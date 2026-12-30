//! W_SetObject — Python `set` type.
//!
//! PyPy equivalent: pypy/objspace/std/setobject.py
//!
//! `setobject.py SetStrategy` is the dispatch. A fresh set is
//! `EmptySetStrategy` (`sstorage` is `erase(None)`). The first `add`
//! (`EmptySetStrategy.add`) installs `IntegerSetStrategy` for a plain int
//! (`is_plain_int1`), `BytesSetStrategy` for an exact `W_BytesObject`,
//! `AsciiSetStrategy` for an exact ASCII `W_UnicodeObject`,
//! `IdentitySetStrategy` when `W_TypeObject.compares_by_identity` holds,
//! and `ObjectSetStrategy` otherwise. `ObjectSetStrategy` stores `ObjectKey`
//! in an [`rordereddict`] and reuses the dict object strategy's hashing and
//! equality. `IdentitySetStrategy` stores the object itself
//! ([`IdentitySetKey`]); its digest is `typedef.py default_identity_hash`.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::gc_hook::GCREF;
use crate::pyobject::*;
use pyre_macros::pyre_class;
use std::sync::atomic::{AtomicUsize, Ordering};

pub static SET_TYPE: PyType = crate::pyobject::new_pytype_with_user_subclass_and_weakref(
    "set",
    &SET_USER_TYPE,
    std::mem::offset_of!(W_SetObject, lifeline),
);
/// `W_SetObjectUser` (`typedef.py` `_getusercls(W_SetObject)`).
pub static SET_USER_TYPE: PyType = crate::pyobject::new_user_pytype_with_access(
    "set",
    &SET_TYPE,
    std::mem::offset_of!(W_SetObjectUser, map),
    &W_SET_USER_MAPDICT_ACCESS,
);
pub static FROZENSET_TYPE: PyType = crate::pyobject::new_pytype_with_user_subclass_and_weakref(
    "frozenset",
    &FROZENSET_USER_TYPE,
    std::mem::offset_of!(W_SetObject, lifeline),
);
/// `W_SetObjectUser` for `frozenset` (`typedef.py` `_getusercls`). The two
/// user typeptrs share one payload layout and one GC tid.
pub static FROZENSET_USER_TYPE: PyType = crate::pyobject::new_user_pytype_with_access(
    "frozenset",
    &FROZENSET_TYPE,
    std::mem::offset_of!(W_SetObjectUser, map),
    &W_SET_USER_MAPDICT_ACCESS,
);

/// setobject.py `W_SetIterObject`.  Unlike the old sequence-iterator
/// adapter this keeps the live set, so a size change is observed by next().
#[pyre_class("set_iterator", static_name = "SET_ITERATOR")]
pub struct W_SetIterObject {
    pub w_set: PyObjectRef,
    pub startlen: usize,
    /// Elements handed out so far, which `descr_reduce` needs and the slot
    /// cursor no longer counts once a hole opens.
    pub index: usize,
    /// Where the next element is read from.  `index` counted table positions
    /// while a delete renumbered them; a tombstoned table renumbers nothing,
    /// so the cursor is a slot and the two part company after a `discard`.
    pub slot: usize,
}

#[expect(
    clippy::not_unsafe_ptr_arg_deref,
    reason = "PyObjectRef is a GC-managed VM handle whose validity is established at the interpreter boundary; this item is the safe object-space facade"
)]
pub fn w_set_iter_new(w_set: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let w_set = crate::gc_roots::pin_root(w_set);
    let startlen = unsafe { w_set_len(w_set) };
    // `malloc_typed_managed` does not collect; the iterator can move at the
    // next minor collection, like the list iterator.
    crate::lltype::malloc_typed_managed(W_SetIterObject {
        ob: PyObject {
            ob_type: &SET_ITERATOR_TYPE as *const PyType,
            w_class: crate::pyobject::get_instantiate(&SET_ITERATOR_TYPE),
        },
        w_set,
        startlen,
        index: 0,
        slot: 0,
    }) as PyObjectRef
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn is_set_iterator(obj: PyObjectRef) -> bool {
    if crate::tagged_int::CAN_BE_TAGGED && crate::tagged_int::is_tagged_int(obj) {
        return false;
    }
    !obj.is_null() && std::ptr::eq((*obj).ob_type, &SET_ITERATOR_TYPE)
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_set_iter_get_set(obj: PyObjectRef) -> PyObjectRef {
    (*(obj as *const W_SetIterObject)).w_set
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_set_iter_set_set(obj: PyObjectRef, w_set: PyObjectRef) {
    (*(obj as *mut W_SetIterObject)).w_set = w_set;
    crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_set_iter_get_startlen(obj: PyObjectRef) -> usize {
    (*(obj as *const W_SetIterObject)).startlen
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_set_iter_set_startlen(obj: PyObjectRef, startlen: usize) {
    (*(obj as *mut W_SetIterObject)).startlen = startlen;
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_set_iter_get_index(obj: PyObjectRef) -> usize {
    (*(obj as *const W_SetIterObject)).index
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_set_iter_set_index(obj: PyObjectRef, index: usize) {
    (*(obj as *mut W_SetIterObject)).index = index;
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_set_iter_get_slot(obj: PyObjectRef) -> usize {
    (*(obj as *const W_SetIterObject)).slot
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_set_iter_set_slot(obj: PyObjectRef, slot: usize) {
    (*(obj as *mut W_SetIterObject)).slot = slot;
}

/// `setobject.py SetStrategy` class identity. A set-specific discriminant:
/// dict's `StrategyKind` names module, map, and kwargs strategies this file
/// does not have (`Ascii` is `AsciiSetStrategy`, not `UnicodeDictStrategy`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SetStrategyKind {
    Empty,
    Object,
    Bytes,
    Ascii,
    Int,
    Identity,
}

impl SetStrategyKind {
    /// `interp_magic.py strategy` reads the concrete strategy class name.
    #[inline]
    pub const fn class_name(self) -> &'static str {
        match self {
            Self::Empty => "EmptySetStrategy",
            Self::Object => "ObjectSetStrategy",
            Self::Bytes => "BytesSetStrategy",
            Self::Ascii => "AsciiSetStrategy",
            Self::Int => "IntegerSetStrategy",
            Self::Identity => "IdentitySetStrategy",
        }
    }
}

/// Failure modes of a set table insert or merge (`W_BaseSetObject.add`,
/// `AbstractUnwrappedSetStrategy.update`).
pub enum SetUpdateError {
    /// An equality callback raised; its concrete exception is parked in the
    /// interpreter's pending dict-key error slot.
    Key(crate::dictmultiobject::DictKeyError),
    /// A callback changed one of the tables while it was being traversed.
    ChangedSize,
    /// Collector allocation failed during `ll_dict_setitem` growth or
    /// `ll_dict_copy`. The pending exception is still in the shared channel.
    Memory,
    /// Failure hashing the incoming wrapped element during ordinary add.
    /// Probe/equality failure and hashing a previously stored key during a
    /// strategy switch stay [`Self::Key`].
    Hash(crate::dictmultiobject::DictKeyError),
}

/// Word status of [`SetStrategy::add`] / [`w_set_add_checked`].
///
/// `setobject.py SetStrategy.add` returns `None`; a raise is
/// `exceptiontransform.py` `exc_data`. rustc `Result<(), SetUpdateError>` is
/// a 1-byte enum, so a residual CALL of the vtable slot cannot return the
/// interned Result shell jitcode GETFIELDs. These Signed codes are that
/// return word instead. After descent the Integer path is constant
/// [`SET_ADD_OK`].
pub const SET_ADD_OK: i64 = 0;
pub const SET_ADD_KEY: i64 = -1;
pub const SET_ADD_CHANGED_SIZE: i64 = -2;
pub const SET_ADD_MEMORY: i64 = -3;
pub const SET_ADD_HASH: i64 = -4;

fn set_update_status(err: SetUpdateError) -> i64 {
    match err {
        SetUpdateError::Key(_) => SET_ADD_KEY,
        SetUpdateError::ChangedSize => SET_ADD_CHANGED_SIZE,
        SetUpdateError::Memory => SET_ADD_MEMORY,
        SetUpdateError::Hash(_) => SET_ADD_HASH,
    }
}

fn set_add_status(result: Result<(), SetUpdateError>) -> i64 {
    match result {
        Ok(()) => SET_ADD_OK,
        Err(err) => set_update_status(err),
    }
}

/// Reconstruct the status word. `0` is success.
pub fn set_update_error_from_status(status: i64) -> Option<SetUpdateError> {
    match status {
        SET_ADD_OK => None,
        SET_ADD_KEY => Some(SetUpdateError::Key(crate::dictmultiobject::DictKeyError)),
        SET_ADD_CHANGED_SIZE => Some(SetUpdateError::ChangedSize),
        SET_ADD_MEMORY => Some(SetUpdateError::Memory),
        SET_ADD_HASH => Some(SetUpdateError::Hash(crate::dictmultiobject::DictKeyError)),
        _ => Some(SetUpdateError::Key(crate::dictmultiobject::DictKeyError)),
    }
}

/// `setobject.py SetStrategy`. `EmptySetStrategy`, `BytesSetStrategy`,
/// `AsciiSetStrategy`, `IntegerSetStrategy`, `IdentitySetStrategy`, and
/// `ObjectSetStrategy` are the live kinds. `W_BaseSetObject` methods are
/// one-line `self.strategy.<op>(self, ...)` forwards: the public `w_set_*`
/// entry points take [`w_set_lock`] (or [`w_set_lock_pair`]), read `strategy`
/// under that same lock as `sstorage`, and call the method here.
/// [`w_set_object_storage`] is only valid for `SetStrategyKind::Object`.
pub trait SetStrategy {
    fn strategy_kind(&self) -> SetStrategyKind;

    /// `SetStrategy.get_empty_storage`.
    fn get_empty_storage(&self) -> GCREF;

    /// `SetStrategy.length`. The published atomic `len` slot, the count
    /// [`w_set_len`] loads without the stripe.
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`.
    unsafe fn length(&self, w_set: PyObjectRef) -> usize;

    /// `SetStrategy.add`. `w_key` is the wrapped element
    /// (`setobject.py SetStrategy.add` / `W_BaseSetObject.add`).
    /// Returns [`SET_ADD_OK`] or a negative [`SetUpdateError`] code: the
    /// Signed word a residual CALL of this slot can return.
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
    unsafe fn add(&self, w_set: PyObjectRef, w_key: PyObjectRef) -> i64;

    /// `SetStrategy.remove`. A removal that empties the live set calls
    /// `W_BaseSetObject.switch_to_empty_strategy` (`W_SetObject._discard_from_set`).
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
    unsafe fn remove(
        &self,
        w_set: PyObjectRef,
        key: crate::dictmultiobject::ObjectKey,
        hash: i64,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError>;

    /// `SetStrategy.has_key`.
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
    /// `hash` is the `space.hash_w` digest of `key.0`.
    unsafe fn has_key(
        &self,
        w_set: PyObjectRef,
        key: crate::dictmultiobject::ObjectKey,
        hash: i64,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError>;

    /// `SetStrategy.has_key` for a wrapped element without a precomputed digest.
    ///
    /// Unwrapped strategies check `is_correct_type` first and switch to
    /// `ObjectSetStrategy` on mismatch; `ObjectSetStrategy` captures and pins
    /// `sstorage` before `rordereddict.py ll_dict_contains` hashes `w_key`, so a
    /// reentrant `__hash__` clearing `w_set` still probes the captured table.
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
    unsafe fn has_key_w(
        &self,
        w_set: PyObjectRef,
        w_key: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError>;

    /// `SetStrategy.clear`.
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
    unsafe fn clear(&self, w_set: PyObjectRef);

    /// `SetStrategy.popitem`. `None` is the KeyError the caller raises.
    /// `AbstractUnwrappedSetStrategy.popitem` does not switch to empty.
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
    unsafe fn popitem(&self, w_set: PyObjectRef) -> Option<PyObjectRef>;

    /// `SetStrategy.get_storage_copy` — clone `w_set`'s erased storage.
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds
    /// `w_set_lock_pair`.
    unsafe fn get_storage_copy(&self, w_set: PyObjectRef)
    -> Result<(GCREF, usize), SetUpdateError>;

    /// `SetStrategy.getkeys`.
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
    unsafe fn getkeys(&self, w_set: PyObjectRef) -> Vec<PyObjectRef>;

    /// Next live iteration slot at or after `from`
    /// (`EmptyIteratorImplementation.next_entry`,
    /// `IntegerIteratorImplementation`, `_ll_dictnext` Signed index).
    /// `-1` when none remain.
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
    unsafe fn next_slot(&self, w_set: PyObjectRef, from: usize) -> isize;

    /// One `iterkeys_with_hash` step: the key stored at `slot`, or
    /// `PY_NULL` on a miss.
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
    unsafe fn key_at(&self, w_set: PyObjectRef, slot: usize) -> PyObjectRef;

    /// `num_ever_used_items` (`rordereddict.py` `_ll_dictnext`).
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
    unsafe fn num_ever_used_items(&self, w_set: PyObjectRef) -> usize;

    /// Key half of `iterkeys_with_hash` at `index`. Null when the slot is dead.
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
    unsafe fn iterkey_at(&self, w_set: PyObjectRef, index: usize) -> *mut PyObject;

    /// Digest half of [`SetStrategy::iterkey_at`].
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
    unsafe fn iterkey_hash_at(&self, w_set: PyObjectRef, index: usize) -> i64;

    /// Digests already stored on the elements, for `W_FrozensetObject.descr_hash`.
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
    unsafe fn stored_hashes(&self, w_set: PyObjectRef) -> Vec<i64>;

    /// `SetStrategy.update`.
    ///
    /// # Safety
    /// Both arguments must point at valid `W_SetObject`s. Caller holds
    /// `w_set_lock_pair`.
    unsafe fn update(&self, w_set: PyObjectRef, w_other: PyObjectRef)
    -> Result<(), SetUpdateError>;

    /// `SetStrategy.difference`.
    ///
    /// # Safety
    /// Both arguments must point at valid `W_SetObject`s. Caller holds
    /// `w_set_lock_pair`.
    unsafe fn difference(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<PyObjectRef, SetUpdateError>;

    /// `SetStrategy.difference_update`.
    ///
    /// # Safety
    /// Both arguments must point at valid `W_SetObject`s. Caller holds
    /// `w_set_lock_pair`.
    unsafe fn difference_update(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError>;

    /// `SetStrategy.equals`.
    ///
    /// # Safety
    /// Both arguments must point at valid `W_SetObject`s. Caller holds
    /// `w_set_lock_pair`.
    unsafe fn equals(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError>;

    /// `SetStrategy.issubset`.
    ///
    /// # Safety
    /// Both arguments must point at valid `W_SetObject`s. Caller holds
    /// `w_set_lock_pair`.
    unsafe fn issubset(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError>;

    /// `SetStrategy.isdisjoint`.
    ///
    /// # Safety
    /// Both arguments must point at valid `W_SetObject`s. Caller holds
    /// `w_set_lock_pair`.
    unsafe fn isdisjoint(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError>;

    /// `SetStrategy.intersect`.
    ///
    /// # Safety
    /// Both arguments must point at valid `W_SetObject`s. Caller holds
    /// `w_set_lock_pair`.
    unsafe fn intersect(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<PyObjectRef, SetUpdateError>;

    /// `SetStrategy.intersect_update`.
    ///
    /// # Safety
    /// Both arguments must point at valid `W_SetObject`s. Caller holds
    /// `w_set_lock_pair`.
    unsafe fn intersect_update(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError>;

    /// `AbstractUnwrappedSetStrategy._intersect_wrapped`.
    ///
    /// # Safety
    /// Both arguments must point at valid `W_SetObject`s. Caller holds
    /// `w_set_lock_pair`.
    unsafe fn intersect_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError>;

    /// `SetStrategy.symmetric_difference`.
    ///
    /// # Safety
    /// Both arguments must point at valid `W_SetObject`s. Caller holds
    /// `w_set_lock_pair`.
    unsafe fn symmetric_difference(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<PyObjectRef, SetUpdateError>;

    /// `SetStrategy.symmetric_difference_update`.
    ///
    /// # Safety
    /// Both arguments must point at valid `W_SetObject`s. Caller holds
    /// `w_set_lock_pair`.
    unsafe fn symmetric_difference_update(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError>;

    /// Element `PyObjectRef` slots. `EmptySetStrategy` and `IntegerSetStrategy`
    /// have none (`IntegerSetStrategy` keys are `i64`). `BytesSetStrategy`
    /// and `AsciiSetStrategy` visit the key block (`BytesKey` / `StrKey`).
    /// `IdentitySetStrategy` visits the object pointer on [`IdentitySetKey`].
    ///
    /// # Safety
    /// `w_set` must point at a valid `W_SetObject`.
    unsafe fn walk_gc_refs(&self, w_set: PyObjectRef, visitor: &mut dyn FnMut(*mut PyObjectRef));
}

/// One-word set-strategy slot.
///
/// `W_BaseSetObject.strategy` is one instance pointer. A `&dyn SetStrategy`
/// in the object would be a fat pointer, and the unit-struct singletons are
/// zero-sized, so this `#[repr(C)]` holder is what `strategy` stores.
///
/// `imp`'s data word is the strategy instance: this holder for a prebuilt
/// strategy, or `owner` for a per-dict one.
#[repr(C)]
pub struct SetStrategyRef {
    /// Compared by field so the strategy check reads `getfield`.
    pub kind: SetStrategyKind,
    pub imp: &'static dyn SetStrategy,
    /// `space.fromcache` singletons leave this null.
    pub owner: GCREF,
}

/// MiniMark-allocated by `malloc_typed_immortal` with the tid from `set_strategy_ref_gc_type_id`.
impl crate::lltype::GcType for SetStrategyRef {
    fn type_id() -> u32 {
        set_strategy_ref_gc_type_id()
    }
    const SIZE: usize = std::mem::size_of::<SetStrategyRef>();
}

unsafe impl Sync for SetStrategyRef {}
unsafe impl Send for SetStrategyRef {}

impl std::ops::Deref for SetStrategyRef {
    type Target = dyn SetStrategy;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.imp
    }
}

impl SetStrategyRef {
    /// Holder whose `imp` vtable is the rustc vtable
    /// [`crate::register_dyn_impl_vtable!`] published for this impl
    /// (`CallControl.getfunctionptr` / `bytecode_for_address`).
    #[inline]
    pub fn new(kind: SetStrategyKind, imp: &'static dyn SetStrategy, owner: GCREF) -> Self {
        debug_assert!(
            crate::lltype::is_registered_dyn_impl_vtable(
                crate::lltype::fat_vtable_word(imp),
                "SetStrategy",
            ),
            "SetStrategyRef vtable is not the registered rustc vtable (`getfunctionptr`)"
        );
        Self { kind, imp, owner }
    }
}

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `SetStrategyRef`.
pub static SET_STRATEGY_REF_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

/// Runtime-assigned GC type id for a `SetStrategyRef` holder.
static SET_STRATEGY_REF_GC_TYPE_ID: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// Record the GC type id registered for the `SetStrategyRef` box.
pub fn set_set_strategy_ref_gc_type_id(id: u32) {
    SET_STRATEGY_REF_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Relaxed);
}

/// Read the runtime-assigned GC type id for the `SetStrategyRef` box.
#[majit_macros::dont_look_inside]
pub fn set_strategy_ref_gc_type_id() -> u32 {
    SET_STRATEGY_REF_GC_TYPE_ID.load(std::sync::atomic::Ordering::Relaxed)
}

/// Rewrite a prebuilt holder's GC header type id, keeping its immortal flags.
///
/// `define_prebuilt_set_strategy_ref!` accessors allocate through
/// `malloc_typed_immortal`, which stamps tid 0 when no collector has
/// registered `SetStrategyRef` yet. `build_gc` restamps the live tid
/// after `register_leaf_storage_box` publishes it, the way
/// `GCTypeLayoutBuilder.consider_constant` visits prebuilts after type
/// ids are assigned.
pub fn stamp_prebuilt_set_strategy_ref(holder: &'static SetStrategyRef, tid: u32) {
    unsafe {
        let hdr = majit_gc::header::header_of(holder as *const SetStrategyRef as usize);
        *hdr = majit_gc::header::GcHeader::with_flags(tid, (*hdr).flags());
    }
}

/// The trait object a prebuilt holder stores: its data word is the holder
/// itself, so the word the JIT reads as `imp`'s data is the prebuilt
/// strategy instance (a GC object), as `space.fromcache(StrategyCls)` is.
/// Every stateless strategy is zero-sized, so a reference to it is valid at
/// the holder's address. The vtable word is copied from `strategy`, which
/// must already have been coerced through that impl's `canonical_dyn`
/// (`CallControl.getfunctionptr` / `rclass.getvtable`).
///
/// # Safety
///
/// `holder` must be the non-null, pointer-aligned address of a live immortal
/// allocation (the prebuilt holder itself) that is never freed, since the
/// returned reference is `'static`.
pub unsafe fn prebuilt_set_strategy_imp(
    strategy: &'static dyn SetStrategy,
    holder: usize,
) -> &'static dyn SetStrategy {
    assert_ne!(holder, 0);
    assert_eq!(
        std::mem::size_of_val(strategy),
        0,
        "a prebuilt strategy is stateless"
    );
    assert_eq!(holder % std::mem::align_of::<usize>(), 0);
    let vtable = crate::lltype::fat_vtable_word(strategy);
    debug_assert!(
        crate::lltype::is_registered_dyn_impl_vtable(vtable, "SetStrategy"),
        "prebuilt SetStrategy vtable is not the registered rustc vtable (`getfunctionptr`)"
    );
    unsafe { &*crate::lltype::fat_ptr_from_parts::<dyn SetStrategy>(holder as *const (), vtable) }
}

/// Same-file `LOAD_GLOBAL` of the OnceLock plus `get_or_init`, matching
/// [`crate::noneobject::w_none`]. The registered refs row is the GC object,
/// not the lock. `get_or_init` lives in the accessor body so the translator
/// folds it to `ConstRefAddr`.
macro_rules! define_prebuilt_set_strategy_ref {
    ($cell:ident, $accessor:ident, $kind:expr, $imp:expr, $canonical_dyn:path) => {
        static $cell: ::std::sync::OnceLock<usize> = ::std::sync::OnceLock::new();
        /// Process-wide `space.fromcache(StrategyCls)` holder. Prebuilt GC
        /// object (`malloc_typed_immortal`), matching `w_not_implemented`.
        /// The holder's `imp` data word is the holder itself; the vtable
        /// word is `$canonical_dyn`'s rustc vtable (`getfunctionptr`).
        #[inline]
        pub fn $accessor() -> &'static crate::setobject::SetStrategyRef {
            let addr = *$cell.get_or_init(|| {
                let imp: &'static dyn crate::setobject::SetStrategy =
                    unsafe { &*$canonical_dyn($imp) };
                let p = crate::lltype::malloc_typed_immortal(
                    crate::setobject::SetStrategyRef::new($kind, imp, ::std::ptr::null_mut()),
                );
                unsafe {
                    (*p).imp = crate::setobject::prebuilt_set_strategy_imp(imp, p as usize);
                }
                p as usize
            });
            unsafe { &*(addr as *const crate::setobject::SetStrategyRef) }
        }
    };
}

/// `setobject.py ObjectSetStrategy`. The erased box is [`SetItemsStorage`]
/// (`newset` → `r_dict(eq_w, hash_w)`).
pub struct ObjectSetStrategy;

/// `setobject.py ObjectSetStrategy` process-wide singleton
/// (`space.fromcache(ObjectSetStrategy)`).
pub static OBJECT_SET_STRATEGY: ObjectSetStrategy = ObjectSetStrategy;

// Each holder is a prebuilt GC object (`space.fromcache` /
// `GCTypeLayoutBuilder.consider_constant` / `init_gc_object_immortal`).
// A bare Rust static would lose the header at `addr-8`.
// Holder `W_SetObject.strategy` points at.
define_prebuilt_set_strategy_ref!(
    OBJECT_SET_STRATEGY_REF,
    object_set_strategy_ref,
    SetStrategyKind::Object,
    &OBJECT_SET_STRATEGY,
    DYN_IMPL_ObjectSetStrategy_canonical_dyn
);

/// `setobject.py EmptySetStrategy`. `get_empty_storage` is `erase(None)`.
pub struct EmptySetStrategy;

/// `setobject.py EmptySetStrategy` process-wide singleton
/// (`space.fromcache(EmptySetStrategy)`).
pub static EMPTY_SET_STRATEGY: EmptySetStrategy = EmptySetStrategy;

// Holder installed by `W_BaseSetObject.switch_to_empty_strategy`.
define_prebuilt_set_strategy_ref!(
    EMPTY_SET_STRATEGY_REF,
    empty_set_strategy_ref,
    SetStrategyKind::Empty,
    &EMPTY_SET_STRATEGY,
    DYN_IMPL_EmptySetStrategy_canonical_dyn
);

/// `setobject.py IntegerSetStrategy`. The erased box is [`IntSetStorage`]
/// (`erase({})` of plain ints). `is_correct_type` is `is_plain_int1`.
pub struct IntegerSetStrategy;

/// `setobject.py IntegerSetStrategy` process-wide singleton
/// (`space.fromcache(IntegerSetStrategy)`).
pub static INTEGER_SET_STRATEGY: IntegerSetStrategy = IntegerSetStrategy;

// Holder installed by `EmptySetStrategy.add` for a plain int.
define_prebuilt_set_strategy_ref!(
    INTEGER_SET_STRATEGY_REF,
    integer_set_strategy_ref,
    SetStrategyKind::Int,
    &INTEGER_SET_STRATEGY,
    DYN_IMPL_IntegerSetStrategy_canonical_dyn
);

/// `setobject.py BytesSetStrategy`. The erased box is [`BytesSetStorage`]
/// (`erase({})` of the `bytes` block). `is_correct_type` is
/// `type(w_key) is W_BytesObject`.
pub struct BytesSetStrategy;

/// `setobject.py BytesSetStrategy` process-wide singleton
/// (`space.fromcache(BytesSetStrategy)`).
pub static BYTES_SET_STRATEGY: BytesSetStrategy = BytesSetStrategy;

// Holder installed by `EmptySetStrategy.add` for an exact `bytes`.
define_prebuilt_set_strategy_ref!(
    BYTES_SET_STRATEGY_REF,
    bytes_set_strategy_ref,
    SetStrategyKind::Bytes,
    &BYTES_SET_STRATEGY,
    DYN_IMPL_BytesSetStrategy_canonical_dyn
);

/// `setobject.py AsciiSetStrategy`. The erased box is [`AsciiSetStorage`]
/// (`erase({})` of the utf8 text). `is_correct_type` is
/// `type(w_key) is W_UnicodeObject and w_key.is_ascii()`.
pub struct AsciiSetStrategy;

/// `setobject.py AsciiSetStrategy` process-wide singleton
/// (`space.fromcache(AsciiSetStrategy)`).
pub static ASCII_SET_STRATEGY: AsciiSetStrategy = AsciiSetStrategy;

// Holder installed by `EmptySetStrategy.add` for an exact ASCII `str`.
define_prebuilt_set_strategy_ref!(
    ASCII_SET_STRATEGY_REF,
    ascii_set_strategy_ref,
    SetStrategyKind::Ascii,
    &ASCII_SET_STRATEGY,
    DYN_IMPL_AsciiSetStrategy_canonical_dyn
);

/// `setobject.py IdentitySetStrategy`. The erased box is [`IdentitySetStorage`]
/// (`erase({})` of the object itself). `is_correct_type` is
/// `W_TypeObject.compares_by_identity`.
pub struct IdentitySetStrategy;

/// `setobject.py IdentitySetStrategy` process-wide singleton
/// (`space.fromcache(IdentitySetStrategy)`).
pub static IDENTITY_SET_STRATEGY: IdentitySetStrategy = IdentitySetStrategy;

// Holder installed by `EmptySetStrategy.add` when `W_TypeObject.compares_by_identity` holds.
define_prebuilt_set_strategy_ref!(
    IDENTITY_SET_STRATEGY_REF,
    identity_set_strategy_ref,
    SetStrategyKind::Identity,
    &IDENTITY_SET_STRATEGY,
    DYN_IMPL_IdentitySetStrategy_canonical_dyn
);

/// Python set object.
///
/// Layout: `[ob_header | sstorage | strategy | len | hash | lifeline]`,
/// the `W_BaseSetObject` slots `sstorage` and `strategy` (`setobject.py`) plus
/// the atomic count and the frozenset hash cache. `sstorage` is the erased box;
/// [`SetItemsStorage`] (`ObjectSetStrategy.unerase`), [`IntSetStorage`]
/// (`IntegerSetStrategy.unerase`), [`BytesSetStorage`]
/// (`BytesSetStrategy.unerase`), [`AsciiSetStorage`]
/// (`AsciiSetStrategy.unerase`), or [`IdentitySetStorage`]
/// (`IdentitySetStrategy.unerase`).
#[repr(C)]
pub struct W_SetObject {
    pub ob_header: PyObject,
    /// `setobject.py W_BaseSetObject.sstorage`. The cast to [`GCREF`] is the
    /// erase; [`w_set_object_storage`] casts it back. Null is
    /// `EmptySetStrategy.get_empty_storage` (`erase(None)`).
    pub sstorage: GCREF,
    /// `setobject.py W_BaseSetObject.strategy`, one word. `w_set_new` stores
    /// [`empty_set_strategy_ref`]; the first add stores
    /// [`integer_set_strategy_ref`], [`bytes_set_strategy_ref`],
    /// [`ascii_set_strategy_ref`], [`identity_set_strategy_ref`], or
    /// [`object_set_strategy_ref`].
    pub strategy: &'static SetStrategyRef,
    /// Element count, read WITHOUT the stripe lock.
    ///
    /// `Objects/setobject.c set_len` answers `len(s)` as
    /// `FT_ATOMIC_LOAD_SSIZE_RELAXED(so->used)` — a relaxed atomic load and no
    /// critical section — so a reader is entitled to a value from either side
    /// of a concurrent mutation but never to a torn one.  The JIT's `len` fold
    /// lowers to exactly that load (`set_len_descr`), which is why the slot
    /// cannot be a plain `usize`: the mutators below write it while a compiled
    /// loop is reading, and only an atomic makes that pair defined.
    ///
    /// Same size and bit validity as `usize`, so the descriptor group keeps
    /// reading it as `Type::Int` at `offset_of!` — the shape
    /// `W_TupleObject.hash` already uses.
    pub len: AtomicUsize,
    /// setobject.py `W_FrozensetObject.hash = DEFAULT_HASH`.
    pub hash: i64,
    /// `setobject.py W_BaseSetObject` `_lifeline_` methods. Exact `set` and
    /// `frozenset` instances store the lifeline here; a `_getusercls` subclass
    /// keeps this null and uses `MapdictWeakrefSupport`.
    pub lifeline: PyObjectRef,
}

impl W_SetObject {
    /// `FT_ATOMIC_LOAD_SSIZE_RELAXED(so->used)`.
    #[inline]
    pub fn len_relaxed(&self) -> usize {
        self.len.load(Ordering::Relaxed)
    }

    /// `FT_ATOMIC_STORE_SSIZE_RELAXED(so->used, n)`.
    #[inline]
    pub fn set_len_relaxed(&self, n: usize) {
        self.len.store(n, Ordering::Relaxed);
    }
}

/// The translated user-subclass layout selected by `typedef.py` `_getusercls`.
/// `W_SetObject` remains the base payload; `MapdictStorageMixin` contributes
/// its fields only to the generated user class. `set` and `frozenset`
/// subclass instances share this layout.
#[repr(C)]
pub struct W_SetObjectUser {
    pub base: W_SetObject,
    pub map: crate::mapdict::MapRef,
    pub storage: *mut crate::object_array::ItemsBlock,
}

const _: () = {
    assert!(
        std::mem::offset_of!(W_SetObjectUser, storage)
            == std::mem::offset_of!(W_SetObjectUser, map)
                + std::mem::size_of::<crate::mapdict::MapRef>()
    );
};

crate::mapdict_mixin_access! {
    /// Typed mixin accessors (`typedef.py` `_getusercls` `import_from_mixin`).
    /// `set` and `frozenset` user typeptrs share this layout.
    pub static W_SET_USER_MAPDICT_ACCESS for W_SetObjectUser;
}

/// GC type id assigned to `W_SetObject` at JitDriver init time.
pub const W_SET_GC_TYPE_ID: u32 = 30;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_SetObject`.
pub static W_SET_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_SET_GC_TYPE_ID);

/// GC-managed element table shared by `set` and `frozenset` bodies.
///
/// Keyed with [`ObjectKeyBuildHasher`](crate::dictmultiobject::ObjectKeyBuildHasher),
/// the same custom-table policy `ObjectDictStorage` uses: the digest already
/// *is* `space.hash_w(obj)` in `Entry.f_hash`, and the table carries
/// `fnkeyeq` / `fnkeyhash` (`setobject.py` `newset`).
pub type SetItemsStorage = crate::rordereddict::RDict<
    crate::dictmultiobject::ObjectKey,
    (),
    crate::dictmultiobject::ObjectKeyBuildHasher,
>;

/// `setobject.py IntegerSetStrategy.get_empty_dict` — `{}` of plain ints.
/// Keys are `i64` (`plain_int_w`); the table hash is [`IntKeyHash`]
/// (`ll_int_hash`), not a second digest of the key.
pub type IntSetStorage = crate::rordereddict::RDict<i64, (), crate::dictmultiobject::IntKeyHash>;

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for int-set `DICTENTRYARRAY`.
pub static INT_SET_ENTRIES_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

/// Runtime-assigned GC type id for the [`IntSetStorage`] entries array
/// (`GcArray` of `i64` keys and unit values; no `PyObjectRef`).
static INT_SET_ENTRIES_GC_TYPE_ID: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// Record the GC type id registered for the [`IntSetStorage`] entries array.
pub fn set_int_set_entries_gc_type_id(id: u32) {
    INT_SET_ENTRIES_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Relaxed);
}

/// Read the runtime-assigned GC type id for the [`IntSetStorage`] entries array.
#[majit_macros::dont_look_inside]
pub fn int_set_entries_gc_type_id() -> u32 {
    INT_SET_ENTRIES_GC_TYPE_ID.load(std::sync::atomic::Ordering::Relaxed)
}

impl crate::rordereddict::GcEntriesType for (i64, ()) {
    fn entries_gc_type_id() -> u32 {
        int_set_entries_gc_type_id()
    }
}

/// `setobject.py BytesSetStrategy.get_empty_dict` — `{}` of `bytes` blocks.
/// The key is [`BytesKey`](crate::dictmultiobject::BytesKey), the same block
/// `BytesDictStorage` stores; the table hash is [`BytesKeyHash`]
/// (`dictmultiobject.rs`), not `space.hash_w`.
pub type BytesSetStorage = crate::rordereddict::RDict<
    crate::dictmultiobject::BytesKey,
    (),
    crate::dictmultiobject::BytesKeyHash,
>;

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for bytes-set `DICTENTRYARRAY`.
pub static BYTES_SET_ENTRIES_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

/// Runtime-assigned GC type id for the [`BytesSetStorage`] entries array.
/// The registration traces the `BytesKey` block pointer
/// (`BytesKey::GC_REF_OFFSETS`).
static BYTES_SET_ENTRIES_GC_TYPE_ID: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// Record the GC type id registered for the [`BytesSetStorage`] entries array.
pub fn set_bytes_set_entries_gc_type_id(id: u32) {
    BYTES_SET_ENTRIES_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Relaxed);
}

/// Read the runtime-assigned GC type id for the [`BytesSetStorage`] entries array.
#[majit_macros::dont_look_inside]
pub fn bytes_set_entries_gc_type_id() -> u32 {
    BYTES_SET_ENTRIES_GC_TYPE_ID.load(std::sync::atomic::Ordering::Relaxed)
}

impl crate::rordereddict::GcEntriesType for (crate::dictmultiobject::BytesKey, ()) {
    fn entries_gc_type_id() -> u32 {
        bytes_set_entries_gc_type_id()
    }
}

/// `setobject.py AsciiSetStrategy.get_empty_dict` — `{}` of utf8 text.
/// The key is [`StrKey`](crate::celldict::StrKey) over an rstr `STR`
/// (`Utf8Str`); the table hash is [`StrKeyBuildHasher`]
/// (`celldict.rs` `ModuleDictEntries`), not `space.hash_w`.
pub type AsciiSetStorage = crate::rordereddict::RDict<
    crate::celldict::StrKey,
    (),
    crate::dictmultiobject::StrKeyBuildHasher,
>;

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for ascii-set `DICTENTRYARRAY`.
pub static ASCII_SET_ENTRIES_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

/// Runtime-assigned GC type id for the [`AsciiSetStorage`] entries array.
/// The registration traces the `StrKey` block pointer
/// (`StrKey::GC_REF_OFFSETS`).
static ASCII_SET_ENTRIES_GC_TYPE_ID: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// Record the GC type id registered for the [`AsciiSetStorage`] entries array.
pub fn set_ascii_set_entries_gc_type_id(id: u32) {
    ASCII_SET_ENTRIES_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Relaxed);
}

/// Read the runtime-assigned GC type id for the [`AsciiSetStorage`] entries array.
#[majit_macros::dont_look_inside]
pub fn ascii_set_entries_gc_type_id() -> u32 {
    ASCII_SET_ENTRIES_GC_TYPE_ID.load(std::sync::atomic::Ordering::Relaxed)
}

impl crate::rordereddict::GcEntriesType for (crate::celldict::StrKey, ()) {
    fn entries_gc_type_id() -> u32 {
        ascii_set_entries_gc_type_id()
    }
}

/// Identity-set key: the object itself (`IdentitySetStrategy.get_empty_dict`
/// `{}`). Equality and the table hash are the object pointer, the same
/// contract as [`crate::identitydict::IdentityKey`]. The insertion digest is
/// `typedef.py default_identity_hash` of the object, recomputed by
/// [`identity_set_digest`], not stored.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct IdentitySetKey(pub PyObjectRef);

/// `typedef.py` `default_identity_hash`: `compute_identity_hash`, which `gc_identityhash` already
/// mangles (MiniMark `identityhash`).
#[inline]
pub(crate) fn identity_set_digest(obj: PyObjectRef) -> i64 {
    crate::gc_hook::gc_identityhash(obj as usize) as i64
}

impl std::hash::Hash for IdentitySetKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // rclass.ll_inst_hash: lltype.identityhash is a Signed word.
        state.write_i64(identity_set_digest(self.0));
    }
}

impl PartialEq for IdentitySetKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for IdentitySetKey {}

impl crate::rordereddict::EntryDummy for IdentitySetKey {
    fn dummy() -> Self {
        Self(std::ptr::null_mut())
    }
}

impl crate::rordereddict::DirectCompare for IdentitySetKey {
    #[inline]
    fn direct_compare(&self, key: &Self) -> bool {
        std::ptr::eq(self.0, key.0)
    }
}

impl crate::rordereddict::GcRefOffsets for IdentitySetKey {
    const GC_REF_OFFSETS: &'static [usize] = &[0];
    const NEEDS_WRITE_BARRIER: bool = true;

    fn gc_word(self) -> crate::gc_hook::GCREF {
        self.0 as crate::gc_hook::GCREF
    }

    fn with_gc_word(self, word: crate::gc_hook::GCREF) -> Self {
        IdentitySetKey(word as crate::pyobject::PyObjectRef)
    }
}

/// `setobject.py IdentitySetStrategy.get_empty_dict` — `{}` keyed by
/// object identity. The key is [`IdentitySetKey`]. The table hash is
/// `gc_identityhash` as is, the hasher `IdentityDictStorage` uses.
/// `(IdentityKey, PyObjectRef)` is the identity-dict entries id; this
/// table's value is `()`.
pub type IdentitySetStorage = crate::rordereddict::RDict<
    IdentitySetKey,
    (),
    crate::dictmultiobject::CachedObjectDigestBuildHasher,
>;

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for identity-set `DICTENTRYARRAY`.
pub static IDENTITY_SET_ENTRIES_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

/// Runtime-assigned GC type id for the [`IdentitySetStorage`] entries array.
/// The registration traces the object pointer on [`IdentitySetKey`]
/// (`IdentitySetKey::GC_REF_OFFSETS`).
static IDENTITY_SET_ENTRIES_GC_TYPE_ID: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// Record the GC type id registered for the [`IdentitySetStorage`] entries array.
pub fn set_identity_set_entries_gc_type_id(id: u32) {
    IDENTITY_SET_ENTRIES_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Relaxed);
}

/// Read the runtime-assigned GC type id for the [`IdentitySetStorage`] entries array.
#[majit_macros::dont_look_inside]
pub fn identity_set_entries_gc_type_id() -> u32 {
    IDENTITY_SET_ENTRIES_GC_TYPE_ID.load(std::sync::atomic::Ordering::Relaxed)
}

impl crate::rordereddict::GcEntriesType for (IdentitySetKey, ()) {
    fn entries_gc_type_id() -> u32 {
        identity_set_entries_gc_type_id()
    }
}

/// `setobject.py ObjectSetStrategy.unerase` — the erased `sstorage` word
/// cast back to [`SetItemsStorage`].
///
/// # Safety
/// `obj` must point to a valid `W_SetObject` whose strategy is
/// [`OBJECT_SET_STRATEGY`].
#[inline]
pub unsafe fn w_set_object_storage<'a>(obj: PyObjectRef) -> &'a SetItemsStorage {
    &*object_set_storage_ptr(&*(obj as *const W_SetObject))
}

/// Mutable [`w_set_object_storage`].
///
/// # Safety
/// Same as [`w_set_object_storage`].
#[inline]
pub unsafe fn w_set_object_storage_mut<'a>(obj: PyObjectRef) -> &'a mut SetItemsStorage {
    &mut *object_set_storage_ptr(&*(obj as *const W_SetObject))
}

/// Pointer form of [`w_set_object_storage`]. Debug-asserts `SetStrategyKind::Object`.
#[inline]
unsafe fn object_set_storage_ptr(set: &W_SetObject) -> *mut SetItemsStorage {
    debug_assert_eq!(set.strategy.kind, SetStrategyKind::Object);
    set.sstorage as *mut SetItemsStorage
}

#[inline]
unsafe fn set_object_table_ptr(obj: PyObjectRef) -> Option<*const SetItemsStorage> {
    let set = &*(obj as *const W_SetObject);
    if set.strategy.kind == SetStrategyKind::Object && !set.sstorage.is_null() {
        Some(set.sstorage as *const SetItemsStorage)
    } else {
        None
    }
}

unsafe fn hash_item_space(item: PyObjectRef) -> (crate::dictmultiobject::ObjectKey, i64) {
    let _roots = crate::gc_roots::push_roots();
    let slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(item);
    let hash = crate::dict_callbacks::space_hash_w(obj);
    // The failed call has no result on a c_last_exception edge.
    // This infallible probe chooses the hash trampoline's error value.
    let hash = if crate::interp_exceptions::rpyexc_occurred() {
        let _ = crate::interp_exceptions::rpyexc_fetch();
        0
    } else {
        hash
    };
    (
        crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(slot)),
        hash,
    )
}

unsafe fn hash_item_space_checked(
    item: PyObjectRef,
) -> Result<(crate::dictmultiobject::ObjectKey, i64), crate::dictmultiobject::DictKeyError> {
    let _roots = crate::gc_roots::push_roots();
    let slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(item);
    let hash = crate::dict_callbacks::space_hash_w(obj);
    if crate::interp_exceptions::rpyexc_occurred() {
        return Err(crate::dictmultiobject::DictKeyError);
    }
    Ok((
        crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(slot)),
        hash,
    ))
}

unsafe fn hash_set_item(
    w_set: PyObjectRef,
    item: PyObjectRef,
) -> (crate::dictmultiobject::ObjectKey, i64) {
    match set_object_table_ptr(w_set) {
        Some(table) => crate::dictmultiobject::object_key_for(table, item),
        None => hash_item_space(item),
    }
}

unsafe fn hash_set_item_checked(
    w_set: PyObjectRef,
    item: PyObjectRef,
) -> Result<(crate::dictmultiobject::ObjectKey, i64), crate::dictmultiobject::DictKeyError> {
    match set_object_table_ptr(w_set) {
        Some(table) => crate::dictmultiobject::object_key_for_checked(table, item),
        None => hash_item_space_checked(item),
    }
}

/// True when `items` is still this set's live `ObjectSetStrategy` box.
///
/// `switch_to_empty_strategy` leaves `sstorage` null
/// (`EmptySetStrategy.get_empty_storage`). A probe that captured the old
/// box must not unerase the live word after that.
#[inline]
fn same_live_object_box(set: &W_SetObject, items: *mut SetItemsStorage) -> bool {
    set.strategy.kind == SetStrategyKind::Object && set.sstorage == items as GCREF
}

/// `BytesSetStrategy.is_correct_type` — `type(w_key) is W_BytesObject`.
#[inline]
unsafe fn is_exact_bytes_object(obj: PyObjectRef) -> bool {
    crate::is_exact_type(obj, &crate::BYTES_TYPE)
}

/// `AsciiSetStrategy.is_correct_type` — exact `W_UnicodeObject` and
/// `W_UnicodeObject.is_ascii`.
#[inline]
unsafe fn is_exact_ascii_str(obj: PyObjectRef) -> bool {
    crate::is_exact_type(obj, &crate::STR_TYPE) && crate::w_str_is_ascii(obj)
}

/// `setobject.py AbstractUnwrappedSetStrategy`.
///
/// One body for every unwrapped set. `IntegerSetStrategy`, `BytesSetStrategy`,
/// `AsciiSetStrategy`, and `IdentitySetStrategy` supply `unwrap` / `wrap` /
/// `is_correct_type` / `may_contain_equal_elements` and the erased storage
/// (`unerase` is [`AbstractUnwrappedSetStrategy::storage_ptr`], `get_empty_dict`
/// is the `RDict` behind [`AbstractUnwrappedSetStrategy::get_empty_storage`]).
pub trait AbstractUnwrappedSetStrategy: Sized {
    type Key: Copy
        + Eq
        + std::hash::Hash
        + crate::rordereddict::EntryDummy
        + crate::rordereddict::GcRefOffsets
        + crate::rordereddict::DirectCompare
        + 'static;
    type Hasher: crate::rordereddict::RDictKeyHash<Self::Key> + Clone + Default + 'static;

    fn kind(&self) -> SetStrategyKind;
    fn strategy_ref(&self) -> &'static SetStrategyRef;
    fn storage_gc_type_id(&self) -> u32;

    /// `is_correct_type`.
    unsafe fn is_correct_type(&self, w_key: PyObjectRef) -> bool;
    /// `unwrap`.
    unsafe fn unwrap(&self, w_key: PyObjectRef) -> Self::Key;
    /// Ordinary add's unwrap. Defaults to [`Self::unwrap`].
    unsafe fn unwrap_for_add(&self, w_key: PyObjectRef) -> Self::Key {
        unsafe { self.unwrap(w_key) }
    }
    /// True when [`Self::insertion_hash`] is the stored-hashes / iterkeys digest.
    /// Identity uses `default_identity_hash`; int, bytes, and ascii recompute
    /// via `hash_w`.
    fn stores_insertion_hash(&self) -> bool {
        false
    }
    /// Insertion digest. Meaningful when [`Self::stores_insertion_hash`] is set.
    fn insertion_hash(&self, key: &Self::Key) -> i64 {
        let _ = key;
        0
    }
    /// `wrap` (`newint` / `newbytes` / `newutf8`, or `IdentitySetStrategy.wrap`).
    unsafe fn wrap(&self, key: Self::Key) -> PyObjectRef;
    /// `may_contain_equal_elements`.
    fn may_contain_equal_elements(&self, other: SetStrategyKind) -> bool;

    /// `unerase`. Each concrete strategy owns its erasing pair
    /// (`rerased.new_erasing_pair`), so each one names its own dict type.
    unsafe fn storage_ptr(
        &self,
        set: &W_SetObject,
    ) -> *mut crate::rordereddict::RDict<Self::Key, (), Self::Hasher>;
    /// `_ll_dictnext` on this strategy's own dict.
    unsafe fn storage_next_slot(&self, set: &W_SetObject, from: usize) -> isize;
    /// `d.num_ever_used_items` of this strategy's own dict.
    unsafe fn storage_entry_slots(&self, set: &W_SetObject) -> usize;
    /// `entries[slot].key` of this strategy's own dict, `None` on a dead slot.
    unsafe fn storage_key_at(&self, set: &W_SetObject, slot: usize) -> Option<Self::Key>;

    /// `get_empty_storage` — `erase(get_empty_dict())`.
    ///
    /// Born young (`gc_alloc_young_storage_box`) like dict strategies so
    /// short-lived sets do not accumulate tables in old gen; callers install
    /// the returned box directly on the set and fire `set_write_barrier`.
    fn get_empty_storage(&self) -> GCREF
    where
        (Self::Key, ()): crate::rordereddict::GcEntriesType,
    {
        alloc_empty_set_storage::<Self::Key, Self::Hasher>(self.storage_gc_type_id()) as GCREF
    }

    /// True when `Key` is a GC block (`BytesKey`, `StrKey`, `IdentitySetKey`).
    /// `i64` is not.
    fn key_is_gc_ref(&self) -> bool {
        false
    }

    /// Root `key` when it is a GC block and return the forwarded key.
    /// A plain `i64` is unchanged. Pointer keys push exactly one shadow-stack
    /// slot (`pin_key`'s contract for [`snap_entries`]).
    fn pin_key(&self, key: Self::Key) -> Self::Key {
        key
    }

    /// Rebuild a GC key from the root [`pin_key`](Self::pin_key) published.
    fn key_from_pinned(&self, pinned: PyObjectRef) -> Self::Key {
        let _ = pinned;
        unreachable!("AbstractUnwrappedSetStrategy::key_from_pinned")
    }

    /// `walk_gc_refs` for one key. `i64` has nothing to visit.
    ///
    /// `iter_mut_for_trace` yields `&Key`. The visitor needs the key-block
    /// slot, so a pointer key casts that shared reference the way
    /// `BytesSetStrategy.walk_gc_refs` did.
    unsafe fn trace_key(&self, key: &Self::Key, visitor: &mut dyn FnMut(*mut PyObjectRef)) {
        let _ = (key, visitor);
    }
}

/// `get_empty_dict` + `erase`: a fresh empty set storage box tagged `tid`.
/// One residual graph per `(K, H)` instance (`getfunctionptr`), so each
/// has its own published funcptr; the payload is built inside the call and
/// only `tid` crosses the residual-call ABI.
#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn alloc_empty_set_storage<K, H>(tid: u32) -> *mut crate::rordereddict::RDict<K, (), H>
where
    K: 'static,
    H: Default + 'static,
{
    crate::gc_storage::gc_alloc_young_storage_box(
        crate::rordereddict::RDict::<K, (), H>::new(),
        tid,
    )
}

macro_rules! on_unwrapped {
    ($kind:expr, $s:ident => $body:expr) => {{
        match $kind {
            SetStrategyKind::Int => {
                let $s = &INTEGER_SET_STRATEGY;
                $body
            }
            SetStrategyKind::Bytes => {
                let $s = &BYTES_SET_STRATEGY;
                $body
            }
            SetStrategyKind::Ascii => {
                let $s = &ASCII_SET_STRATEGY;
                $body
            }
            SetStrategyKind::Identity => {
                let $s = &IDENTITY_SET_STRATEGY;
                $body
            }
            _ => unreachable!("AbstractUnwrappedSetStrategy"),
        }
    }};
}

struct KeySnap<K> {
    /// Parallel to `entry_slots`. `false` is a tombstone.
    live: Vec<bool>,
    /// Shadow-stack index of each live GC key, in slot order.
    pins: Vec<usize>,
    /// Live keys, in slot order. Empty when [`key_is_gc_ref`] is set.
    plain: Vec<K>,
    /// `RDict` probe-table length at the snapshot. Not a pointer.
    index_len: usize,
    nlive: usize,
}

unsafe fn key_at_slot<S: AbstractUnwrappedSetStrategy>(
    strategy: &S,
    set: &W_SetObject,
    slot: usize,
) -> Option<S::Key> {
    unsafe { strategy.storage_key_at(set, slot) }
}

/// Snapshot live keys, rooting GC blocks first.
///
/// A nursery `STR` moves when `wrap` allocates. The entries array's trace
/// rewrites the table slot; a `Vec<StrKey>` copied earlier does not. GC keys
/// are therefore pinned, and later reads go through that pin. `i64` keys are
/// not pointers. `try_gc_alloc_stable_raw` is not used here, so this snapshot
/// is taken before any collecting `wrap`.
unsafe fn snap_entries<S: AbstractUnwrappedSetStrategy>(
    strategy: &S,
    set_slot: usize,
) -> KeySnap<S::Key> {
    let (n, index_len) = {
        let set = unsafe { &*(crate::gc_roots::shadow_stack_get(set_slot) as *const W_SetObject) };
        let storage = unsafe { &*strategy.storage_ptr(set) };
        (storage.entry_slots(), storage.index_len())
    };
    let mut live = vec![false; n];
    let mut pins = Vec::new();
    let mut plain = Vec::new();
    for slot in 0..n {
        let set = unsafe { &*(crate::gc_roots::shadow_stack_get(set_slot) as *const W_SetObject) };
        let Some(key) = key_at_slot(strategy, set, slot) else {
            continue;
        };
        live[slot] = true;
        if strategy.key_is_gc_ref() {
            let idx = crate::gc_roots::shadow_stack_len();
            let _ = strategy.pin_key(key);
            pins.push(idx);
        } else {
            plain.push(key);
        }
    }
    let nlive = if strategy.key_is_gc_ref() {
        pins.len()
    } else {
        plain.len()
    };
    KeySnap {
        live,
        pins,
        plain,
        index_len,
        nlive,
    }
}

unsafe fn snap_key<S: AbstractUnwrappedSetStrategy>(
    strategy: &S,
    snap: &KeySnap<S::Key>,
    live_index: usize,
) -> S::Key {
    if strategy.key_is_gc_ref() {
        strategy.key_from_pinned(crate::gc_roots::shadow_stack_get(snap.pins[live_index]))
    } else {
        snap.plain[live_index]
    }
}

unsafe fn publish_unwrapped_len<S>(strategy: &S, obj: PyObjectRef)
where
    S: AbstractUnwrappedSetStrategy,
{
    let set = unsafe { &mut *(obj as *mut W_SetObject) };
    if set.strategy.kind != strategy.kind() {
        return;
    }
    set.set_len_relaxed(unsafe { (*strategy.storage_ptr(set)).len() });
    set.hash = -1;
}

/// `W_SetObject._discard_from_set`: length 0 calls `switch_to_empty_strategy`.
unsafe fn publish_unwrapped_discard<S>(strategy: &S, obj: PyObjectRef)
where
    S: AbstractUnwrappedSetStrategy,
{
    let emptied = {
        let set = unsafe { &*(obj as *const W_SetObject) };
        set.strategy.kind == strategy.kind() && unsafe { (*strategy.storage_ptr(set)).is_empty() }
    };
    if emptied {
        unsafe { switch_to_empty_strategy(obj) };
    } else {
        publish_unwrapped_len(strategy, obj);
    }
}

/// `EmptySetStrategy.add` installs `strategy` and `get_empty_storage`.
///
/// Storage is published before the kind, so the word is never the new
/// strategy over null.
unsafe fn switch_empty_to<S>(strategy: &S, obj: PyObjectRef)
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let _roots = crate::gc_roots::push_roots();
    let set_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let storage = AbstractUnwrappedSetStrategy::get_empty_storage(strategy);
    let obj = crate::gc_roots::shadow_stack_get(set_slot);
    {
        let set = unsafe { &mut *(obj as *mut W_SetObject) };
        set.sstorage = storage;
        set.strategy = strategy.strategy_ref();
    }
    set_write_barrier(obj);
}

/// `W_BaseSetObject.switch_to_object_strategy` for an unwrapped set.
/// The set is pinned in this function's own bracket, so the caller passes
/// the object, not a slot index.
///
/// `getdict_w` wraps each live key and `result[wrap(key)] = None` runs
/// `hash_w` before `switch_to_object_strategy` assigns the object
/// strategy. The slot image (live flags, probe-table length, pinned
/// keys) is taken first. The object table is built from that image
/// ([`crate::rordereddict::RDict::from_preserved_slots`]), and only then
/// are `sstorage` and the strategy published. A `hash_w` that `clear`s
/// the set replaces storage while the digests are still being computed;
/// the image is what gets installed, tombstones included, so slot numbers
/// stay those of the image. A `hash_w` that raises returns before that
/// publish, leaving the unwrapped strategy in place. The elements do not
/// change, so the frozenset hash cache is left alone.
unsafe fn unwrapped_switch_to_object<S>(
    strategy: &S,
    w_set: PyObjectRef,
) -> Result<(), crate::dictmultiobject::DictKeyError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let roots = crate::gc_roots::push_roots();
    let set_slot = roots.base();
    let _ = roots.pin_root(w_set);
    let snap = snap_entries(strategy, set_slot);
    let n = snap.live.len();
    let index_len = snap.index_len;
    let hasher = crate::dict_callbacks::object_key_build_hasher();
    let dest = SetItemsStorage::with_hasher(hasher);
    let mut live_hashes = Vec::with_capacity(snap.nlive);
    let wrap_base = crate::gc_roots::shadow_stack_len();
    for live_i in 0..snap.nlive {
        let key = snap_key(strategy, &snap, live_i);
        let wrapped = crate::gc_roots::pin_root(unsafe { strategy.wrap(key) });
        let (keyed, digest) =
            unsafe { crate::dictmultiobject::object_key_for_checked(&dest, wrapped)? };
        let _ = keyed;
        live_hashes.push(digest as u64);
    }
    let mut slot_keys = Vec::with_capacity(n);
    let mut slot_hashes = Vec::with_capacity(n);
    let mut live_i = 0usize;
    for slot in 0..n {
        if snap.live[slot] {
            slot_keys.push(crate::dictmultiobject::ObjectKey(
                crate::gc_roots::shadow_stack_get(wrap_base + live_i),
            ));
            slot_hashes.push(live_hashes[live_i]);
            live_i += 1;
        } else {
            slot_keys.push(crate::dictmultiobject::ObjectKey(std::ptr::null_mut()));
            slot_hashes.push(0);
        }
    }
    // Do not read `sstorage` here. `hash_w` above may have `clear`ed the set
    // and published a different box, or null.
    let mapped = SetItemsStorage::from_preserved_slots(
        &slot_keys,
        &slot_hashes,
        &snap.live,
        index_len,
        hasher,
    );
    if crate::gc_hook::gc_alloc_failed_pending() {
        return Err(crate::dictmultiobject::DictKeyError);
    }
    // `from_preserved_slots` pins the wrapped keys across `_ll_malloc_entries`.
    // The box malloc below is stable and does not collect; the keys stay on
    // the shadow stack until that box, which traces them, is installed.
    let storage = crate::gc_storage::gc_alloc_storage_box(mapped, set_items_gc_type_id());
    let obj = crate::gc_roots::shadow_stack_get(set_slot);
    {
        let set = unsafe { &mut *(obj as *mut W_SetObject) };
        let len = unsafe { (*storage).len() };
        set.sstorage = storage as GCREF;
        set.strategy = object_set_strategy_ref();
        // `clear` during `hash_w` has already published length 0 on the empty
        // strategy. The installed table is the pre-callback image, so the
        // length has to come from that table. `hash` stays as it was: a
        // cached frozenset digest is left alone, and `clear` already stored
        // the uncomputed sentinel.
        set.set_len_relaxed(len);
    }
    set_write_barrier(obj);
    set_items_write_barrier(storage);
    Ok(())
}

/// `W_BaseSetObject.switch_to_object_strategy`. Dispatches on the set's
/// current unwrapped strategy (`self.strategy.getdict_w(self)`) and installs
/// the object strategy. Returns `0` on success and `1` when a key's
/// `hash_w` raised (`DictKeyError`); the set then keeps its strategy.
#[majit_macros::dont_look_inside]
pub fn w_set_switch_to_object_strategy(w_set: PyObjectRef) -> i64 {
    let kind = unsafe { (*(w_set as *const W_SetObject)).strategy.kind };
    match on_unwrapped!(kind, strategy => unsafe {
        unwrapped_switch_to_object(strategy, w_set)
    }) {
        Ok(()) => 0,
        Err(_) => 1,
    }
}

/// `space`-level call of [`w_set_switch_to_object_strategy`] as a `Result`.
fn switch_to_object_strategy(
    w_set: PyObjectRef,
) -> Result<(), crate::dictmultiobject::DictKeyError> {
    if w_set_switch_to_object_strategy(w_set) == 0 {
        Ok(())
    } else {
        Err(crate::dictmultiobject::DictKeyError)
    }
}

/// `AbstractUnwrappedSetStrategy.add`'s correct-type arm,
/// `d[self.unwrap(w_key)] = None`, on `w_set`, pinned in this function's own
/// bracket. The table insert may allocate (`ll_dict_setitem`), so the set is
/// read back from that bracket. A collector failure leaves the length unpublished;
/// otherwise the length is republished from the table (PyPy's `W_SetObject.length` reads the table).
unsafe fn unwrapped_store<S>(
    strategy: &S,
    w_set: PyObjectRef,
    unwrapped: S::Key,
) -> Result<(), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let roots = crate::gc_roots::push_roots();
    let base = roots.base();
    let _ = roots.pin_root(w_set);
    {
        let set = unsafe { &mut *(roots.get(base) as *mut W_SetObject) };
        unsafe { (*strategy.storage_ptr(set)).setitem(unwrapped, ()) };
    }
    if crate::gc_hook::gc_alloc_failed_pending() {
        return Err(SetUpdateError::Memory);
    }
    publish_unwrapped_len(strategy, roots.get(base));
    Ok(())
}

/// Digest-owning `AbstractUnwrappedSetStrategy.add`. Caller already holds
/// the set lock and the `space.hash_w` digest.
unsafe fn unwrapped_add_hashed<S>(
    strategy: &S,
    w_set: PyObjectRef,
    key: crate::dictmultiobject::ObjectKey,
    hash: i64,
) -> Result<(), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_set);
    let key_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(key.0);
    let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
    if unsafe { strategy.is_correct_type(key_obj) } {
        let unwrapped = unsafe { strategy.unwrap(key_obj) };
        unsafe {
            unwrapped_store(
                strategy,
                crate::gc_roots::shadow_stack_get(obj_slot),
                unwrapped,
            )?
        };
        return Ok(());
    }
    // Wrong type: `switch_to_object_strategy`, then digest insertion.
    // `getdict_w` raises before the strategy word is published.
    if let Err(err) = switch_to_object_strategy(crate::gc_roots::shadow_stack_get(obj_slot)) {
        return Err(SetUpdateError::Key(err));
    }
    set_insert_key_with_hash_unlocked(
        crate::gc_roots::shadow_stack_get(obj_slot),
        crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot)),
        hash,
    )
}

/// `AbstractUnwrappedSetStrategy.add`. Correct-type unwrap/store before
/// any generic hash (`setobject.py AbstractUnwrappedSetStrategy.add`).
unsafe fn unwrapped_add<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_key: PyObjectRef,
) -> Result<(), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let roots = crate::gc_roots::push_roots();
    let base = roots.base();
    let _ = roots.pin_root(w_set);
    let _ = roots.pin_root(w_key);
    if strategy.is_correct_type(roots.get(base + 1)) {
        let key = strategy.unwrap_for_add(roots.get(base + 1));
        unwrapped_store(strategy, roots.get(base), key)?;
        return Ok(());
    }
    if let Err(err) = switch_to_object_strategy(roots.get(base)) {
        return Err(SetUpdateError::Key(err));
    }
    let w_set = roots.get(base);
    let status = (*(w_set as *const W_SetObject))
        .strategy
        .add(w_set, roots.get(base + 1));
    match set_update_error_from_status(status) {
        None => Ok(()),
        Some(err) => Err(err),
    }
}

/// `AbstractUnwrappedSetStrategy.has_key`.
unsafe fn unwrapped_has_key<S>(
    strategy: &S,
    w_set: PyObjectRef,
    key: crate::dictmultiobject::ObjectKey,
    hash: i64,
) -> Result<bool, crate::dictmultiobject::DictKeyError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_set);
    let key_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(key.0);
    let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
    if unsafe { strategy.is_correct_type(key_obj) } {
        let unwrapped = unsafe { strategy.unwrap(key_obj) };
        let set = unsafe { &*(crate::gc_roots::shadow_stack_get(obj_slot) as *const W_SetObject) };
        return Ok(unsafe { (*strategy.storage_ptr(set)).contains_key(&unwrapped) });
    }
    switch_to_object_strategy(crate::gc_roots::shadow_stack_get(obj_slot))?;
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
    unsafe {
        (*(obj as *const W_SetObject))
            .strategy
            .has_key(obj, key, hash)
    }
}

/// `AbstractUnwrappedSetStrategy.has_key` for a wrapped `w_key`.
unsafe fn unwrapped_has_key_w<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_key: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_key]);
    let obj_slot = base;
    let key_slot = base + 1;
    let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
    if unsafe { strategy.is_correct_type(key_obj) } {
        let unwrapped = unsafe { strategy.unwrap(key_obj) };
        let set = unsafe { &*(crate::gc_roots::shadow_stack_get(obj_slot) as *const W_SetObject) };
        return Ok(unsafe { (*strategy.storage_ptr(set)).contains_key(&unwrapped) });
    }
    switch_to_object_strategy(crate::gc_roots::shadow_stack_get(obj_slot))?;
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
    unsafe {
        (*(obj as *const W_SetObject))
            .strategy
            .has_key_w(obj, key_obj)
    }
}

/// Delete one unwrapped key. `to_empty` is `W_SetObject._discard_from_set`.
/// `delitem_with_hash` passes `false` and leaves an empty dict in place.
unsafe fn unwrapped_delete<S>(
    strategy: &S,
    obj: PyObjectRef,
    w_key: PyObjectRef,
    to_empty: bool,
) -> bool
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let unwrapped = unsafe { strategy.unwrap(w_key) };
    let removed = {
        let set = unsafe { &mut *(obj as *mut W_SetObject) };
        unsafe { (*strategy.storage_ptr(set)).remove(&unwrapped).is_some() }
    };
    if removed {
        if to_empty {
            publish_unwrapped_discard(strategy, obj);
        } else {
            publish_unwrapped_len(strategy, obj);
        }
    }
    removed
}

/// `AbstractUnwrappedSetStrategy.remove`.
unsafe fn unwrapped_remove<S>(
    strategy: &S,
    w_set: PyObjectRef,
    key: crate::dictmultiobject::ObjectKey,
    hash: i64,
) -> Result<bool, crate::dictmultiobject::DictKeyError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_set);
    let key_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(key.0);
    let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
    if unsafe { strategy.is_correct_type(key_obj) } {
        return Ok(unwrapped_delete(
            strategy,
            crate::gc_roots::shadow_stack_get(obj_slot),
            key_obj,
            true,
        ));
    }
    switch_to_object_strategy(crate::gc_roots::shadow_stack_get(obj_slot))?;
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
    unsafe {
        (*(obj as *const W_SetObject))
            .strategy
            .remove(obj, key, hash)
    }
}

/// `AbstractUnwrappedSetStrategy.popitem`. The set stays on this strategy
/// when the dict underneath becomes empty.
unsafe fn unwrapped_popitem<S>(strategy: &S, w_set: PyObjectRef) -> Option<PyObjectRef>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let key = {
        let s = unsafe { &mut *(w_set as *mut W_SetObject) };
        let entries = unsafe { &mut *strategy.storage_ptr(s) };
        let (key, ()) = entries.pop()?;
        s.set_len_relaxed(s.len_relaxed() - 1);
        s.hash = -1;
        key
    };
    let _roots = crate::gc_roots::push_roots();
    let _ = crate::gc_roots::pin_root(w_set);
    // The popped block is no longer in the table. Pin it before `wrap`.
    let key = strategy.pin_key(key);
    Some(unsafe { strategy.wrap(key) })
}

/// `AbstractUnwrappedSetStrategy.get_storage_copy` — `erase(d.copy())`.
///
/// `RDict::clone_rooted` reaches `_ll_malloc_entries` / `alloc_entries`, a
/// collection point; pin `w_set` before cloning without allocating the target
/// set first (`setobject.py AbstractUnwrappedSetStrategy.copy_real`).
unsafe fn unwrapped_get_storage_copy<S>(
    strategy: &S,
    w_set: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let _roots = crate::gc_roots::push_roots();
    let set_slot = crate::gc_roots::pin_roots(&[w_set]);
    let w_set = crate::gc_roots::shadow_stack_get(set_slot);
    let copied = unsafe { (*strategy.storage_ptr(&*(w_set as *const W_SetObject))).clone_rooted() };
    if crate::gc_hook::gc_alloc_failed_pending() {
        return Err(SetUpdateError::Memory);
    }
    let len = copied.len();
    let storage =
        crate::gc_storage::gc_alloc_storage_box(copied, strategy.storage_gc_type_id()) as GCREF;
    if crate::gc_hook::gc_alloc_failed_pending() && storage.is_null() {
        return Err(SetUpdateError::Memory);
    }
    Ok((storage, len))
}

/// `getkeys` — `[wrap(key) for key in keys]`.
unsafe fn unwrapped_getkeys<S>(strategy: &S, w_set: PyObjectRef) -> Vec<PyObjectRef>
where
    S: AbstractUnwrappedSetStrategy,
{
    let _roots = crate::gc_roots::push_roots();
    let set_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_set);
    let snap = snap_entries(strategy, set_slot);
    let base = crate::gc_roots::shadow_stack_len();
    for live_i in 0..snap.nlive {
        let key = snap_key(strategy, &snap, live_i);
        let wrapped = unsafe { strategy.wrap(key) };
        let _ = crate::gc_roots::pin_root(wrapped);
    }
    (0..snap.nlive)
        .map(|i| crate::gc_roots::shadow_stack_get(base + i))
        .collect()
}

/// One `iterkeys_with_hash` step.
///
/// Int, bytes, and ascii take the digest from `hash_w` of `wrap(key)`.
/// Identity uses [`identity_set_digest`], so this does not call `hash_w`.
unsafe fn unwrapped_key_object<S>(
    strategy: &S,
    w_set: PyObjectRef,
    slot: usize,
) -> Option<(crate::dictmultiobject::ObjectKey, i64)>
where
    S: AbstractUnwrappedSetStrategy,
{
    let key = {
        let set = unsafe { &*(w_set as *const W_SetObject) };
        key_at_slot(strategy, set, slot)?
    };
    let _roots = crate::gc_roots::push_roots();
    let _ = crate::gc_roots::pin_root(w_set);
    if strategy.stores_insertion_hash() {
        let hash = strategy.insertion_hash(&key);
        let key = strategy.pin_key(key);
        let wrapped = crate::gc_roots::pin_root(unsafe { strategy.wrap(key) });
        return Some((crate::dictmultiobject::ObjectKey(wrapped), hash));
    }
    let key = strategy.pin_key(key);
    let wrapped = crate::gc_roots::pin_root(unsafe { strategy.wrap(key) });
    Some(hash_item_space(wrapped))
}

unsafe fn unwrapped_stored_hashes<S>(strategy: &S, w_set: PyObjectRef) -> Vec<i64>
where
    S: AbstractUnwrappedSetStrategy,
{
    if strategy.stores_insertion_hash() {
        let set = unsafe { &*(w_set as *const W_SetObject) };
        let storage = unsafe { &*strategy.storage_ptr(set) };
        let mut hashes = Vec::new();
        let mut i = 0;
        while let Some((slot, key, _)) = storage.next_entry(i) {
            hashes.push(strategy.insertion_hash(key));
            i = slot + 1;
        }
        return hashes;
    }
    let _roots = crate::gc_roots::push_roots();
    let set_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_set);
    let snap = snap_entries(strategy, set_slot);
    let mut hashes = Vec::with_capacity(snap.nlive);
    for live_i in 0..snap.nlive {
        let key = snap_key(strategy, &snap, live_i);
        let wrapped = crate::gc_roots::pin_root(unsafe { strategy.wrap(key) });
        let (_keyed, hash) = hash_item_space(wrapped);
        hashes.push(hash);
    }
    hashes
}

/// One step of `iterkeys_with_hash` (`objectmodel.py`) over the set at
/// `set_slot`: the first live slot at or after `from`, its key and its hash.
///
/// Reads the table through the shadow stack each time. An insertion between
/// two steps can collect and move the keys, and only the table is traced.
unsafe fn next_key_with_hash<S>(
    strategy: &S,
    set_slot: usize,
    from: usize,
) -> Option<(usize, S::Key, u64)>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let set = unsafe { &*(crate::gc_roots::shadow_stack_get(set_slot) as *const W_SetObject) };
    let storage = unsafe { &*strategy.storage_ptr(set) };
    let slot = storage.next_valid_slot(from)?;
    Some((slot, *storage.slot_key(slot)?, storage.slot_hash(slot)?))
}

/// `AbstractUnwrappedSetStrategy.update` when both sets use this strategy:
/// `d_set.update(d_other)`.
unsafe fn unwrapped_update_same<S>(
    strategy: &S,
    dst_slot: usize,
    src_slot: usize,
) -> Result<(), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    // `ll_prepare_dict_update(dic1, dic2.num_live_items)`.
    let num_extra = unsafe { w_set_len(crate::gc_roots::shadow_stack_get(src_slot)) };
    let dst = crate::gc_roots::shadow_stack_get(dst_slot);
    let storage = unsafe { &mut *strategy.storage_ptr(&*(dst as *mut W_SetObject)) };
    crate::rordereddict::ll_prepare_dict_update(storage, num_extra);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return Err(SetUpdateError::Memory);
    }
    // `ll_dict_update` (`rordereddict.py`) reads `dic2.entries` again for each
    // item: `_ll_dict_setitem_lookup_done` allocates.
    let mut failed = false;
    let mut from = 0;
    while let Some((slot, key, hash)) = next_key_with_hash(strategy, src_slot, from) {
        let dst = crate::gc_roots::shadow_stack_get(dst_slot);
        let storage = unsafe { &mut *strategy.storage_ptr(&*(dst as *mut W_SetObject)) };
        storage.setitem_with_hash(hash, key, ());
        if crate::gc_hook::gc_alloc_failed_pending() {
            failed = true;
            break;
        }
        from = slot + 1;
    }
    // `AbstractUnwrappedSetStrategy.length` reads the storage, so insertions
    // made before an allocation failure stay counted.
    publish_unwrapped_len(strategy, crate::gc_roots::shadow_stack_get(dst_slot));
    if failed {
        return Err(SetUpdateError::Memory);
    }
    Ok(())
}

/// `AbstractUnwrappedSetStrategy._difference_update_unwrapped` for this
/// strategy's key type. Both storage boxes are captured once; deleting from
/// `d_this` keeps the strategy even when the dict becomes empty.
unsafe fn unwrapped_difference_update_unwrapped<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let d_this_box = unsafe { (*(w_set as *const W_SetObject)).sstorage as PyObjectRef };
    let d_other_box = unsafe { (*(w_other as *const W_SetObject)).sstorage as PyObjectRef };
    if same_erased_storage(w_set, w_other) {
        return clear_own_storage(
            w_set,
            d_this_box as *mut crate::rordereddict::RDict<S::Key, (), S::Hasher>,
        );
    }
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other, d_this_box, d_other_box]);
    let d_this_slot = base + 2;
    let d_other_slot = base + 3;
    let mut removed = false;
    let mut from = 0;
    loop {
        let d_other = unsafe {
            &*(crate::gc_roots::shadow_stack_get(d_other_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let Some(slot) = d_other.next_valid_slot(from) else {
            break;
        };
        let Some(&key) = d_other.slot_key(slot) else {
            break;
        };
        let Some(hash) = d_other.slot_hash(slot) else {
            break;
        };
        let d_this = unsafe {
            &mut *(crate::gc_roots::shadow_stack_get(d_this_slot)
                as *mut crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        if d_this.remove_with_hash(hash, &key).is_some() {
            removed = true;
        }
        from = slot + 1;
    }
    if removed {
        // `delitem_with_hash` does not call `switch_to_empty_strategy`.
        publish_unwrapped_len(strategy, crate::gc_roots::shadow_stack_get(base));
    }
    Ok(())
}

/// `AbstractUnwrappedSetStrategy.update`.
unsafe fn unwrapped_update<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let src_kind = unsafe { (*(w_other as *const W_SetObject)).strategy.kind };
    if src_kind == SetStrategyKind::Empty {
        return Ok(());
    }
    if same_erased_storage(w_set, w_other) {
        return Ok(());
    }
    let _roots = crate::gc_roots::push_roots();
    let dst_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_set);
    let src_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_other);
    if src_kind == strategy.kind() {
        return unwrapped_update_same(strategy, dst_slot, src_slot);
    }
    // A different strategy switches to object and retries. The kind is read
    // again because `switch_to_object_strategy` can run user code.
    switch_to_object_strategy(crate::gc_roots::shadow_stack_get(dst_slot))
        .map_err(SetUpdateError::Key)?;
    update_object_from_other(dst_slot, src_slot)
}

/// `_difference_update_unwrapped` when both operands share one storage:
/// `my_dict.clear()`. The set keeps its strategy.
unsafe fn clear_own_storage<K, H>(
    w_set: PyObjectRef,
    storage: *mut crate::rordereddict::RDict<K, (), H>,
) -> Result<(), SetUpdateError>
where
    (K, ()): crate::rordereddict::GcEntriesType,
{
    // `ll_dict_clear` allocates the new index array.
    let _roots = crate::gc_roots::push_roots();
    let set_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_set);
    unsafe { (*storage).clear() };
    if crate::gc_hook::gc_alloc_failed_pending() {
        return Err(SetUpdateError::Memory);
    }
    let set = unsafe { &mut *(crate::gc_roots::shadow_stack_get(set_slot) as *mut W_SetObject) };
    set.set_len_relaxed(0);
    set.hash = -1;
    Ok(())
}

/// `AbstractUnwrappedSetStrategy._issubset_unwrapped`.
unsafe fn unwrapped_issubset_unwrapped<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> bool
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let d_set = unsafe { &*strategy.storage_ptr(&*(w_set as *const W_SetObject)) };
    let d_other = unsafe { &*strategy.storage_ptr(&*(w_other as *const W_SetObject)) };
    let mut from = 0;
    while let Some(slot) = d_set.next_valid_slot(from) {
        let Some(key) = d_set.slot_key(slot) else {
            break;
        };
        let Some(hash) = d_set.slot_hash(slot) else {
            break;
        };
        if !d_other.contains_with_hash(hash, key) {
            return false;
        }
        from = slot + 1;
    }
    true
}

/// `AbstractUnwrappedSetStrategy._isdisjoint_unwrapped`.
unsafe fn unwrapped_isdisjoint_unwrapped<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> bool
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let d_set = unsafe { &*strategy.storage_ptr(&*(w_set as *const W_SetObject)) };
    let d_other = unsafe { &*strategy.storage_ptr(&*(w_other as *const W_SetObject)) };
    let mut from = 0;
    while let Some(slot) = d_set.next_valid_slot(from) {
        let Some(key) = d_set.slot_key(slot) else {
            break;
        };
        let Some(hash) = d_set.slot_hash(slot) else {
            break;
        };
        if d_other.contains_with_hash(hash, key) {
            return false;
        }
        from = slot + 1;
    }
    true
}

/// `AbstractUnwrappedSetStrategy._issubset_wrapped`.
unsafe fn unwrapped_issubset_wrapped<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let d_set_box = unsafe { (*(w_set as *const W_SetObject)).sstorage as PyObjectRef };
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other, d_set_box]);
    let other_slot = base + 1;
    let d_set_slot = base + 2;
    let mut from = 0;
    loop {
        let d_set = unsafe {
            &*(crate::gc_roots::shadow_stack_get(d_set_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let Some(slot) = d_set.next_valid_slot(from) else {
            return Ok(true);
        };
        let Some(key) = d_set.slot_key(slot).copied() else {
            return Ok(true);
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key = strategy.pin_key(key);
        let item_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(unsafe { strategy.wrap(key) });
        let other = crate::gc_roots::shadow_stack_get(other_slot);
        let item = crate::gc_roots::shadow_stack_get(item_slot);
        if !unsafe {
            (*(other as *const W_SetObject))
                .strategy
                .has_key_w(other, item)?
        } {
            return Ok(false);
        }
        from = slot + 1;
    }
}

/// `AbstractUnwrappedSetStrategy._isdisjoint_wrapped`.
unsafe fn unwrapped_isdisjoint_wrapped<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let d_set_box = unsafe { (*(w_set as *const W_SetObject)).sstorage as PyObjectRef };
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other, d_set_box]);
    let other_slot = base + 1;
    let d_set_slot = base + 2;
    let mut from = 0;
    loop {
        let d_set = unsafe {
            &*(crate::gc_roots::shadow_stack_get(d_set_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let Some(slot) = d_set.next_valid_slot(from) else {
            return Ok(true);
        };
        let Some(key) = d_set.slot_key(slot).copied() else {
            return Ok(true);
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key = strategy.pin_key(key);
        let item_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(unsafe { strategy.wrap(key) });
        let other = crate::gc_roots::shadow_stack_get(other_slot);
        let item = crate::gc_roots::shadow_stack_get(item_slot);
        if unsafe {
            (*(other as *const W_SetObject))
                .strategy
                .has_key_w(other, item)?
        } {
            return Ok(false);
        }
        from = slot + 1;
    }
}

/// `AbstractUnwrappedSetStrategy._difference_unwrapped`.
unsafe fn unwrapped_difference_unwrapped<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let _roots = crate::gc_roots::push_roots();
    let d_this_box = unsafe { (*(w_set as *const W_SetObject)).sstorage as PyObjectRef };
    let d_other_box = unsafe { (*(w_other as *const W_SetObject)).sstorage as PyObjectRef };
    let base = crate::gc_roots::pin_roots(&[w_set, w_other, d_this_box, d_other_box]);
    let result_box = strategy.get_empty_storage();
    if crate::gc_hook::gc_alloc_failed_pending() && result_box.is_null() {
        return Err(SetUpdateError::Memory);
    }
    let result_slot = crate::gc_roots::publish_roots(&[result_box as PyObjectRef]);
    crate::gc_roots::normalize_roots(base, 5);
    let d_this_slot = base + 2;
    let d_other_slot = base + 3;
    let mut from = 0;
    loop {
        let d_this = unsafe {
            &*(crate::gc_roots::shadow_stack_get(d_this_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let d_other = unsafe {
            &*(crate::gc_roots::shadow_stack_get(d_other_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let Some(slot) = d_this.next_valid_slot(from) else {
            break;
        };
        let Some(&key) = d_this.slot_key(slot) else {
            break;
        };
        let Some(hash) = d_this.slot_hash(slot) else {
            break;
        };
        if !d_other.contains_with_hash(hash, &key) {
            let result = unsafe {
                &mut *(crate::gc_roots::shadow_stack_get(result_slot)
                    as *mut crate::rordereddict::RDict<S::Key, (), S::Hasher>)
            };
            result.setitem_with_hash(hash, key, ());
            if crate::gc_hook::gc_alloc_failed_pending() {
                return Err(SetUpdateError::Memory);
            }
        }
        from = slot + 1;
    }
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as GCREF;
    let len = unsafe {
        (*(result_box as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)).len()
    };
    Ok((result_box, len))
}

/// `AbstractUnwrappedSetStrategy._difference_wrapped`.
unsafe fn unwrapped_difference_wrapped<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let _roots = crate::gc_roots::push_roots();
    let d_set_box = unsafe { (*(w_set as *const W_SetObject)).sstorage as PyObjectRef };
    let base = crate::gc_roots::pin_roots(&[w_set, w_other, d_set_box]);
    let result_box = strategy.get_empty_storage();
    if crate::gc_hook::gc_alloc_failed_pending() && result_box.is_null() {
        return Err(SetUpdateError::Memory);
    }
    let result_slot = crate::gc_roots::publish_roots(&[result_box as PyObjectRef]);
    crate::gc_roots::normalize_roots(base, 4);
    let other_slot = base + 1;
    let d_set_slot = base + 2;
    let mut from = 0;
    loop {
        let d_set = unsafe {
            &*(crate::gc_roots::shadow_stack_get(d_set_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let Some(slot) = d_set.next_valid_slot(from) else {
            break;
        };
        let Some(&key) = d_set.slot_key(slot) else {
            break;
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key = strategy.pin_key(key);
        let wrapped = unsafe { strategy.wrap(key) };
        if wrapped.is_null() && crate::gc_hook::gc_alloc_failed_pending() {
            return Err(SetUpdateError::Memory);
        }
        let item_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(wrapped);
        let other = crate::gc_roots::shadow_stack_get(other_slot);
        let item = crate::gc_roots::shadow_stack_get(item_slot);
        if !unsafe {
            (*(other as *const W_SetObject))
                .strategy
                .has_key_w(other, item)
                .map_err(SetUpdateError::Key)?
        } {
            let key = unsafe { strategy.unwrap(crate::gc_roots::shadow_stack_get(item_slot)) };
            let result = unsafe {
                &mut *(crate::gc_roots::shadow_stack_get(result_slot)
                    as *mut crate::rordereddict::RDict<S::Key, (), S::Hasher>)
            };
            result.setitem(key, ());
            if crate::gc_hook::gc_alloc_failed_pending() {
                return Err(SetUpdateError::Memory);
            }
        }
        from = slot + 1;
    }
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as GCREF;
    let len = unsafe {
        (*(result_box as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)).len()
    };
    Ok((result_box, len))
}

/// `AbstractUnwrappedSetStrategy._intersect_unwrapped`.
unsafe fn unwrapped_intersect_unwrapped<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let result_box = strategy.get_empty_storage();
    if crate::gc_hook::gc_alloc_failed_pending() && result_box.is_null() {
        return Err(SetUpdateError::Memory);
    }
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let w_other = crate::gc_roots::shadow_stack_get(base + 1);
    let d_this_box = unsafe { (*(w_set as *const W_SetObject)).sstorage as PyObjectRef };
    let d_other_box = unsafe { (*(w_other as *const W_SetObject)).sstorage as PyObjectRef };
    let tail_base =
        crate::gc_roots::publish_roots(&[d_this_box, d_other_box, result_box as PyObjectRef]);
    crate::gc_roots::normalize_roots(base, 5);
    let d_this_slot = tail_base;
    let d_other_slot = tail_base + 1;
    let result_slot = tail_base + 2;
    let mut from = 0;
    loop {
        let d_this = unsafe {
            &*(crate::gc_roots::shadow_stack_get(d_this_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let d_other = unsafe {
            &*(crate::gc_roots::shadow_stack_get(d_other_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let Some(slot) = d_this.next_valid_slot(from) else {
            break;
        };
        let Some(&key) = d_this.slot_key(slot) else {
            break;
        };
        let Some(hash) = d_this.slot_hash(slot) else {
            break;
        };
        if d_other.contains_with_hash(hash, &key) {
            let result = unsafe {
                &mut *(crate::gc_roots::shadow_stack_get(result_slot)
                    as *mut crate::rordereddict::RDict<S::Key, (), S::Hasher>)
            };
            result.setitem_with_hash(hash, key, ());
            if crate::gc_hook::gc_alloc_failed_pending() {
                return Err(SetUpdateError::Memory);
            }
        }
        from = slot + 1;
    }
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as GCREF;
    let len = unsafe {
        (*(result_box as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)).len()
    };
    Ok((result_box, len))
}

/// `AbstractUnwrappedSetStrategy._intersect_wrapped`.
unsafe fn unwrapped_intersect_wrapped<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let result_box = OBJECT_SET_STRATEGY.get_empty_storage();
    if crate::gc_hook::gc_alloc_failed_pending() && result_box.is_null() {
        return Err(SetUpdateError::Memory);
    }
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let d_set_box = unsafe { (*(w_set as *const W_SetObject)).sstorage as PyObjectRef };
    let tail_base = crate::gc_roots::publish_roots(&[d_set_box, result_box as PyObjectRef]);
    crate::gc_roots::normalize_roots(base, 4);
    let other_slot = base + 1;
    let d_set_slot = tail_base;
    let result_slot = tail_base + 1;
    let mut from = 0;
    loop {
        let d_set = unsafe {
            &*(crate::gc_roots::shadow_stack_get(d_set_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let Some(slot) = d_set.next_valid_slot(from) else {
            break;
        };
        let Some(&key) = d_set.slot_key(slot) else {
            break;
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key = strategy.pin_key(key);
        let wrapped = unsafe { strategy.wrap(key) };
        if wrapped.is_null() && crate::gc_hook::gc_alloc_failed_pending() {
            return Err(SetUpdateError::Memory);
        }
        let item_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(wrapped);
        let other = crate::gc_roots::shadow_stack_get(other_slot);
        let item = crate::gc_roots::shadow_stack_get(item_slot);
        if unsafe {
            (*(other as *const W_SetObject))
                .strategy
                .has_key_w(other, item)
                .map_err(SetUpdateError::Key)?
        } {
            let result_box = crate::gc_roots::shadow_stack_get(result_slot) as *mut SetItemsStorage;
            let item = crate::gc_roots::shadow_stack_get(item_slot);
            let (obj_key, hash) =
                unsafe { crate::dictmultiobject::object_key_for_checked(result_box, item) }
                    .map_err(SetUpdateError::Hash)?;
            let result_box = crate::gc_roots::shadow_stack_get(result_slot) as *mut SetItemsStorage;
            unsafe { insert_key_into_result_storage(result_box, obj_key, hash)? };
        }
        from = slot + 1;
    }
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as GCREF;
    let len = unsafe { (*(result_box as *const SetItemsStorage)).len() };
    Ok((result_box, len))
}

/// One pass of `AbstractUnwrappedSetStrategy._symmetric_difference_unwrapped`.
unsafe fn unwrapped_symmetric_difference_one_side<S>(
    walk_slot: usize,
    probe_slot: usize,
    result_slot: usize,
) -> Result<(), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let mut from = 0;
    loop {
        let d_walk = unsafe {
            &*(crate::gc_roots::shadow_stack_get(walk_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let d_probe = unsafe {
            &*(crate::gc_roots::shadow_stack_get(probe_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let Some(slot) = d_walk.next_valid_slot(from) else {
            break;
        };
        let Some(&key) = d_walk.slot_key(slot) else {
            break;
        };
        let Some(hash) = d_walk.slot_hash(slot) else {
            break;
        };
        if !d_probe.contains_with_hash(hash, &key) {
            let result = unsafe {
                &mut *(crate::gc_roots::shadow_stack_get(result_slot)
                    as *mut crate::rordereddict::RDict<S::Key, (), S::Hasher>)
            };
            result.setitem_with_hash(hash, key, ());
            if crate::gc_hook::gc_alloc_failed_pending() {
                return Err(SetUpdateError::Memory);
            }
        }
        from = slot + 1;
    }
    Ok(())
}

/// `AbstractUnwrappedSetStrategy._symmetric_difference_unwrapped`.
unsafe fn unwrapped_symmetric_difference_unwrapped<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let result_box = strategy.get_empty_storage();
    if crate::gc_hook::gc_alloc_failed_pending() && result_box.is_null() {
        return Err(SetUpdateError::Memory);
    }
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let w_other = crate::gc_roots::shadow_stack_get(base + 1);
    let d_this_box = unsafe { (*(w_set as *const W_SetObject)).sstorage as PyObjectRef };
    let d_other_box = unsafe { (*(w_other as *const W_SetObject)).sstorage as PyObjectRef };
    let tail_base =
        crate::gc_roots::publish_roots(&[d_this_box, d_other_box, result_box as PyObjectRef]);
    crate::gc_roots::normalize_roots(base, 5);
    let d_this_slot = tail_base;
    let d_other_slot = tail_base + 1;
    let result_slot = tail_base + 2;
    // Two passes in upstream order: `d_other` first, then `d_this`.
    unsafe {
        unwrapped_symmetric_difference_one_side::<S>(d_other_slot, d_this_slot, result_slot)?;
        unwrapped_symmetric_difference_one_side::<S>(d_this_slot, d_other_slot, result_slot)?;
    }
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as GCREF;
    let len = unsafe {
        (*(result_box as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)).len()
    };
    Ok((result_box, len))
}

/// Insert a rooted wrapped object into a rooted `ObjectSetStrategy` result box.
unsafe fn insert_w_into_result_storage(
    result_slot: usize,
    key_slot: usize,
) -> Result<(), SetUpdateError> {
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as *mut SetItemsStorage;
    let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
    let (_, hash) = crate::dictmultiobject::object_key_for_checked(result_box, key_obj)
        .map_err(SetUpdateError::Hash)?;
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as *mut SetItemsStorage;
    let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
    insert_key_into_result_storage(result_box, key, hash)
}

/// Pass 2 of `AbstractUnwrappedSetStrategy._symmetric_difference_wrapped` when
/// the captured `w_other` storage is an unwrapped table.
unsafe fn symmetric_difference_wrapped_other_unwrapped<S>(
    strategy: &S,
    set_slot: usize,
    d_other_slot: usize,
    result_slot: usize,
) -> Result<(), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let mut from = 0;
    loop {
        let d_other = unsafe {
            &*(crate::gc_roots::shadow_stack_get(d_other_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let Some(slot) = d_other.next_valid_slot(from) else {
            break;
        };
        let Some(&key) = d_other.slot_key(slot) else {
            break;
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key = strategy.pin_key(key);
        let wrapped = unsafe { strategy.wrap(key) };
        if wrapped.is_null() && crate::gc_hook::gc_alloc_failed_pending() {
            return Err(SetUpdateError::Memory);
        }
        let item_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(wrapped);
        let set = crate::gc_roots::shadow_stack_get(set_slot);
        let item = crate::gc_roots::shadow_stack_get(item_slot);
        if !unsafe {
            (*(set as *const W_SetObject))
                .strategy
                .has_key_w(set, item)
                .map_err(SetUpdateError::Key)?
        } {
            unsafe { insert_w_into_result_storage(result_slot, item_slot)? };
        }
        from = slot + 1;
    }
    Ok(())
}

/// Pass 2 of `AbstractUnwrappedSetStrategy._symmetric_difference_wrapped` when
/// the captured `w_other` storage is an `ObjectSetStrategy` table.
unsafe fn symmetric_difference_wrapped_other_object(
    set_slot: usize,
    d_other_slot: usize,
    result_slot: usize,
) -> Result<(), SetUpdateError> {
    let mut from = 0;
    loop {
        let d_other = crate::gc_roots::shadow_stack_get(d_other_slot) as *mut SetItemsStorage;
        let Some(slot) = (*d_other).next_valid_slot(from) else {
            break;
        };
        let Some(&key) = (*d_other).slot_key(slot) else {
            break;
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key_slot = crate::gc_roots::pin_roots(&[key.0]);
        let set = crate::gc_roots::shadow_stack_get(set_slot);
        let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
        if !(*(set as *const W_SetObject))
            .strategy
            .has_key_w(set, key_obj)
            .map_err(SetUpdateError::Key)?
        {
            insert_w_into_result_storage(result_slot, key_slot)?;
        }
        from = slot + 1;
    }
    Ok(())
}

/// Pass 2 of `AbstractUnwrappedSetStrategy._symmetric_difference_wrapped`:
/// capture `w_other`'s live strategy and backing storage once, matching
/// `w_iterator = w_other.iter()` (`RDictIteratorImplementation.__init__`), so a
/// reentrant `w_other.clear()` detaches `sstorage` without exhausting the walk.
unsafe fn symmetric_difference_wrapped_other_side(
    set_slot: usize,
    other_slot: usize,
    result_slot: usize,
) -> Result<(), SetUpdateError> {
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    let other_set = &*(other as *const W_SetObject);
    let other_kind = other_set.strategy.kind;
    let d_other_box = other_set.sstorage as PyObjectRef;
    if other_kind == SetStrategyKind::Empty || d_other_box.is_null() {
        return Ok(());
    }
    let _other_roots = crate::gc_roots::push_roots();
    let d_other_slot = crate::gc_roots::pin_roots(&[d_other_box]);
    match other_kind {
        SetStrategyKind::Empty => Ok(()),
        SetStrategyKind::Object => {
            symmetric_difference_wrapped_other_object(set_slot, d_other_slot, result_slot)
        }
        _ => on_unwrapped!(other_kind, strategy => symmetric_difference_wrapped_other_unwrapped(
            strategy,
            set_slot,
            d_other_slot,
            result_slot,
        )),
    }
}

/// `AbstractUnwrappedSetStrategy._symmetric_difference_wrapped`.
unsafe fn unwrapped_symmetric_difference_wrapped<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let result_box = OBJECT_SET_STRATEGY.get_empty_storage();
    if crate::gc_hook::gc_alloc_failed_pending() && result_box.is_null() {
        return Err(SetUpdateError::Memory);
    }
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let d_set_box = unsafe { (*(w_set as *const W_SetObject)).sstorage as PyObjectRef };
    let tail_base = crate::gc_roots::publish_roots(&[d_set_box, result_box as PyObjectRef]);
    crate::gc_roots::normalize_roots(base, 4);
    let set_slot = base;
    let other_slot = base + 1;
    let d_set_slot = tail_base;
    let result_slot = tail_base + 1;
    let mut from = 0;
    loop {
        let d_set = unsafe {
            &*(crate::gc_roots::shadow_stack_get(d_set_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let Some(slot) = d_set.next_valid_slot(from) else {
            break;
        };
        let Some(&key) = d_set.slot_key(slot) else {
            break;
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key = strategy.pin_key(key);
        let wrapped = unsafe { strategy.wrap(key) };
        if wrapped.is_null() && crate::gc_hook::gc_alloc_failed_pending() {
            return Err(SetUpdateError::Memory);
        }
        let item_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(wrapped);
        let other = crate::gc_roots::shadow_stack_get(other_slot);
        let item = crate::gc_roots::shadow_stack_get(item_slot);
        if !unsafe {
            (*(other as *const W_SetObject))
                .strategy
                .has_key_w(other, item)
                .map_err(SetUpdateError::Key)?
        } {
            unsafe { insert_w_into_result_storage(result_slot, item_slot)? };
        }
        from = slot + 1;
    }
    unsafe { symmetric_difference_wrapped_other_side(set_slot, other_slot, result_slot)? };
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as GCREF;
    let len = unsafe { (*(result_box as *const SetItemsStorage)).len() };
    Ok((result_box, len))
}

/// Shared `AbstractUnwrappedSetStrategy` subset/disjoint/difference/intersect/
/// symmetric_difference dispatch operations for the unwrapped strategies and
/// `ObjectSetStrategy`.
trait AbstractUnwrappedSetOps: SetStrategy {
    fn ops_kind(&self) -> SetStrategyKind;
    fn ops_strategy_ref(&self) -> &'static SetStrategyRef;
    fn ops_may_contain_equal_elements(&self, other: SetStrategyKind) -> bool;
    unsafe fn difference_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError>;
    unsafe fn difference_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError>;
    unsafe fn difference_update_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError>;
    unsafe fn issubset_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError>;
    unsafe fn issubset_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError>;
    unsafe fn isdisjoint_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError>;
    unsafe fn isdisjoint_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError>;
    unsafe fn intersect_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError>;
    unsafe fn intersect_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError>;
    unsafe fn symmetric_difference_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError>;
    unsafe fn symmetric_difference_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError>;
}

impl<S> AbstractUnwrappedSetOps for S
where
    S: AbstractUnwrappedSetStrategy + SetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    fn ops_kind(&self) -> SetStrategyKind {
        AbstractUnwrappedSetStrategy::kind(self)
    }

    fn ops_strategy_ref(&self) -> &'static SetStrategyRef {
        AbstractUnwrappedSetStrategy::strategy_ref(self)
    }

    fn ops_may_contain_equal_elements(&self, other: SetStrategyKind) -> bool {
        AbstractUnwrappedSetStrategy::may_contain_equal_elements(self, other)
    }

    unsafe fn difference_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        unsafe { unwrapped_difference_unwrapped(self, w_set, w_other) }
    }

    unsafe fn difference_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        unsafe { unwrapped_difference_wrapped(self, w_set, w_other) }
    }

    unsafe fn difference_update_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError> {
        unsafe { unwrapped_difference_update_unwrapped(self, w_set, w_other) }
    }

    unsafe fn issubset_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        Ok(unsafe { unwrapped_issubset_unwrapped(self, w_set, w_other) })
    }

    unsafe fn issubset_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        unsafe { unwrapped_issubset_wrapped(self, w_set, w_other) }
    }

    unsafe fn isdisjoint_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        Ok(unsafe { unwrapped_isdisjoint_unwrapped(self, w_set, w_other) })
    }

    unsafe fn isdisjoint_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        unsafe { unwrapped_isdisjoint_wrapped(self, w_set, w_other) }
    }

    unsafe fn intersect_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        unsafe { unwrapped_intersect_unwrapped(self, w_set, w_other) }
    }

    unsafe fn intersect_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        unsafe { unwrapped_intersect_wrapped(self, w_set, w_other) }
    }

    unsafe fn symmetric_difference_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        unsafe { unwrapped_symmetric_difference_unwrapped(self, w_set, w_other) }
    }

    unsafe fn symmetric_difference_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        unsafe { unwrapped_symmetric_difference_wrapped(self, w_set, w_other) }
    }
}

/// Install erased storage, strategy, and length on an existing `W_SetObject`.
#[inline]
unsafe fn install_set_storage(
    w_set: PyObjectRef,
    storage: GCREF,
    strategy: &'static SetStrategyRef,
    len: usize,
) {
    let set = unsafe { &mut *(w_set as *mut W_SetObject) };
    set.sstorage = storage;
    set.strategy = strategy;
    set.set_len_relaxed(len);
    set.hash = -1;
    set_write_barrier(w_set);
}

/// `W_BaseSetObject.from_storage_and_strategy`.
unsafe fn set_from_storage_and_strategy(
    w_template: PyObjectRef,
    storage: GCREF,
    strategy: &'static SetStrategyRef,
    len: usize,
) -> Result<PyObjectRef, SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_template, storage as PyObjectRef]);
    let w_new = if unsafe { is_frozenset(crate::gc_roots::shadow_stack_get(base)) } {
        w_frozenset_new()
    } else {
        w_set_new()
    };
    if crate::gc_hook::gc_alloc_failed_pending() && w_new.is_null() {
        return Err(SetUpdateError::Memory);
    }
    let storage = crate::gc_roots::shadow_stack_get(base + 1) as GCREF;
    unsafe { install_set_storage(w_new, storage, strategy, len) };
    Ok(w_new)
}

/// `W_BaseSetObject.copy_real` order: clone `w_src`'s storage before
/// allocating the destination set with `w_base`'s base type
/// (`setobject.py AbstractUnwrappedSetStrategy.copy_real`).
unsafe fn copy_set_with_base_type(
    w_base: PyObjectRef,
    w_src: PyObjectRef,
) -> Result<PyObjectRef, SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_base, w_src]);
    let src = crate::gc_roots::shadow_stack_get(base + 1);
    let src_strategy = unsafe { (*(src as *const W_SetObject)).strategy };
    let (storage, len) = unsafe { src_strategy.get_storage_copy(src)? };
    unsafe {
        set_from_storage_and_strategy(
            crate::gc_roots::shadow_stack_get(base),
            storage,
            src_strategy,
            len,
        )
    }
}

/// `AbstractUnwrappedSetStrategy._symmetric_difference_base`.
unsafe fn abstract_unwrapped_symmetric_difference_base<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, &'static SetStrategyRef, usize), SetUpdateError>
where
    S: AbstractUnwrappedSetOps,
{
    let other_kind = unsafe { (*(w_other as *const W_SetObject)).strategy.kind };
    if other_kind == strategy.ops_kind() {
        let (storage, len) = unsafe { strategy.symmetric_difference_unwrapped(w_set, w_other)? };
        Ok((storage, strategy.ops_strategy_ref(), len))
    } else {
        let (storage, len) = unsafe { strategy.symmetric_difference_wrapped(w_set, w_other)? };
        Ok((storage, object_set_strategy_ref(), len))
    }
}

/// `AbstractUnwrappedSetStrategy.symmetric_difference`.
unsafe fn abstract_unwrapped_symmetric_difference<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<PyObjectRef, SetUpdateError>
where
    S: AbstractUnwrappedSetOps,
{
    if unsafe { (*(w_other as *const W_SetObject)).strategy.length(w_other) } == 0 {
        return unsafe { copy_set_with_base_type(w_set, w_set) };
    }
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let (storage, result_strategy, len) = unsafe {
        abstract_unwrapped_symmetric_difference_base(
            strategy,
            crate::gc_roots::shadow_stack_get(base),
            crate::gc_roots::shadow_stack_get(base + 1),
        )?
    };
    unsafe {
        set_from_storage_and_strategy(
            crate::gc_roots::shadow_stack_get(base),
            storage,
            result_strategy,
            len,
        )
    }
}

/// `AbstractUnwrappedSetStrategy.symmetric_difference_update`.
unsafe fn abstract_unwrapped_symmetric_difference_update<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(), SetUpdateError>
where
    S: AbstractUnwrappedSetOps,
{
    if unsafe { (*(w_other as *const W_SetObject)).strategy.length(w_other) } == 0 {
        return Ok(());
    }
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let (storage, result_strategy, len) = unsafe {
        abstract_unwrapped_symmetric_difference_base(
            strategy,
            crate::gc_roots::shadow_stack_get(base),
            crate::gc_roots::shadow_stack_get(base + 1),
        )?
    };
    let set = crate::gc_roots::shadow_stack_get(base);
    unsafe { install_set_storage(set, storage, result_strategy, len) };
    Ok(())
}

/// `AbstractUnwrappedSetStrategy._difference_base`.
unsafe fn abstract_unwrapped_difference_base<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError>
where
    S: AbstractUnwrappedSetOps,
{
    let other_kind = unsafe { (*(w_other as *const W_SetObject)).strategy.kind };
    if other_kind == strategy.ops_kind() {
        unsafe { strategy.difference_unwrapped(w_set, w_other) }
    } else if !strategy.ops_may_contain_equal_elements(other_kind) {
        unsafe { strategy.get_storage_copy(w_set) }
    } else {
        unsafe { strategy.difference_wrapped(w_set, w_other) }
    }
}

/// `AbstractUnwrappedSetStrategy.difference`.
///
/// [3.15-spec] `pypy/objspace/std/setobject.py
/// AbstractUnwrappedSetStrategy.difference` passes live `w_set.strategy` to
/// `from_storage_and_strategy`, which causes `pypy3` 7.3.23 to SIGSEGV when a
/// reentrant `__eq__` switches `w_set` from `IntegerSetStrategy` to
/// `ObjectSetStrategy` (e.g. `w_set.add("not-an-int")`) while
/// `_difference_base` returned `IntegerSetStrategy` storage; measured CPython
/// 3.15 returns `{2, 3}` with no crash. Passing `strategy.ops_strategy_ref()`
/// preserves the erased-storage type invariant and matches CPython 3.15.
unsafe fn abstract_unwrapped_difference<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<PyObjectRef, SetUpdateError>
where
    S: AbstractUnwrappedSetOps,
{
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let (storage, len) = unsafe {
        abstract_unwrapped_difference_base(
            strategy,
            crate::gc_roots::shadow_stack_get(base),
            crate::gc_roots::shadow_stack_get(base + 1),
        )?
    };
    let set = crate::gc_roots::shadow_stack_get(base);
    if unsafe { (*(set as *const W_SetObject)).strategy.kind } == SetStrategyKind::Empty {
        // When a callback called `w_set.clear()`, both CPython and PyPy yield
        // an empty result (`EmptySetStrategy` on PyPy).
        return unsafe {
            set_from_storage_and_strategy(set, std::ptr::null_mut(), empty_set_strategy_ref(), 0)
        };
    }
    unsafe { set_from_storage_and_strategy(set, storage, strategy.ops_strategy_ref(), len) }
}

/// `AbstractUnwrappedSetStrategy.difference_update`.
unsafe fn abstract_unwrapped_difference_update<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(), SetUpdateError>
where
    S: AbstractUnwrappedSetOps,
{
    let set_len = unsafe { strategy.length(w_set) };
    let other_len = unsafe { (*(w_other as *const W_SetObject)).strategy.length(w_other) };
    if set_len < other_len {
        let _roots = crate::gc_roots::push_roots();
        let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
        let (storage, len) = unsafe {
            abstract_unwrapped_difference_base(
                strategy,
                crate::gc_roots::shadow_stack_get(base),
                crate::gc_roots::shadow_stack_get(base + 1),
            )?
        };
        let set = crate::gc_roots::shadow_stack_get(base);
        if unsafe { (*(set as *const W_SetObject)).strategy.kind } == SetStrategyKind::Empty {
            // When a callback called `w_set.clear()`, both CPython and PyPy
            // keep the live `EmptySetStrategy` (empty receiver) instead of
            // reinstalling captured survivors.
            return Ok(());
        }
        // [3.15-spec] / memory-safety adaptation: upstream
        // `AbstractUnwrappedSetStrategy.difference_update` assigns
        // `w_set.sstorage = storage` without updating `w_set.strategy`; when a
        // reentrant `__eq__` switches `w_set`'s strategy mid-`_difference_base`,
        // `pypy3` 7.3.23 SIGSEGVs (`rc=139`). Pairing `storage` with
        // `strategy.ops_strategy_ref()` preserves strategy/storage consistency
        // (same as `abstract_unwrapped_difference`).
        unsafe { install_set_storage(set, storage, strategy.ops_strategy_ref(), len) };
        Ok(())
    } else {
        let other_kind = unsafe { (*(w_other as *const W_SetObject)).strategy.kind };
        if other_kind == strategy.ops_kind() {
            unsafe { strategy.difference_update_unwrapped(w_set, w_other) }
        } else if strategy.ops_may_contain_equal_elements(other_kind) {
            unsafe { difference_update_wrapped(w_set, w_other) }
        } else {
            Ok(())
        }
    }
}

/// `AbstractUnwrappedSetStrategy._intersect_base`.
unsafe fn abstract_unwrapped_intersect_base<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, &'static SetStrategyRef, usize), SetUpdateError>
where
    S: AbstractUnwrappedSetOps,
{
    let other_kind = unsafe { (*(w_other as *const W_SetObject)).strategy.kind };
    if other_kind == strategy.ops_kind() {
        let set_len = unsafe { (*(w_set as *const W_SetObject)).len_relaxed() };
        let other_len = unsafe { (*(w_other as *const W_SetObject)).len_relaxed() };
        let (storage, len) = if set_len > other_len {
            unsafe { strategy.intersect_unwrapped(w_other, w_set)? }
        } else {
            unsafe { strategy.intersect_unwrapped(w_set, w_other)? }
        };
        Ok((storage, strategy.ops_strategy_ref(), len))
    } else if !strategy.ops_may_contain_equal_elements(other_kind) {
        Ok((std::ptr::null_mut(), empty_set_strategy_ref(), 0))
    } else {
        let set_len = unsafe { (*(w_set as *const W_SetObject)).len_relaxed() };
        let other_len = unsafe { (*(w_other as *const W_SetObject)).strategy.length(w_other) };
        let (storage, len) = if set_len > other_len {
            unsafe {
                (*(w_other as *const W_SetObject))
                    .strategy
                    .intersect_wrapped(w_other, w_set)?
            }
        } else {
            unsafe { AbstractUnwrappedSetOps::intersect_wrapped(strategy, w_set, w_other)? }
        };
        Ok((storage, object_set_strategy_ref(), len))
    }
}

/// `AbstractUnwrappedSetStrategy.intersect`.
unsafe fn abstract_unwrapped_intersect<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<PyObjectRef, SetUpdateError>
where
    S: AbstractUnwrappedSetOps,
{
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let (storage, result_strategy, len) = unsafe {
        abstract_unwrapped_intersect_base(
            strategy,
            crate::gc_roots::shadow_stack_get(base),
            crate::gc_roots::shadow_stack_get(base + 1),
        )?
    };
    unsafe {
        set_from_storage_and_strategy(
            crate::gc_roots::shadow_stack_get(base),
            storage,
            result_strategy,
            len,
        )
    }
}

/// `AbstractUnwrappedSetStrategy.intersect_update`.
unsafe fn abstract_unwrapped_intersect_update<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(), SetUpdateError>
where
    S: AbstractUnwrappedSetOps,
{
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let set = crate::gc_roots::shadow_stack_get(base);
    let other = crate::gc_roots::shadow_stack_get(base + 1);
    let set_len = unsafe { (*(set as *const W_SetObject)).len_relaxed() };
    let other_len = unsafe { (*(other as *const W_SetObject)).strategy.length(other) };
    if set_len > other_len {
        let w_inter = unsafe {
            (*(other as *const W_SetObject))
                .strategy
                .intersect(other, set)?
        };
        let inter = unsafe { &*(w_inter as *const W_SetObject) };
        let storage = inter.sstorage;
        let result_strategy = inter.strategy;
        let len = inter.len_relaxed();
        let set = crate::gc_roots::shadow_stack_get(base);
        unsafe { install_set_storage(set, storage, result_strategy, len) };
    } else {
        let (storage, result_strategy, len) =
            unsafe { abstract_unwrapped_intersect_base(strategy, set, other)? };
        let set = crate::gc_roots::shadow_stack_get(base);
        unsafe { install_set_storage(set, storage, result_strategy, len) };
    }
    Ok(())
}

/// `AbstractUnwrappedSetStrategy.equals`.
///
/// Walks the captured `d_set_box` on compatible mixed-strategy pairs
/// (`issubset_wrapped`), matching both PyPy's `AbstractUnwrappedSetStrategy.equals`
/// (no `@jit.*` hint on the method) and CPython's `Objects/setobject.c`
/// `set_richcompare` `Py_EQ` -> `set_issubset` on in-place `add` mutation
/// during `__eq__`.
unsafe fn abstract_unwrapped_equals<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError>
where
    S: AbstractUnwrappedSetOps,
{
    let set_len = unsafe { (*(w_set as *const W_SetObject)).len_relaxed() };
    let other_len = unsafe { (*(w_other as *const W_SetObject)).strategy.length(w_other) };
    if set_len != other_len {
        return Ok(false);
    }
    if set_len == 0 {
        return Ok(true);
    }
    let other_kind = unsafe { (*(w_other as *const W_SetObject)).strategy.kind };
    if other_kind == strategy.ops_kind() {
        unsafe { strategy.issubset_unwrapped(w_set, w_other) }
    } else if !strategy.ops_may_contain_equal_elements(other_kind) {
        Ok(false)
    } else {
        unsafe { strategy.issubset_wrapped(w_set, w_other) }
    }
}

/// `AbstractUnwrappedSetStrategy.issubset`.
unsafe fn abstract_unwrapped_issubset<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError>
where
    S: AbstractUnwrappedSetOps,
{
    if unsafe { (*(w_set as *const W_SetObject)).len_relaxed() } == 0 {
        return Ok(true);
    }
    let other_kind = unsafe { (*(w_other as *const W_SetObject)).strategy.kind };
    if other_kind == strategy.ops_kind() {
        unsafe { strategy.issubset_unwrapped(w_set, w_other) }
    } else if !strategy.ops_may_contain_equal_elements(other_kind) {
        Ok(false)
    } else {
        unsafe { strategy.issubset_wrapped(w_set, w_other) }
    }
}

/// `AbstractUnwrappedSetStrategy.isdisjoint`.
unsafe fn abstract_unwrapped_isdisjoint<S>(
    strategy: &S,
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError>
where
    S: AbstractUnwrappedSetOps,
{
    let other_len = unsafe { (*(w_other as *const W_SetObject)).strategy.length(w_other) };
    if other_len == 0 {
        return Ok(true);
    }
    if unsafe { (*(w_set as *const W_SetObject)).len_relaxed() } > other_len {
        return unsafe {
            (*(w_other as *const W_SetObject))
                .strategy
                .isdisjoint(w_other, w_set)
        };
    }
    let other_kind = unsafe { (*(w_other as *const W_SetObject)).strategy.kind };
    if other_kind == strategy.ops_kind() {
        unsafe { strategy.isdisjoint_unwrapped(w_set, w_other) }
    } else if !strategy.ops_may_contain_equal_elements(other_kind) {
        Ok(true)
    } else {
        unsafe { strategy.isdisjoint_wrapped(w_set, w_other) }
    }
}

unsafe fn unwrapped_walk_gc_refs<S>(
    strategy: &S,
    w_set: PyObjectRef,
    visitor: &mut dyn FnMut(*mut PyObjectRef),
) where
    S: AbstractUnwrappedSetStrategy,
{
    let set = unsafe { &mut *(w_set as *mut W_SetObject) };
    if set.sstorage.is_null() {
        return;
    }
    let entries = unsafe { &mut *strategy.storage_ptr(set) };
    if strategy.key_is_gc_ref() {
        visitor(entries.entries_slot() as *mut PyObjectRef);
        for (key, _) in entries.iter_mut_for_trace() {
            unsafe { strategy.trace_key(key, visitor) };
        }
    }
    entries.visit_indexes(&mut |slot| visitor(slot as *mut PyObjectRef));
}

/// `ObjectSetStrategy.update` for an unwrapped operand: iterate `wrap` keys
/// into the object table. Does not switch this strategy.
unsafe fn object_update_from_unwrapped<S>(
    strategy: &S,
    dst_slot: usize,
    src_slot: usize,
) -> Result<(), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
{
    let snap = snap_entries(strategy, src_slot);
    for live_i in 0..snap.nlive {
        let key = snap_key(strategy, &snap, live_i);
        let wrapped = crate::gc_roots::pin_root(unsafe { strategy.wrap(key) });
        let (keyed, hash) = hash_set_item(crate::gc_roots::shadow_stack_get(dst_slot), wrapped);
        let _key_roots = crate::gc_roots::push_roots();
        let key_obj = crate::gc_roots::pin_root(keyed.0);
        w_set_insert_key_checked(
            crate::gc_roots::shadow_stack_get(dst_slot),
            crate::dictmultiobject::ObjectKey(key_obj),
            hash,
        )?;
    }
    Ok(())
}

/// `ObjectSetStrategy.update` after `self` is on the object strategy.
/// Reads `src`'s kind again: `switch_to_object_strategy` can run user code.
unsafe fn update_object_from_other(dst_slot: usize, src_slot: usize) -> Result<(), SetUpdateError> {
    let src = crate::gc_roots::shadow_stack_get(src_slot);
    let kind = unsafe { (*(src as *const W_SetObject)).strategy.kind };
    match kind {
        SetStrategyKind::Empty => Ok(()),
        SetStrategyKind::Int
        | SetStrategyKind::Bytes
        | SetStrategyKind::Ascii
        | SetStrategyKind::Identity => {
            on_unwrapped!(kind, strategy => object_update_from_unwrapped(strategy, dst_slot, src_slot))
        }
        SetStrategyKind::Object => object_set_merge_captured(dst_slot, src),
    }
}

/// The storage methods each concrete strategy owns. `setobject.py`
/// `AbstractUnwrappedSetStrategy` is `_mixin_ = True`: every concrete class
/// gets its own copy, over its own erasing pair and its own dict type.
macro_rules! unwrapped_storage_methods {
    ($storage:ty, $key:ty) => {
        /// `unerase`.
        unsafe fn storage_ptr(&self, set: &W_SetObject) -> *mut $storage {
            debug_assert_eq!(set.strategy.kind, self.kind());
            set.sstorage as *mut $storage
        }
        unsafe fn storage_next_slot(&self, set: &W_SetObject, from: usize) -> isize {
            let storage = unsafe { &*(set.sstorage as *const $storage) };
            crate::rordereddict::ll_dictnext(storage, from)
        }
        unsafe fn storage_entry_slots(&self, set: &W_SetObject) -> usize {
            let storage = unsafe { &*(set.sstorage as *const $storage) };
            storage.entry_slots()
        }
        unsafe fn storage_key_at(&self, set: &W_SetObject, slot: usize) -> Option<$key> {
            let storage = unsafe { &*(set.sstorage as *const $storage) };
            match storage.slot_key(slot) {
                Some(key) => Some(*key),
                None => None,
            }
        }
    };
}

impl AbstractUnwrappedSetStrategy for IntegerSetStrategy {
    type Key = i64;
    type Hasher = crate::dictmultiobject::IntKeyHash;

    unwrapped_storage_methods!(IntSetStorage, i64);

    fn kind(&self) -> SetStrategyKind {
        SetStrategyKind::Int
    }
    fn strategy_ref(&self) -> &'static SetStrategyRef {
        integer_set_strategy_ref()
    }
    fn storage_gc_type_id(&self) -> u32 {
        int_set_storage_gc_type_id()
    }
    unsafe fn is_correct_type(&self, w_key: PyObjectRef) -> bool {
        unsafe { crate::listobject::is_plain_int1(w_key) }
    }
    unsafe fn unwrap(&self, w_key: PyObjectRef) -> i64 {
        unsafe { crate::listobject::plain_int_w(w_key) }
    }
    unsafe fn wrap(&self, key: i64) -> PyObjectRef {
        crate::w_int_new(key)
    }
    fn may_contain_equal_elements(&self, other: SetStrategyKind) -> bool {
        // `IntegerSetStrategy.may_contain_equal_elements`.
        !matches!(
            other,
            SetStrategyKind::Bytes
                | SetStrategyKind::Ascii
                | SetStrategyKind::Empty
                | SetStrategyKind::Identity
        )
    }
}

impl AbstractUnwrappedSetStrategy for BytesSetStrategy {
    type Key = crate::dictmultiobject::BytesKey;
    type Hasher = crate::dictmultiobject::BytesKeyHash;

    unwrapped_storage_methods!(BytesSetStorage, crate::dictmultiobject::BytesKey);

    fn kind(&self) -> SetStrategyKind {
        SetStrategyKind::Bytes
    }
    fn strategy_ref(&self) -> &'static SetStrategyRef {
        bytes_set_strategy_ref()
    }
    fn storage_gc_type_id(&self) -> u32 {
        bytes_set_storage_gc_type_id()
    }
    unsafe fn is_correct_type(&self, w_key: PyObjectRef) -> bool {
        unsafe { is_exact_bytes_object(w_key) }
    }
    /// `BytesSetStrategy.unwrap` — the `bytes` block (`space.bytes_w`).
    unsafe fn unwrap(&self, w_key: PyObjectRef) -> Self::Key {
        crate::dictmultiobject::BytesKey(unsafe {
            crate::w_bytes_block(w_key) as *mut crate::bytesobject::BytesBlock
        })
    }
    /// `BytesSetStrategy.wrap` — `space.newbytes` (`w_bytes_from_block`).
    unsafe fn wrap(&self, key: Self::Key) -> PyObjectRef {
        crate::w_bytes_from_block(key.0)
    }
    fn may_contain_equal_elements(&self, other: SetStrategyKind) -> bool {
        // `BytesSetStrategy.may_contain_equal_elements`.
        !matches!(
            other,
            SetStrategyKind::Int | SetStrategyKind::Empty | SetStrategyKind::Identity
        )
    }
    fn key_is_gc_ref(&self) -> bool {
        true
    }
    fn pin_key(&self, key: Self::Key) -> Self::Key {
        crate::dictmultiobject::BytesKey(
            crate::gc_roots::pin_root(key.0 as PyObjectRef) as *mut crate::bytesobject::BytesBlock
        )
    }
    fn key_from_pinned(&self, pinned: PyObjectRef) -> Self::Key {
        crate::dictmultiobject::BytesKey(pinned as *mut crate::bytesobject::BytesBlock)
    }
    unsafe fn trace_key(&self, key: &Self::Key, visitor: &mut dyn FnMut(*mut PyObjectRef)) {
        let key_ptr = key as *const Self::Key as *mut Self::Key;
        visitor(std::ptr::addr_of_mut!((*key_ptr).0) as *mut PyObjectRef);
    }
}

impl AbstractUnwrappedSetStrategy for AsciiSetStrategy {
    type Key = crate::celldict::StrKey;
    type Hasher = crate::dictmultiobject::StrKeyBuildHasher;

    unwrapped_storage_methods!(AsciiSetStorage, crate::celldict::StrKey);

    fn kind(&self) -> SetStrategyKind {
        SetStrategyKind::Ascii
    }
    fn strategy_ref(&self) -> &'static SetStrategyRef {
        ascii_set_strategy_ref()
    }
    fn storage_gc_type_id(&self) -> u32 {
        ascii_set_storage_gc_type_id()
    }
    unsafe fn is_correct_type(&self, w_key: PyObjectRef) -> bool {
        unsafe { is_exact_ascii_str(w_key) }
    }
    /// `AsciiSetStrategy.unwrap` — `space.utf8_w`, the str's `_utf8`.
    ///
    /// `module_dict_key_block` stores an interned str's block instead of
    /// copying the characters. The set key is that same word on the caller
    /// (`W_UnicodeObject.value`). The entries array traces `StrKey`, so a
    /// later nursery move rewrites the slot; an immortal block does not move
    /// or get swept. `RDict::setitem` roots the key across its own
    /// allocations. `pin_key` reloads it before `wrap`.
    unsafe fn unwrap(&self, w_key: PyObjectRef) -> Self::Key {
        crate::celldict::StrKey(unsafe {
            (*(w_key as *const crate::unicodeobject::W_UnicodeObject)).value
        })
    }
    /// `AsciiSetStrategy.wrap` — `space.newutf8` (`w_str_from_storage`).
    ///
    /// `w_str_from_storage` is the wrap: `malloc_typed_managed` records
    /// `NewWithVtable` plus the field stores, so a traced unpacking keeps the
    /// class word.
    unsafe fn wrap(&self, key: Self::Key) -> PyObjectRef {
        crate::unicodeobject::w_str_from_storage(key.0) as PyObjectRef
    }
    fn may_contain_equal_elements(&self, other: SetStrategyKind) -> bool {
        // `AsciiSetStrategy.may_contain_equal_elements` — the bytes exclusions.
        !matches!(
            other,
            SetStrategyKind::Int | SetStrategyKind::Empty | SetStrategyKind::Identity
        )
    }
    fn key_is_gc_ref(&self) -> bool {
        true
    }
    fn pin_key(&self, key: Self::Key) -> Self::Key {
        crate::celldict::StrKey(
            crate::gc_roots::pin_root(key.0 as PyObjectRef) as *mut crate::unicodeobject::Utf8Str
        )
    }
    fn key_from_pinned(&self, pinned: PyObjectRef) -> Self::Key {
        crate::celldict::StrKey(pinned as *mut crate::unicodeobject::Utf8Str)
    }
    unsafe fn trace_key(&self, key: &Self::Key, visitor: &mut dyn FnMut(*mut PyObjectRef)) {
        let key_ptr = key as *const Self::Key as *mut Self::Key;
        visitor(std::ptr::addr_of_mut!((*key_ptr).0) as *mut PyObjectRef);
    }
}

impl AbstractUnwrappedSetStrategy for IdentitySetStrategy {
    type Key = IdentitySetKey;
    type Hasher = crate::dictmultiobject::CachedObjectDigestBuildHasher;

    unwrapped_storage_methods!(IdentitySetStorage, IdentitySetKey);

    fn kind(&self) -> SetStrategyKind {
        SetStrategyKind::Identity
    }
    fn strategy_ref(&self) -> &'static SetStrategyRef {
        identity_set_strategy_ref()
    }
    fn storage_gc_type_id(&self) -> u32 {
        identity_set_storage_gc_type_id()
    }
    /// `IdentitySetStrategy.is_correct_type` —
    /// `space.type(w_key).compares_by_identity()`. Same resolution as
    /// `IdentityDictStrategy.is_correct_type` /
    /// `EmptyDictStrategy.switch_to_correct_strategy`.
    unsafe fn is_correct_type(&self, w_key: PyObjectRef) -> bool {
        crate::dictmultiobject::key_compares_by_identity(w_key)
    }
    /// `IdentitySetStrategy.unwrap` — the object itself
    /// (`IdentitySetStrategy.get_empty_dict` `{}`).
    unsafe fn unwrap(&self, w_key: PyObjectRef) -> Self::Key {
        IdentitySetKey(w_key)
    }
    fn stores_insertion_hash(&self) -> bool {
        true
    }
    fn insertion_hash(&self, ident: &Self::Key) -> i64 {
        identity_set_digest(ident.0)
    }
    /// `IdentitySetStrategy.wrap`. `IdentityIteratorImplementation.next_entry`
    /// returns `w_key`.
    unsafe fn wrap(&self, ident: Self::Key) -> PyObjectRef {
        ident.0
    }
    fn may_contain_equal_elements(&self, other: SetStrategyKind) -> bool {
        // `IdentitySetStrategy.may_contain_equal_elements`.
        !matches!(
            other,
            SetStrategyKind::Empty
                | SetStrategyKind::Int
                | SetStrategyKind::Bytes
                | SetStrategyKind::Ascii
        )
    }
    fn key_is_gc_ref(&self) -> bool {
        true
    }
    fn pin_key(&self, ident: Self::Key) -> Self::Key {
        IdentitySetKey(crate::gc_roots::pin_root(ident.0))
    }
    fn key_from_pinned(&self, pinned: PyObjectRef) -> Self::Key {
        IdentitySetKey(pinned)
    }
    unsafe fn trace_key(&self, key: &Self::Key, visitor: &mut dyn FnMut(*mut PyObjectRef)) {
        let key_ptr = key as *const Self::Key as *mut Self::Key;
        visitor(std::ptr::addr_of_mut!((*key_ptr).0));
    }
}

crate::register_dyn_impl_vtable!(DYN_IMPL_IntegerSetStrategy, IntegerSetStrategy, SetStrategy);
crate::register_dyn_impl_vtable!(DYN_IMPL_BytesSetStrategy, BytesSetStrategy, SetStrategy);
crate::register_dyn_impl_vtable!(DYN_IMPL_AsciiSetStrategy, AsciiSetStrategy, SetStrategy);
crate::register_dyn_impl_vtable!(
    DYN_IMPL_IdentitySetStrategy,
    IdentitySetStrategy,
    SetStrategy
);
// `setobject.py` `AbstractUnwrappedSetStrategy` is `_mixin_ = True`, so each
// concrete strategy class owns its own copies of the shared methods
// (`rpbc.py MethodsPBCRepr` family members).
macro_rules! impl_unwrapped_set_strategy {
    ($strategy:ty) => {
        #[majit_macros::icf_distinct_methods]
        impl SetStrategy for $strategy {
            fn strategy_kind(&self) -> SetStrategyKind {
                self.kind()
            }

            fn get_empty_storage(&self) -> GCREF {
                AbstractUnwrappedSetStrategy::get_empty_storage(self)
            }

            unsafe fn length(&self, w_set: PyObjectRef) -> usize {
                unsafe { (*(w_set as *const W_SetObject)).len_relaxed() }
            }

            unsafe fn add(&self, w_set: PyObjectRef, w_key: PyObjectRef) -> i64 {
                set_add_status(unwrapped_add(self, w_set, w_key))
            }

            unsafe fn remove(
                &self,
                w_set: PyObjectRef,
                key: crate::dictmultiobject::ObjectKey,
                hash: i64,
            ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
                unwrapped_remove(self, w_set, key, hash)
            }

            unsafe fn has_key(
                &self,
                w_set: PyObjectRef,
                key: crate::dictmultiobject::ObjectKey,
                hash: i64,
            ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
                unwrapped_has_key(self, w_set, key, hash)
            }

            unsafe fn has_key_w(
                &self,
                w_set: PyObjectRef,
                w_key: PyObjectRef,
            ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
                unwrapped_has_key_w(self, w_set, w_key)
            }

            unsafe fn clear(&self, w_set: PyObjectRef) {
                // `AbstractUnwrappedSetStrategy.clear` → `switch_to_empty_strategy`.
                unsafe { switch_to_empty_strategy(w_set) };
            }

            unsafe fn popitem(&self, w_set: PyObjectRef) -> Option<PyObjectRef> {
                unwrapped_popitem(self, w_set)
            }

            unsafe fn get_storage_copy(
                &self,
                w_set: PyObjectRef,
            ) -> Result<(GCREF, usize), SetUpdateError> {
                unwrapped_get_storage_copy(self, w_set)
            }

            unsafe fn getkeys(&self, w_set: PyObjectRef) -> Vec<PyObjectRef> {
                unwrapped_getkeys(self, w_set)
            }

            unsafe fn next_slot(&self, w_set: PyObjectRef, from: usize) -> isize {
                let set = unsafe { &*(w_set as *const W_SetObject) };
                unsafe { self.storage_next_slot(set, from) }
            }

            unsafe fn key_at(&self, w_set: PyObjectRef, slot: usize) -> PyObjectRef {
                match unwrapped_key_object(self, w_set, slot) {
                    Some((key, _)) => key.0,
                    None => PY_NULL,
                }
            }

            unsafe fn num_ever_used_items(&self, w_set: PyObjectRef) -> usize {
                let set = unsafe { &*(w_set as *const W_SetObject) };
                unsafe { (*self.storage_ptr(set)).entry_slots() }
            }

            unsafe fn iterkey_at(&self, w_set: PyObjectRef, index: usize) -> *mut PyObject {
                match unwrapped_key_object(self, w_set, index) {
                    Some((key, _)) => key.0,
                    None => std::ptr::null_mut(),
                }
            }

            unsafe fn iterkey_hash_at(&self, w_set: PyObjectRef, index: usize) -> i64 {
                match unwrapped_key_object(self, w_set, index) {
                    Some((_, hash)) => hash,
                    None => 0,
                }
            }

            unsafe fn stored_hashes(&self, w_set: PyObjectRef) -> Vec<i64> {
                unwrapped_stored_hashes(self, w_set)
            }

            unsafe fn update(
                &self,
                w_set: PyObjectRef,
                w_other: PyObjectRef,
            ) -> Result<(), SetUpdateError> {
                unwrapped_update(self, w_set, w_other)
            }

            unsafe fn difference(
                &self,
                w_set: PyObjectRef,
                w_other: PyObjectRef,
            ) -> Result<PyObjectRef, SetUpdateError> {
                abstract_unwrapped_difference(self, w_set, w_other)
            }

            unsafe fn difference_update(
                &self,
                w_set: PyObjectRef,
                w_other: PyObjectRef,
            ) -> Result<(), SetUpdateError> {
                abstract_unwrapped_difference_update(self, w_set, w_other)
            }

            unsafe fn equals(
                &self,
                w_set: PyObjectRef,
                w_other: PyObjectRef,
            ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
                abstract_unwrapped_equals(self, w_set, w_other)
            }

            unsafe fn issubset(
                &self,
                w_set: PyObjectRef,
                w_other: PyObjectRef,
            ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
                abstract_unwrapped_issubset(self, w_set, w_other)
            }

            unsafe fn isdisjoint(
                &self,
                w_set: PyObjectRef,
                w_other: PyObjectRef,
            ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
                abstract_unwrapped_isdisjoint(self, w_set, w_other)
            }

            unsafe fn intersect(
                &self,
                w_set: PyObjectRef,
                w_other: PyObjectRef,
            ) -> Result<PyObjectRef, SetUpdateError> {
                abstract_unwrapped_intersect(self, w_set, w_other)
            }

            unsafe fn intersect_update(
                &self,
                w_set: PyObjectRef,
                w_other: PyObjectRef,
            ) -> Result<(), SetUpdateError> {
                abstract_unwrapped_intersect_update(self, w_set, w_other)
            }

            unsafe fn intersect_wrapped(
                &self,
                w_set: PyObjectRef,
                w_other: PyObjectRef,
            ) -> Result<(GCREF, usize), SetUpdateError> {
                unwrapped_intersect_wrapped(self, w_set, w_other)
            }

            unsafe fn symmetric_difference(
                &self,
                w_set: PyObjectRef,
                w_other: PyObjectRef,
            ) -> Result<PyObjectRef, SetUpdateError> {
                abstract_unwrapped_symmetric_difference(self, w_set, w_other)
            }

            unsafe fn symmetric_difference_update(
                &self,
                w_set: PyObjectRef,
                w_other: PyObjectRef,
            ) -> Result<(), SetUpdateError> {
                abstract_unwrapped_symmetric_difference_update(self, w_set, w_other)
            }

            unsafe fn walk_gc_refs(
                &self,
                w_set: PyObjectRef,
                visitor: &mut dyn FnMut(*mut PyObjectRef),
            ) {
                unwrapped_walk_gc_refs(self, w_set, visitor);
            }
        }
    };
}

impl_unwrapped_set_strategy!(IntegerSetStrategy);
impl_unwrapped_set_strategy!(BytesSetStrategy);
impl_unwrapped_set_strategy!(AsciiSetStrategy);
impl_unwrapped_set_strategy!(IdentitySetStrategy);

/// Remove the entry occupying `slot` in O(1).
///
/// `_ll_dict_del_entry` marks the index slot [`DELETED`] and clears the entry
/// in place, so every surviving key keeps both its slot number and its
/// position in the walk order.
///
/// [`DELETED`]: crate::rordereddict::DELETED
unsafe fn set_remove_slot(items: *mut SetItemsStorage, slot: usize) {
    let _ = (*items).remove_slot(slot);
}

/// The slot holding the first element at or after `from`, or `None` past the
/// last one.
///
/// A walk counts in slots, not in positions: `_ll_dict_del_entry` leaves a
/// hole where it deleted, so slot numbers outlive their neighbours' removal
/// but stop being contiguous.  A caller re-reads its key with [`w_set_key_at`]
/// at the slot this hands back and resumes from `slot + 1`.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
pub unsafe fn w_set_next_slot(mut obj: PyObjectRef, from: usize) -> Option<usize> {
    // `W_BaseSetObject` iteration reads through `self.strategy`.
    crate::with_objlock!(w_set_lock_acquire; obj => {
        let s = &*(obj as *const W_SetObject);
        let slot = s.strategy.next_slot(obj, from);
        if slot < 0 { None } else { Some(slot as usize) }
    })
}

// PyPy serializes set strategy/storage operations with the GIL. Pyre is
// free-threaded, so use the same narrow address-striped reentrant-lock
// adaptation as listobject and dictmultiobject. Semantic state remains on
// W_SetObject; the stripes only restore the indivisible operation boundary
// supplied by PyPy's GIL. Stripes are reset in a fork child because a vanished
// thread may have held one at fork time.
static SET_LOCKS: crate::objlock::LockFamily = crate::objlock::LockFamily::new();

type SetGuard = crate::objlock::ObjectLockGuard;

/// PyPy runs every set operation under the GIL and has no per-set lock
/// (`pypy/objspace/std/setobject.py`). The quasi-immutable `gil_disabled`
/// ([`crate::gil_ready`]) stays 0 in a process that has the GIL, and until
/// `setup_threads` in one that has not, so the guard holds the zero word and
/// its release does nothing: a traced body records no lock call. Publication
/// fails the guard on the folded zero; the retrace calls
/// [`w_set_lock_acquire`], whose stripe restores the indivisible operation
/// boundary the GIL supplies. Same shape as `listobject::w_list_lock`.
unsafe fn w_set_lock(obj: PyObjectRef) -> SetGuard {
    let disabled = crate::gil_ready::gil_disabled_word();
    let lock = if disabled != 0 {
        w_set_lock_acquire(obj)
    } else {
        0
    };
    crate::objlock::ObjectLockGuard::from_word(lock)
}

/// [`w_set_lock`] for the residual-call ABI: the guard's lock word.
/// Arguments and the result are descr words (`'r'`/`'i'` → i64;
/// `descr.py` `CallDescr.create_call_stub`, `callbuilder.py` `emit_raw_call`).
/// Conversion matches `helper_arg_from_i64` / `helper_return_to_i64` on the
/// macro trampoline (`emit_helper_fnaddr_registration`). The jitcode's drop
/// of the guard releases it through [`w_set_lock_release`].
pub extern "C" fn w_set_lock_jit_abi(obj: i64) -> i64 {
    let obj = obj as usize as PyObjectRef;
    unsafe { w_set_lock(obj) }.into_word() as i64
}

// The traced call names `w_set_lock`. Publish the word-returning entry under
// that path; `SetGuard` itself is not a residual result word.
#[cfg(not(target_arch = "wasm32"))]
#[majit_ir::linkme::distributed_slice(majit_ir::helper_fnaddr::HELPER_FNADDRS)]
#[linkme(crate = majit_ir::linkme)]
#[allow(non_upper_case_globals)]
static W_SET_LOCK_JIT_ABI: majit_ir::helper_fnaddr::HelperFnAddr =
    majit_ir::helper_fnaddr::HelperFnAddr::new(
        "pyre_object::setobject::w_set_lock",
        w_set_lock_jit_abi as *const (),
        1,
        "w>w",
    );

#[cfg(target_arch = "wasm32")]
#[ctor::ctor(unsafe)]
fn register_w_set_lock_jit_abi() {
    majit_ir::helper_fnaddr::register(
        "pyre_object::setobject::w_set_lock",
        w_set_lock_jit_abi as *const (),
        1,
        "w>w",
    );
}

/// Acquire one recursion level and return its opaque owner.
///
/// # Safety
/// `obj` must be a live set. The caller must release the returned handle
/// exactly once on the acquiring thread.
#[majit_macros::dont_look_inside]
pub unsafe fn w_set_lock_acquire(obj: PyObjectRef) -> usize {
    SET_LOCKS.acquire(obj as usize)
}

/// Discharge one acquisition of a handle from [`w_set_lock_acquire`].
///
/// # Safety
/// `lock` must be an unreleased handle from [`w_set_lock_acquire`] on this thread.
#[majit_macros::dont_look_inside_cannot_raise]
pub unsafe fn w_set_lock_release(lock: usize) {
    unsafe { crate::objlock::object_lock_release(lock) };
}

/// `try_lock` only. A contended stripe returns `None` so the caller can
/// leave the insert to [`w_set_lock`], which parks at a safepoint.
#[majit_macros::dont_look_inside]
fn try_w_set_lock(obj: PyObjectRef) -> Option<SetGuard> {
    SET_LOCKS
        .try_acquire(obj as usize)
        .map(|lock| unsafe { crate::objlock::ObjectLockGuard::from_word(lock) })
}

/// `IntegerSetStrategy.has_key` for a key that `is_correct_type`:
/// `self.unwrap(w_key) in self.unerase(w_set.sstorage)`. The int-keyed lookup
/// runs no `__hash__` or `__eq__`, so this cannot raise or force.
///
/// Answers `1` or `0`. `-1` means the set no longer holds
/// `IntegerSetStrategy` or its stripe is contended; the caller then takes
/// `strategy.has_key` with the wrapped key.
///
/// `call.py getcalldescr` non-elidable `EF_CANNOT_RAISE`: the probe runs
/// no `__hash__` / `__eq__`, so the residual has no `GUARD_NO_EXCEPTION`.
#[majit_macros::dont_look_inside_cannot_raise]
pub extern "C" fn jit_int_set_has_key(set: PyObjectRef, key: i64) -> i64 {
    unsafe {
        let Some(_guard) = try_w_set_lock(set) else {
            return -1;
        };
        let set_obj = &*(set as *const W_SetObject);
        if set_obj.strategy.kind != SetStrategyKind::Int || set_obj.sstorage.is_null() {
            return -1;
        }
        i64::from((*(set_obj.sstorage as *const IntSetStorage)).contains_key(&key))
    }
}

/// Lock two sets in stripe order. A shared stripe is acquired once.
/// Keys are computed before the first wait because a wait can move either set.
#[majit_macros::dont_look_inside]
unsafe fn w_set_lock_pair(left: PyObjectRef, right: PyObjectRef) -> (SetGuard, Option<SetGuard>) {
    if !crate::objlock::stripes_taken() {
        return (w_set_lock(left), None);
    }
    let left_key = crate::gc_hook::gc_id(left as usize);
    let right_key = crate::gc_hook::gc_id(right as usize);
    let left_index = crate::objlock::stripe_index(left_key);
    let right_index = crate::objlock::stripe_index(right_key);
    if left_index == right_index {
        return (
            crate::objlock::ObjectLockGuard::from_word(SET_LOCKS.acquire_unconditionally(left_key)),
            None,
        );
    }
    let (first_key, second_key) = if left_index < right_index {
        (left_key, right_key)
    } else {
        (right_key, left_key)
    };
    (
        crate::objlock::ObjectLockGuard::from_word(SET_LOCKS.acquire_unconditionally(first_key)),
        Some(crate::objlock::ObjectLockGuard::from_word(
            SET_LOCKS.acquire_unconditionally(second_key),
        )),
    )
}

pub fn set_locks_after_fork_child() {
    SET_LOCKS.after_fork_child();
}

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for [`SetItemsStorage`].
pub static SET_ITEMS_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell = crate::lltype::TypeIdCell::auto();

/// Runtime-assigned GC type id for [`SetItemsStorage`], published by
/// `pyre-jit::eval` after the fixed-constant type registrations. A compiled
/// `new` of the table reads it through the SizeDescr binding.
static SET_ITEMS_GC_TYPE_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Record the GC type id registered for [`SetItemsStorage`].
pub fn set_set_items_gc_type_id(id: u32) {
    SET_ITEMS_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Relaxed);
}

/// Read the runtime-assigned GC type id for [`SetItemsStorage`].
#[majit_macros::dont_look_inside]
pub fn set_items_gc_type_id() -> u32 {
    SET_ITEMS_GC_TYPE_ID.load(std::sync::atomic::Ordering::Relaxed)
}

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for [`IntSetStorage`].
pub static INT_SET_STORAGE_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

/// Runtime-assigned GC type id for the [`IntSetStorage`] box.
static INT_SET_STORAGE_GC_TYPE_ID: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// Record the GC type id registered for the [`IntSetStorage`] box.
pub fn set_int_set_storage_gc_type_id(id: u32) {
    INT_SET_STORAGE_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Relaxed);
}

/// Read the runtime-assigned GC type id for the [`IntSetStorage`] box.
#[majit_macros::dont_look_inside]
pub fn int_set_storage_gc_type_id() -> u32 {
    INT_SET_STORAGE_GC_TYPE_ID.load(std::sync::atomic::Ordering::Relaxed)
}

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for [`BytesSetStorage`].
pub static BYTES_SET_STORAGE_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

/// Runtime-assigned GC type id for the [`BytesSetStorage`] box.
static BYTES_SET_STORAGE_GC_TYPE_ID: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// Record the GC type id registered for the [`BytesSetStorage`] box.
pub fn set_bytes_set_storage_gc_type_id(id: u32) {
    BYTES_SET_STORAGE_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Relaxed);
}

/// Read the runtime-assigned GC type id for the [`BytesSetStorage`] box.
#[majit_macros::dont_look_inside]
pub fn bytes_set_storage_gc_type_id() -> u32 {
    BYTES_SET_STORAGE_GC_TYPE_ID.load(std::sync::atomic::Ordering::Relaxed)
}

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for [`AsciiSetStorage`].
pub static ASCII_SET_STORAGE_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

/// Runtime-assigned GC type id for the [`AsciiSetStorage`] box.
static ASCII_SET_STORAGE_GC_TYPE_ID: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// Record the GC type id registered for the [`AsciiSetStorage`] box.
pub fn set_ascii_set_storage_gc_type_id(id: u32) {
    ASCII_SET_STORAGE_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Relaxed);
}

/// Read the runtime-assigned GC type id for the [`AsciiSetStorage`] box.
#[majit_macros::dont_look_inside]
pub fn ascii_set_storage_gc_type_id() -> u32 {
    ASCII_SET_STORAGE_GC_TYPE_ID.load(std::sync::atomic::Ordering::Relaxed)
}

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for [`IdentitySetStorage`].
pub static IDENTITY_SET_STORAGE_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

/// Runtime-assigned GC type id for the [`IdentitySetStorage`] box.
static IDENTITY_SET_STORAGE_GC_TYPE_ID: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// Record the GC type id registered for the [`IdentitySetStorage`] box.
pub fn set_identity_set_storage_gc_type_id(id: u32) {
    IDENTITY_SET_STORAGE_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Relaxed);
}

/// Read the runtime-assigned GC type id for the [`IdentitySetStorage`] box.
#[majit_macros::dont_look_inside]
pub fn identity_set_storage_gc_type_id() -> u32 {
    IDENTITY_SET_STORAGE_GC_TYPE_ID.load(std::sync::atomic::Ordering::Relaxed)
}

/// Fixed payload size (`framework.py:811`).
pub const W_SET_OBJECT_SIZE: usize = std::mem::size_of::<W_SetObject>();
/// User-subclass set layout (`typedef.py` `_getusercls`). Unconditional,
/// so its tid sits with the other closed ids (165) ahead of the
/// target-gated tail. `set` and `frozenset` share it.
pub const W_SET_USER_GC_TYPE_ID: u32 = 166;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_SetObjectUser`.
pub static W_SET_USER_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_SET_USER_GC_TYPE_ID);
pub const W_SET_USER_OBJECT_SIZE: usize = std::mem::size_of::<W_SetObjectUser>();

impl crate::lltype::GcType for W_SetObject {
    fn type_id() -> u32 {
        W_SET_GC_TYPE_ID
    }
    const SIZE: usize = W_SET_OBJECT_SIZE;
}

impl crate::lltype::GcType for W_SetObjectUser {
    #[inline(always)]
    fn type_id() -> u32 {
        W_SET_USER_GC_TYPE_ID
    }
    const SIZE: usize = W_SET_USER_OBJECT_SIZE;
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn is_set(obj: PyObjectRef) -> bool {
    unsafe { py_type_check(obj, &SET_TYPE) || py_type_check(obj, &SET_USER_TYPE) }
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn is_frozenset(obj: PyObjectRef) -> bool {
    unsafe { py_type_check(obj, &FROZENSET_TYPE) || py_type_check(obj, &FROZENSET_USER_TYPE) }
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn is_set_or_frozenset(obj: PyObjectRef) -> bool {
    unsafe { is_set(obj) || is_frozenset(obj) }
}

/// `interp_magic.py strategy` — concrete set strategy class name.
///
/// # Safety
/// `obj` must point to a live `W_SetObject`.
#[inline]
pub unsafe fn w_set_strategy_name(obj: PyObjectRef) -> &'static str {
    unsafe { (*(obj as *const W_SetObject)).strategy.kind.class_name() }
}

/// Fire the write barrier on a set whose `items` field was just replaced.
///
/// `ll_dict_setitem` records the store on the `dicttable`
/// (`rordereddict.py` `GcStruct("dicttable")`), not on the set.
/// [`set_items_write_barrier`] is that store. This one is only the
/// `sstorage` assignment (`setobject.py` `W_BaseSetObject.clear`,
/// `get_storage_copy`). A no-GC-hook fallback allocation is not
/// collector-owned.
#[inline]
fn set_write_barrier(obj: PyObjectRef) {
    crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
    if obj.is_null() {
        return;
    }
    let set = unsafe { &*(obj as *const W_SetObject) };
    // `EmptySetStrategy.get_empty_storage` is null. Kind and storage are
    // read together; an empty set has nothing to remember.
    if set.strategy.kind != SetStrategyKind::Object {
        return;
    }
    let items = unsafe { object_set_storage_ptr(set) };
    if !items.is_null() && crate::gc_hook::try_gc_owns_object(items as crate::gc_hook::GCREF) {
        crate::gc_hook::try_gc_write_barrier(items as crate::gc_hook::GCREF);
    }
}

/// `setobject.py W_BaseSetObject.switch_to_empty_strategy`.
///
/// Strategy is published before the null storage word, so a reader still
/// observing `ObjectSetStrategy` still has the previous box.
///
/// # Safety
/// `obj` must point at a valid `W_SetObject`. Caller holds `w_set_lock`.
unsafe fn switch_to_empty_strategy(obj: PyObjectRef) {
    {
        let s = &mut *(obj as *mut W_SetObject);
        s.strategy = empty_set_strategy_ref();
        s.sstorage = EMPTY_SET_STRATEGY.get_empty_storage();
        s.set_len_relaxed(0);
        s.hash = -1;
    }
    set_write_barrier(obj);
}

/// `setobject.py EmptySetStrategy.add` — select storage/strategy for `w_key`.
/// A plain int, an exact `bytes`, an exact ASCII `str`, and a key whose type
/// `W_TypeObject.compares_by_identity` holds take [`switch_empty_to`]
/// with `IntegerSetStrategy`, `BytesSetStrategy`, `AsciiSetStrategy`, or
/// `IdentitySetStrategy`; else [`switch_empty_to_object_strategy`].
///
/// # Safety
/// `w_set` must point at a valid `W_SetObject` whose strategy is
/// `EmptySetStrategy`. Caller holds `w_set_lock`.
unsafe fn switch_empty_for_key(w_set: PyObjectRef, w_key: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_set);
    let key_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_key);
    let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
    if crate::listobject::is_plain_int1(key_obj) {
        switch_empty_to(
            &INTEGER_SET_STRATEGY,
            crate::gc_roots::shadow_stack_get(obj_slot),
        );
    } else if is_exact_bytes_object(key_obj) {
        switch_empty_to(
            &BYTES_SET_STRATEGY,
            crate::gc_roots::shadow_stack_get(obj_slot),
        );
    } else if is_exact_ascii_str(key_obj) {
        switch_empty_to(
            &ASCII_SET_STRATEGY,
            crate::gc_roots::shadow_stack_get(obj_slot),
        );
    } else if IDENTITY_SET_STRATEGY.is_correct_type(key_obj) {
        switch_empty_to(
            &IDENTITY_SET_STRATEGY,
            crate::gc_roots::shadow_stack_get(obj_slot),
        );
    } else {
        switch_empty_to_object_strategy(crate::gc_roots::shadow_stack_get(obj_slot));
    }
}

/// `setobject.py EmptySetStrategy.add` — install `ObjectSetStrategy` and
/// its empty storage, then the caller performs the add.
///
/// Storage is published before the kind, so the word is never
/// `ObjectSetStrategy` over null. `try_gc_alloc_young_nonmoving_no_collect_raw`
/// does not collect; the pin matches `install_empty_strategy`.
///
/// # Safety
/// `obj` must point at a valid `W_SetObject` whose strategy is
/// `EmptySetStrategy`. Caller holds `w_set_lock`.
unsafe fn switch_empty_to_object_strategy(obj: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let set_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let storage = OBJECT_SET_STRATEGY.get_empty_storage();
    let obj = crate::gc_roots::shadow_stack_get(set_slot);
    {
        let set = &mut *(obj as *mut W_SetObject);
        set.sstorage = storage;
        set.strategy = object_set_strategy_ref();
    }
    set_write_barrier(obj);
}

/// Publish `items`'s length when that box is still `dst`'s live storage.
///
/// A re-entrant `clear` has already stored length 0 on the empty strategy;
/// copying the orphan's length back would resurrect it.
///
/// # Safety
/// `dst` must point at a valid `W_SetObject`. `items` must be a live
/// [`SetItemsStorage`] box when it is still `dst`'s storage.
unsafe fn publish_len_if_live_box(dst: PyObjectRef, items: *mut SetItemsStorage) {
    let set = &mut *(dst as *mut W_SetObject);
    if same_live_object_box(set, items) {
        set.set_len_relaxed((*items).len());
        set.hash = -1;
    }
}

/// `setobject.py W_SetObject._discard_from_set`: a removal that leaves
/// `length() == 0` calls `switch_to_empty_strategy`. A removal against a box
/// `clear` already detached does not touch the live set.
///
/// # Safety
/// `obj` must point at a valid `W_SetObject`. `items` must be a live
/// [`SetItemsStorage`] box when it is still `obj`'s storage. Caller holds
/// `w_set_lock`.
unsafe fn publish_discard_if_live_box(obj: PyObjectRef, items: *mut SetItemsStorage) {
    let emptied = {
        let set = &mut *(obj as *mut W_SetObject);
        if !same_live_object_box(set, items) {
            false
        } else {
            let new_len = (*items).len();
            if new_len == 0 {
                true
            } else {
                set.set_len_relaxed(new_len);
                set.hash = -1;
                false
            }
        }
    };
    if emptied {
        switch_to_empty_strategy(obj);
    }
}

/// Remember `items` after a store of a GC reference into that box.
///
/// The box is old (`gc_alloc_storage_box`) and `set_items_storage_custom_trace`
/// forwards `d.entries`. A minor reaches an old box only from the
/// remembered set — `drag_out` does not trace an old root — including a box
/// `clear` has already detached (`d = self.unerase(w_set.sstorage)`,
/// `setobject.py`). An old `DICTENTRYARRAY` that holds a young `ObjectKey`
/// is the `setinteriorfield` case `RDict.barrier_entries` records, the same
/// store `ll_dict_setitem_lookup_done` barriers before the Entry write.
#[inline]
fn set_items_write_barrier(items: *mut SetItemsStorage) {
    if items.is_null() {
        return;
    }
    unsafe { (*items).barrier_entries() };
}

/// Allocate an empty `set`: `objspace.py newset` →
/// `W_SetObject(space, None)` → `set_strategy_and_setdata(space, w_set,
/// None)`, the [`crate::dictmultiobject::newdict_empty`] twin.
///
/// Look-inside, so pyopcode.py BUILD_SET's `space.newset()` traces.
/// `malloc_typed_managed` is the boxing primitive `fuse_boxing_alloc`
/// rewrites to `new_with_vtable` + `setfield_gc`; it does not collect, so
/// the `w_class` word read before it stays valid. Storage is
/// `EmptySetStrategy.get_empty_storage` (`erase(None)`); the
/// `SetItemsStorage` box appears on the first add.
#[inline(never)]
pub fn w_set_new() -> PyObjectRef {
    crate::lltype::malloc_typed_managed(W_SetObject {
        ob_header: PyObject {
            ob_type: &SET_TYPE as *const PyType,
            w_class: get_instantiate(&SET_TYPE),
        },
        sstorage: std::ptr::null_mut(),
        strategy: empty_set_strategy_ref(),
        len: crate::object_array::length_cell(0),
        hash: -1,
        lifeline: PY_NULL,
    }) as PyObjectRef
}

/// Allocate an empty `frozenset`.
///
/// `#[dont_look_inside]`: the body is a nursery allocation
/// (`try_gc_alloc_nursery_raw`), which the residual call models by
/// signature, a plain `PyObjectRef` GCREF.
#[majit_macros::dont_look_inside]
pub fn w_frozenset_new() -> PyObjectRef {
    alloc_set_object(&FROZENSET_TYPE)
}

fn alloc_set_object(set_type: &'static PyType) -> PyObjectRef {
    // Allocate the body on the same nursery bump as `w_tuple_new`
    // (`malloc_fixedsize`). Falls back to `malloc_typed` when no GC hook is
    // installed (unit tests). `EmptySetStrategy.get_empty_storage` is
    // `erase(None)`, so there is no items box to pin. The class is reloaded
    // after the nursery allocation (`get_instantiate` / the body malloc can
    // collect).
    let _roots = crate::gc_roots::push_roots();
    let class_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(get_instantiate(set_type));
    let raw = crate::gc_hook::try_gc_alloc_nursery_raw(W_SET_GC_TYPE_ID, W_SET_OBJECT_SIZE);
    let body = W_SetObject {
        ob_header: PyObject {
            ob_type: set_type as *const PyType,
            w_class: crate::gc_roots::shadow_stack_get(class_slot),
        },
        sstorage: EMPTY_SET_STRATEGY.get_empty_storage(),
        strategy: empty_set_strategy_ref(),
        len: crate::object_array::length_cell(0),
        hash: -1,
        lifeline: PY_NULL,
    };
    if !raw.is_null() {
        unsafe {
            std::ptr::write(raw as *mut W_SetObject, body);
        }
        crate::gc_hook::try_gc_write_barrier_managed(raw);
        raw as PyObjectRef
    } else {
        if crate::gc_hook::gc_alloc_failed_pending() {
            PY_NULL
        } else {
            crate::lltype::malloc_typed(body) as PyObjectRef
        }
    }
}

/// `allocate_instance(W_SetObjectUser, w_class)`: empty set or frozenset,
/// with `map`/`storage` as `MapdictStorageMixin.user_setup` leaves them.
/// `frozen` selects `FROZENSET_USER_TYPE`.
///
/// `#[dont_look_inside]` for the same nursery-allocation reason as
/// [`w_set_new`]. The subclass word is pinned before the body malloc: a
/// user class is movable, and the allocation can collect.
#[majit_macros::dont_look_inside]
pub fn w_set_user_new_empty(w_class: PyObjectRef, frozen: bool) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let class_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_class);
    let user_type: &'static PyType = if frozen {
        &FROZENSET_USER_TYPE
    } else {
        &SET_USER_TYPE
    };
    let raw =
        crate::gc_hook::try_gc_alloc_nursery_raw(W_SET_USER_GC_TYPE_ID, W_SET_USER_OBJECT_SIZE);
    let (map, header_class) = unsafe {
        crate::objectobject::instantiate_user_layout(
            user_type,
            crate::gc_roots::shadow_stack_get(class_slot),
        )
    };
    let body = W_SetObjectUser {
        base: W_SetObject {
            ob_header: PyObject {
                ob_type: user_type as *const PyType,
                w_class: header_class,
            },
            sstorage: EMPTY_SET_STRATEGY.get_empty_storage(),
            strategy: empty_set_strategy_ref(),
            len: crate::object_array::length_cell(0),
            hash: -1,
            lifeline: PY_NULL,
        },
        map,
        storage: std::ptr::null_mut(),
    };
    if !raw.is_null() {
        unsafe {
            std::ptr::write(raw as *mut W_SetObjectUser, body);
        }
        crate::gc_hook::try_gc_write_barrier_managed(raw);
        raw as PyObjectRef
    } else {
        if crate::gc_hook::gc_alloc_failed_pending() {
            PY_NULL
        } else {
            crate::lltype::malloc_typed(body) as PyObjectRef
        }
    }
}

/// Allocate a populated set-like from a slice of elements (deduped).
///
/// A `&[PyObjectRef]` is not a root area, so the caller's words go stale at
/// the first insert: ordinary add may hash an object-strategy element, switch
/// storage, or grow the table.
/// The whole slice is therefore published as one livevar set before the
/// constructor allocates, and both the set and each element are read back
/// out of their slots per insert.
fn set_from_items(new_set: impl FnOnce() -> PyObjectRef, items: &[PyObjectRef]) -> PyObjectRef {
    let roots = crate::gc_roots::push_roots();
    let base = roots.publish(items);
    roots.normalize(base, items.len());
    let set = base + items.len();
    let _ = roots.pin_root(new_set());
    for i in 0..items.len() {
        unsafe { w_set_add(roots.get(set), roots.get(base + i)) };
    }
    roots.get(set)
}

/// Allocate a populated set from a slice of elements (deduped).
pub fn w_set_from_items(items: &[PyObjectRef]) -> PyObjectRef {
    set_from_items(w_set_new, items)
}

/// Allocate a populated frozenset from a slice of elements (deduped).
pub fn w_frozenset_from_items(items: &[PyObjectRef]) -> PyObjectRef {
    set_from_items(w_frozenset_new, items)
}

/// Insert an element. No-op when already present.
///
/// Legacy infallible API: errors from hashing or equality are ignored.
/// Python-exposed checked add paths call [`w_set_add_checked`].
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
pub unsafe fn w_set_add(obj: PyObjectRef, item: PyObjectRef) {
    let _ = w_set_add_checked(obj, item);
}

/// Ordinary checked add: `W_BaseSetObject.add` → `self.strategy.add(self, w_key)`.
///
/// Roots before [`w_set_lock`]: contended acquisition parks at a GC safepoint.
/// The strategy is read only after acquire and reload. Caller-visible hash
/// of the incoming element happens only inside `ObjectSetStrategy.add`.
/// Returns [`SET_ADD_OK`] or a negative [`SetUpdateError`] code.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
pub unsafe fn w_set_add_checked(obj: PyObjectRef, item: PyObjectRef) -> i64 {
    let roots = crate::gc_roots::push_roots();
    let base = roots.base();
    let _ = roots.pin_root(obj);
    let _ = roots.pin_root(item);
    let _set_guard = w_set_lock(roots.get(base));
    let obj = roots.get(base);
    (*(obj as *const W_SetObject))
        .strategy
        .add(obj, roots.get(base + 1))
}

/// Insert an element keyed on a `space.hash_w` digest the caller already
/// holds, propagating an `eq_w` raise from the bucket probe.
///
/// `setobject.py newset` builds the backing `r_dict` with both
/// `space.eq_w` and `space.hash_w`, so one `add` hashes the element once and
/// compares it with `eq_w`, and either callback raising aborts the store.
/// A user `__hash__` is a collection point that can move both `obj` and
/// `item`, so the hash is taken by the caller while they are still rooted and
/// the digest handed down here; `hash` must be the `space.hash_w` result for
/// `item` (see [`object_key_hashed`](crate::dictmultiobject::object_key_hashed)).
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
pub unsafe fn w_set_add_hashed_checked(
    obj: PyObjectRef,
    item: PyObjectRef,
    hash: i64,
) -> Result<(), SetUpdateError> {
    w_set_insert_key_checked(obj, crate::dictmultiobject::object_key_hashed(item), hash)
}

/// Run a set operation with the callback-free guard raised, so
/// `dict_keys_equal` answers from its builtin type ladder and the table's
/// `fnkeyeq` is not invoked while the container is borrowed.
///
/// Returns `None` when a comparison escaped the ladder: `op` withholds its
/// mutation in that case, so the set is untouched and the caller re-runs the
/// operation by scanning entries without holding a table borrow across a
/// callback.
#[inline]
unsafe fn callback_free_set_op<T>(
    op: impl FnOnce() -> T,
) -> Option<Result<T, crate::dictmultiobject::DictKeyError>> {
    crate::dict_eq_hook::begin_callback_free_probe();
    let result = op();
    if crate::dict_eq_hook::end_callback_free_probe() {
        return None;
    }
    if crate::dictmultiobject::take_dict_key_error() {
        return Some(Err(crate::dictmultiobject::DictKeyError));
    }
    Some(Ok(result))
}

/// Find `key` by following the hash-index probe sequence of a *captured*
/// storage box, matching `rordereddict.py ll_dict_lookup`.  `items` is the box
/// the caller snapshotted at operation entry and pinned, mirroring
/// `AbstractUnwrappedSetStrategy.add`'s `d = self.unerase(w_set.sstorage)`: the
/// whole probe runs against that box, so if a probing `__eq__` swaps the set's
/// live storage (`AbstractUnwrappedSetStrategy.clear` →
/// `switch_to_empty_strategy`) the probe completes against the now-orphaned
/// snapshot. The live word is `EmptySetStrategy.get_empty_storage`
/// (`erase(None)`), not a new table.
///
/// Each valid candidate slot is first checked for pointer identity
/// (`checkingkey == key`) before comparing `slot_hash` against `hash`, matching
/// `ll_dict_lookup`.  The storage box has a stable address
/// (`gc_alloc_storage_box` → `try_gc_alloc_stable_raw`), so `items` never
/// moves; the caller's pin only keeps an orphaned box alive across the
/// callbacks.  The table borrow ends before equality can call user code; a
/// callback that grows, reindexes, or replaces the candidate restarts the probe
/// (`ll_dict_lookup` paranoia, `rordereddict.py`).  The generation counter is
/// bumped by every compaction, reindex, clear, and reallocating growth.
unsafe fn scan_set_key_reentrant(
    items: *mut SetItemsStorage,
    mut key: crate::dictmultiobject::ObjectKey,
    hash: i64,
    store_flag: i64,
) -> Result<(Option<usize>, crate::dictmultiobject::ObjectKey), crate::dictmultiobject::DictKeyError>
{
    let hash_u64 = hash as u64;
    'restart: loop {
        let mut n = (*items).index_len();
        if n == 0 {
            if store_flag != crate::rordereddict::FLAG_STORE {
                return Ok((None, key));
            }
            let _roots = crate::gc_roots::push_roots();
            let key_slot = crate::gc_roots::pin_roots(&[key.0]);
            let created = crate::rordereddict::ll_dict_create_initial_index(&mut *items);
            key.0 = crate::gc_roots::shadow_stack_get(key_slot);
            if !created {
                return Ok((None, key));
            }
            n = (*items).index_len();
            if n == 0 {
                return Ok((None, key));
            }
        }
        let generation = (*items).generation();
        let mask = n - 1;
        let mut i = (hash_u64 as usize) & mask;
        let mut perturb = hash_u64;
        let mut deletedslot: isize = -1;
        loop {
            let index = (*items).index_at(i);
            if index == crate::rordereddict::FREE {
                if store_flag == crate::rordereddict::FLAG_STORE {
                    if deletedslot == -1 {
                        deletedslot = i as isize;
                    }
                    let claim = (*items).entry_slots() as u32 + crate::rordereddict::VALID_OFFSET;
                    (*items).set_index_at(deletedslot as usize, claim);
                }
                return Ok((None, key));
            }
            if index >= crate::rordereddict::VALID_OFFSET {
                let slot = (index - crate::rordereddict::VALID_OFFSET) as usize;
                if let Some((stored, _)) = (*items).get_slot(slot) {
                    let stored_obj = stored.0;
                    // `ll_dict_lookup`: `if direct_compare and checkingkey == key`
                    // runs before testing `entries.entry_hash(d, slot) == hash`.
                    if stored_obj == key.0 {
                        return Ok((Some(slot), key));
                    }
                    if (*items).slot_hash(slot) == Some(hash_u64) {
                        // `ll_keyeq_custom` copies `fnkeyeq` before the invoke.
                        let _roots = crate::gc_roots::push_roots();
                        let base = crate::gc_roots::pin_roots(&[stored_obj, key.0]);
                        let stored_obj = crate::gc_roots::shadow_stack_get(base);
                        key.0 = crate::gc_roots::shadow_stack_get(base + 1);

                        let equal = (*items)
                            .ll_keyeq_custom(crate::dictmultiobject::ObjectKey(stored_obj), key);
                        let stored_obj = crate::gc_roots::shadow_stack_get(base);
                        key.0 = crate::gc_roots::shadow_stack_get(base + 1);
                        if crate::dictmultiobject::take_dict_key_error() {
                            return Err(crate::dictmultiobject::DictKeyError);
                        }
                        // Validate the paranoia condition before acting on the result:
                        // `ll_dict_lookup` restarts even when the comparison answered
                        // `true`, because a callback that reallocated the buffer or moved
                        // the candidate leaves the matched index stale (`rordereddict.py`).
                        let disturbed = (*items).generation() != generation
                            // `entries.valid(index) && entries[index].key == checkingkey`.
                            || !(*items)
                                .get_slot(slot)
                                .is_some_and(|(stored, _)| stored.0 == stored_obj);
                        if disturbed {
                            continue 'restart;
                        }
                        if equal {
                            return Ok((Some(slot), key));
                        }
                    }
                }
            } else if deletedslot == -1 {
                deletedslot = i as isize;
            }
            i = SetItemsStorage::probe_next(i, perturb, mask);
            perturb >>= crate::rordereddict::PERTURB_SHIFT;
        }
    }
}

/// Snapshot the set's storage box and pin it for a reentrant probe, mirroring
/// PyPy's capture-before-probe (`d = self.unerase(w_set.sstorage)`).  The pin
/// keeps the box alive even if a probing `__eq__` swaps the set's live storage
/// (`w_set_clear`); the returned pointer is the live word `pin_root` holds
/// after a collection, and is used for the whole operation.
#[inline]
unsafe fn capture_set_items(obj: PyObjectRef) -> *mut SetItemsStorage {
    let items = object_set_storage_ptr(&*(obj as *const W_SetObject));
    crate::gc_roots::pin_root(items as PyObjectRef) as *mut SetItemsStorage
}

/// Store a key that carries its own digest, propagating an `eq_w` raise from
/// the bucket probe.
///
/// `setobject.py _intersect_unwrapped` places a key it took from another
/// set with `setitem_with_hash(result, key, keyhash, None)`, i.e. under the
/// digest the key already carries rather than one taken afresh.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`, and `hash` must be the
/// `space.hash_w` digest of `key.0`.
pub unsafe fn w_set_insert_key_checked(
    mut obj: PyObjectRef,
    key: crate::dictmultiobject::ObjectKey,
    hash: i64,
) -> Result<(), SetUpdateError> {
    let mut key_obj = key.0;
    crate::with_objlock!(w_set_lock_acquire; obj, key_obj => set_insert_key_with_hash_unlocked(
        obj,
        crate::dictmultiobject::ObjectKey(key_obj),
        hash,
    ))
}

/// Storage insert for a caller that already owns the digest. Caller holds
/// the set lock.
unsafe fn set_insert_key_with_hash_unlocked(
    obj: PyObjectRef,
    key: crate::dictmultiobject::ObjectKey,
    hash: i64,
) -> Result<(), SetUpdateError> {
    let roots = crate::gc_roots::push_roots();
    let base = roots.base();
    let _ = roots.pin_root(obj);
    let _ = roots.pin_root(key.0);
    let obj = roots.get(base);
    let kind = (*(obj as *const W_SetObject)).strategy.kind;
    match kind {
        SetStrategyKind::Empty => {
            switch_empty_for_key(roots.get(base), roots.get(base + 1));
            set_insert_key_with_hash_unlocked(
                roots.get(base),
                crate::dictmultiobject::ObjectKey(roots.get(base + 1)),
                hash,
            )
        }
        SetStrategyKind::Object => w_set_insert_key_reentrant(
            roots.get(base),
            crate::dictmultiobject::ObjectKey(roots.get(base + 1)),
            hash,
        ),
        _ => on_unwrapped!(kind, strategy => unwrapped_add_hashed(
            strategy,
            roots.get(base),
            crate::dictmultiobject::ObjectKey(roots.get(base + 1)),
            hash,
        )),
    }
}

/// Explicit `Result` shell the trace field-reads. `__discriminant` is an
/// `i64` at byte 0 (`0` = `Ok`, `1` = `Err`) and `__pos_0` is one word at
/// byte 8.
///
/// `Ok(false)` stores a zero payload. `Ok(true)` stores 1.
/// `Err(DictKeyError)` stores the address of one static unit.
#[majit_macros::jit_immutable_fields("discriminant", "payload")]
#[repr(C)]
struct StrategyResultShell {
    discriminant: i64,
    payload: i64,
}

/// Same two words as [`StrategyResultShell`], with the payload spelled as a
/// pointer so the unit's address can live in a static.
#[repr(C)]
struct DictKeyResultShell {
    discriminant: i64,
    payload: &'static crate::dictmultiobject::DictKeyError,
}

const _: () = {
    assert!(std::mem::size_of::<StrategyResultShell>() == 16);
    assert!(std::mem::offset_of!(StrategyResultShell, discriminant) == 0);
    assert!(std::mem::offset_of!(StrategyResultShell, payload) == 8);
    assert!(std::mem::size_of::<DictKeyResultShell>() == 16);
    assert!(std::mem::offset_of!(DictKeyResultShell, discriminant) == 0);
    assert!(std::mem::offset_of!(DictKeyResultShell, payload) == 8);
};

static STRATEGY_RESULT_OK_ZERO: StrategyResultShell = StrategyResultShell {
    discriminant: 0,
    payload: 0,
};
static STRATEGY_RESULT_OK_TRUE: StrategyResultShell = StrategyResultShell {
    discriminant: 0,
    payload: 1,
};
static DICT_KEY_ERROR_UNIT: crate::dictmultiobject::DictKeyError =
    crate::dictmultiobject::DictKeyError;
static STRATEGY_RESULT_ERR_DICT_KEY: DictKeyResultShell = DictKeyResultShell {
    discriminant: 1,
    payload: &DICT_KEY_ERROR_UNIT,
};

fn strategy_result_ptr<T>(shell: &'static T) -> crate::gc_hook::GCREF {
    std::ptr::from_ref(shell) as crate::gc_hook::GCREF
}

fn set_strategy_bool_shell(
    result: Result<bool, crate::dictmultiobject::DictKeyError>,
) -> crate::gc_hook::GCREF {
    match result {
        Ok(true) => strategy_result_ptr(&STRATEGY_RESULT_OK_TRUE),
        Ok(false) => strategy_result_ptr(&STRATEGY_RESULT_OK_ZERO),
        Err(_) => strategy_result_ptr(&STRATEGY_RESULT_ERR_DICT_KEY),
    }
}

/// Residual word ABI for `SetStrategy::remove`. The traced call passes
/// `(w_set, ObjectKey, hash)` (one-pointer `ObjectKey`,
/// `rordereddict.py get_ll_dict` DICTKEY = OBJECTPTR; digest = third residual
/// word).
#[majit_macros::dont_look_inside]
pub extern "C" fn set_strategy_remove_key_ptr(
    w_set: PyObjectRef,
    key: crate::dictmultiobject::ObjectKey,
    hash: i64,
) -> crate::gc_hook::GCREF {
    let result = unsafe {
        (*(w_set as *const W_SetObject))
            .strategy
            .remove(w_set, key, hash)
    };
    set_strategy_bool_shell(result)
}

/// Residual word ABI for `SetStrategy::has_key`. The traced call passes
/// `(w_set, ObjectKey, hash)` (one-pointer `ObjectKey`,
/// `rordereddict.py get_ll_dict` DICTKEY = OBJECTPTR; digest = third residual
/// word).
#[majit_macros::dont_look_inside]
pub extern "C" fn set_strategy_has_key_ptr(
    w_set: PyObjectRef,
    key: crate::dictmultiobject::ObjectKey,
    hash: i64,
) -> crate::gc_hook::GCREF {
    let result = unsafe {
        (*(w_set as *const W_SetObject))
            .strategy
            .has_key(w_set, key, hash)
    };
    set_strategy_bool_shell(result)
}

/// Membership test for a key that carries its own digest, propagating an
/// `eq_w` raise from the bucket probe.
///
/// `setobject.py _intersect_unwrapped` probes the other side with
/// `contains_with_hash(d_other, key, keyhash)`, reusing the digest the key was
/// stored under instead of hashing it again.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`, and `hash` must be the
/// `space.hash_w` digest of `key.0`.
pub unsafe fn w_set_contains_key_checked(
    mut obj: PyObjectRef,
    key: crate::dictmultiobject::ObjectKey,
    hash: i64,
) -> Result<bool, crate::dictmultiobject::DictKeyError> {
    let mut key_obj = key.0;
    // `W_BaseSetObject.has_key` → `self.strategy.has_key(self, w_key)`.
    crate::with_objlock!(w_set_lock_acquire; obj, key_obj => (*(obj as *const W_SetObject))
        .strategy
        .has_key(obj, crate::dictmultiobject::ObjectKey(key_obj), hash))
}

/// Remove a key that carries its own digest, propagating an `eq_w` raise from
/// the bucket probe. Returns true when an element was removed.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`, and `hash` must be the
/// `space.hash_w` digest of `key.0`.
pub unsafe fn w_set_discard_key_checked(
    mut obj: PyObjectRef,
    key: crate::dictmultiobject::ObjectKey,
    hash: i64,
) -> Result<bool, crate::dictmultiobject::DictKeyError> {
    let mut key_obj = key.0;
    // `W_BaseSetObject.remove` → `self.strategy.remove(self, w_item)`,
    // then `_discard_from_set` switches when the set is empty.
    crate::with_objlock!(w_set_lock_acquire; obj, key_obj => (*(obj as *const W_SetObject))
        .strategy
        .remove(obj, crate::dictmultiobject::ObjectKey(key_obj), hash))
}

/// Membership test.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
pub unsafe fn w_set_contains(obj: PyObjectRef, item: PyObjectRef) -> bool {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::pin_roots(&[obj, item]);
    let item_slot = obj_slot + 1;
    let (key, hash) = hash_set_item(
        crate::gc_roots::shadow_stack_get(obj_slot),
        crate::gc_roots::shadow_stack_get(item_slot),
    );
    w_set_contains_key_checked(crate::gc_roots::shadow_stack_get(obj_slot), key, hash)
        .unwrap_or(false)
}

/// Fallible variant of [`w_set_contains`].
///
/// `setobject.py EmptySetStrategy.has_key` — the element is hashed
/// even when the set is empty, so an unhashable element raises rather than
/// reading as absent.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
pub unsafe fn w_set_contains_checked(
    obj: PyObjectRef,
    item: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError> {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::pin_roots(&[obj, item]);
    let item_slot = obj_slot + 1;
    let (key, hash) = hash_set_item_checked(
        crate::gc_roots::shadow_stack_get(obj_slot),
        crate::gc_roots::shadow_stack_get(item_slot),
    )?;
    w_set_contains_key_checked(crate::gc_roots::shadow_stack_get(obj_slot), key, hash)
}

/// Remove an element if present. Returns true when removed.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
pub unsafe fn w_set_discard(obj: PyObjectRef, item: PyObjectRef) -> bool {
    // Hashing the element can run `__hash__` and collect: the set and the
    // element are livevars across it, as in `w_set_contains`.
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::pin_roots(&[obj, item]);
    let item_slot = obj_slot + 1;
    let (key, hash) = hash_set_item(
        crate::gc_roots::shadow_stack_get(obj_slot),
        crate::gc_roots::shadow_stack_get(item_slot),
    );
    w_set_discard_key_checked(crate::gc_roots::shadow_stack_get(obj_slot), key, hash)
        .unwrap_or(false)
}

/// Fallible variant of [`w_set_discard`].
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
pub unsafe fn w_set_discard_checked(
    obj: PyObjectRef,
    item: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError> {
    // Same livevar set as [`w_set_discard`].
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::pin_roots(&[obj, item]);
    let item_slot = obj_slot + 1;
    let (key, hash) = hash_set_item_checked(
        crate::gc_roots::shadow_stack_get(obj_slot),
        crate::gc_roots::shadow_stack_get(item_slot),
    )?;
    w_set_discard_key_checked(crate::gc_roots::shadow_stack_get(obj_slot), key, hash)
}

/// Remove every element.
///
/// `setobject.py W_BaseSetObject.clear` → `AbstractUnwrappedSetStrategy.clear`
/// → `switch_to_empty_strategy`. `EmptySetStrategy.clear` is a no-op.
/// `get_empty_storage` is `erase(None)`, so the live word becomes null rather
/// than an emptied box. A probe that captured the old box
/// (`scan_set_key_reentrant`) keeps running against that orphan: a later
/// insert lands in the dropped box and is lost, and a membership test
/// completes against the snapshot.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
pub unsafe fn w_set_clear(obj: PyObjectRef) {
    let roots = crate::gc_roots::push_roots();
    let base = roots.base();
    let _ = roots.pin_root(obj);
    let _set_guard = w_set_lock(roots.get(base));
    let obj = roots.get(base);
    // `W_BaseSetObject.clear` → `self.strategy.clear(self)`.
    (*(obj as *const W_SetObject)).strategy.clear(obj)
}

/// Remove and return an arbitrary stored element without hashing it again.
///
/// `setobject.py ObjectSetStrategy.popitem` delegates to the backing
/// dictionary's `popitem`; the key already occupies a bucket, so no user
/// `__hash__` or `__eq__` callback occurs while it leaves the set.
///
/// # Safety
/// `obj` must point to a valid mutable `W_SetObject`.
pub unsafe fn w_set_popitem(mut obj: PyObjectRef) -> Option<PyObjectRef> {
    // `W_BaseSetObject.popitem` → `self.strategy.popitem(self)`.
    crate::with_objlock!(w_set_lock_acquire; obj => (*(obj as *const W_SetObject)).strategy.popitem(obj))
}

/// Take over a copy of another set's storage, keeping the digest each element
/// was stored under.
///
/// `EmptySetStrategy.update` assigns a fresh storage table to the GC pointer
/// field (`w_set.sstorage = w_other.get_storage_copy()`), while
/// `ObjectSetStrategy.get_storage_copy` creates that table with
/// `self.erase(d.copy())`. The underlying table is the GC-managed
/// `rordereddict.py` `GcStruct("dicttable")`. Do the same field reassignment here,
/// rather than overwriting the old table's pointee. Copying the buckets is
/// what makes the operand's elements reach the new set without handing them
/// to a user `__hash__` (or `__eq__`) a second time.
///
/// `RDict::clone_rooted` allocates a young `DICTENTRYARRAY` (`_ll_malloc_entries` /
/// `alloc_entries`), which is a collection point. `src` and `dst` are
/// nursery-born set objects, so they live on the shadow stack across that
/// malloc and `get_storage_copy` writes through the reloaded `dst`.
///
/// `#[dont_look_inside]` (`@jit.dont_look_inside`, `rlib/jit.py`), the
/// `w_set_new` twin: cloning `src`'s `SetItemsStorage` (`RDict<ObjectKey,
/// ()>`) and boxing it into `d.sstorage` is a foreign `RDict::clone_rooted` +
/// storage-box write. Tracing into it carries that host container op into the
/// caller and unifies the `sstorage` field as `Instance(RDict)`; residualising
/// the whole assignment keeps the box off the trace, modelling it as a void
/// effect on two GCREFs.
///
/// # Safety
/// `dst` and `src` must point to valid `W_SetObject`s.
#[majit_macros::dont_look_inside]
pub unsafe fn w_set_copy_storage_from(dst: PyObjectRef, src: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let dst_slot = crate::gc_roots::pin_roots(&[dst, src]);
    let src_slot = dst_slot + 1;
    let (_first_guard, _second_guard) = w_set_lock_pair(
        crate::gc_roots::shadow_stack_get(dst_slot),
        crate::gc_roots::shadow_stack_get(src_slot),
    );
    // `w_other.get_storage_copy()` installed by `copy_real` /
    // `EmptySetStrategy.update`.
    let src = crate::gc_roots::shadow_stack_get(src_slot);
    let src_strategy = (*(src as *const W_SetObject)).strategy;
    let Ok((storage, len)) = src_strategy.get_storage_copy(src) else {
        return;
    };
    let dst = crate::gc_roots::shadow_stack_get(dst_slot);
    install_set_storage(dst, storage, src_strategy, len);
}

/// `W_BaseSetObject.copy_real` — clone `w_set`'s storage before allocating the
/// destination set (`setobject.py AbstractUnwrappedSetStrategy.copy_real` /
/// `EmptySetStrategy.copy_real`).
///
/// # Safety
/// `w_set` must point to a valid `W_SetObject`.
pub unsafe fn w_set_copy_real(w_set: PyObjectRef) -> Result<PyObjectRef, SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let set_slot = crate::gc_roots::pin_roots(&[w_set]);
    let _guard = w_set_lock(crate::gc_roots::shadow_stack_get(set_slot));
    let w_set = crate::gc_roots::shadow_stack_get(set_slot);
    copy_set_with_base_type(w_set, w_set)
}

/// Remove `key_slot` with digest `hash` from the caller-pinned
/// `ObjectSetStrategy` table box at `items_slot` without switching to
/// `EmptySetStrategy` (`delitem_with_hash`). Updates `set_slot`'s published
/// length only when `items_slot` is still `set_slot`'s live storage box.
unsafe fn object_storage_remove_key(
    set_slot: usize,
    items_slot: usize,
    key_slot: usize,
    hash: i64,
) -> Result<(), SetUpdateError> {
    let items = crate::gc_roots::shadow_stack_get(items_slot) as *mut SetItemsStorage;
    let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
    if let Some(result) = callback_free_set_op(|| {
        let index = (*items).index_of_with_hash(hash as u64, &key);
        if crate::dict_eq_hook::callback_free_probe_broken() {
            return false;
        }
        if let Some(index) = index {
            set_remove_slot(items, index);
            true
        } else {
            false
        }
    }) {
        if result.map_err(SetUpdateError::Key)? {
            let set_obj = crate::gc_roots::shadow_stack_get(set_slot);
            let items = crate::gc_roots::shadow_stack_get(items_slot) as *mut SetItemsStorage;
            if same_live_object_box(&*(set_obj as *const W_SetObject), items) {
                let set = &mut *(set_obj as *mut W_SetObject);
                set.set_len_relaxed((*items).len());
                set.hash = -1;
            }
        }
        return Ok(());
    }
    let items = crate::gc_roots::shadow_stack_get(items_slot) as *mut SetItemsStorage;
    let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
    let (found, _) = scan_set_key_reentrant(items, key, hash, crate::rordereddict::FLAG_LOOKUP)
        .map_err(SetUpdateError::Key)?;
    if let Some(index) = found {
        let items = crate::gc_roots::shadow_stack_get(items_slot) as *mut SetItemsStorage;
        set_remove_slot(items, index);
        let set_obj = crate::gc_roots::shadow_stack_get(set_slot);
        if same_live_object_box(&*(set_obj as *const W_SetObject), items) {
            let set = &mut *(set_obj as *mut W_SetObject);
            set.set_len_relaxed((*items).len());
            set.hash = -1;
        }
    }
    Ok(())
}

/// `AbstractUnwrappedSetStrategy.remove` (`w_set.remove(w_item)` without
/// `W_SetObject._discard_from_set`'s switch-to-empty).
unsafe fn w_set_remove_w_no_empty(
    set_slot: usize,
    item_slot: usize,
    has_stored_hash: bool,
    stored_hash: i64,
) -> Result<(), SetUpdateError> {
    let set = crate::gc_roots::shadow_stack_get(set_slot);
    let item = crate::gc_roots::shadow_stack_get(item_slot);
    let kind = (*(set as *const W_SetObject)).strategy.kind;
    if kind == SetStrategyKind::Empty {
        // `EmptySetStrategy.remove` returns False without hashing `w_item`.
        return Ok(());
    }
    if matches!(
        kind,
        SetStrategyKind::Int
            | SetStrategyKind::Bytes
            | SetStrategyKind::Ascii
            | SetStrategyKind::Identity
    ) {
        let removed_in_place = on_unwrapped!(kind, strategy => {
            if strategy.is_correct_type(item) {
                unwrapped_delete(strategy, set, item, false);
                true
            } else {
                false
            }
        });
        if removed_in_place {
            return Ok(());
        }
        switch_to_object_strategy(set).map_err(SetUpdateError::Key)?;
    }
    let set = crate::gc_roots::shadow_stack_get(set_slot);
    if (*(set as *const W_SetObject)).strategy.kind == SetStrategyKind::Empty {
        return Ok(());
    }
    // Capture `d` before `rordereddict.py ll_dict_delitem` hashes `w_item`.
    let items_box = object_set_storage_ptr(&*(set as *const W_SetObject)) as PyObjectRef;
    let _items_roots = crate::gc_roots::push_roots();
    let items_slot = crate::gc_roots::pin_roots(&[items_box]);
    let hash = if has_stored_hash {
        stored_hash
    } else {
        let items = crate::gc_roots::shadow_stack_get(items_slot) as *const SetItemsStorage;
        let item = crate::gc_roots::shadow_stack_get(item_slot);
        crate::dictmultiobject::object_key_for_checked(items, item)
            .map_err(SetUpdateError::Hash)?
            .1
    };
    object_storage_remove_key(set_slot, items_slot, item_slot, hash)
}

unsafe fn difference_update_wrapped_other_unwrapped<S>(
    other_strategy: &S,
    set_slot: usize,
    d_other_slot: usize,
) -> Result<(), SetUpdateError>
where
    S: AbstractUnwrappedSetStrategy,
    (S::Key, ()): crate::rordereddict::GcEntriesType,
{
    let mut from = 0;
    loop {
        let d_other = unsafe {
            &*(crate::gc_roots::shadow_stack_get(d_other_slot)
                as *const crate::rordereddict::RDict<S::Key, (), S::Hasher>)
        };
        let Some(slot) = d_other.next_valid_slot(from) else {
            break;
        };
        let Some(&key) = d_other.slot_key(slot) else {
            break;
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key = other_strategy.pin_key(key);
        let wrapped = unsafe { other_strategy.wrap(key) };
        if wrapped.is_null() && crate::gc_hook::gc_alloc_failed_pending() {
            return Err(SetUpdateError::Memory);
        }
        let item_slot = crate::gc_roots::pin_roots(&[wrapped]);
        w_set_remove_w_no_empty(set_slot, item_slot, false, 0)?;
        from = slot + 1;
    }
    Ok(())
}

/// `AbstractUnwrappedSetStrategy._difference_update_wrapped`: capture
/// `w_other`'s live strategy and backing storage once (`w_other.iter()`) and
/// remove each yielded element from `w_set` via `w_set.remove(w_item)`.
unsafe fn difference_update_wrapped(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(), SetUpdateError> {
    let other_set = &*(w_other as *const W_SetObject);
    let other_kind = other_set.strategy.kind;
    let d_other_box = other_set.sstorage as PyObjectRef;
    if other_kind == SetStrategyKind::Empty || d_other_box.is_null() {
        return Ok(());
    }
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other, d_other_box]);
    let set_slot = base;
    let d_other_slot = base + 2;
    match other_kind {
        SetStrategyKind::Empty => Ok(()),
        SetStrategyKind::Object => {
            // [3.15-spec] Reuse the stored hash digest from `d_other` when
            // removing from an `ObjectSetStrategy` receiver: CPython 3.15
            // (`Objects/setobject.c` `set_difference_update_internal`,
            // `test_do_not_rehash_dict_keys`,
            // `set_reuses_the_hashes_a_dict_stores.py`) avoids re-hashing
            // keys from a set/dict operand (`hash_calls == 0` on
            // `big int_set -= small obj_set`), whereas PyPy's
            // `AbstractUnwrappedSetStrategy._difference_update_wrapped`
            // (no `@jit.*` hint on the method) re-hashes via
            // `w_set.remove(w_item)`.
            let mut from = 0;
            loop {
                let d_other =
                    crate::gc_roots::shadow_stack_get(d_other_slot) as *mut SetItemsStorage;
                let Some(slot) = (*d_other).next_valid_slot(from) else {
                    break;
                };
                let Some(&key) = (*d_other).slot_key(slot) else {
                    break;
                };
                let Some(stored_hash) = (*d_other).slot_hash(slot) else {
                    break;
                };
                let _item_roots = crate::gc_roots::push_roots();
                let item_slot = crate::gc_roots::pin_roots(&[key.0]);
                w_set_remove_w_no_empty(set_slot, item_slot, true, stored_hash as i64)?;
                from = slot + 1;
            }
            Ok(())
        }
        _ => on_unwrapped!(other_kind, other_strategy => {
            difference_update_wrapped_other_unwrapped(other_strategy, set_slot, d_other_slot)
        }),
    }
}

/// `AbstractUnwrappedSetStrategy._difference_update_unwrapped` on
/// `ObjectSetStrategy`: capture both tables once and delete `d_other`'s keys
/// using their stored digests (`delitem_with_hash`).
unsafe fn object_difference_update_unwrapped(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(), SetUpdateError> {
    let d_this_box = object_set_storage_ptr(&*(w_set as *const W_SetObject)) as PyObjectRef;
    let d_other_box = object_set_storage_ptr(&*(w_other as *const W_SetObject)) as PyObjectRef;
    if same_erased_storage(w_set, w_other) {
        return clear_own_storage(w_set, d_this_box as *mut SetItemsStorage);
    }
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other, d_this_box, d_other_box]);
    let set_slot = base;
    let d_this_slot = base + 2;
    let d_other_slot = base + 3;
    let mut from = 0;
    loop {
        let d_other = crate::gc_roots::shadow_stack_get(d_other_slot) as *mut SetItemsStorage;
        let Some(slot) = (*d_other).next_valid_slot(from) else {
            break;
        };
        let Some(&key) = (*d_other).slot_key(slot) else {
            break;
        };
        let Some(stored_hash) = (*d_other).slot_hash(slot) else {
            break;
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key_slot = crate::gc_roots::pin_roots(&[key.0]);
        object_storage_remove_key(set_slot, d_this_slot, key_slot, stored_hash as i64)?;
        from = slot + 1;
    }
    Ok(())
}

/// `ObjectSetStrategy.update` when the other side is also an object set:
/// `d_obj.update(d_other)` on the two captured tables (`ll_dict_update`).
///
/// Both boxes are captured once. A callback that clears either set swaps its
/// live storage; the merge keeps reading the captured source and inserting
/// into the captured destination. Keys stay in the table so
/// `set_items_storage_custom_trace` can move them; a `Vec` lifted out would
/// not be walked.
///
/// # Safety
/// `dst` is on [`OBJECT_SET_STRATEGY`]. Caller holds `w_set_lock_pair`.
/// `dst_slot` is pinned. `src` is rooted for the capture.
unsafe fn object_set_merge_captured(
    dst_slot: usize,
    src: PyObjectRef,
) -> Result<(), SetUpdateError> {
    let dst = crate::gc_roots::shadow_stack_get(dst_slot);
    let dst_items = capture_set_items(dst);
    let src_items = capture_set_items(src);
    crate::rordereddict::ll_prepare_dict_update(&mut *dst_items, (*src_items).len());
    if crate::gc_hook::gc_alloc_failed_pending() {
        return Err(SetUpdateError::Memory);
    }
    let mut i = 0;
    while let Some((slot, &key, _)) = (*src_items).next_entry(i) {
        let hash = (*src_items).slot_hash(slot).unwrap_or(0) as i64;
        w_set_insert_key_into(
            crate::gc_roots::shadow_stack_get(dst_slot),
            dst_items,
            key,
            hash,
        )?;
        i = slot + 1;
    }
    Ok(())
}

/// `W_BaseSetObject.difference` → `self.strategy.difference(self, w_other)`.
///
/// # Safety
/// `w_set` and `w_other` must point to valid `W_SetObject`s.
pub unsafe fn w_set_difference(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<PyObjectRef, SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let (_first_guard, _second_guard) = w_set_lock_pair(
        crate::gc_roots::shadow_stack_get(base),
        crate::gc_roots::shadow_stack_get(base + 1),
    );
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let w_other = crate::gc_roots::shadow_stack_get(base + 1);
    (*(w_set as *const W_SetObject))
        .strategy
        .difference(w_set, w_other)
}

/// # Safety
/// `dst` and `src` must point to valid `W_SetObject`s.
pub unsafe fn w_set_difference_update_from_set(
    dst: PyObjectRef,
    src: PyObjectRef,
) -> Result<(), SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let dst_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dst);
    let src_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(src);
    let (_first_guard, _second_guard) = w_set_lock_pair(
        crate::gc_roots::shadow_stack_get(dst_slot),
        crate::gc_roots::shadow_stack_get(src_slot),
    );
    let dst = crate::gc_roots::shadow_stack_get(dst_slot);
    let src = crate::gc_roots::shadow_stack_get(src_slot);
    // `W_BaseSetObject.difference_update` → `self.strategy.difference_update`.
    (*(dst as *const W_SetObject))
        .strategy
        .difference_update(dst, src)
}

/// `W_BaseSetObject.equals` → `self.strategy.equals(self, w_other)`.
///
/// # Safety
/// `w_set` and `w_other` must point to valid `W_SetObject`s.
pub unsafe fn w_set_equals(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let (_first_guard, _second_guard) = w_set_lock_pair(
        crate::gc_roots::shadow_stack_get(base),
        crate::gc_roots::shadow_stack_get(base + 1),
    );
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let w_other = crate::gc_roots::shadow_stack_get(base + 1);
    (*(w_set as *const W_SetObject))
        .strategy
        .equals(w_set, w_other)
}

/// `W_BaseSetObject.issubset` → `self.strategy.issubset(self, w_other)`.
///
/// # Safety
/// `w_set` and `w_other` must point to valid `W_SetObject`s.
pub unsafe fn w_set_issubset(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let (_first_guard, _second_guard) = w_set_lock_pair(
        crate::gc_roots::shadow_stack_get(base),
        crate::gc_roots::shadow_stack_get(base + 1),
    );
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let w_other = crate::gc_roots::shadow_stack_get(base + 1);
    (*(w_set as *const W_SetObject))
        .strategy
        .issubset(w_set, w_other)
}

/// `W_BaseSetObject.isdisjoint` → `self.strategy.isdisjoint(self, w_other)`.
///
/// # Safety
/// `w_set` and `w_other` must point to valid `W_SetObject`s.
pub unsafe fn w_set_isdisjoint(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let (_first_guard, _second_guard) = w_set_lock_pair(
        crate::gc_roots::shadow_stack_get(base),
        crate::gc_roots::shadow_stack_get(base + 1),
    );
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let w_other = crate::gc_roots::shadow_stack_get(base + 1);
    (*(w_set as *const W_SetObject))
        .strategy
        .isdisjoint(w_set, w_other)
}

/// `W_BaseSetObject.intersect` → `self.strategy.intersect(self, w_other)`.
///
/// # Safety
/// `w_set` and `w_other` must point to valid `W_SetObject`s.
pub unsafe fn w_set_intersect(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<PyObjectRef, SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let (_first_guard, _second_guard) = w_set_lock_pair(
        crate::gc_roots::shadow_stack_get(base),
        crate::gc_roots::shadow_stack_get(base + 1),
    );
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let w_other = crate::gc_roots::shadow_stack_get(base + 1);
    (*(w_set as *const W_SetObject))
        .strategy
        .intersect(w_set, w_other)
}

/// `W_BaseSetObject.intersect_update` → `self.strategy.intersect_update(self, w_other)`.
///
/// # Safety
/// `w_set` and `w_other` must point to valid `W_SetObject`s.
pub unsafe fn w_set_intersect_update(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(), SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let (_first_guard, _second_guard) = w_set_lock_pair(
        crate::gc_roots::shadow_stack_get(base),
        crate::gc_roots::shadow_stack_get(base + 1),
    );
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let w_other = crate::gc_roots::shadow_stack_get(base + 1);
    (*(w_set as *const W_SetObject))
        .strategy
        .intersect_update(w_set, w_other)
}

/// `W_BaseSetObject.symmetric_difference` → `self.strategy.symmetric_difference(self, w_other)`.
///
/// # Safety
/// `w_set` and `w_other` must point to valid `W_SetObject`s.
pub unsafe fn w_set_symmetric_difference(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<PyObjectRef, SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let (_first_guard, _second_guard) = w_set_lock_pair(
        crate::gc_roots::shadow_stack_get(base),
        crate::gc_roots::shadow_stack_get(base + 1),
    );
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let w_other = crate::gc_roots::shadow_stack_get(base + 1);
    (*(w_set as *const W_SetObject))
        .strategy
        .symmetric_difference(w_set, w_other)
}

/// `W_BaseSetObject.symmetric_difference_update` → `self.strategy.symmetric_difference_update(self, w_other)`.
///
/// # Safety
/// `w_set` and `w_other` must point to valid `W_SetObject`s.
pub unsafe fn w_set_symmetric_difference_update(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(), SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let (_first_guard, _second_guard) = w_set_lock_pair(
        crate::gc_roots::shadow_stack_get(base),
        crate::gc_roots::shadow_stack_get(base + 1),
    );
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let w_other = crate::gc_roots::shadow_stack_get(base + 1);
    (*(w_set as *const W_SetObject))
        .strategy
        .symmetric_difference_update(w_set, w_other)
}

/// Merge a set operand's storage in, keeping the digests it holds.
///
/// `setobject.py ObjectSetStrategy.update` takes `d_obj.update(
/// d_other)` when the operand shares this strategy — labelled "optimization
/// only" upstream, but it is also what keeps a set operand's elements from
/// being handed to a user `__hash__` a second time. Elements equal across the
/// two sides still meet in a bucket, so `eq_w` runs and can raise.
///
/// # Safety
/// `dst` and `src` must point to valid `W_SetObject`s.
pub unsafe fn w_set_update_from_set(
    dst: PyObjectRef,
    src: PyObjectRef,
) -> Result<(), SetUpdateError> {
    // The bodies relocate: `w_set_insert_key_into` runs `eq_w`, and this
    // frame's `dst`/`src` locals are the only referrers for a temporary.
    let _roots = crate::gc_roots::push_roots();
    let dst_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dst);
    let src_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(src);
    let (_first_guard, _second_guard) = w_set_lock_pair(
        crate::gc_roots::shadow_stack_get(dst_slot),
        crate::gc_roots::shadow_stack_get(src_slot),
    );
    let dst = crate::gc_roots::shadow_stack_get(dst_slot);
    let src = crate::gc_roots::shadow_stack_get(src_slot);
    // `W_BaseSetObject.update` → `self.strategy.update(self, w_other)`.
    (*(dst as *const W_SetObject)).strategy.update(dst, src)
}

/// Insert one cached-hash key without holding a table borrow across user
/// `eq_w`.
///
/// The set's storage box is captured and pinned once at entry
/// (`capture_set_items`), mirroring PyPy's `d = self.unerase(w_set.sstorage)`
/// (`AbstractUnwrappedSetStrategy.add`): the membership probe and the
/// follow-up insert both run against that box.  If a probing `__eq__` clears
/// the set, `switch_to_empty_strategy` nulls the live word while this insert
/// still targets the orphaned snapshot, so the element lands in the dropped
/// box and is lost — the behaviour PyPy exhibits when `add` captures its
/// storage before a re-entrant `clear`.  The scan drops the table borrow before each
/// comparison and inserts through an already-proven vacant raw entry, so
/// insertion performs no second user callback.
unsafe fn w_set_insert_key_reentrant(
    dst: PyObjectRef,
    key: crate::dictmultiobject::ObjectKey,
    hash: i64,
) -> Result<(), SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::pin_roots(&[dst, key.0]);
    let key_slot = obj_slot + 1;
    let items = capture_set_items(crate::gc_roots::shadow_stack_get(obj_slot));
    let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
    w_set_insert_key_into(
        crate::gc_roots::shadow_stack_get(obj_slot),
        items,
        key,
        hash,
    )
}

/// Status words of [`w_set_insert_key_into_status`].
const SET_INSERT_OK: isize = 0;
const SET_INSERT_KEY_ERROR: isize = 1; // raising key eq/hash: rpyexc left pending, not fetched
const SET_INSERT_MEMORY: isize = 2; // gc_alloc_failed_pending()

fn w_set_insert_key_into_status_iff(
    _dst: PyObjectRef,
    items: *mut SetItemsStorage,
    key: PyObjectRef,
    _hash: i64,
) -> bool {
    majit_rlib::jit::isvirtual(unsafe { &*items }) && majit_rlib::jit::isconstant(&key)
}

/// `rordereddict.py ll_dict_setitem_with_hash` (`ll_call_lookup_function` +
/// `_ll_dict_setitem_lookup_done`) for a set table: `look_inside_iff(isvirtual(d) and
/// isconstant(key))`. One word, like `ll_dict_lookup`; a raising key callback leaves rpyexc
/// pending like `scan_dict_key_reentrant`.
///
/// Probe-and-insert half of [`w_set_insert_key_reentrant`] against a storage
/// box the caller already captured and pinned.  `w_set_update_from_set` passes
/// the box it captured for the whole merge so every source key targets the same
/// (possibly orphaned) table, the way `ll_dict_update` keeps inserting into its
/// captured `dic1`.
#[majit_macros::look_inside_iff(w_set_insert_key_into_status_iff)]
pub unsafe fn w_set_insert_key_into_status(
    dst: PyObjectRef,
    items: *mut SetItemsStorage,
    key: PyObjectRef,
    hash: i64,
) -> isize {
    let _dst_roots = crate::gc_roots::push_roots();
    let dst_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dst);
    let key_slot = crate::gc_roots::shadow_stack_len();
    let mut key = crate::dictmultiobject::ObjectKey(key);
    key.0 = crate::gc_roots::pin_root(key.0);
    // Single insert probe (matches `r_dict.setitem`'s one bucket scan), run
    // callback-free so no user `__eq__` mutates the set while the table
    // borrow is live.  When every same-hash comparison stays inside the
    // builtin ladder the probe appends in place; a pair it cannot decide
    // breaks the probe, withholds the store, and re-runs the operation over
    // `scan_set_key_reentrant` below.  Without this the membership half of
    // every `add` walks the table entry by entry, which is quadratic in the
    // set's size.
    if let Some(result) = callback_free_set_op(|| {
        let entries = &mut *items;
        let index = entries.index_of_with_hash(hash as u64, &key);
        if crate::dict_eq_hook::callback_free_probe_broken() {
            return false;
        }
        if index.is_some() {
            return false;
        }
        // The probe above proved no bucket entry compares equal without
        // leaving the ladder, so this placement probe repeats those same
        // comparisons and cannot break either.
        let mut live_key = key;
        live_key.0 = crate::gc_roots::shadow_stack_get(key_slot);
        entries.setitem_with_hash(hash as u64, live_key, ());
        true
    }) {
        let inserted = match result {
            Ok(inserted) => inserted,
            Err(_) => return SET_INSERT_KEY_ERROR,
        };
        if inserted {
            if crate::gc_hook::gc_alloc_failed_pending() {
                return SET_INSERT_MEMORY;
            }
            // The key landed in `items`, which a probing `clear` may already
            // have detached from `dst`. Barrier that box, not the set body.
            // The live length stays the 0 `clear` published.
            set_items_write_barrier(items);
            let dst = crate::gc_roots::shadow_stack_get(dst_slot);
            publish_len_if_live_box(dst, items);
        }
        return SET_INSERT_OK;
    }

    key.0 = crate::gc_roots::shadow_stack_get(key_slot);
    let (found, key) =
        match scan_set_key_reentrant(items, key, hash, crate::rordereddict::FLAG_STORE) {
            Ok(pair) => pair,
            Err(_) => return SET_INSERT_KEY_ERROR,
        };
    if found.is_some() {
        return SET_INSERT_OK;
    }
    // `scan_set_key_reentrant(..., FLAG_STORE)` already claimed the first
    // `DELETED` slot encountered during the probe or the terminating `FREE`
    // slot, matching `ll_dict_lookup` + `_ll_dict_setitem_lookup_done`.
    crate::rordereddict::ll_dict_setitem_lookup_done(&mut *items, hash as u64, -1, key, ());
    if crate::gc_hook::gc_alloc_failed_pending() {
        return SET_INSERT_MEMORY;
    }
    // Same box the scan captured. A `clear` inside that scan has already
    // nulled `dst.sstorage`; the new key lives here, and the live length
    // stays the 0 `clear` published.
    set_items_write_barrier(items);
    let dst = crate::gc_roots::shadow_stack_get(dst_slot);
    publish_len_if_live_box(dst, items);
    SET_INSERT_OK
}

/// `ll_dict_setitem`'s exception test around the insert.
unsafe fn w_set_insert_key_into(
    dst: PyObjectRef,
    items: *mut SetItemsStorage,
    key: crate::dictmultiobject::ObjectKey,
    hash: i64,
) -> Result<(), SetUpdateError> {
    match w_set_insert_key_into_status(dst, items, key.0, hash) {
        SET_INSERT_OK => Ok(()),
        SET_INSERT_KEY_ERROR => Err(SetUpdateError::Key(crate::dictmultiobject::DictKeyError)),
        _ => Err(SetUpdateError::Memory),
    }
}

/// Number of elements in the set.
///
/// Takes no stripe lock, matching `Objects/setobject.c set_len`:
/// `FT_ATOMIC_LOAD_SSIZE_RELAXED(so->used)`.  A lock here would be stricter
/// than the spec and would not buy anything — every mutator publishes the
/// count with a relaxed store while holding the stripe, so the value read is
/// from one side of a concurrent mutation either way, and the JIT's `len` fold
/// lowers to this same unlocked load.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
pub unsafe fn w_set_len(obj: PyObjectRef) -> usize {
    (*(obj as *const W_SetObject)).len_relaxed()
}

/// Cached frozenset hash; `-1` is the uncomputed sentinel.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_frozenset_cached_hash(mut obj: PyObjectRef) -> Option<i64> {
    crate::with_objlock!(w_set_lock_acquire; obj => {
        let hash = (*(obj as *const W_SetObject)).hash;
        (hash != -1).then_some(hash)
    })
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_frozenset_set_cached_hash(mut obj: PyObjectRef, hash: i64) {
    crate::with_objlock!(w_set_lock_acquire; obj => (*(obj as *mut W_SetObject)).hash = hash)
}

/// Digests already carried by the r_dict keys. Python 3.14 frozenset hashing
/// consumes these instead of invoking each element's `__hash__` again.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_set_stored_hashes(mut obj: PyObjectRef) -> Vec<i64> {
    // `EmptySetStrategy.iter` yields nothing. `IntegerSetStrategy` wraps
    // through `hash_w` (`intobject.py _hash_int`) inside `stored_hashes`.
    crate::with_objlock!(w_set_lock_acquire; obj => (*(obj as *const W_SetObject)).strategy.stored_hashes(obj))
}

/// The key in `slot`, or `PY_NULL` when nothing occupies it — past the last
/// entry, or in the hole a delete left. [`w_set_next_slot`] finds the slots
/// that answer. The stored digest is [`w_set_iterkey_hash_at`].
///
/// `setobject.py iterkeys_with_hash` walks a storage handing out
/// `(key, keyhash)` pairs so the walk's consumer can place or probe the key
/// without hashing it again. Reading one index at a time lets a caller whose
/// loop body reaches user code (an `eq_w` from a bucket probe) re-read the key
/// afterwards: the collector rewrites the `obj` slots inside the table in place
/// (`set_items_storage_custom_trace`), so a key read before that point can be
/// stale while the table itself stays correct.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
pub unsafe fn w_set_key_at(mut obj: PyObjectRef, slot: usize) -> PyObjectRef {
    // `IntegerIteratorImplementation.next_entry` is `space.newint`.
    crate::with_objlock!(w_set_lock_acquire; obj => (*(obj as *const W_SetObject)).strategy.key_at(obj, slot))
}

#[cfg(test)]
unsafe fn object_key_at(
    obj: PyObjectRef,
    slot: usize,
) -> Option<(crate::dictmultiobject::ObjectKey, i64)> {
    let obj_key = w_set_key_at(obj, slot);
    if obj_key.is_null() {
        None
    } else {
        Some((
            crate::dictmultiobject::ObjectKey(obj_key),
            w_set_iterkey_hash_at(obj, slot),
        ))
    }
}

/// `num_ever_used_items` (`rordereddict.py` `_ll_dictnext`): one past the
/// highest slot a walk may name. Dead slots below it read as null from
/// [`w_set_iterkey_at`].
///
/// `#[dont_look_inside]` (`@jit.dont_look_inside`, `rlib/jit.py`) so the
/// entries-length read stays inside this residual and the caller's merge
/// loop only sees a word.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_set_num_ever_used_items(mut obj: *mut PyObject) -> usize {
    crate::with_objlock!(w_set_lock_acquire; obj => (*(obj as *const W_SetObject))
        .strategy
        .num_ever_used_items(obj))
}

/// One step of `iterkeys_with_hash` (`rlib/objectmodel.py`): the key stored
/// at `index`, or null when that slot is dead or past the end.
///
/// The slot read (`RDict::get_slot`, the `get_index` lookup the merge used to
/// inline) is residual (`@jit.dont_look_inside`, `rlib/jit.py`) so a traced
/// merge loop does not lower it. The digest half is [`w_set_iterkey_hash_at`].
/// Parameters are `*mut PyObject` so the word-ABI trampoline is emitted; a
/// `PyObjectRef` alias is not that token.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_set_iterkey_at(mut obj: *mut PyObject, index: usize) -> *mut PyObject {
    crate::with_objlock!(w_set_lock_acquire; obj => (*(obj as *const W_SetObject))
        .strategy
        .iterkey_at(obj, index))
}

/// Digest half of [`w_set_iterkey_at`]. Only meaningful when that call
/// returned a key. Same residual boundary.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`, and `index` must name a live slot.
#[majit_macros::dont_look_inside]
pub unsafe fn w_set_iterkey_hash_at(mut obj: *mut PyObject, index: usize) -> i64 {
    crate::with_objlock!(w_set_lock_acquire; obj => (*(obj as *const W_SetObject))
        .strategy
        .iterkey_hash_at(obj, index))
}

/// `contains_with_hash` (`rlib/objectmodel.py` / `ll_dict_contains_with_hash`).
///
/// Returns `1` when present, `0` when absent, and `-1` when user `__eq__`
/// raised. The concrete exception stays in the pending dict-key slot, the
/// same channel [`w_set_contains_key_checked`] uses. The reentrant scan lives
/// inside this residual so the caller's loop does not lower it.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`, and `hash` must be the digest
/// `key` was stored under.
#[majit_macros::dont_look_inside]
pub unsafe fn w_set_contains_with_hash(obj: *mut PyObject, key: *mut PyObject, hash: i64) -> i64 {
    match w_set_contains_key_checked(obj, crate::dictmultiobject::ObjectKey(key), hash) {
        Ok(true) => 1,
        Ok(false) => 0,
        Err(_) => -1,
    }
}

/// `setitem_with_hash` (`rlib/objectmodel.py` / `ll_dict_setitem_with_hash`)
/// placing `None` as the set value.
///
/// Returns `0` on success, `-1` when user `__eq__` raised (the exception is
/// in the pending dict-key slot), `-2` when a callback resized the table
/// (`SetUpdateError::ChangedSize`), and `-3` on collector allocation failure
/// (`SetUpdateError::Memory` / `ll_dict_setitem`). Absence was
/// already decided by [`w_set_contains_with_hash`]; insertion still probes,
/// because a callback may have changed the table, and that probe is
/// [`w_set_insert_key_checked`] (callback-free, then
/// [`scan_set_key_reentrant`]).
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`, and `hash` must be the digest
/// `key` was stored under.
#[majit_macros::dont_look_inside]
pub unsafe fn w_set_setitem_with_hash(obj: *mut PyObject, key: *mut PyObject, hash: i64) -> i64 {
    match w_set_insert_key_checked(obj, crate::dictmultiobject::ObjectKey(key), hash) {
        Ok(()) => 0,
        Err(SetUpdateError::Key(_)) => -1,
        Err(SetUpdateError::ChangedSize) => -2,
        Err(SetUpdateError::Memory) => -3,
        Err(SetUpdateError::Hash(_)) => -1,
    }
}

/// Snapshot the contained elements as a `Vec`.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
pub unsafe fn w_set_items(obj: PyObjectRef) -> Vec<PyObjectRef> {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _set_guard = w_set_lock(obj);
    // `W_BaseSetObject.getkeys` → `self.strategy.getkeys(self)`.
    // A contended stripe parks in `before_external_block`, so the set is
    // reloaded after the acquire rather than kept in the pre-lock local.
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    (*(obj as *const W_SetObject)).strategy.getkeys(obj)
}

/// Walk, in place, every element `PyObjectRef` slot of a set for an
/// immortal owner.  Forwards each `ObjectKey` pointer word: the digest lives in
/// `Entry.f_hash` (`ll_hash_from_cache`) and is content-derived, so rewriting
/// the pointer after a young-gen move keeps the bucket index valid.  Alloc-free — unlike
/// [`w_set_items`], which materialises a `Vec`.  A collector-owned set does
/// not use this walk: `set_items_storage_custom_trace` traces the storage
/// box, and the set body only forwards `items`.
///
/// # Safety
/// `obj` must point to a valid `W_SetObject`.
pub unsafe fn w_set_walk_gc_refs(obj: PyObjectRef, visitor: &mut dyn FnMut(*mut PyObjectRef)) {
    // No stripe: an immortal owner, the way `w_dict_walk_gc_refs` walks.
    // `EmptySetStrategy` / `IntegerSetStrategy` visit nothing.
    // `BytesSetStrategy` / `AsciiSetStrategy` visit the key block.
    // `IdentitySetStrategy` visits the object pointer on `IdentitySetKey`.
    (*(obj as *const W_SetObject))
        .strategy
        .walk_gc_refs(obj, visitor);
}

fn same_erased_storage(left: PyObjectRef, right: PyObjectRef) -> bool {
    let left = unsafe { &*(left as *const W_SetObject) };
    let right = unsafe { &*(right as *const W_SetObject) };
    left.strategy.kind == right.strategy.kind
        && !left.sstorage.is_null()
        && std::ptr::eq(left.sstorage, right.sstorage)
}

crate::register_dyn_impl_vtable!(DYN_IMPL_EmptySetStrategy, EmptySetStrategy, SetStrategy);
#[majit_macros::icf_distinct_methods]
impl SetStrategy for EmptySetStrategy {
    fn strategy_kind(&self) -> SetStrategyKind {
        SetStrategyKind::Empty
    }

    /// `EmptySetStrategy.get_empty_storage` — `erase(None)`.
    fn get_empty_storage(&self) -> GCREF {
        std::ptr::null_mut()
    }

    /// `EmptySetStrategy.length` is 0. The atomic slot is published as 0.
    unsafe fn length(&self, _w_set: PyObjectRef) -> usize {
        0
    }

    unsafe fn add(&self, w_set: PyObjectRef, w_key: PyObjectRef) -> i64 {
        // `EmptySetStrategy.add`: select storage, then `w_set.add`.
        let roots = crate::gc_roots::push_roots();
        let base = roots.base();
        let _ = roots.pin_root(w_set);
        let _ = roots.pin_root(w_key);
        switch_empty_for_key(roots.get(base), roots.get(base + 1));
        let w_set = roots.get(base);
        (*(w_set as *const W_SetObject))
            .strategy
            .add(w_set, roots.get(base + 1))
    }

    /// `EmptySetStrategy.remove` returns False. The caller already hashed.
    unsafe fn remove(
        &self,
        _w_set: PyObjectRef,
        _key: crate::dictmultiobject::ObjectKey,
        _hash: i64,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        Ok(false)
    }

    /// `EmptySetStrategy.has_key` is False once `hash_w` has run.
    unsafe fn has_key(
        &self,
        _w_set: PyObjectRef,
        _key: crate::dictmultiobject::ObjectKey,
        _hash: i64,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        Ok(false)
    }

    /// `EmptySetStrategy.has_key` hashes `w_key` (`space.hash_w`) and returns `False`.
    unsafe fn has_key_w(
        &self,
        _w_set: PyObjectRef,
        w_key: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        let _ = hash_item_space_checked(w_key)?;
        Ok(false)
    }

    /// `EmptySetStrategy.clear` is a no-op.
    unsafe fn clear(&self, _w_set: PyObjectRef) {}

    /// `EmptySetStrategy.popitem` raises KeyError.
    unsafe fn popitem(&self, _w_set: PyObjectRef) -> Option<PyObjectRef> {
        None
    }

    /// `EmptySetStrategy.get_storage_copy` is the null word (`erase(None)`).
    unsafe fn get_storage_copy(
        &self,
        _w_set: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        Ok((std::ptr::null_mut(), 0))
    }

    /// `EmptySetStrategy.getkeys` is `[]`.
    unsafe fn getkeys(&self, _w_set: PyObjectRef) -> Vec<PyObjectRef> {
        Vec::new()
    }

    /// `EmptyIteratorImplementation.next_entry` is always None.
    unsafe fn next_slot(&self, _w_set: PyObjectRef, _from: usize) -> isize {
        -1
    }

    unsafe fn key_at(&self, _w_set: PyObjectRef, _slot: usize) -> PyObjectRef {
        PY_NULL
    }

    unsafe fn num_ever_used_items(&self, _w_set: PyObjectRef) -> usize {
        0
    }

    unsafe fn iterkey_at(&self, _w_set: PyObjectRef, _index: usize) -> *mut PyObject {
        std::ptr::null_mut()
    }

    unsafe fn iterkey_hash_at(&self, _w_set: PyObjectRef, _index: usize) -> i64 {
        0
    }

    /// `EmptySetStrategy.iter` yields nothing.
    unsafe fn stored_hashes(&self, _w_set: PyObjectRef) -> Vec<i64> {
        Vec::new()
    }

    /// `EmptySetStrategy.update` steals the other's strategy and storage copy.
    unsafe fn update(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError> {
        if (*(w_other as *const W_SetObject)).strategy.kind != SetStrategyKind::Empty {
            w_set_copy_storage_from(w_set, w_other);
            if crate::gc_hook::gc_alloc_failed_pending() {
                return Err(SetUpdateError::Memory);
            }
        }
        Ok(())
    }

    /// `EmptySetStrategy.difference` returns `w_set.copy_real()`.
    unsafe fn difference(
        &self,
        w_set: PyObjectRef,
        _w_other: PyObjectRef,
    ) -> Result<PyObjectRef, SetUpdateError> {
        set_from_storage_and_strategy(w_set, std::ptr::null_mut(), empty_set_strategy_ref(), 0)
    }

    /// `EmptySetStrategy.difference_update` is a no-op.
    /// `may_contain_equal_elements(EmptySetStrategy)` is false, so an empty
    /// operand removes nothing; an empty self has nothing to remove.
    unsafe fn difference_update(
        &self,
        _w_set: PyObjectRef,
        _w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError> {
        Ok(())
    }

    /// `EmptySetStrategy.equals` returns `True` iff `w_other` is also empty.
    unsafe fn equals(
        &self,
        _w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        let other = &*(w_other as *const W_SetObject);
        Ok(other.strategy.kind == SetStrategyKind::Empty || other.strategy.length(w_other) == 0)
    }

    /// `EmptySetStrategy.issubset` returns `True`.
    unsafe fn issubset(
        &self,
        _w_set: PyObjectRef,
        _w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        Ok(true)
    }

    /// `EmptySetStrategy.isdisjoint` returns `True`.
    unsafe fn isdisjoint(
        &self,
        _w_set: PyObjectRef,
        _w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        Ok(true)
    }

    /// `EmptySetStrategy.intersect` returns `w_set.copy_real()`.
    unsafe fn intersect(
        &self,
        w_set: PyObjectRef,
        _w_other: PyObjectRef,
    ) -> Result<PyObjectRef, SetUpdateError> {
        set_from_storage_and_strategy(w_set, std::ptr::null_mut(), empty_set_strategy_ref(), 0)
    }

    /// `EmptySetStrategy.intersect_update` is a no-op.
    unsafe fn intersect_update(
        &self,
        _w_set: PyObjectRef,
        _w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError> {
        Ok(())
    }

    unsafe fn intersect_wrapped(
        &self,
        _w_set: PyObjectRef,
        _w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        let storage = OBJECT_SET_STRATEGY.get_empty_storage();
        if crate::gc_hook::gc_alloc_failed_pending() && storage.is_null() {
            return Err(SetUpdateError::Memory);
        }
        Ok((storage, 0))
    }

    // [3.15-spec] `EmptySetStrategy.symmetric_difference` in
    // `pypy/objspace/std/setobject.py` returns `w_other.copy_real()`, which
    // yields `set` for `frozenset() ^ {1}` and `frozenset` for
    // `set() ^ frozenset([1])`. Measured on CPython 3.15.0rc1,
    // `type(frozenset() ^ {1}) is frozenset`,
    // `type(set() ^ frozenset([1])) is set`,
    // `type(frozenset().symmetric_difference({1})) is frozenset`, and
    // `type(set().symmetric_difference(frozenset([1]))) is set`, so copy
    // `w_other`'s storage and strategy into a new instance of `w_set`'s base
    // type.
    unsafe fn symmetric_difference(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<PyObjectRef, SetUpdateError> {
        copy_set_with_base_type(w_set, w_other)
    }

    /// `EmptySetStrategy.symmetric_difference_update` steals the other's
    /// strategy and storage copy.
    unsafe fn symmetric_difference_update(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError> {
        let _roots = crate::gc_roots::push_roots();
        let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
        let other = crate::gc_roots::shadow_stack_get(base + 1);
        if (*(other as *const W_SetObject)).strategy.kind != SetStrategyKind::Empty {
            let (storage, len) = (*(other as *const W_SetObject))
                .strategy
                .get_storage_copy(other)?;
            let other_strategy =
                (*(crate::gc_roots::shadow_stack_get(base + 1) as *const W_SetObject)).strategy;
            let set = crate::gc_roots::shadow_stack_get(base);
            install_set_storage(set, storage, other_strategy, len);
        }
        Ok(())
    }

    unsafe fn walk_gc_refs(&self, _w_set: PyObjectRef, _visitor: &mut dyn FnMut(*mut PyObjectRef)) {
    }
}

crate::register_dyn_impl_vtable!(DYN_IMPL_ObjectSetStrategy, ObjectSetStrategy, SetStrategy);
#[majit_macros::icf_distinct_methods]
impl SetStrategy for ObjectSetStrategy {
    fn strategy_kind(&self) -> SetStrategyKind {
        SetStrategyKind::Object
    }

    /// `ObjectSetStrategy.get_empty_storage` — `erase(newset)`.
    fn get_empty_storage(&self) -> GCREF {
        // `setobject.py ObjectSetStrategy.get_empty_dict`: `newset(self.space)`
        // is an `r_dict` = `GcStruct("dicttable")` (rdict.py), a nursery object.
        // `rordereddict.py ll_newdict` / `jtransform.py rewrite_op_malloc`.
        crate::lltype::malloc_young_nonmoving_storage!(
            set_items_gc_type_id(),
            std::mem::size_of::<SetItemsStorage>(),
            std::mem::align_of::<SetItemsStorage>(),
            SetItemsStorage,
            d => crate::rordereddict::rdict_ll_newdict_custom_fields!(
                d,
                crate::dict_callbacks::object_key_build_hasher(),
            ),
        ) as GCREF
    }

    unsafe fn length(&self, w_set: PyObjectRef) -> usize {
        (*(w_set as *const W_SetObject)).len_relaxed()
    }

    unsafe fn add(&self, w_set: PyObjectRef, w_key: PyObjectRef) -> i64 {
        // `setobject.py AbstractUnwrappedSetStrategy.add` captures `d` before
        // hashing; measured 3.15.0t hash-clears-set add retains the incoming
        // element, so retry the live strategy with the already computed digest.
        let roots = crate::gc_roots::push_roots();
        let base = roots.base();
        let _ = roots.pin_root(w_set);
        let _ = roots.pin_root(w_key);
        let result = match hash_set_item_checked(roots.get(base), roots.get(base + 1)) {
            Ok((_, hash)) => set_insert_key_with_hash_unlocked(
                roots.get(base),
                crate::dictmultiobject::ObjectKey(roots.get(base + 1)),
                hash,
            ),
            Err(err) => Err(SetUpdateError::Hash(err)),
        };
        set_add_status(result)
    }

    unsafe fn remove(
        &self,
        w_set: PyObjectRef,
        key: crate::dictmultiobject::ObjectKey,
        hash: i64,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(w_set);
        let key_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(key.0);
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
        if let Some(result) = callback_free_set_op(|| {
            let items = {
                let s = &*(obj as *const W_SetObject);
                object_set_storage_ptr(s)
            };
            let index = (*items).index_of_with_hash(hash as u64, &key);
            if crate::dict_eq_hook::callback_free_probe_broken() {
                return false;
            }
            let Some(index) = index else {
                return false;
            };
            set_remove_slot(items, index);
            publish_discard_if_live_box(obj, items);
            true
        }) {
            return result;
        }
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
        let items = capture_set_items(obj);
        let (found, _) =
            scan_set_key_reentrant(items, key, hash, crate::rordereddict::FLAG_LOOKUP)?;
        if let Some(index) = found {
            // Remove from the captured box; a `clear` during the probe orphans
            // it. A removal that empties the live box runs
            // `switch_to_empty_strategy` (`W_SetObject._discard_from_set`).
            set_remove_slot(items, index);
            let obj = crate::gc_roots::shadow_stack_get(obj_slot);
            publish_discard_if_live_box(obj, items);
            return Ok(true);
        }
        Ok(false)
    }

    unsafe fn has_key(
        &self,
        w_set: PyObjectRef,
        key: crate::dictmultiobject::ObjectKey,
        hash: i64,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        let items = object_set_storage_ptr(&*(w_set as *const W_SetObject));
        let _roots = crate::gc_roots::push_roots();
        let base = crate::gc_roots::pin_roots(&[w_set, key.0, items as PyObjectRef]);
        let items = crate::gc_roots::shadow_stack_get(base + 2) as *mut SetItemsStorage;
        let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(base + 1));
        object_storage_contains_key(items, key, hash)
    }

    /// `AbstractUnwrappedSetStrategy.has_key` on `ObjectSetStrategy`:
    /// capture and pin `d = self.unerase(w_set.sstorage)` before
    /// `rordereddict.py ll_dict_contains` hashes `w_key`.
    unsafe fn has_key_w(
        &self,
        w_set: PyObjectRef,
        w_key: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        let items = object_set_storage_ptr(&*(w_set as *const W_SetObject));
        let _roots = crate::gc_roots::push_roots();
        let base = crate::gc_roots::pin_roots(&[w_set, w_key, items as PyObjectRef]);
        let key_slot = base + 1;
        let items_slot = base + 2;
        let (_, hash) = crate::dictmultiobject::object_key_for_checked(
            crate::gc_roots::shadow_stack_get(items_slot) as *const SetItemsStorage,
            crate::gc_roots::shadow_stack_get(key_slot),
        )?;
        let items = crate::gc_roots::shadow_stack_get(items_slot) as *mut SetItemsStorage;
        let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
        object_storage_contains_key(items, key, hash)
    }

    /// `AbstractUnwrappedSetStrategy.clear` → `switch_to_empty_strategy`.
    unsafe fn clear(&self, w_set: PyObjectRef) {
        switch_to_empty_strategy(w_set);
    }

    unsafe fn popitem(&self, w_set: PyObjectRef) -> Option<PyObjectRef> {
        // `ObjectSetStrategy.popitem` delegates to the backing dict. The set
        // stays on this strategy when the dict underneath becomes empty.
        let s = &mut *(w_set as *mut W_SetObject);
        let entries = &mut *object_set_storage_ptr(s);
        let (key, ()) = entries.pop()?;
        s.set_len_relaxed(s.len_relaxed() - 1);
        s.hash = -1;
        Some(key.0)
    }

    /// `ObjectSetStrategy.get_storage_copy` — clone the backing table and run
    /// the element write barrier on the new storage box before returning it.
    unsafe fn get_storage_copy(
        &self,
        w_set: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        let _roots = crate::gc_roots::push_roots();
        let set_slot = crate::gc_roots::pin_roots(&[w_set]);
        let src = crate::gc_roots::shadow_stack_get(set_slot);
        let copied = (*object_set_storage_ptr(&*(src as *const W_SetObject))).clone_rooted();
        // `RDict::clone_rooted` is `ll_dict_copy` and has no error channel; a failed
        // entries/index allocation leaves an empty table and the pending flag.
        if crate::gc_hook::gc_alloc_failed_pending() {
            return Err(SetUpdateError::Memory);
        }
        let len = copied.len();
        let storage =
            crate::gc_storage::gc_alloc_storage_box(copied, set_items_gc_type_id()) as GCREF;
        if crate::gc_hook::gc_alloc_failed_pending() && storage.is_null() {
            return Err(SetUpdateError::Memory);
        }
        // The clone filled a host `RDict` before the box existed, so the
        // element barrier did not run for those stores.
        if len > 0 {
            set_items_write_barrier(storage as *mut SetItemsStorage);
        }
        Ok((storage, len))
    }

    unsafe fn getkeys(&self, w_set: PyObjectRef) -> Vec<PyObjectRef> {
        let s = &*(w_set as *const W_SetObject);
        let mut items = Vec::with_capacity((*object_set_storage_ptr(s)).len());
        for key in (*object_set_storage_ptr(s)).keys() {
            items.push(key.0);
        }
        items
    }

    unsafe fn next_slot(&self, w_set: PyObjectRef, from: usize) -> isize {
        let s = &*(w_set as *const W_SetObject);
        crate::rordereddict::ll_dictnext(&*object_set_storage_ptr(s), from)
    }

    unsafe fn key_at(&self, w_set: PyObjectRef, slot: usize) -> PyObjectRef {
        let s = &*(w_set as *const W_SetObject);
        match (*object_set_storage_ptr(s)).get_slot(slot) {
            Some((key, _)) => key.0,
            None => PY_NULL,
        }
    }

    unsafe fn num_ever_used_items(&self, w_set: PyObjectRef) -> usize {
        let s = &*(w_set as *const W_SetObject);
        (*object_set_storage_ptr(s)).entry_slots()
    }

    unsafe fn iterkey_at(&self, w_set: PyObjectRef, index: usize) -> *mut PyObject {
        let s = &*(w_set as *const W_SetObject);
        match (*object_set_storage_ptr(s)).get_slot(index) {
            Some((key, _)) => key.0,
            None => std::ptr::null_mut(),
        }
    }

    unsafe fn iterkey_hash_at(&self, w_set: PyObjectRef, index: usize) -> i64 {
        let s = &*(w_set as *const W_SetObject);
        let items = object_set_storage_ptr(s);
        match (*items).get_slot(index) {
            Some(_) => (*items).slot_hash(index).unwrap_or(0) as i64,
            None => 0,
        }
    }

    unsafe fn stored_hashes(&self, w_set: PyObjectRef) -> Vec<i64> {
        let s = &*(w_set as *const W_SetObject);
        let items = object_set_storage_ptr(s);
        let mut hashes = Vec::new();
        let mut i = 0;
        while let Some((slot, _, _)) = (*items).next_entry(i) {
            hashes.push((*items).slot_hash(slot).unwrap_or(0) as i64);
            i = slot + 1;
        }
        hashes
    }

    unsafe fn update(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError> {
        // `ObjectSetStrategy.update`. An empty operand stops immediately.
        // The same strategy takes `d_obj.update(d_other)`; an int operand is
        // iterated as wrapped keys and does not switch this strategy.
        let src_kind = (*(w_other as *const W_SetObject)).strategy.kind;
        if src_kind == SetStrategyKind::Empty {
            return Ok(());
        }
        if same_erased_storage(w_set, w_other) {
            return Ok(());
        }
        let _roots = crate::gc_roots::push_roots();
        let dst_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(w_set);
        let src_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(w_other);
        update_object_from_other(dst_slot, src_slot)
    }

    unsafe fn difference(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<PyObjectRef, SetUpdateError> {
        abstract_unwrapped_difference(self, w_set, w_other)
    }

    unsafe fn difference_update(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError> {
        abstract_unwrapped_difference_update(self, w_set, w_other)
    }

    unsafe fn equals(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        abstract_unwrapped_equals(self, w_set, w_other)
    }

    unsafe fn issubset(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        abstract_unwrapped_issubset(self, w_set, w_other)
    }

    unsafe fn isdisjoint(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        abstract_unwrapped_isdisjoint(self, w_set, w_other)
    }

    unsafe fn intersect(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<PyObjectRef, SetUpdateError> {
        abstract_unwrapped_intersect(self, w_set, w_other)
    }

    unsafe fn intersect_update(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError> {
        abstract_unwrapped_intersect_update(self, w_set, w_other)
    }

    unsafe fn intersect_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        object_intersect_wrapped(w_set, w_other)
    }

    unsafe fn symmetric_difference(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<PyObjectRef, SetUpdateError> {
        abstract_unwrapped_symmetric_difference(self, w_set, w_other)
    }

    unsafe fn symmetric_difference_update(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError> {
        abstract_unwrapped_symmetric_difference_update(self, w_set, w_other)
    }

    unsafe fn walk_gc_refs(&self, w_set: PyObjectRef, visitor: &mut dyn FnMut(*mut PyObjectRef)) {
        let set = &mut *(w_set as *mut W_SetObject);
        // `get_empty_storage` is null only on `EmptySetStrategy`. An object
        // set with a null word is not unerase'd.
        if set.sstorage.is_null() {
            return;
        }
        let entries = &mut *object_set_storage_ptr(set);
        visitor(entries.entries_slot() as *mut PyObjectRef);
        for (key, _) in entries.iter_mut_for_trace() {
            let key_ptr = key as *const crate::dictmultiobject::ObjectKey
                as *mut crate::dictmultiobject::ObjectKey;
            visitor(std::ptr::addr_of_mut!((*key_ptr).0) as *mut PyObjectRef);
        }
        entries.visit_indexes(&mut |slot| visitor(slot as *mut PyObjectRef));
    }
}

impl AbstractUnwrappedSetOps for ObjectSetStrategy {
    fn ops_kind(&self) -> SetStrategyKind {
        SetStrategyKind::Object
    }

    fn ops_strategy_ref(&self) -> &'static SetStrategyRef {
        object_set_strategy_ref()
    }

    fn ops_may_contain_equal_elements(&self, other: SetStrategyKind) -> bool {
        // `ObjectSetStrategy.may_contain_equal_elements`.
        other != SetStrategyKind::Empty
    }

    unsafe fn difference_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        object_difference_unwrapped(w_set, w_other)
    }

    unsafe fn difference_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        object_difference_wrapped(w_set, w_other)
    }

    unsafe fn difference_update_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(), SetUpdateError> {
        object_difference_update_unwrapped(w_set, w_other)
    }

    unsafe fn issubset_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        object_issubset_unwrapped(w_set, w_other)
    }

    unsafe fn issubset_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        object_issubset_wrapped(w_set, w_other)
    }

    unsafe fn isdisjoint_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        object_isdisjoint_unwrapped(w_set, w_other)
    }

    unsafe fn isdisjoint_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<bool, crate::dictmultiobject::DictKeyError> {
        object_isdisjoint_wrapped(w_set, w_other)
    }

    unsafe fn intersect_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        object_intersect_unwrapped(w_set, w_other)
    }

    unsafe fn intersect_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        object_intersect_wrapped(w_set, w_other)
    }

    unsafe fn symmetric_difference_unwrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        object_symmetric_difference_unwrapped(w_set, w_other)
    }

    unsafe fn symmetric_difference_wrapped(
        &self,
        w_set: PyObjectRef,
        w_other: PyObjectRef,
    ) -> Result<(GCREF, usize), SetUpdateError> {
        object_symmetric_difference_wrapped(w_set, w_other)
    }
}

/// One pass of `ObjectSetStrategy._symmetric_difference_unwrapped`.
unsafe fn object_symmetric_difference_one_side(
    d_walk_slot: usize,
    d_probe_slot: usize,
    result_slot: usize,
) -> Result<(), SetUpdateError> {
    let mut from = 0;
    loop {
        let d_walk = crate::gc_roots::shadow_stack_get(d_walk_slot) as *mut SetItemsStorage;
        let Some(slot) = (*d_walk).next_valid_slot(from) else {
            break;
        };
        let Some(&key) = (*d_walk).slot_key(slot) else {
            break;
        };
        let Some(stored_hash) = (*d_walk).slot_hash(slot) else {
            break;
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key_slot = crate::gc_roots::pin_roots(&[key.0]);
        let d_probe = crate::gc_roots::shadow_stack_get(d_probe_slot) as *mut SetItemsStorage;
        let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
        if !object_storage_contains_key(d_probe, key, stored_hash as i64)
            .map_err(SetUpdateError::Key)?
        {
            let result_box = crate::gc_roots::shadow_stack_get(result_slot) as *mut SetItemsStorage;
            let key =
                crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
            insert_key_into_result_storage(result_box, key, stored_hash as i64)?;
        }
        from = slot + 1;
    }
    Ok(())
}

/// `AbstractUnwrappedSetStrategy._symmetric_difference_unwrapped` on `ObjectSetStrategy`.
unsafe fn object_symmetric_difference_unwrapped(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let result_box = OBJECT_SET_STRATEGY.get_empty_storage();
    if crate::gc_hook::gc_alloc_failed_pending() && result_box.is_null() {
        return Err(SetUpdateError::Memory);
    }
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let w_other = crate::gc_roots::shadow_stack_get(base + 1);
    let d_this_box = object_set_storage_ptr(&*(w_set as *const W_SetObject)) as PyObjectRef;
    let d_other_box = object_set_storage_ptr(&*(w_other as *const W_SetObject)) as PyObjectRef;
    let tail_base =
        crate::gc_roots::publish_roots(&[d_this_box, d_other_box, result_box as PyObjectRef]);
    crate::gc_roots::normalize_roots(base, 5);
    let d_this_slot = tail_base;
    let d_other_slot = tail_base + 1;
    let result_slot = tail_base + 2;
    // Two passes in upstream order: `d_other` first, then `d_this`.
    object_symmetric_difference_one_side(d_other_slot, d_this_slot, result_slot)?;
    object_symmetric_difference_one_side(d_this_slot, d_other_slot, result_slot)?;
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as GCREF;
    let len = (*(result_box as *const SetItemsStorage)).len();
    Ok((result_box, len))
}

/// `AbstractUnwrappedSetStrategy._symmetric_difference_wrapped` on `ObjectSetStrategy`.
unsafe fn object_symmetric_difference_wrapped(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let result_box = OBJECT_SET_STRATEGY.get_empty_storage();
    if crate::gc_hook::gc_alloc_failed_pending() && result_box.is_null() {
        return Err(SetUpdateError::Memory);
    }
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let d_set_box = object_set_storage_ptr(&*(w_set as *const W_SetObject)) as PyObjectRef;
    let tail_base = crate::gc_roots::publish_roots(&[d_set_box, result_box as PyObjectRef]);
    crate::gc_roots::normalize_roots(base, 4);
    let set_slot = base;
    let other_slot = base + 1;
    let d_set_slot = tail_base;
    let result_slot = tail_base + 1;
    let mut from = 0;
    loop {
        let d_set = crate::gc_roots::shadow_stack_get(d_set_slot) as *mut SetItemsStorage;
        let Some(slot) = (*d_set).next_valid_slot(from) else {
            break;
        };
        let Some(&key) = (*d_set).slot_key(slot) else {
            break;
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key_slot = crate::gc_roots::pin_roots(&[key.0]);
        let other = crate::gc_roots::shadow_stack_get(other_slot);
        let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
        if !(*(other as *const W_SetObject))
            .strategy
            .has_key_w(other, key_obj)
            .map_err(SetUpdateError::Key)?
        {
            insert_w_into_result_storage(result_slot, key_slot)?;
        }
        from = slot + 1;
    }
    symmetric_difference_wrapped_other_side(set_slot, other_slot, result_slot)?;
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as GCREF;
    let len = (*(result_box as *const SetItemsStorage)).len();
    Ok((result_box, len))
}

const SET_LOOKUP_ABSENT: isize = -1;
const SET_LOOKUP_ERROR: isize = -2;
const SET_LOOKUP_MEMORY: isize = -3;

/// Single-probe callback-free `FLAG_STORE` lookup matching
/// `rordereddict.py ll_dict_lookup`. Returns `None` without claiming an index
/// slot if equality breaks the callback-free ladder so the caller falls back
/// to `scan_set_key_reentrant`.
#[majit_macros::unroll_safe]
unsafe fn callback_free_lookup_store(
    d: *mut SetItemsStorage,
    key: crate::dictmultiobject::ObjectKey,
    hash: u64,
) -> Option<isize> {
    let table = &*d;
    let n = table.index_len();
    if n == 0 {
        return Some(SET_LOOKUP_ABSENT);
    }
    let mask = n - 1;
    let mut i = (hash as usize) & mask;
    let mut perturb = hash;
    let mut deletedslot: isize = -1;
    loop {
        let index = table.index_at(i);
        if index == crate::rordereddict::FREE {
            if deletedslot == -1 {
                deletedslot = i as isize;
            }
            let claim = (table.entry_slots() as u32) + crate::rordereddict::VALID_OFFSET;
            (*d).set_index_at(deletedslot as usize, claim);
            return Some(SET_LOOKUP_ABSENT);
        }
        if index >= crate::rordereddict::VALID_OFFSET {
            let slot = (index - crate::rordereddict::VALID_OFFSET) as usize;
            if let Some(&stored_key) = table.slot_key(slot) {
                if std::ptr::eq(stored_key.0, key.0) {
                    return Some(slot as isize);
                }
                if table.slot_hash(slot) == Some(hash) && stored_key == key {
                    if crate::dict_eq_hook::callback_free_probe_broken() {
                        return None;
                    }
                    return Some(slot as isize);
                }
                if crate::dict_eq_hook::callback_free_probe_broken() {
                    return None;
                }
            }
        } else if deletedslot == -1 {
            deletedslot = i as isize;
        }
        i = SetItemsStorage::probe_next(i, perturb, mask);
        perturb >>= crate::rordereddict::PERTURB_SHIFT;
    }
}

#[majit_macros::unroll_safe]
unsafe fn set_result_lookup_probe_orig(
    items: *mut SetItemsStorage,
    key: PyObjectRef,
    hash: i64,
) -> isize {
    let _roots = crate::gc_roots::push_roots();
    let key_slot = crate::gc_roots::pin_roots(&[key]);
    let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
    if let Some(result) =
        callback_free_set_op(|| callback_free_lookup_store(items, key, hash as u64))
    {
        match result {
            Ok(Some(index)) => return index,
            Ok(None) => {}
            Err(_) => return SET_LOOKUP_ERROR,
        }
    }
    let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
    match scan_set_key_reentrant(items, key, hash, crate::rordereddict::FLAG_STORE) {
        Ok((Some(slot), _)) => slot as isize,
        Ok((None, _)) => SET_LOOKUP_ABSENT,
        Err(_) => SET_LOOKUP_ERROR,
    }
}

#[inline(never)]
#[majit_macros::dont_look_inside]
#[majit_macros::oopspec("ordereddict.lookup(d, key, hash, flag)")]
unsafe fn set_result_lookup_probe_trampoline(
    d: *mut SetItemsStorage,
    key: PyObjectRef,
    hash: i64,
    flag: i64,
) -> isize {
    debug_assert_eq!(flag, crate::rordereddict::FLAG_STORE);
    set_result_lookup_probe_orig(d, key, hash)
}

#[majit_macros::unroll_safe]
unsafe fn set_result_lookup_store_orig(
    items: *mut SetItemsStorage,
    key: PyObjectRef,
    hash: i64,
) -> isize {
    let _roots = crate::gc_roots::push_roots();
    let key_slot = crate::gc_roots::pin_roots(&[key]);
    if (*items).index_len() == 0 && !crate::rordereddict::ll_dict_create_initial_index(&mut *items)
    {
        return SET_LOOKUP_MEMORY;
    }
    let key = crate::gc_roots::shadow_stack_get(key_slot);
    if !majit_rlib::jit::we_are_jitted()
        || (majit_rlib::jit::isvirtual(unsafe { &*items }) && majit_rlib::jit::isconstant(&key))
    {
        set_result_lookup_probe_orig(items, key, hash)
    } else {
        set_result_lookup_probe_trampoline(items, key, hash, crate::rordereddict::FLAG_STORE)
    }
}

#[inline(never)]
#[majit_macros::dont_look_inside]
#[majit_macros::oopspec("ordereddict.lookup(d, key, hash, flag)")]
unsafe fn set_result_lookup_store_trampoline(
    d: *mut SetItemsStorage,
    key: PyObjectRef,
    hash: i64,
    flag: i64,
) -> isize {
    debug_assert_eq!(flag, crate::rordereddict::FLAG_STORE);
    set_result_lookup_store_orig(d, key, hash)
}

/// `rordereddict.py ll_call_lookup_function` (`FLAG_STORE`) boundary for a
/// caller-pinned detached `ObjectSetStrategy` result storage box: outer
/// `look_inside_iff(isvirtual(d))` around initial-index creation, inner
/// `look_inside_iff(isvirtual(d) and isconstant(key))` around the probe
/// (matching `rordereddict.rs` `ll_dict_lookup_store` / `ll_dict_lookup_store_orig`).
unsafe fn set_result_lookup_store(d: *mut SetItemsStorage, key: PyObjectRef, hash: i64) -> isize {
    if !majit_rlib::jit::we_are_jitted() || majit_rlib::jit::isvirtual(unsafe { &*d }) {
        set_result_lookup_store_orig(d, key, hash)
    } else {
        set_result_lookup_store_trampoline(d, key, hash, crate::rordereddict::FLAG_STORE)
    }
}

/// `rordereddict.py ll_dict_setitem_with_hash`: keeps the `ordereddict.lookup`
/// and `ll_dict_setitem_lookup_done` boundaries separate instead of enclosing
/// both in one hint.
unsafe fn insert_key_into_result_storage(
    items: *mut SetItemsStorage,
    key: crate::dictmultiobject::ObjectKey,
    hash: i64,
) -> Result<(), SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let key_slot = crate::gc_roots::pin_roots(&[key.0]);
    let index = set_result_lookup_store(items, crate::gc_roots::shadow_stack_get(key_slot), hash);
    if index == SET_LOOKUP_ERROR {
        return Err(SetUpdateError::Key(crate::dictmultiobject::DictKeyError));
    }
    if index == SET_LOOKUP_MEMORY {
        return Err(SetUpdateError::Memory);
    }
    if index >= 0 {
        return Ok(());
    }
    let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
    crate::rordereddict::ll_dict_setitem_lookup_done(&mut *items, hash as u64, -1, key, ());
    if crate::gc_hook::gc_alloc_failed_pending() {
        return Err(SetUpdateError::Memory);
    }
    set_items_write_barrier(items);
    Ok(())
}

/// `AbstractUnwrappedSetStrategy._difference_unwrapped` on `ObjectSetStrategy`.
unsafe fn object_difference_unwrapped(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let d_this_box = object_set_storage_ptr(&*(w_set as *const W_SetObject)) as PyObjectRef;
    let d_other_box = object_set_storage_ptr(&*(w_other as *const W_SetObject)) as PyObjectRef;
    let base = crate::gc_roots::pin_roots(&[w_set, w_other, d_this_box, d_other_box]);
    let result_box = OBJECT_SET_STRATEGY.get_empty_storage();
    if crate::gc_hook::gc_alloc_failed_pending() && result_box.is_null() {
        return Err(SetUpdateError::Memory);
    }
    let result_slot = crate::gc_roots::publish_roots(&[result_box as PyObjectRef]);
    crate::gc_roots::normalize_roots(base, 5);
    let d_this_slot = base + 2;
    let d_other_slot = base + 3;
    let mut from = 0;
    loop {
        let d_this = crate::gc_roots::shadow_stack_get(d_this_slot) as *mut SetItemsStorage;
        let Some(slot) = (*d_this).next_valid_slot(from) else {
            break;
        };
        let Some(&key) = (*d_this).slot_key(slot) else {
            break;
        };
        let Some(stored_hash) = (*d_this).slot_hash(slot) else {
            break;
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key_slot = crate::gc_roots::pin_roots(&[key.0]);
        let d_other = crate::gc_roots::shadow_stack_get(d_other_slot) as *mut SetItemsStorage;
        let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
        if !object_storage_contains_key(d_other, key, stored_hash as i64)
            .map_err(SetUpdateError::Key)?
        {
            let result_box = crate::gc_roots::shadow_stack_get(result_slot) as *mut SetItemsStorage;
            let key =
                crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
            insert_key_into_result_storage(result_box, key, stored_hash as i64)?;
        }
        from = slot + 1;
    }
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as GCREF;
    let len = (*(result_box as *const SetItemsStorage)).len();
    Ok((result_box, len))
}

/// `AbstractUnwrappedSetStrategy._difference_wrapped` on `ObjectSetStrategy`.
unsafe fn object_difference_wrapped(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let d_set_box = object_set_storage_ptr(&*(w_set as *const W_SetObject)) as PyObjectRef;
    let base = crate::gc_roots::pin_roots(&[w_set, w_other, d_set_box]);
    let result_box = OBJECT_SET_STRATEGY.get_empty_storage();
    if crate::gc_hook::gc_alloc_failed_pending() && result_box.is_null() {
        return Err(SetUpdateError::Memory);
    }
    let result_slot = crate::gc_roots::publish_roots(&[result_box as PyObjectRef]);
    crate::gc_roots::normalize_roots(base, 4);
    let other_slot = base + 1;
    let d_set_slot = base + 2;
    let mut from = 0;
    loop {
        let d_set = crate::gc_roots::shadow_stack_get(d_set_slot) as *mut SetItemsStorage;
        let Some(slot) = (*d_set).next_valid_slot(from) else {
            break;
        };
        let Some(&key) = (*d_set).slot_key(slot) else {
            break;
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key_slot = crate::gc_roots::pin_roots(&[key.0]);
        let other = crate::gc_roots::shadow_stack_get(other_slot);
        let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
        if !(*(other as *const W_SetObject))
            .strategy
            .has_key_w(other, key_obj)
            .map_err(SetUpdateError::Key)?
        {
            insert_w_into_result_storage(result_slot, key_slot)?;
        }
        from = slot + 1;
    }
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as GCREF;
    let len = (*(result_box as *const SetItemsStorage)).len();
    Ok((result_box, len))
}

/// `AbstractUnwrappedSetStrategy._intersect_unwrapped` on `ObjectSetStrategy`.
unsafe fn object_intersect_unwrapped(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let result_box = OBJECT_SET_STRATEGY.get_empty_storage();
    if crate::gc_hook::gc_alloc_failed_pending() && result_box.is_null() {
        return Err(SetUpdateError::Memory);
    }
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let w_other = crate::gc_roots::shadow_stack_get(base + 1);
    let d_this_box = object_set_storage_ptr(&*(w_set as *const W_SetObject)) as PyObjectRef;
    let d_other_box = object_set_storage_ptr(&*(w_other as *const W_SetObject)) as PyObjectRef;
    let tail_base =
        crate::gc_roots::publish_roots(&[d_this_box, d_other_box, result_box as PyObjectRef]);
    crate::gc_roots::normalize_roots(base, 5);
    let d_this_slot = tail_base;
    let d_other_slot = tail_base + 1;
    let result_slot = tail_base + 2;
    let mut from = 0;
    loop {
        let d_this = crate::gc_roots::shadow_stack_get(d_this_slot) as *mut SetItemsStorage;
        let Some(slot) = (*d_this).next_valid_slot(from) else {
            break;
        };
        let Some(&key) = (*d_this).slot_key(slot) else {
            break;
        };
        let Some(stored_hash) = (*d_this).slot_hash(slot) else {
            break;
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key_slot = crate::gc_roots::pin_roots(&[key.0]);
        let d_other = crate::gc_roots::shadow_stack_get(d_other_slot) as *mut SetItemsStorage;
        let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
        if object_storage_contains_key(d_other, key, stored_hash as i64)
            .map_err(SetUpdateError::Key)?
        {
            let result_box = crate::gc_roots::shadow_stack_get(result_slot) as *mut SetItemsStorage;
            let key =
                crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
            insert_key_into_result_storage(result_box, key, stored_hash as i64)?;
        }
        from = slot + 1;
    }
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as GCREF;
    let len = (*(result_box as *const SetItemsStorage)).len();
    Ok((result_box, len))
}

/// `AbstractUnwrappedSetStrategy._intersect_wrapped` on `ObjectSetStrategy`.
unsafe fn object_intersect_wrapped(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<(GCREF, usize), SetUpdateError> {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other]);
    let result_box = OBJECT_SET_STRATEGY.get_empty_storage();
    if crate::gc_hook::gc_alloc_failed_pending() && result_box.is_null() {
        return Err(SetUpdateError::Memory);
    }
    let w_set = crate::gc_roots::shadow_stack_get(base);
    let d_set_box = object_set_storage_ptr(&*(w_set as *const W_SetObject)) as PyObjectRef;
    let tail_base = crate::gc_roots::publish_roots(&[d_set_box, result_box as PyObjectRef]);
    crate::gc_roots::normalize_roots(base, 4);
    let other_slot = base + 1;
    let d_set_slot = tail_base;
    let result_slot = tail_base + 1;
    let mut from = 0;
    loop {
        let d_set = crate::gc_roots::shadow_stack_get(d_set_slot) as *mut SetItemsStorage;
        let Some(slot) = (*d_set).next_valid_slot(from) else {
            break;
        };
        let Some(&key) = (*d_set).slot_key(slot) else {
            break;
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key_slot = crate::gc_roots::pin_roots(&[key.0]);
        let other = crate::gc_roots::shadow_stack_get(other_slot);
        let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
        if (*(other as *const W_SetObject))
            .strategy
            .has_key_w(other, key_obj)
            .map_err(SetUpdateError::Key)?
        {
            let result_box = crate::gc_roots::shadow_stack_get(result_slot) as *mut SetItemsStorage;
            let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
            let (obj_key, hash) =
                crate::dictmultiobject::object_key_for_checked(result_box, key_obj)
                    .map_err(SetUpdateError::Hash)?;
            let result_box = crate::gc_roots::shadow_stack_get(result_slot) as *mut SetItemsStorage;
            insert_key_into_result_storage(result_box, obj_key, hash)?;
        }
        from = slot + 1;
    }
    let result_box = crate::gc_roots::shadow_stack_get(result_slot) as GCREF;
    let len = (*(result_box as *const SetItemsStorage)).len();
    Ok((result_box, len))
}

/// `rordereddict.py ll_dict_contains_with_hash` on a caller-captured and
/// caller-pinned `ObjectSetStrategy` table box.
unsafe fn object_storage_contains_key(
    items: *mut SetItemsStorage,
    key: crate::dictmultiobject::ObjectKey,
    hash: i64,
) -> Result<bool, crate::dictmultiobject::DictKeyError> {
    if let Some(result) = callback_free_set_op(|| (*items).contains_with_hash(hash as u64, &key)) {
        return result;
    }
    let (found, _) = scan_set_key_reentrant(items, key, hash, crate::rordereddict::FLAG_LOOKUP)?;
    Ok(found.is_some())
}

/// `AbstractUnwrappedSetStrategy._issubset_unwrapped` on `ObjectSetStrategy`.
///
/// Both storage boxes are captured and pinned up front so a reentrant `__eq__`
/// clearing either set cannot drop the tables mid-walk.
unsafe fn object_issubset_unwrapped(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError> {
    let d_set_box = object_set_storage_ptr(&*(w_set as *const W_SetObject)) as PyObjectRef;
    let d_other_box = object_set_storage_ptr(&*(w_other as *const W_SetObject)) as PyObjectRef;
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other, d_set_box, d_other_box]);
    let d_set_slot = base + 2;
    let d_other_slot = base + 3;
    let mut from = 0;
    loop {
        let d_set = crate::gc_roots::shadow_stack_get(d_set_slot) as *mut SetItemsStorage;
        let Some(slot) = (*d_set).next_valid_slot(from) else {
            return Ok(true);
        };
        let Some(key) = (*d_set).slot_key(slot).copied() else {
            return Ok(true);
        };
        let Some(stored_hash) = (*d_set).slot_hash(slot) else {
            return Ok(true);
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key_slot = crate::gc_roots::pin_roots(&[key.0]);
        let d_other = crate::gc_roots::shadow_stack_get(d_other_slot) as *mut SetItemsStorage;
        let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
        if !object_storage_contains_key(d_other, key, stored_hash as i64)? {
            return Ok(false);
        }
        from = slot + 1;
    }
}

/// `AbstractUnwrappedSetStrategy._isdisjoint_unwrapped` on `ObjectSetStrategy`.
///
/// Both storage boxes are captured and pinned up front so a reentrant `__eq__`
/// clearing either set cannot drop the tables mid-walk.
unsafe fn object_isdisjoint_unwrapped(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError> {
    let d_set_box = object_set_storage_ptr(&*(w_set as *const W_SetObject)) as PyObjectRef;
    let d_other_box = object_set_storage_ptr(&*(w_other as *const W_SetObject)) as PyObjectRef;
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other, d_set_box, d_other_box]);
    let d_set_slot = base + 2;
    let d_other_slot = base + 3;
    let mut from = 0;
    loop {
        let d_set = crate::gc_roots::shadow_stack_get(d_set_slot) as *mut SetItemsStorage;
        let Some(slot) = (*d_set).next_valid_slot(from) else {
            return Ok(true);
        };
        let Some(key) = (*d_set).slot_key(slot).copied() else {
            return Ok(true);
        };
        let Some(stored_hash) = (*d_set).slot_hash(slot) else {
            return Ok(true);
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key_slot = crate::gc_roots::pin_roots(&[key.0]);
        let d_other = crate::gc_roots::shadow_stack_get(d_other_slot) as *mut SetItemsStorage;
        let key = crate::dictmultiobject::ObjectKey(crate::gc_roots::shadow_stack_get(key_slot));
        if object_storage_contains_key(d_other, key, stored_hash as i64)? {
            return Ok(false);
        }
        from = slot + 1;
    }
}

/// `AbstractUnwrappedSetStrategy._issubset_wrapped` on `ObjectSetStrategy`.
unsafe fn object_issubset_wrapped(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError> {
    let d_set_box = object_set_storage_ptr(&*(w_set as *const W_SetObject)) as PyObjectRef;
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other, d_set_box]);
    let other_slot = base + 1;
    let d_set_slot = base + 2;
    let mut from = 0;
    loop {
        let d_set = crate::gc_roots::shadow_stack_get(d_set_slot) as *mut SetItemsStorage;
        let Some(slot) = (*d_set).next_valid_slot(from) else {
            return Ok(true);
        };
        let Some(key) = (*d_set).slot_key(slot).copied() else {
            return Ok(true);
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key_slot = crate::gc_roots::pin_roots(&[key.0]);
        let other = crate::gc_roots::shadow_stack_get(other_slot);
        let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
        if !(*(other as *const W_SetObject))
            .strategy
            .has_key_w(other, key_obj)?
        {
            return Ok(false);
        }
        from = slot + 1;
    }
}

/// `AbstractUnwrappedSetStrategy._isdisjoint_wrapped` on `ObjectSetStrategy`.
unsafe fn object_isdisjoint_wrapped(
    w_set: PyObjectRef,
    w_other: PyObjectRef,
) -> Result<bool, crate::dictmultiobject::DictKeyError> {
    let d_set_box = object_set_storage_ptr(&*(w_set as *const W_SetObject)) as PyObjectRef;
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_other, d_set_box]);
    let other_slot = base + 1;
    let d_set_slot = base + 2;
    let mut from = 0;
    loop {
        let d_set = crate::gc_roots::shadow_stack_get(d_set_slot) as *mut SetItemsStorage;
        let Some(slot) = (*d_set).next_valid_slot(from) else {
            return Ok(true);
        };
        let Some(key) = (*d_set).slot_key(slot).copied() else {
            return Ok(true);
        };
        let _item_roots = crate::gc_roots::push_roots();
        let key_slot = crate::gc_roots::pin_roots(&[key.0]);
        let other = crate::gc_roots::shadow_stack_get(other_slot);
        let key_obj = crate::gc_roots::shadow_stack_get(key_slot);
        if (*(other as *const W_SetObject))
            .strategy
            .has_key_w(other, key_obj)?
        {
            return Ok(false);
        }
        from = slot + 1;
    }
}

/// `setobject.py UNROLL_CUTOFF`, the cutoff on
/// `get_storage_from_unwrapped_list`.
const SET_UNROLL_CUTOFF: usize = 5;

fn int_storage_from_unwrapped_iff(items: &[i64]) -> bool {
    majit_rlib::jit::loop_unrolling_heuristic(items, items.len(), SET_UNROLL_CUTOFF)
}

fn bytes_storage_from_unwrapped_iff(items: &[*const crate::bytesobject::BytesBlock]) -> bool {
    majit_rlib::jit::loop_unrolling_heuristic(items, items.len(), SET_UNROLL_CUTOFF)
}

fn ascii_storage_from_unwrapped_iff(
    items: &[*const crate::unicodeobject::UnicodeValueStorage],
) -> bool {
    majit_rlib::jit::loop_unrolling_heuristic(items, items.len(), SET_UNROLL_CUTOFF)
}

/// `AbstractUnwrappedSetStrategy.get_storage_from_unwrapped_list` for
/// plain ints. Duplicates collapse; the first insertion stays.
///
/// `get_empty_dict` then insert. `gc_alloc_storage_box` first so the
/// rdict is a GC object before the loop.
#[majit_macros::look_inside_iff(int_storage_from_unwrapped_iff)]
fn int_storage_from_unwrapped(items: &[i64]) -> (GCREF, usize) {
    let _roots = crate::gc_roots::push_roots();
    let storage =
        crate::gc_storage::gc_alloc_storage_box(IntSetStorage::new(), int_set_storage_gc_type_id());
    let _ = crate::gc_roots::pin_root(storage as PyObjectRef);
    let dict = unsafe { &mut *(storage as *mut IntSetStorage) };
    let idx_slot = dict.pin_indexes();
    for &item in items {
        dict.setitem(item, ());
        dict.reload_indexes_root(idx_slot);
    }
    let len = dict.len();
    (storage as GCREF, len)
}

/// `get_storage_from_unwrapped_list` for `bytes` blocks. The key is the
/// block `BytesSetStrategy.unwrap` stores, not a copy of its characters.
///
/// `get_empty_dict` then insert through `gc_alloc_storage_box`.
#[majit_macros::look_inside_iff(bytes_storage_from_unwrapped_iff)]
fn bytes_storage_from_unwrapped(items: &[*const crate::bytesobject::BytesBlock]) -> (GCREF, usize) {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::shadow_stack_len();
    for &item in items {
        let _ = crate::gc_roots::pin_root(item as PyObjectRef);
    }
    let storage = crate::gc_storage::gc_alloc_storage_box(
        BytesSetStorage::new(),
        bytes_set_storage_gc_type_id(),
    );
    let _ = crate::gc_roots::pin_root(storage as PyObjectRef);
    let dict = unsafe { &mut *(storage as *mut BytesSetStorage) };
    let idx_slot = dict.pin_indexes();
    for index in 0..items.len() {
        let block =
            crate::gc_roots::shadow_stack_get(base + index) as *mut crate::bytesobject::BytesBlock;
        dict.setitem(crate::dictmultiobject::BytesKey(block), ());
        dict.reload_indexes_root(idx_slot);
    }
    let len = dict.len();
    (storage as GCREF, len)
}

/// `get_storage_from_unwrapped_list` for ASCII rstrs.
///
/// One `publish_roots` per item (no query), then one `normalize_roots`.
/// Per-item `pin_root` would query after the first rstr and leave the rest
/// invisible. The pins stay up across `gc_alloc_storage_box`. `get_empty_dict`
/// then insert through that box.
#[majit_macros::look_inside_iff(ascii_storage_from_unwrapped_iff)]
fn ascii_storage_from_unwrapped(
    items: &[*const crate::unicodeobject::UnicodeValueStorage],
) -> (GCREF, usize) {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::shadow_stack_len();
    for &item in items {
        let _ = crate::gc_roots::publish_roots(&[item as PyObjectRef]);
    }
    crate::gc_roots::normalize_roots(base, items.len());
    let storage = crate::gc_storage::gc_alloc_storage_box(
        AsciiSetStorage::new(),
        ascii_set_storage_gc_type_id(),
    );
    let _ = crate::gc_roots::pin_root(storage as PyObjectRef);
    let dict = unsafe { &mut *(storage as *mut AsciiSetStorage) };
    let idx_slot = dict.pin_indexes();
    for index in 0..items.len() {
        let block =
            crate::gc_roots::shadow_stack_get(base + index) as *mut crate::unicodeobject::Utf8Str;
        dict.setitem(crate::celldict::StrKey(block), ());
        dict.reload_indexes_root(idx_slot);
    }
    let len = dict.len();
    (storage as GCREF, len)
}

/// Publish unwrapped storage. `sstorage` lands before the strategy, the
/// same order as `switch_empty_to`. The frozenset hash cache is left
/// alone: `set_strategy_and_setdata` assigns strategy and storage only.
///
/// # Safety
/// `obj` must be a live `W_SetObject`. Caller holds `w_set_lock`.
/// `storage` must be the box for `strategy_ref`.
unsafe fn publish_set_listview_storage(
    obj: PyObjectRef,
    storage: GCREF,
    strategy_ref: &'static SetStrategyRef,
    len: usize,
) {
    {
        let set = &mut *(obj as *mut W_SetObject);
        set.sstorage = storage;
        set.strategy = strategy_ref;
        set.set_len_relaxed(len);
    }
    set_write_barrier(obj);
}

/// Install `IntegerSetStrategy` from `listview_int`, including `[]`.
///
/// The box is pinned before `w_set_lock`. `gc_alloc_storage_box` is old-gen,
/// and a contended stripe parks in `before_external_block`; mark-sweep
/// reclaims a box that is not yet stored in `sstorage` (`IntArray::pin_block`
/// is the same bracket).
///
/// # Safety
/// `obj` must be a live `W_SetObject`.
pub unsafe fn w_set_install_int_items(obj: PyObjectRef, items: &[i64]) {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let (storage, len) = int_storage_from_unwrapped(items);
    let storage_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(storage as PyObjectRef);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let _guard = w_set_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let storage = crate::gc_roots::shadow_stack_get(storage_slot) as GCREF;
    publish_set_listview_storage(obj, storage, integer_set_strategy_ref(), len);
}

/// Install `BytesSetStrategy` from `listview_bytes`, including `[]`.
///
/// # Safety
/// `obj` must be a live `W_SetObject`. Each pointer must be a live
/// `BytesBlock` or the slice must be empty.
pub unsafe fn w_set_install_bytes_items(
    obj: PyObjectRef,
    items: &[*const crate::bytesobject::BytesBlock],
) {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let (storage, len) = bytes_storage_from_unwrapped(items);
    let storage_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(storage as PyObjectRef);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let _guard = w_set_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let storage = crate::gc_roots::shadow_stack_get(storage_slot) as GCREF;
    publish_set_listview_storage(obj, storage, bytes_set_strategy_ref(), len);
}

/// Install `AsciiSetStrategy` from `listview_ascii`, including `[]`.
///
/// The set and every rstr are one `publish_roots` before
/// `normalize_roots`. `listview_ascii` on a `str` returns fresh nursery
/// rstrs (`alloc_utf8_payload`); `pin_root` on the set alone would query
/// before those rstrs were roots. The box is pinned before `w_set_lock`.
///
/// # Safety
/// `obj` must be a live `W_SetObject`. Each pointer must be a live rstr
/// or the slice must be empty.
pub unsafe fn w_set_install_ascii_items(
    obj: PyObjectRef,
    items: &[*const crate::unicodeobject::UnicodeValueStorage],
) {
    let _roots = crate::gc_roots::push_roots();
    let mut published = Vec::with_capacity(1 + items.len());
    published.push(obj);
    for &item in items {
        published.push(item as PyObjectRef);
    }
    let base = crate::gc_roots::publish_roots(&published);
    crate::gc_roots::normalize_roots(base, published.len());
    let mut live = Vec::with_capacity(items.len());
    for index in 0..items.len() {
        live.push(crate::gc_roots::shadow_stack_get(base + 1 + index)
            as *const crate::unicodeobject::UnicodeValueStorage);
    }
    let (storage, len) = ascii_storage_from_unwrapped(&live);
    let storage_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(storage as PyObjectRef);
    let obj = crate::gc_roots::shadow_stack_get(base);
    let _guard = w_set_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(base);
    let storage = crate::gc_roots::shadow_stack_get(storage_slot) as GCREF;
    publish_set_listview_storage(obj, storage, ascii_set_strategy_ref(), len);
}

/// `IntegerSetStrategy.listview_int`. `None` unless the strategy is
/// integer and the box is present. An empty integer set is `Some([])`.
///
/// # Safety
/// `obj` must be null or a live set or frozenset.
pub unsafe fn w_set_listview_int(obj: PyObjectRef) -> Option<Vec<i64>> {
    if obj.is_null() || !is_set_or_frozenset(obj) {
        return None;
    }
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _guard = w_set_lock(obj);
    let set = &*(crate::gc_roots::shadow_stack_get(obj_slot) as *const W_SetObject);
    if set.strategy.kind != SetStrategyKind::Int || set.sstorage.is_null() {
        return None;
    }
    let storage = &*(set.sstorage as *const IntSetStorage);
    // Walk the slots by index (`_ll_dictnext`), as the ll dict's keys() does.
    let mut keys = Vec::with_capacity(storage.len());
    let mut slot = crate::rordereddict::ll_dictnext(storage, 0);
    while slot >= 0 {
        if let Some(key) = storage.slot_key(slot as usize) {
            keys.push(*key);
        }
        slot = crate::rordereddict::ll_dictnext(storage, slot as usize + 1);
    }
    Some(keys)
}

/// `BytesSetStrategy.listview_bytes`.
///
/// # Safety
/// `obj` must be null or a live set or frozenset.
pub unsafe fn w_set_listview_bytes(
    obj: PyObjectRef,
) -> Option<Vec<*const crate::bytesobject::BytesBlock>> {
    if obj.is_null() || !is_set_or_frozenset(obj) {
        return None;
    }
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _guard = w_set_lock(obj);
    let set = &*(crate::gc_roots::shadow_stack_get(obj_slot) as *const W_SetObject);
    if set.strategy.kind != SetStrategyKind::Bytes || set.sstorage.is_null() {
        return None;
    }
    let storage = &*(set.sstorage as *const BytesSetStorage);
    // Walk the slots by index (`_ll_dictnext`), as the ll dict's keys() does.
    let mut keys = Vec::with_capacity(storage.len());
    let mut slot = crate::rordereddict::ll_dictnext(storage, 0);
    while slot >= 0 {
        if let Some(key) = storage.slot_key(slot as usize) {
            keys.push(key.0 as *const crate::bytesobject::BytesBlock);
        }
        slot = crate::rordereddict::ll_dictnext(storage, slot as usize + 1);
    }
    Some(keys)
}

/// `AsciiSetStrategy.listview_ascii`.
///
/// # Safety
/// `obj` must be null or a live set or frozenset.
pub unsafe fn w_set_listview_ascii(
    obj: PyObjectRef,
) -> Option<Vec<*const crate::unicodeobject::UnicodeValueStorage>> {
    if obj.is_null() || !is_set_or_frozenset(obj) {
        return None;
    }
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _guard = w_set_lock(obj);
    let set = &*(crate::gc_roots::shadow_stack_get(obj_slot) as *const W_SetObject);
    if set.strategy.kind != SetStrategyKind::Ascii || set.sstorage.is_null() {
        return None;
    }
    let storage = &*(set.sstorage as *const AsciiSetStorage);
    // Walk the slots by index (`_ll_dictnext`), as the ll dict's keys() does.
    let mut keys = Vec::with_capacity(storage.len());
    let mut slot = crate::rordereddict::ll_dictnext(storage, 0);
    while slot >= 0 {
        if let Some(key) = storage.slot_key(slot as usize) {
            keys.push(key.0 as *const crate::unicodeobject::UnicodeValueStorage);
        }
        slot = crate::rordereddict::ll_dictnext(storage, slot as usize + 1);
    }
    Some(keys)
}

/// `objspace.py listview_bytes` for an exact list or an exact dict.
/// Bytes objects are not a list of bytes (`listview_bytes` returns
/// `None` for `W_BytesObject`).
unsafe fn listview_bytes_of(
    obj: PyObjectRef,
) -> Option<Vec<*const crate::bytesobject::BytesBlock>> {
    if unsafe { crate::is_exact_list(obj) } {
        return unsafe { crate::listobject::w_list_getitems_bytes(obj) };
    }
    if unsafe { crate::is_exact_type(obj, &crate::DICT_TYPE) } {
        crate::dictmultiobject::lock_dict_refs!(_dict_guard, obj);
        let dict = unsafe { &*(obj as *const crate::dictmultiobject::W_DictObject) };
        if dict.dstrategy.strategy_kind() != crate::dictmultiobject::StrategyKind::Bytes
            || dict.dstorage.is_null()
        {
            return None;
        }
        let storage = unsafe { crate::dictmultiobject::w_dict_bytes_storage(obj) };
        // rordereddict.py `ll_dict_keys` / dictmultiobject.py
        // `BytesDictStrategy.listview_bytes`: walk the live slots by index
        // (`_ll_dictnext`) and append each key.
        let mut keys = Vec::with_capacity(storage.len());
        let mut slot = crate::rordereddict::ll_dictnext(storage, 0);
        while slot >= 0 {
            if let Some((key, _)) = storage.get_slot(slot as usize) {
                keys.push(key.0 as *const crate::bytesobject::BytesBlock);
            }
            slot = crate::rordereddict::ll_dictnext(storage, slot as usize + 1);
        }
        return Some(keys);
    }
    None
}

/// `objspace.py listview_ascii` for an exact list, set, frozenset or `str`.
/// `UnicodeDictStrategy` has no `listview_ascii`.
///
/// # Safety
/// `obj` must be a live object.
pub unsafe fn listview_ascii_of(
    obj: PyObjectRef,
) -> Option<Vec<*const crate::unicodeobject::UnicodeValueStorage>> {
    if unsafe { crate::is_exact_list(obj) } {
        return unsafe { crate::listobject::w_list_getitems_ascii(obj) };
    }
    if unsafe {
        crate::is_exact_type(obj, &crate::SET_TYPE)
            || crate::is_exact_type(obj, &crate::FROZENSET_TYPE)
    } {
        return unsafe { w_set_listview_ascii(obj) };
    }
    if unsafe { crate::is_exact_type(obj, &crate::STR_TYPE) } {
        return unsafe { crate::w_unicode_listview_ascii(obj) };
    }
    None
}

/// `objspace.py listview_int` for an exact list, an exact dict, or an
/// exact `bytes` (`W_BytesObject.listview_int` / `_create_list_from_bytes`).
/// A bytes subclass is not this arm.
unsafe fn listview_int_of(obj: PyObjectRef) -> Option<Vec<i64>> {
    if unsafe { crate::is_exact_list(obj) } {
        return unsafe { crate::listobject::w_list_getitems_int(obj) };
    }
    if unsafe { crate::is_exact_type(obj, &crate::DICT_TYPE) } {
        crate::dictmultiobject::lock_dict_refs!(_dict_guard, obj);
        let dict = unsafe { &*(obj as *const crate::dictmultiobject::W_DictObject) };
        if dict.dstrategy.strategy_kind() != crate::dictmultiobject::StrategyKind::Int
            || dict.dstorage.is_null()
        {
            return None;
        }
        let storage = unsafe { crate::dictmultiobject::w_dict_int_storage(obj) };
        // Walk the slots by index (`_ll_dictnext`), as the ll dict's keys() does.
        let mut keys = Vec::with_capacity(storage.len());
        let mut slot = crate::rordereddict::ll_dictnext(storage, 0);
        while slot >= 0 {
            if let Some((key, _)) = storage.get_slot(slot as usize) {
                keys.push(*key);
            }
            slot = crate::rordereddict::ll_dictnext(storage, slot as usize + 1);
        }
        return Some(keys);
    }
    if unsafe { crate::is_exact_type(obj, &crate::BYTES_TYPE) } {
        let data = unsafe { crate::w_bytes_data(obj) };
        // Index loop over the bytes, as `_create_list_from_bytes` does.
        let mut ints = Vec::with_capacity(data.len());
        let mut i = 0;
        while i < data.len() {
            ints.push(i64::from(data[i]));
            i += 1;
        }
        return Some(ints);
    }
    None
}

/// `set_strategy_and_setdata` for one exact list: `getitems_bytes`, then
/// `getitems_ascii`, then `getitems_int`. `Some([])` installs that
/// strategy. `None` from every probe leaves the set untouched.
///
/// # Safety
/// `w_set` must be a live set or frozenset. `w_list` must be a live list
/// (a subclass shares the `W_ListObject` prefix).
pub unsafe fn w_set_init_from_list_storage(w_set: PyObjectRef, w_list: PyObjectRef) -> bool {
    if w_set.is_null() || w_list.is_null() {
        return false;
    }
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_list]);
    if let Some(items) =
        crate::listobject::w_list_getitems_bytes(crate::gc_roots::shadow_stack_get(base + 1))
    {
        w_set_install_bytes_items(crate::gc_roots::shadow_stack_get(base), &items);
        return true;
    }
    if let Some(items) =
        crate::listobject::w_list_getitems_ascii(crate::gc_roots::shadow_stack_get(base + 1))
    {
        w_set_install_ascii_items(crate::gc_roots::shadow_stack_get(base), &items);
        return true;
    }
    if let Some(items) =
        crate::listobject::w_list_getitems_int(crate::gc_roots::shadow_stack_get(base + 1))
    {
        w_set_install_int_items(crate::gc_roots::shadow_stack_get(base), &items);
        return true;
    }
    false
}

/// `setobject.py set_strategy_and_setdata` listview arm.
///
/// Order is `listview_bytes`, `listview_ascii`, `listview_int`. An empty
/// view installs that strategy (`set(b"")` is an empty
/// `IntegerSetStrategy`, `set("")` is an empty `AsciiSetStrategy`).
/// Exact list, exact dict, exact bytes, and exact ASCII `str` are the
/// probes in `objspace.py`. A set operand is copied by the caller before
/// this runs. Returns false when every probe is `None`.
///
/// # Safety
/// `w_set` must be a live set or frozenset. `w_iterable` must be a live
/// object.
pub unsafe fn w_set_init_from_listview(w_set: PyObjectRef, w_iterable: PyObjectRef) -> bool {
    if w_set.is_null() || w_iterable.is_null() {
        return false;
    }
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_set, w_iterable]);
    if let Some(items) = listview_bytes_of(crate::gc_roots::shadow_stack_get(base + 1)) {
        w_set_install_bytes_items(crate::gc_roots::shadow_stack_get(base), &items);
        return true;
    }
    if let Some(items) = listview_ascii_of(crate::gc_roots::shadow_stack_get(base + 1)) {
        w_set_install_ascii_items(crate::gc_roots::shadow_stack_get(base), &items);
        return true;
    }
    if let Some(items) = listview_int_of(crate::gc_roots::shadow_stack_get(base + 1)) {
        w_set_install_int_items(crate::gc_roots::shadow_stack_get(base), &items);
        return true;
    }
    false
}

/// `EmptyListStrategy._extend_from_iterable` when the iterable is a
/// builtin set. `unpackiterable_int` installs only a non-empty int view
/// (`if lst`). `listview_bytes` and `listview_ascii` install an empty
/// view. A receiver that is no longer `Empty` or `Size`, and a set with
/// no view, return false so the caller keeps its snapshot.
///
/// The set lock inside the listview helper is released before the list
/// lock in the install.
///
/// # Safety
/// `list` must be a live list. `set` must be a live set or frozenset.
pub unsafe fn w_list_try_extend_empty_from_set(list: PyObjectRef, set: PyObjectRef) -> bool {
    if list.is_null() || set.is_null() {
        return false;
    }
    if !matches!(
        crate::listobject::w_list_strategy(list),
        crate::listobject::ListStrategy::Empty | crate::listobject::ListStrategy::Size
    ) {
        return false;
    }
    // Each listview helper takes the set stripe. A contended acquire parks
    // in `before_external_block`, so both operands are reloaded after the
    // view and before the matching install.
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[list, set]);
    if let Some(ints) = w_set_listview_int(crate::gc_roots::shadow_stack_get(base + 1))
        && !ints.is_empty()
        && crate::listobject::w_list_install_int_items(
            crate::gc_roots::shadow_stack_get(base),
            &ints,
        )
    {
        return true;
    }
    if let Some(blocks) = w_set_listview_bytes(crate::gc_roots::shadow_stack_get(base + 1))
        && crate::listobject::w_list_install_bytes_items(
            crate::gc_roots::shadow_stack_get(base),
            &blocks,
        )
    {
        return true;
    }
    if let Some(chars) = w_set_listview_ascii(crate::gc_roots::shadow_stack_get(base + 1))
        && crate::listobject::w_list_install_ascii_items(
            crate::gc_roots::shadow_stack_get(base),
            &chars,
        )
    {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dictmultiobject::DictKeyError;
    use crate::intobject::w_int_new;

    fn shell_words(ptr: crate::gc_hook::GCREF) -> (i64, i64) {
        unsafe {
            let base = ptr as *const i64;
            (*base, *base.add(1))
        }
    }

    #[test]
    fn set_strategy_result_shells_keep_payload_words() {
        let ok_false = super::set_strategy_bool_shell(Ok(false));
        let ok_true = super::set_strategy_bool_shell(Ok(true));
        let err_dict = super::set_strategy_bool_shell(Err(DictKeyError));

        assert_ne!(ok_true, ok_false);
        assert_ne!(err_dict, ok_true);

        assert_eq!(shell_words(ok_false), (0, 0));
        assert_eq!(shell_words(ok_true), (0, 1));
        let (discriminant, payload) = shell_words(err_dict);
        assert_eq!(discriminant, 1);
        assert_eq!(
            payload as usize as *const DictKeyError,
            std::ptr::from_ref(&super::DICT_KEY_ERROR_UNIT)
        );
    }

    unsafe fn test_hash_int(obj: PyObjectRef) -> i64 {
        // Bool is not a plain int (`is_plain_int1`). A str must not be
        // read as `W_IntObject`. Exact ints hash to their value here;
        // production `hash_w` is `intobject.py _hash_int`. Bytes and str
        // hash by content, the way `hash_w` does, so a wrapped key's
        // digest can be compared with `space_hash_w`.
        if crate::is_bool(obj) {
            return crate::w_bool_get_value(obj) as i64;
        }
        if crate::py_type_check(obj, &crate::INT_TYPE) {
            return crate::w_int_get_value(obj);
        }
        if crate::is_exact_type(obj, &crate::BYTES_TYPE) {
            return hash_test_bytes(crate::w_bytes_data(obj));
        }
        if crate::is_str(obj) {
            return hash_test_bytes(crate::w_str_get_wtf8(obj).as_bytes());
        }
        0
    }

    fn hash_test_bytes(bytes: &[u8]) -> i64 {
        let mut hash: i64 = 0x345678;
        for &byte in bytes {
            hash = hash.wrapping_mul(1_000_003).wrapping_add(byte as i64);
        }
        if hash == -1 { -2 } else { hash }
    }

    unsafe fn test_hash_str(_ptr: *const u8, _len: usize) -> i64 {
        0
    }

    fn install_test_hash_hook() -> crate::dict_callbacks::ObjectCallbacksTestGuard {
        crate::interp_exceptions::install_test_rpyexc();
        crate::dict_callbacks::object_callbacks_test_slots(
            crate::dict_callbacks::ObjectCallbackTestSlots {
                hash_w: Some(test_hash_int),
                hash_str: Some(test_hash_str),
                ..Default::default()
            },
        )
    }

    fn test_hash_slots() -> crate::dict_callbacks::ObjectCallbackTestSlots {
        crate::dict_callbacks::ObjectCallbackTestSlots {
            hash_w: Some(test_hash_int),
            hash_str: Some(test_hash_str),
            ..Default::default()
        }
    }

    #[test]
    fn add_dedupes() {
        crate::interp_exceptions::install_test_rpyexc();
        unsafe fn always_raise_hash(obj: PyObjectRef) -> i64 {
            crate::interp_exceptions::rpyexc_raise(obj);
            0
        }
        unsafe fn hash_str(_ptr: *const u8, _len: usize) -> i64 {
            0
        }
        let _hooks = crate::dict_callbacks::object_callbacks_test_slots(
            crate::dict_callbacks::ObjectCallbackTestSlots {
                hash_w: Some(always_raise_hash),
                hash_str: Some(hash_str),
                ..Default::default()
            },
        );
        let s = w_set_new();
        unsafe {
            assert_eq!(
                (*(s as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Empty
            );
            assert_eq!(w_set_add_checked(s, w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(s, w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(s, w_int_new(2)), SET_ADD_OK);
            assert_eq!(
                (*(s as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Int
            );
            assert_eq!(w_set_len(s), 2);
            assert!(!crate::interp_exceptions::rpyexc_occurred());
        }
        _hooks.set_slots(test_hash_slots());
        unsafe {
            assert!(w_set_contains(s, w_int_new(1)));
            assert!(w_set_contains(s, w_int_new(2)));
            assert!(!w_set_contains(s, w_int_new(3)));
        }
    }

    #[test]
    fn plain_int_hit_does_not_insert() {
        let _hooks = install_test_hash_hook();
        let s = w_set_new();
        let one = w_int_new(1);
        assert_eq!(jit_int_set_has_key(s, 1), -1);
        unsafe {
            assert_eq!(w_set_add_checked(s, one), SET_ADD_OK);
        }
        assert_eq!(
            unsafe { (*(s as *const W_SetObject)).strategy.kind },
            SetStrategyKind::Int
        );
        assert_eq!(jit_int_set_has_key(s, 1), 1);
        assert_eq!(jit_int_set_has_key(s, 2), 0);
        assert_eq!(unsafe { w_set_len(s) }, 1);
        unsafe {
            assert_eq!(w_set_add_checked(s, w_int_new(2)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(s, w_int_new(2)), SET_ADD_OK);
        }
        assert_eq!(jit_int_set_has_key(s, 2), 1);
        assert_eq!(unsafe { w_set_len(s) }, 2);
        unsafe { w_set_add(s, crate::w_bool_from(true)) };
        assert_eq!(
            unsafe { (*(s as *const W_SetObject)).strategy.kind },
            SetStrategyKind::Object
        );
        assert_eq!(jit_int_set_has_key(s, 1), -1);
        assert_eq!(unsafe { w_set_len(s) }, 2);
    }

    #[test]
    fn ordinary_add_tags_hash_and_eq_failures() {
        crate::interp_exceptions::install_test_rpyexc();
        let _hooks = crate::dict_callbacks::object_callbacks_test_slots(
            crate::dict_callbacks::ObjectCallbackTestSlots {
                compares_by_identity: Some(compares_by_identity_yes_only),
                ..Default::default()
            },
        );
        let w_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
        unsafe fn raising_hash(obj: PyObjectRef) -> i64 {
            crate::interp_exceptions::rpyexc_raise(obj);
            0
        }
        unsafe fn hash_str(_ptr: *const u8, _len: usize) -> i64 {
            0
        }
        _hooks.set_hash_w(Some(raising_hash));
        _hooks.set_hash_str(Some(hash_str));
        unsafe {
            let inst = crate::w_instance_new(w_type);
            let s = w_set_new();
            let err = w_set_add_checked(s, inst);
            assert_eq!(err, SET_ADD_HASH);
            assert!(crate::interp_exceptions::rpyexc_occurred());
            let _ = crate::interp_exceptions::rpyexc_fetch();
            assert!(!crate::interp_exceptions::rpyexc_occurred());
            assert_eq!(w_set_len(s), 0);
        }

        unsafe fn constant_hash(_obj: PyObjectRef) -> i64 {
            42
        }
        unsafe fn raising_eq(a: PyObjectRef, _b: PyObjectRef) -> bool {
            crate::interp_exceptions::rpyexc_raise(a);
            false
        }
        _hooks.set_hash_w(Some(constant_hash));
        _hooks.set_eq_w(Some(raising_eq));
        unsafe {
            let a = crate::w_instance_new(w_type);
            let b = crate::w_instance_new(w_type);
            let s = w_set_new();
            assert_eq!(w_set_add_checked(s, a), SET_ADD_OK);
            assert_eq!(w_set_len(s), 1);
            let err = w_set_add_checked(s, b);
            assert_eq!(err, SET_ADD_KEY);
            assert!(crate::interp_exceptions::rpyexc_occurred());
            let _ = crate::interp_exceptions::rpyexc_fetch();
            assert!(!crate::interp_exceptions::rpyexc_occurred());
            assert_eq!(w_set_len(s), 1);
        }
        _hooks.set_eq_w(None);
        _hooks.set_slots(test_hash_slots());
    }

    #[test]
    fn digest_insert_does_not_call_hash_hook() {
        crate::interp_exceptions::install_test_rpyexc();
        unsafe fn always_raise(obj: PyObjectRef) -> i64 {
            crate::interp_exceptions::rpyexc_raise(obj);
            0
        }
        unsafe fn hash_str(_ptr: *const u8, _len: usize) -> i64 {
            0
        }
        let _hooks = crate::dict_callbacks::object_callbacks_test_slots(
            crate::dict_callbacks::ObjectCallbackTestSlots {
                hash_w: Some(always_raise),
                hash_str: Some(hash_str),
                ..Default::default()
            },
        );
        unsafe {
            let s = w_set_new();
            assert!(w_set_add_hashed_checked(s, w_int_new(1), 1).is_ok());
            assert_eq!(
                (*(s as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Int
            );
            assert_eq!(w_set_len(s), 1);
            assert!(!crate::interp_exceptions::rpyexc_occurred());
        }

        _hooks.set_compares_by_identity(Some(compares_by_identity_yes_only));
        let w_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
        unsafe fn raise_non_int(obj: PyObjectRef) -> i64 {
            if crate::is_bool(obj) {
                crate::interp_exceptions::rpyexc_raise(obj);
                return 0;
            }
            if crate::py_type_check(obj, &crate::INT_TYPE) {
                return crate::w_int_get_value(obj);
            }
            crate::interp_exceptions::rpyexc_raise(obj);
            0
        }
        _hooks.set_hash_w(Some(raise_non_int));
        unsafe {
            let s = w_set_new();
            assert!(w_set_add_hashed_checked(s, w_int_new(1), 1).is_ok());
            let inst = crate::w_instance_new(w_type);
            assert!(w_set_add_hashed_checked(s, inst, 99).is_ok());
            assert_eq!(
                (*(s as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Object
            );
            assert_eq!(w_set_len(s), 2);
            assert!(!crate::interp_exceptions::rpyexc_occurred());
        }
        _hooks.set_slots(test_hash_slots());
    }

    #[test]
    fn discard_from_the_front_keeps_later_members() {
        let _hooks = install_test_hash_hook();
        let s = w_set_new();
        unsafe {
            for i in 0..64 {
                w_set_add(s, w_int_new(i));
            }
            for i in 0..32 {
                assert!(w_set_discard(s, w_int_new(i)));
            }
            assert_eq!(w_set_len(s), 32);
            for i in 0..32 {
                assert!(!w_set_contains(s, w_int_new(i)));
            }
            for i in 32..64 {
                assert!(w_set_contains(s, w_int_new(i)));
            }
        }
    }

    #[test]
    fn frozenset_distinct_type() {
        let s = w_set_new();
        let fs = w_frozenset_new();
        unsafe {
            assert!(is_set(s));
            assert!(!is_frozenset(s));
            assert!(is_frozenset(fs));
            assert!(!is_set(fs));
        }
    }

    /// `typedef.py` `_getusercls(W_SetObject)`: a subclass instance is
    /// `W_SetObjectUser` carrying `SET_USER_TYPE` or `FROZENSET_USER_TYPE`.
    #[test]
    fn set_subclass_instance_carries_user_typeptr() {
        assert_eq!(W_SET_USER_GC_TYPE_ID, 166);
        assert_eq!(
            W_SET_OBJECT_SIZE,
            std::mem::offset_of!(W_SetObject, lifeline) + std::mem::size_of::<PyObjectRef>()
        );
        assert_eq!(
            W_SET_USER_OBJECT_SIZE,
            W_SET_OBJECT_SIZE
                + std::mem::size_of::<usize>()
                + std::mem::size_of::<*mut crate::object_array::ItemsBlock>()
        );
        let obj = w_set_new();
        unsafe {
            assert!(std::ptr::eq((*obj).ob_type, &SET_TYPE));
            assert!(is_set(obj));
            assert!(!is_frozenset(obj));
        }
        let obj = w_frozenset_new();
        unsafe {
            assert!(std::ptr::eq((*obj).ob_type, &FROZENSET_TYPE));
            assert!(is_frozenset(obj));
            assert!(!is_set(obj));
        }
        let obj = w_set_user_new_empty(get_instantiate(&SET_TYPE), false);
        unsafe {
            assert!(std::ptr::eq((*obj).ob_type, &SET_USER_TYPE));
            assert!(is_set(obj));
            assert!(!is_frozenset(obj));
            assert!(!crate::pyobject::is_exact_type(obj, &SET_TYPE));
            assert_eq!(w_set_len(obj), 0);
        }
        let obj = w_set_user_new_empty(get_instantiate(&FROZENSET_TYPE), true);
        unsafe {
            assert!(std::ptr::eq((*obj).ob_type, &FROZENSET_USER_TYPE));
            assert!(is_frozenset(obj));
            assert!(!is_set(obj));
            assert!(!crate::pyobject::is_exact_type(obj, &FROZENSET_TYPE));
            assert_eq!(w_set_len(obj), 0);
        }
    }

    #[test]
    fn fresh_set_is_empty_with_null_storage() {
        let s = w_set_new();
        let fs = w_frozenset_new();
        unsafe {
            let set = &*(s as *const W_SetObject);
            assert_eq!(set.strategy.kind, SetStrategyKind::Empty);
            assert!(set.sstorage.is_null());
            assert_eq!(w_set_len(s), 0);
            let frozen = &*(fs as *const W_SetObject);
            assert_eq!(frozen.strategy.kind, SetStrategyKind::Empty);
            assert!(frozen.sstorage.is_null());
            assert_eq!(w_set_len(fs), 0);
        }
    }

    #[test]
    fn first_plain_int_add_promotes_to_int() {
        let _hooks = install_test_hash_hook();
        let s = w_set_new();
        unsafe {
            w_set_add(s, w_int_new(1));
            let set = &*(s as *const W_SetObject);
            assert_eq!(set.strategy.kind, SetStrategyKind::Int);
            assert!(!set.sstorage.is_null());
            assert_eq!(w_set_len(s), 1);
            assert!(w_set_contains(s, w_int_new(1)));
        }
    }

    #[test]
    fn clear_returns_to_empty() {
        let _hooks = install_test_hash_hook();
        let s = w_set_new();
        unsafe {
            w_set_add(s, w_int_new(1));
            w_set_add(s, w_int_new(2));
            w_set_clear(s);
            let set = &*(s as *const W_SetObject);
            assert_eq!(set.strategy.kind, SetStrategyKind::Empty);
            assert!(set.sstorage.is_null());
            assert_eq!(w_set_len(s), 0);
            assert!(!w_set_contains(s, w_int_new(1)));
            // `EmptySetStrategy.clear` is a no-op.
            w_set_clear(s);
            assert_eq!(
                (*(s as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Empty
            );
            assert!((*(s as *const W_SetObject)).sstorage.is_null());
        }
    }

    #[test]
    fn discard_of_last_element_returns_to_empty() {
        let _hooks = install_test_hash_hook();
        let s = w_set_new();
        unsafe {
            w_set_add(s, w_int_new(1));
            w_set_add(s, w_int_new(2));
            assert!(w_set_discard(s, w_int_new(1)));
            assert_eq!(
                (*(s as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Int
            );
            assert!(w_set_discard(s, w_int_new(2)));
            let set = &*(s as *const W_SetObject);
            assert_eq!(set.strategy.kind, SetStrategyKind::Empty);
            assert!(set.sstorage.is_null());
            assert_eq!(w_set_len(s), 0);
        }
    }

    #[test]
    fn contains_and_discard_on_empty_are_false() {
        let _hooks = install_test_hash_hook();
        let s = w_set_new();
        unsafe {
            assert!(!w_set_contains(s, w_int_new(1)));
            assert!(!w_set_discard(s, w_int_new(1)));
            let set = &*(s as *const W_SetObject);
            assert_eq!(set.strategy.kind, SetStrategyKind::Empty);
            assert!(set.sstorage.is_null());
            assert!(w_set_popitem(s).is_none());
            assert!(w_set_next_slot(s, 0).is_none());
            assert!(w_set_key_at(s, 0).is_null());
            assert!(w_set_items(s).is_empty());
            assert!(w_set_stored_hashes(s).is_empty());
            assert_eq!(w_set_num_ever_used_items(s), 0);
            assert!(w_set_iterkey_at(s, 0).is_null());
            assert_eq!(w_set_iterkey_hash_at(s, 0), 0);
        }
    }

    #[test]
    fn empty_update_copy_and_difference_do_not_deref_null() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let empty = w_set_new();
            let other = w_set_new();
            w_set_add(other, w_int_new(7));
            assert!(w_set_update_from_set(empty, other).is_ok());
            assert_eq!(
                (*(empty as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Int
            );
            assert_eq!(w_set_len(empty), 1);
            assert!(w_set_contains(empty, w_int_new(7)));

            let empty2 = w_set_new();
            assert!(w_set_update_from_set(other, empty2).is_ok());
            assert_eq!(w_set_len(other), 1);
            assert_eq!(
                (*(other as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Int
            );

            let dst = w_set_new();
            w_set_add(dst, w_int_new(1));
            w_set_copy_storage_from(dst, empty2);
            assert_eq!(
                (*(dst as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Empty
            );
            assert!((*(dst as *const W_SetObject)).sstorage.is_null());
            assert_eq!(w_set_len(dst), 0);

            assert!(w_set_difference_update_from_set(other, empty2).is_ok());
            assert_eq!(w_set_len(other), 1);
            assert!(w_set_difference_update_from_set(empty2, other).is_ok());
            assert_eq!(
                (*(empty2 as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Empty
            );
            assert!((*(empty2 as *const W_SetObject)).sstorage.is_null());

            // `AbstractUnwrappedSetStrategy.popitem` keeps the strategy when
            // the dict underneath becomes empty.
            let popped = w_set_popitem(other);
            assert!(popped.is_some());
            assert_eq!(w_set_len(other), 0);
            assert_eq!(
                (*(other as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Int
            );
            assert!(!(*(other as *const W_SetObject)).sstorage.is_null());
            // Same storage (`s -= s`) is `my_dict.clear()`: the strategy and
            // the dict stay.
            w_set_add(other, w_int_new(5));
            let storage = (*(other as *const W_SetObject)).sstorage;
            assert!(w_set_difference_update_from_set(other, other).is_ok());
            assert_eq!(w_set_len(other), 0);
            assert_eq!(
                (*(other as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Int
            );
            assert_eq!((*(other as *const W_SetObject)).sstorage, storage);
        }
    }

    #[test]
    fn same_strategy_update_republishes_length_without_insert_result() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let dst = w_set_new();
            w_set_add(dst, w_int_new(1));
            w_set_add(dst, w_int_new(2));
            assert_eq!(
                (*(dst as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Int
            );
            assert_eq!(w_set_len(dst), 2);

            let src = w_set_new();
            w_set_add(src, w_int_new(2));
            w_set_add(src, w_int_new(3));
            assert_eq!(
                (*(src as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Int
            );
            assert!(w_set_update_from_set(dst, src).is_ok());
            assert_eq!(w_set_len(dst), 3);
            assert!(w_set_contains(dst, w_int_new(1)));
            assert!(w_set_contains(dst, w_int_new(2)));
            assert!(w_set_contains(dst, w_int_new(3)));

            let dups = w_set_new();
            w_set_add(dups, w_int_new(1));
            w_set_add(dups, w_int_new(2));
            w_set_add(dups, w_int_new(3));
            assert_eq!(
                (*(dups as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Int
            );
            assert!(w_set_update_from_set(dst, dups).is_ok());
            assert_eq!(w_set_len(dst), 3);
            assert!(w_set_contains(dst, w_int_new(1)));
            assert!(w_set_contains(dst, w_int_new(2)));
            assert!(w_set_contains(dst, w_int_new(3)));
        }
    }

    #[test]
    fn integer_strategy_switches_to_object_without_renumbering_slots() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let s = w_set_new();
            w_set_add(s, w_int_new(1));
            assert_eq!(
                (*(s as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Int
            );
            w_set_add(s, w_int_new(2));
            assert_eq!(
                (*(s as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Int
            );
            assert!(w_set_contains(s, w_int_new(1)));
            assert!(!w_set_contains(s, w_int_new(99)));
            w_set_add(s, w_int_new(3));
            assert!(w_set_discard(s, w_int_new(2)));
            let slot_a = w_set_next_slot(s, 0).unwrap();
            let key_a = object_key_at(s, slot_a).unwrap();
            assert_eq!(crate::w_int_get_value(key_a.0.0), 1);
            assert_eq!(key_a.1, 1);
            let slot_b = w_set_next_slot(s, slot_a + 1).unwrap();
            let key_b = object_key_at(s, slot_b).unwrap();
            assert_eq!(crate::w_int_get_value(key_b.0.0), 3);
            let hole = slot_a + 1;
            if hole != slot_b {
                assert!(w_set_key_at(s, hole).is_null());
            }
            w_set_add(s, crate::w_str_new("x"));
            assert_eq!(
                (*(s as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Object
            );
            assert_eq!(w_set_len(s), 3);
            assert_eq!(crate::w_int_get_value(w_set_key_at(s, slot_a)), 1);
            assert_eq!(crate::w_int_get_value(w_set_key_at(s, slot_b)), 3);
            if hole != slot_b {
                assert!(w_set_key_at(s, hole).is_null());
            }
            assert!(w_set_contains(s, w_int_new(1)));
            assert!(w_set_contains(s, w_int_new(3)));
            assert!(w_set_contains(s, crate::w_str_new("x")));
            assert!(!w_set_contains(s, w_int_new(2)));

            let t = w_set_new();
            w_set_add(t, w_int_new(5));
            assert!(w_set_discard(t, w_int_new(5)));
            assert_eq!(
                (*(t as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Empty
            );
            assert!((*(t as *const W_SetObject)).sstorage.is_null());

            let p = w_set_new();
            w_set_add(p, w_int_new(9));
            let popped = w_set_popitem(p).unwrap();
            assert!(crate::is_int(popped));
            assert_eq!(crate::w_int_get_value(popped), 9);

            // `is_plain_int1` rejects bool, so `{True}` stays an object set.
            let b = w_set_new();
            w_set_add(b, crate::w_bool_from(true));
            assert_eq!(
                (*(b as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Object
            );
        }
    }

    fn strategy_kind(obj: PyObjectRef) -> SetStrategyKind {
        unsafe { (*(obj as *const W_SetObject)).strategy.kind }
    }

    #[test]
    fn strategy_class_name_tracks_empty_int_and_bytes() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let empty = w_set_new();
            assert_eq!(w_set_strategy_name(empty), "EmptySetStrategy");
            w_set_add(empty, crate::w_int_new(1));
            assert_eq!(w_set_strategy_name(empty), "IntegerSetStrategy");
            let bytes = w_set_new();
            w_set_add(bytes, crate::w_bytes_from_bytes(b"ab"));
            assert_eq!(w_set_strategy_name(bytes), "BytesSetStrategy");
        }
    }

    #[test]
    fn first_exact_bytes_add_installs_bytes() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let s = w_set_new();
            let first = crate::w_bytes_from_bytes(b"ab");
            w_set_add(s, first);
            w_set_add(s, crate::w_bytes_from_bytes(b"ab"));
            w_set_add(s, crate::w_bytes_from_bytes(b"cd"));
            assert_eq!(strategy_kind(s), SetStrategyKind::Bytes);
            assert_eq!(w_set_len(s), 2);
            assert!(w_set_contains(s, crate::w_bytes_from_bytes(b"ab")));
            assert!(w_set_contains(s, crate::w_bytes_from_bytes(b"cd")));
            assert!(!w_set_contains(s, crate::w_bytes_from_bytes(b"ef")));
            let slot = w_set_next_slot(s, 0).unwrap();
            let key = object_key_at(s, slot).unwrap();
            assert_eq!(crate::w_bytes_data(key.0.0), b"ab");
            assert_eq!(key.1, crate::dict_callbacks::space_hash_w(first));
            assert_eq!(key.1, crate::dict_callbacks::space_hash_w(key.0.0));
            assert!(w_set_discard(s, crate::w_bytes_from_bytes(b"cd")));
            assert_eq!(w_set_len(s), 1);
            assert!(!w_set_discard(s, crate::w_bytes_from_bytes(b"zz")));
            let popped = w_set_popitem(s).unwrap();
            assert_eq!(crate::w_bytes_data(popped), b"ab");
            assert_eq!(w_set_len(s), 0);
            // `AbstractUnwrappedSetStrategy.popitem` keeps the strategy.
            assert_eq!(strategy_kind(s), SetStrategyKind::Bytes);
        }
    }

    #[test]
    fn first_ascii_str_add_installs_ascii() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let s = w_set_new();
            let first = crate::w_str_new("ab");
            w_set_add(s, first);
            w_set_add(s, crate::w_str_new("ab"));
            w_set_add(s, crate::w_str_new("cd"));
            assert_eq!(strategy_kind(s), SetStrategyKind::Ascii);
            assert_eq!(w_set_len(s), 2);
            assert!(w_set_contains(s, crate::w_str_new("ab")));
            assert!(w_set_contains(s, crate::w_str_new("cd")));
            assert!(!w_set_contains(s, crate::w_str_new("ef")));
            let slot = w_set_next_slot(s, 0).unwrap();
            let key = object_key_at(s, slot).unwrap();
            assert_eq!(crate::w_str_get_wtf8(key.0.0).as_bytes(), b"ab");
            assert_eq!(key.1, crate::dict_callbacks::space_hash_w(first));
            assert_eq!(key.1, crate::dict_callbacks::space_hash_w(key.0.0));
            assert!(w_set_discard(s, crate::w_str_new("cd")));
            let popped = w_set_popitem(s).unwrap();
            assert_eq!(crate::w_str_get_wtf8(popped).as_bytes(), b"ab");
            assert_eq!(w_set_len(s), 0);
            assert_eq!(strategy_kind(s), SetStrategyKind::Ascii);
        }
    }

    #[test]
    fn first_non_ascii_str_installs_object() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let s = w_set_new();
            w_set_add(s, crate::w_str_new("\u{00e9}"));
            assert_eq!(strategy_kind(s), SetStrategyKind::Object);
            assert_eq!(w_set_len(s), 1);
            assert!(w_set_contains(s, crate::w_str_new("\u{00e9}")));
        }
    }

    #[test]
    fn discard_of_last_bytes_or_ascii_element_returns_to_empty() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let bytes = w_set_new();
            w_set_add(bytes, crate::w_bytes_from_bytes(b"ab"));
            w_set_add(bytes, crate::w_bytes_from_bytes(b"cd"));
            assert!(w_set_discard(bytes, crate::w_bytes_from_bytes(b"ab")));
            assert_eq!(strategy_kind(bytes), SetStrategyKind::Bytes);
            assert!(w_set_discard(bytes, crate::w_bytes_from_bytes(b"cd")));
            assert_eq!(strategy_kind(bytes), SetStrategyKind::Empty);
            assert!((*(bytes as *const W_SetObject)).sstorage.is_null());
            assert_eq!(w_set_len(bytes), 0);

            let ascii = w_set_new();
            w_set_add(ascii, crate::w_str_new("ab"));
            assert!(w_set_discard(ascii, crate::w_str_new("ab")));
            assert_eq!(strategy_kind(ascii), SetStrategyKind::Empty);
            assert!((*(ascii as *const W_SetObject)).sstorage.is_null());
            assert_eq!(w_set_len(ascii), 0);
        }
    }

    #[test]
    fn bytes_strategy_switches_to_object_without_renumbering_slots() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let s = w_set_new();
            w_set_add(s, crate::w_bytes_from_bytes(b"a"));
            w_set_add(s, crate::w_bytes_from_bytes(b"b"));
            w_set_add(s, crate::w_bytes_from_bytes(b"c"));
            assert!(w_set_discard(s, crate::w_bytes_from_bytes(b"b")));
            assert_eq!(strategy_kind(s), SetStrategyKind::Bytes);
            let slot_a = w_set_next_slot(s, 0).unwrap();
            let key_a = object_key_at(s, slot_a).unwrap();
            assert_eq!(crate::w_bytes_data(key_a.0.0), b"a");
            let slot_c = w_set_next_slot(s, slot_a + 1).unwrap();
            let key_c = object_key_at(s, slot_c).unwrap();
            assert_eq!(crate::w_bytes_data(key_c.0.0), b"c");
            let hole = slot_a + 1;
            if hole != slot_c {
                assert!(w_set_key_at(s, hole).is_null());
            }
            w_set_add(s, w_int_new(7));
            assert_eq!(strategy_kind(s), SetStrategyKind::Object);
            assert_eq!(w_set_len(s), 3);
            assert_eq!(crate::w_bytes_data(w_set_key_at(s, slot_a)), b"a");
            assert_eq!(crate::w_bytes_data(w_set_key_at(s, slot_c)), b"c");
            if hole != slot_c {
                assert!(w_set_key_at(s, hole).is_null());
            }
            assert!(w_set_contains(s, crate::w_bytes_from_bytes(b"a")));
            assert!(w_set_contains(s, crate::w_bytes_from_bytes(b"c")));
            assert!(w_set_contains(s, w_int_new(7)));
            assert!(!w_set_contains(s, crate::w_bytes_from_bytes(b"b")));
            let stored = object_key_at(s, slot_a).unwrap();
            assert_eq!(
                stored.1,
                crate::dict_callbacks::space_hash_w(crate::w_bytes_from_bytes(b"a"))
            );
        }
    }

    #[test]
    fn ascii_strategy_switches_to_object_without_renumbering_slots() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let s = w_set_new();
            w_set_add(s, crate::w_str_new("a"));
            w_set_add(s, crate::w_str_new("b"));
            w_set_add(s, crate::w_str_new("c"));
            assert!(w_set_discard(s, crate::w_str_new("b")));
            assert_eq!(strategy_kind(s), SetStrategyKind::Ascii);
            let slot_a = w_set_next_slot(s, 0).unwrap();
            assert_eq!(
                crate::w_str_get_wtf8(w_set_key_at(s, slot_a)).as_bytes(),
                b"a"
            );
            let slot_c = w_set_next_slot(s, slot_a + 1).unwrap();
            assert_eq!(
                crate::w_str_get_wtf8(w_set_key_at(s, slot_c)).as_bytes(),
                b"c"
            );
            let hole = slot_a + 1;
            if hole != slot_c {
                assert!(w_set_key_at(s, hole).is_null());
            }
            w_set_add(s, crate::w_bytes_from_bytes(b"z"));
            assert_eq!(strategy_kind(s), SetStrategyKind::Object);
            assert_eq!(w_set_len(s), 3);
            assert_eq!(
                crate::w_str_get_wtf8(w_set_key_at(s, slot_a)).as_bytes(),
                b"a"
            );
            assert_eq!(
                crate::w_str_get_wtf8(w_set_key_at(s, slot_c)).as_bytes(),
                b"c"
            );
            if hole != slot_c {
                assert!(w_set_key_at(s, hole).is_null());
            }
            assert!(w_set_contains(s, crate::w_str_new("a")));
            assert!(w_set_contains(s, crate::w_str_new("c")));
            assert!(w_set_contains(s, crate::w_bytes_from_bytes(b"z")));
            assert!(!w_set_contains(s, crate::w_str_new("b")));
            let stored = object_key_at(s, slot_a).unwrap();
            assert_eq!(
                stored.1,
                crate::dict_callbacks::space_hash_w(crate::w_str_new("a"))
            );
        }
    }

    #[test]
    fn switch_to_object_strategy_installs_object_strategy() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let s = w_set_new();
            assert_eq!(w_set_add_checked(s, w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(s, w_int_new(2)), SET_ADD_OK);
            assert_eq!(strategy_kind(s), SetStrategyKind::Int);
            assert_eq!(w_set_switch_to_object_strategy(s), 0);
            assert_eq!(strategy_kind(s), SetStrategyKind::Object);
            assert_eq!(w_set_len(s), 2);
            assert!(w_set_contains(s, w_int_new(1)));
            assert!(w_set_contains(s, w_int_new(2)));
        }
    }

    #[test]
    fn w_set_gc_type_id_matches_descr() {
        assert_eq!(W_SET_GC_TYPE_ID, 30);
        assert_eq!(
            <W_SetObject as crate::lltype::GcType>::type_id(),
            W_SET_GC_TYPE_ID
        );
        assert_eq!(
            <W_SetObject as crate::lltype::GcType>::SIZE,
            W_SET_OBJECT_SIZE
        );
    }

    /// `ComparesByIdentityHookFn`: true only for `COMPARES_BY_IDENTITY_YES`.
    unsafe fn compares_by_identity_yes_only(w_type: PyObjectRef) -> bool {
        crate::w_type_compares_by_identity_status(w_type) == crate::COMPARES_BY_IDENTITY_YES
    }

    fn install_compares_by_identity_hook(hooks: &crate::dict_callbacks::ObjectCallbacksTestGuard) {
        hooks.set_compares_by_identity(Some(compares_by_identity_yes_only));
    }

    fn new_ident_type(status: Option<u8>) -> PyObjectRef {
        let w_type = crate::w_type_new("Ident", crate::PY_NULL, std::ptr::null_mut());
        if let Some(status) = status {
            unsafe {
                crate::w_type_set_compares_by_identity_status(w_type, status);
            }
        }
        w_type
    }

    #[test]
    fn identity_may_contain_equal_elements_excludes_int_bytes_ascii_empty() {
        assert!(!IDENTITY_SET_STRATEGY.may_contain_equal_elements(SetStrategyKind::Empty));
        assert!(!IDENTITY_SET_STRATEGY.may_contain_equal_elements(SetStrategyKind::Int));
        assert!(!IDENTITY_SET_STRATEGY.may_contain_equal_elements(SetStrategyKind::Bytes));
        assert!(!IDENTITY_SET_STRATEGY.may_contain_equal_elements(SetStrategyKind::Ascii));
        assert!(IDENTITY_SET_STRATEGY.may_contain_equal_elements(SetStrategyKind::Object));
        assert!(IDENTITY_SET_STRATEGY.may_contain_equal_elements(SetStrategyKind::Identity));
    }

    #[test]
    fn fresh_set_stays_empty_and_identity_add_keeps_pointers() {
        let _hooks = install_test_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        let w_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
        let first = crate::w_instance_new(w_type);
        let second = crate::w_instance_new(w_type);
        let third = crate::w_instance_new(w_type);
        let s = w_set_new();
        unsafe {
            assert_eq!(strategy_kind(s), SetStrategyKind::Empty);
            w_set_add(s, first);
            assert_eq!(strategy_kind(s), SetStrategyKind::Identity);
            assert_eq!(w_set_len(s), 1);
            w_set_add(s, first);
            assert_eq!(w_set_len(s), 1);
            assert_eq!(strategy_kind(s), SetStrategyKind::Identity);
            w_set_add(s, second);
            assert_eq!(strategy_kind(s), SetStrategyKind::Identity);
            assert_eq!(w_set_len(s), 2);
            w_set_add(s, first);
            assert_eq!(w_set_len(s), 2);
            assert!(w_set_contains(s, first));
            assert!(w_set_contains(s, second));
            assert!(!w_set_contains(s, third));
            let items = w_set_items(s);
            assert_eq!(items.len(), 2);
            assert!(items.contains(&first));
            assert!(items.contains(&second));
        }
    }

    #[test]
    fn identity_set_switches_to_object_for_int_or_str() {
        let _hooks = install_test_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        let w_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
        unsafe {
            let by_int = w_set_new();
            let first = crate::w_instance_new(w_type);
            let second = crate::w_instance_new(w_type);
            w_set_add(by_int, first);
            w_set_add(by_int, second);
            assert_eq!(strategy_kind(by_int), SetStrategyKind::Identity);
            w_set_add(by_int, w_int_new(1));
            assert_eq!(strategy_kind(by_int), SetStrategyKind::Object);
            assert_eq!(w_set_len(by_int), 3);
            assert!(w_set_contains(by_int, first));
            assert!(w_set_contains(by_int, second));
            assert!(w_set_contains(by_int, w_int_new(1)));

            let by_str = w_set_new();
            let third = crate::w_instance_new(w_type);
            w_set_add(by_str, third);
            assert_eq!(strategy_kind(by_str), SetStrategyKind::Identity);
            w_set_add(by_str, crate::w_str_new("a"));
            assert_eq!(strategy_kind(by_str), SetStrategyKind::Object);
            assert_eq!(w_set_len(by_str), 2);
            assert!(w_set_contains(by_str, third));
            assert!(w_set_contains(by_str, crate::w_str_new("a")));
        }
    }

    #[test]
    fn compares_by_identity_no_or_unset_installs_object() {
        let _hooks = install_test_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        unsafe {
            let unset = new_ident_type(None);
            let unset_inst = crate::w_instance_new(unset);
            let s = w_set_new();
            w_set_add(s, unset_inst);
            assert_eq!(strategy_kind(s), SetStrategyKind::Object);
            assert_eq!(w_set_len(s), 1);
            assert!(w_set_contains(s, unset_inst));

            let no = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
            let no_inst = crate::w_instance_new(no);
            let t = w_set_new();
            w_set_add(t, no_inst);
            assert_eq!(strategy_kind(t), SetStrategyKind::Object);
            assert!(w_set_contains(t, no_inst));
        }
    }

    #[test]
    fn no_compares_by_identity_hook_stays_on_object() {
        let _hooks = install_test_hash_hook();
        _hooks.set_compares_by_identity(None);
        let w_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
        unsafe {
            assert!(crate::dict_eq_hook::try_compares_by_identity(w_type).is_none());
            let inst = crate::w_instance_new(w_type);
            let s = w_set_new();
            assert_eq!(strategy_kind(s), SetStrategyKind::Empty);
            w_set_add(s, inst);
            assert_eq!(strategy_kind(s), SetStrategyKind::Object);
            assert_eq!(w_set_len(s), 1);
            assert!(w_set_contains(s, inst));
        }
    }

    #[test]
    fn identity_difference_against_int_set_stays_identity() {
        let _hooks = install_test_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        let w_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
        let first = crate::w_instance_new(w_type);
        let second = crate::w_instance_new(w_type);
        unsafe {
            let ident = w_set_new();
            w_set_add(ident, first);
            w_set_add(ident, second);
            let ints = w_set_new();
            w_set_add(ints, w_int_new(1));
            w_set_add(ints, w_int_new(2));
            assert!(w_set_difference_update_from_set(ident, ints).is_ok());
            assert_eq!(strategy_kind(ident), SetStrategyKind::Identity);
            assert_eq!(w_set_len(ident), 2);
            assert!(w_set_contains(ident, first));
            assert!(w_set_contains(ident, second));
        }
    }

    #[test]
    fn identity_update_from_identity_stays_identity() {
        let _hooks = install_test_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        let w_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
        let a = crate::w_instance_new(w_type);
        let b = crate::w_instance_new(w_type);
        let c = crate::w_instance_new(w_type);
        unsafe {
            let left = w_set_new();
            w_set_add(left, a);
            w_set_add(left, b);
            let right = w_set_new();
            w_set_add(right, b);
            w_set_add(right, c);
            assert!(w_set_update_from_set(left, right).is_ok());
            assert_eq!(strategy_kind(left), SetStrategyKind::Identity);
            assert_eq!(w_set_len(left), 3);
            assert!(w_set_contains(left, a));
            assert!(w_set_contains(left, b));
            assert!(w_set_contains(left, c));
        }
    }

    #[test]
    fn identity_status_flip_to_no_switches_on_next_add() {
        let _hooks = install_test_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        let w_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
        let inst = crate::w_instance_new(w_type);
        unsafe {
            let s = w_set_new();
            w_set_add(s, inst);
            assert_eq!(strategy_kind(s), SetStrategyKind::Identity);
            assert_eq!(w_set_len(s), 1);
            crate::w_type_set_compares_by_identity_status(w_type, crate::COMPARES_BY_IDENTITY_NO);
            let extra = crate::w_instance_new(w_type);
            w_set_add(s, extra);
            assert_eq!(strategy_kind(s), SetStrategyKind::Object);
            assert!(w_set_contains(s, inst));
            assert!(w_set_contains(s, extra));
            assert_eq!(w_set_len(s), 2);
        }
    }

    use std::cell::Cell;

    thread_local! {
        static INSTANCE_HASH: Cell<i64> = const { Cell::new(11) };
        static CLEAR_SET: Cell<PyObjectRef> = const { Cell::new(std::ptr::null_mut()) };
        static RAISE_INSTANCE_HASH: Cell<bool> = const { Cell::new(false) };
    }

    unsafe fn identity_test_hash(obj: PyObjectRef) -> i64 {
        if crate::is_bool(obj) {
            return crate::w_bool_get_value(obj) as i64;
        }
        if crate::py_type_check(obj, &crate::INT_TYPE) {
            return crate::w_int_get_value(obj);
        }
        if crate::is_exact_type(obj, &crate::BYTES_TYPE) || crate::is_str(obj) {
            return 2;
        }
        let clear = CLEAR_SET.with(|cell| cell.replace(std::ptr::null_mut()));
        if !clear.is_null() {
            w_set_clear(clear);
        }
        if RAISE_INSTANCE_HASH.with(|cell| cell.get()) {
            crate::interp_exceptions::rpyexc_raise(obj);
            return 0;
        }
        INSTANCE_HASH.with(|cell| cell.get())
    }

    unsafe fn identity_test_hash_str(_ptr: *const u8, _len: usize) -> i64 {
        0
    }

    fn install_identity_hash_hook() -> crate::dict_callbacks::ObjectCallbacksTestGuard {
        INSTANCE_HASH.with(|cell| cell.set(11));
        CLEAR_SET.with(|cell| cell.set(std::ptr::null_mut()));
        RAISE_INSTANCE_HASH.with(|cell| cell.set(false));
        crate::interp_exceptions::install_test_rpyexc();
        crate::dict_callbacks::object_callbacks_test_slots(
            crate::dict_callbacks::ObjectCallbackTestSlots {
                hash_w: Some(identity_test_hash),
                hash_str: Some(identity_test_hash_str),
                ..Default::default()
            },
        )
    }

    fn identity_insertion_hash(obj: PyObjectRef) -> i64 {
        identity_set_digest(obj)
    }

    #[test]
    fn identity_keys_hash_through_object_key_hasher_as_signed_word() {
        use crate::dictmultiobject::ObjectKeyHasher;
        use crate::identitydict::IdentityKey;
        use std::hash::{Hash, Hasher};

        let p = 0x1234_0008 as PyObjectRef;
        let digest = identity_set_digest(p) as u64;

        let mut set_hasher = ObjectKeyHasher::default();
        IdentitySetKey(p).hash(&mut set_hasher);
        assert_eq!(set_hasher.finish(), digest);

        let mut dict_hasher = ObjectKeyHasher::default();
        IdentityKey(p).hash(&mut dict_hasher);
        assert_eq!(dict_hasher.finish(), digest);
        assert_eq!(
            dict_hasher.finish(),
            crate::gc_hook::gc_identityhash(p as usize) as u64
        );
    }

    #[test]
    fn identity_set_keeps_insertion_hash_after_hook_changes() {
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        let w_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
        let inst = crate::w_instance_new(w_type);
        let extra = crate::w_instance_new(w_type);
        let inst_hash = identity_insertion_hash(inst);
        let extra_hash = identity_insertion_hash(extra);
        unsafe {
            let s = w_set_new();
            w_set_add(s, inst);
            assert_eq!(strategy_kind(s), SetStrategyKind::Identity);
            let slot = w_set_next_slot(s, 0).unwrap();
            assert_eq!(w_set_iterkey_hash_at(s, slot), inst_hash);
            assert_eq!(w_set_stored_hashes(s), vec![inst_hash]);

            INSTANCE_HASH.with(|cell| cell.set(99));
            assert_eq!(w_set_stored_hashes(s), vec![inst_hash]);
            assert_eq!(w_set_iterkey_hash_at(s, slot), inst_hash);
            assert_eq!(w_set_iterkey_hash_at(s, slot), inst_hash);
            assert!(w_set_contains(s, inst));

            let copied = w_set_new();
            w_set_copy_storage_from(copied, s);
            assert_eq!(strategy_kind(copied), SetStrategyKind::Identity);
            assert_eq!(w_set_stored_hashes(copied), vec![inst_hash]);

            let right = w_set_new();
            w_set_add(right, extra);
            assert_eq!(w_set_stored_hashes(right), vec![extra_hash]);
            assert!(w_set_update_from_set(s, right).is_ok());
            assert_eq!(strategy_kind(s), SetStrategyKind::Identity);
            assert_eq!(w_set_len(s), 2);
            let hashes = w_set_stored_hashes(s);
            assert_eq!(hashes, vec![inst_hash, extra_hash]);

            let other = w_set_new();
            w_set_add(other, w_int_new(1));
            w_set_add(other, crate::w_str_new("a"));
            assert_eq!(strategy_kind(other), SetStrategyKind::Object);
            INSTANCE_HASH.with(|cell| cell.set(11));
            let kept = w_set_new();
            w_set_add(kept, inst);
            assert_eq!(w_set_stored_hashes(kept), vec![inst_hash]);
            INSTANCE_HASH.with(|cell| cell.set(99));
            assert!(w_set_difference_update_from_set(kept, other).is_ok());
            assert_eq!(strategy_kind(kept), SetStrategyKind::Identity);
            assert_eq!(w_set_len(kept), 1);
            assert_eq!(w_set_stored_hashes(kept), vec![inst_hash]);
            assert!(w_set_contains(kept, inst));

            let hashed_inst = crate::w_instance_new(w_type);
            let prehashed = w_set_new();
            const SENTINEL: i64 = 0x1234_5678;
            assert!(w_set_add_hashed_checked(prehashed, hashed_inst, SENTINEL).is_ok());
            assert_eq!(strategy_kind(prehashed), SetStrategyKind::Identity);
            // IdentitySetStrategy.get_empty_dict keys the object itself.
            assert_eq!(
                w_set_stored_hashes(prehashed),
                vec![identity_insertion_hash(hashed_inst)]
            );
        }
    }

    #[test]
    fn identity_contains_survives_hash_that_clears_the_set() {
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        let w_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
        let inst = crate::w_instance_new(w_type);
        unsafe {
            let s = w_set_new();
            w_set_add(s, inst);
            assert_eq!(strategy_kind(s), SetStrategyKind::Identity);
            assert_eq!(w_set_len(s), 1);
            CLEAR_SET.with(|cell| cell.set(s));
            assert!(!w_set_contains(s, w_int_new(1)));
            assert_eq!(w_set_len(s), 1);
            assert_eq!(strategy_kind(s), SetStrategyKind::Object);
            assert!(w_set_contains(s, inst));
            assert!(!w_set_contains(s, w_int_new(1)));
            let items = w_set_items(s);
            assert_eq!(items, vec![inst]);
        }
    }

    #[test]
    fn null_w_class_uses_instantiate_for_identity() {
        let _hooks = install_test_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        let yes = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
        let no = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
        let yes_tp = Box::leak(Box::new(crate::new_pytype("NullClassIdent")));
        let no_tp = Box::leak(Box::new(crate::new_pytype("NullClassValue")));
        let bare_tp = Box::leak(Box::new(crate::new_pytype("NullClassBare")));
        crate::set_instantiate(yes_tp, yes);
        crate::set_instantiate(no_tp, no);
        unsafe {
            let ident = crate::w_instance_new(yes);
            (*ident).w_class = std::ptr::null_mut();
            (*ident).ob_type = yes_tp;
            assert!(IDENTITY_SET_STRATEGY.is_correct_type(ident));
            let s = w_set_new();
            w_set_add(s, ident);
            assert_eq!(strategy_kind(s), SetStrategyKind::Identity);
            assert_eq!(w_set_len(s), 1);
            assert!(w_set_contains(s, ident));

            let valued = crate::w_instance_new(no);
            (*valued).w_class = std::ptr::null_mut();
            (*valued).ob_type = no_tp;
            assert!(!IDENTITY_SET_STRATEGY.is_correct_type(valued));
            let t = w_set_new();
            w_set_add(t, valued);
            assert_eq!(strategy_kind(t), SetStrategyKind::Object);

            let bare = crate::w_instance_new(yes);
            (*bare).w_class = std::ptr::null_mut();
            (*bare).ob_type = bare_tp;
            assert!(!IDENTITY_SET_STRATEGY.is_correct_type(bare));
            let u = w_set_new();
            w_set_add(u, bare);
            assert_eq!(strategy_kind(u), SetStrategyKind::Object);
        }
    }

    #[test]
    fn identity_switch_leaves_strategy_when_hash_raises() {
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        let w_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
        let inst = crate::w_instance_new(w_type);
        struct ResetRaise;
        impl Drop for ResetRaise {
            fn drop(&mut self) {
                RAISE_INSTANCE_HASH.with(|cell| cell.set(false));
            }
        }
        let _reset = ResetRaise;
        unsafe {
            let s = w_set_new();
            w_set_add(s, inst);
            assert_eq!(strategy_kind(s), SetStrategyKind::Identity);
            assert_eq!(w_set_len(s), 1);
            let initial = identity_insertion_hash(inst);
            let item = w_int_new(1);
            let hash = identity_test_hash(item);
            RAISE_INSTANCE_HASH.with(|cell| cell.set(true));
            let err = w_set_add_hashed_checked(s, item, hash);
            assert!(err.is_err());
            assert_eq!(strategy_kind(s), SetStrategyKind::Identity);
            assert_eq!(w_set_len(s), 1);
            assert_eq!(w_set_stored_hashes(s), vec![initial]);
            assert!(w_set_contains(s, inst));
        }
    }

    fn set_hash(obj: PyObjectRef) -> i64 {
        unsafe { (*(obj as *const W_SetObject)).hash }
    }

    fn list_kind(obj: PyObjectRef) -> crate::ListStrategy {
        unsafe { crate::w_list_strategy(obj) }
    }

    fn set_int_values(obj: PyObjectRef) -> Vec<i64> {
        unsafe {
            w_set_items(obj)
                .into_iter()
                .map(|item| crate::w_int_get_value(item))
                .collect()
        }
    }

    fn set_bytes_values(obj: PyObjectRef) -> Vec<Vec<u8>> {
        unsafe {
            w_set_items(obj)
                .into_iter()
                .map(|item| crate::w_bytes_data(item).to_vec())
                .collect()
        }
    }

    fn set_str_bytes(obj: PyObjectRef) -> Vec<Vec<u8>> {
        unsafe {
            w_set_items(obj)
                .into_iter()
                .map(|item| crate::w_str_get_wtf8(item).as_bytes().to_vec())
                .collect()
        }
    }

    #[test]
    fn listview_int_list_dedupes_in_insertion_order() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let items = crate::w_list_new(vec![w_int_new(1), w_int_new(1), w_int_new(2)]);
            let set = w_set_new();
            assert!(w_set_init_from_listview(set, items));
            assert_eq!(strategy_kind(set), SetStrategyKind::Int);
            assert_eq!(w_set_len(set), 2);
            assert_eq!(set_int_values(set), vec![1, 2]);
            assert!(w_set_contains(set, w_int_new(1)));
            assert!(w_set_contains(set, w_int_new(2)));
            assert!(!w_set_contains(set, w_int_new(3)));
            assert_eq!(set_hash(set), -1);
        }
    }

    #[test]
    fn listview_bytes_list_shares_blocks() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let first = crate::w_bytes_from_bytes(b"a");
            let items = crate::w_list_new(vec![
                first,
                crate::w_bytes_from_bytes(b"a"),
                crate::w_bytes_from_bytes(b"b"),
            ]);
            let set = w_set_new();
            assert!(w_set_init_from_listview(set, items));
            assert_eq!(strategy_kind(set), SetStrategyKind::Bytes);
            assert_eq!(w_set_len(set), 2);
            assert_eq!(set_bytes_values(set), vec![b"a".to_vec(), b"b".to_vec()]);
            assert!(w_set_contains(set, crate::w_bytes_from_bytes(b"a")));
            assert!(w_set_contains(set, crate::w_bytes_from_bytes(b"b")));
            let stored = w_set_listview_bytes(set).unwrap();
            let listed = crate::w_list_getitems_bytes(items).unwrap();
            assert_eq!(stored[0], listed[0]);
            assert_eq!(stored[1], listed[2]);
        }
    }

    #[test]
    fn listview_ascii_list_installs_strings() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let items = crate::w_list_new(vec![crate::w_str_new("a"), crate::w_str_new("b")]);
            let set = w_set_new();
            assert!(w_set_init_from_listview(set, items));
            assert_eq!(strategy_kind(set), SetStrategyKind::Ascii);
            assert_eq!(set_str_bytes(set), vec![b"a".to_vec(), b"b".to_vec()]);
            assert!(w_set_contains(set, crate::w_str_new("a")));
            assert!(!w_set_contains(set, crate::w_str_new("ab")));
        }
    }

    #[test]
    fn listview_str_splits_chars_and_empty_ascii_switches_to_object() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let set = w_set_new();
            assert!(w_set_init_from_listview(set, crate::w_str_new("ab")));
            assert_eq!(strategy_kind(set), SetStrategyKind::Ascii);
            assert_eq!(w_set_len(set), 2);
            assert_eq!(set_str_bytes(set), vec![b"a".to_vec(), b"b".to_vec()]);
            assert!(w_set_contains(set, crate::w_str_new("a")));
            assert!(w_set_contains(set, crate::w_str_new("b")));
            assert!(!w_set_contains(set, crate::w_str_new("ab")));

            let dup = w_set_new();
            assert!(w_set_init_from_listview(dup, crate::w_str_new("aa")));
            assert_eq!(w_set_len(dup), 1);
            assert_eq!(set_str_bytes(dup), vec![b"a".to_vec()]);

            let empty = w_set_new();
            assert!(w_set_init_from_listview(empty, crate::w_str_new("")));
            assert_eq!(strategy_kind(empty), SetStrategyKind::Ascii);
            assert_eq!(w_set_len(empty), 0);
            assert_eq!(set_hash(empty), -1);
            w_set_add(empty, w_int_new(1));
            assert_eq!(strategy_kind(empty), SetStrategyKind::Object);

            let plain = w_set_new();
            w_set_add(plain, w_int_new(1));
            assert_eq!(strategy_kind(plain), SetStrategyKind::Int);
        }
    }

    #[test]
    fn listview_range_list_installs_ints() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let items = crate::w_list_new_range(0, 1, 3);
            let set = w_set_new();
            assert!(w_set_init_from_listview(set, items));
            assert_eq!(strategy_kind(set), SetStrategyKind::Int);
            assert_eq!(set_int_values(set), vec![0, 1, 2]);
        }
    }

    #[test]
    fn listview_mixed_list_and_non_ascii_stay_empty() {
        unsafe {
            let mixed = crate::w_list_new(vec![w_int_new(1), crate::w_str_new("a")]);
            let set = w_set_new();
            assert!(!w_set_init_from_listview(set, mixed));
            assert_eq!(strategy_kind(set), SetStrategyKind::Empty);

            let text = w_set_new();
            assert!(!w_set_init_from_listview(
                text,
                crate::w_str_new("\u{00e9}")
            ));
            assert_eq!(strategy_kind(text), SetStrategyKind::Empty);
        }
    }

    #[test]
    fn listview_bytes_object_installs_ords_and_empty_int_switches_to_object() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let set = w_set_new();
            assert!(w_set_init_from_listview(
                set,
                crate::w_bytes_from_bytes(b"ab")
            ));
            assert_eq!(strategy_kind(set), SetStrategyKind::Int);
            assert_eq!(set_int_values(set), vec![97, 98]);
            assert!(w_set_contains(set, w_int_new(97)));
            assert!(w_set_contains(set, w_int_new(98)));

            let empty = w_set_new();
            assert!(w_set_init_from_listview(
                empty,
                crate::w_bytes_from_bytes(b"")
            ));
            assert_eq!(strategy_kind(empty), SetStrategyKind::Int);
            assert_eq!(w_set_len(empty), 0);
            assert_eq!(set_hash(empty), -1);
            w_set_add(empty, crate::w_bytes_from_bytes(b"a"));
            assert_eq!(strategy_kind(empty), SetStrategyKind::Object);

            let plain = w_set_new();
            w_set_add(plain, crate::w_bytes_from_bytes(b"a"));
            assert_eq!(strategy_kind(plain), SetStrategyKind::Bytes);
        }
    }

    #[test]
    fn listview_int_and_bytes_dicts_install_typed_sets() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let ints = crate::w_dict_new();
            crate::w_dict_setitem(ints, 1, crate::w_none());
            crate::w_dict_setitem(ints, 1, crate::w_none());
            crate::w_dict_setitem(ints, 2, crate::w_none());
            let set = w_set_new();
            assert!(w_set_init_from_listview(set, ints));
            assert_eq!(strategy_kind(set), SetStrategyKind::Int);
            assert_eq!(set_int_values(set), vec![1, 2]);

            let bytes = crate::w_dict_new();
            crate::w_dict_store(bytes, crate::w_bytes_from_bytes(b"a"), crate::w_none());
            crate::w_dict_store(bytes, crate::w_bytes_from_bytes(b"b"), crate::w_none());
            let set = w_set_new();
            assert!(w_set_init_from_listview(set, bytes));
            assert_eq!(strategy_kind(set), SetStrategyKind::Bytes);
            assert_eq!(set_bytes_values(set), vec![b"a".to_vec(), b"b".to_vec()]);
        }
    }

    #[test]
    fn listview_unicode_and_object_dicts_stay_empty() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let text = crate::w_dict_new();
            crate::w_dict_store(text, crate::w_str_new("a"), crate::w_none());
            let set = w_set_new();
            assert!(!w_set_init_from_listview(set, text));
            assert_eq!(strategy_kind(set), SetStrategyKind::Empty);

            let obj = crate::w_dict_new();
            crate::w_dict_store(obj, crate::w_none(), crate::w_none());
            let set = w_set_new();
            assert!(!w_set_init_from_listview(set, obj));
            assert_eq!(strategy_kind(set), SetStrategyKind::Empty);
        }
    }

    #[test]
    fn listview_emptied_bytes_list_round_trips_into_empty_bytes_list() {
        unsafe {
            let items = crate::w_list_new(vec![crate::w_bytes_from_bytes(b"a")]);
            assert_eq!(list_kind(items), crate::ListStrategy::Bytes);
            assert!(crate::w_list_pop(items, 0, true).is_some());
            assert_eq!(list_kind(items), crate::ListStrategy::Bytes);
            assert_eq!(crate::w_list_len(items), 0);

            let set = w_set_new();
            assert!(w_set_init_from_listview(set, items));
            assert_eq!(strategy_kind(set), SetStrategyKind::Bytes);
            assert_eq!(w_set_len(set), 0);
            assert_eq!(set_hash(set), -1);

            let dest = crate::w_list_new(Vec::new());
            assert_eq!(list_kind(dest), crate::ListStrategy::Empty);
            assert!(w_list_try_extend_empty_from_set(dest, set));
            assert_eq!(list_kind(dest), crate::ListStrategy::Bytes);
            assert_eq!(crate::w_list_len(dest), 0);
        }
    }

    #[test]
    fn listview_empty_int_set_leaves_empty_list_empty() {
        unsafe {
            let set = w_set_new();
            assert!(w_set_init_from_listview(
                set,
                crate::w_bytes_from_bytes(b"")
            ));
            assert_eq!(strategy_kind(set), SetStrategyKind::Int);
            let dest = crate::w_list_new(Vec::new());
            assert!(!w_list_try_extend_empty_from_set(dest, set));
            assert_eq!(list_kind(dest), crate::ListStrategy::Empty);
            assert_eq!(crate::w_list_len(dest), 0);
        }
    }

    #[test]
    fn listview_size_list_takes_int_set_and_drops_hint() {
        unsafe {
            let dest = crate::w_list_new_with_sizehint(4);
            assert_eq!(list_kind(dest), crate::ListStrategy::Size);
            assert_eq!(crate::w_list_sizehint(dest), Some(4));
            let set = w_set_new();
            assert!(w_set_init_from_listview(
                set,
                crate::w_bytes_from_bytes(b"ab")
            ));
            assert!(w_list_try_extend_empty_from_set(dest, set));
            assert_eq!(list_kind(dest), crate::ListStrategy::Integer);
            assert_eq!(crate::w_list_len(dest), 2);
            assert_eq!(crate::w_list_getitems_int(dest), Some(vec![97, 98]));
            assert!(crate::w_list_sizehint(dest).is_none());
            // Two items from an empty receiver: `list_resize` allocates 8 slots.
            assert_eq!(crate::w_list_allocated(dest), 8);
            assert_eq!(crate::w_list_physical_size(dest), Some(8));
        }
    }

    #[test]
    fn listview_nonempty_list_is_left_to_the_snapshot() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let dest = crate::w_list_new(vec![w_int_new(7)]);
            let set = w_set_new();
            w_set_add(set, w_int_new(1));
            assert!(!w_list_try_extend_empty_from_set(dest, set));
            assert_eq!(list_kind(dest), crate::ListStrategy::Integer);
            assert_eq!(crate::w_list_len(dest), 1);
            assert_eq!(crate::w_list_getitems_int(dest), Some(vec![7]));
        }
    }

    #[test]
    fn listview_frozenset_from_int_list_keeps_uncomputed_hash() {
        unsafe {
            let items = crate::w_list_new(vec![w_int_new(1), w_int_new(2)]);
            let set = w_frozenset_new();
            assert_eq!(set_hash(set), -1);
            assert!(w_set_init_from_listview(set, items));
            assert_eq!(strategy_kind(set), SetStrategyKind::Int);
            assert_eq!(w_set_len(set), 2);
            assert_eq!(set_int_values(set), vec![1, 2]);
            assert_eq!(set_hash(set), -1);
        }
    }

    #[test]
    fn prebuilt_set_strategy_holders_carry_immortal_gc_header() {
        let holder: &'static SetStrategyRef = unsafe {
            &*majit_gc::header::alloc_with_gc_header_immortal(
                SetStrategyRef::new(
                    SetStrategyKind::Object,
                    &*DYN_IMPL_ObjectSetStrategy_canonical_dyn(&OBJECT_SET_STRATEGY),
                    std::ptr::null_mut(),
                ),
                set_strategy_ref_gc_type_id(),
            )
        };
        const T: u32 = 7;
        stamp_prebuilt_set_strategy_ref(holder, T);
        unsafe {
            let hdr = majit_gc::header::header_of(holder as *const SetStrategyRef as usize);
            assert_eq!((*hdr).type_id(), T);
            assert!((*hdr).has_flag(majit_gc::GcFlags::GCFLAG_NO_HEAP_PTRS));
            assert!((*hdr).has_flag(majit_gc::GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
        }
    }

    #[test]
    fn prebuilt_set_strategy_holders_point_imp_at_themselves() {
        let holders = [
            object_set_strategy_ref(),
            empty_set_strategy_ref(),
            integer_set_strategy_ref(),
            bytes_set_strategy_ref(),
            ascii_set_strategy_ref(),
            identity_set_strategy_ref(),
        ];
        for holder in holders {
            assert_eq!(
                holder.imp as *const dyn SetStrategy as *const u8 as usize,
                holder as *const _ as usize
            );
            assert!(crate::lltype::is_registered_dyn_impl_vtable(
                crate::lltype::fat_vtable_word(holder.imp),
                "SetStrategy",
            ));
        }
    }

    #[test]
    fn process_wide_set_strategy_holders_are_header_bearing_prebuilt_objects() {
        let tid = set_strategy_ref_gc_type_id();
        let holders = [
            object_set_strategy_ref() as *const _ as usize,
            empty_set_strategy_ref() as *const _ as usize,
            integer_set_strategy_ref() as *const _ as usize,
            bytes_set_strategy_ref() as *const _ as usize,
            ascii_set_strategy_ref() as *const _ as usize,
            identity_set_strategy_ref() as *const _ as usize,
        ];
        for addr in holders {
            unsafe {
                let hdr = majit_gc::header::header_of(addr);
                assert_eq!((*hdr).type_id(), tid);
                assert!((*hdr).has_flag(majit_gc::GcFlags::GCFLAG_NO_HEAP_PTRS));
            }
        }
        assert!(std::ptr::eq(
            object_set_strategy_ref(),
            object_set_strategy_ref()
        ));
    }

    #[test]
    fn set_lock_takes_stripe_after_thread_publication() {
        crate::gil_ready::publish_gil_disabled_for_test();
        let obj = w_set_new();
        unsafe {
            let guard = w_set_lock(obj);
            assert_ne!(guard.word(), 0);
            drop(guard);
        }
    }

    unsafe fn set_with_key_callbacks(
        eq: crate::dictmultiobject::ObjectKeyEqFn,
        hash: crate::dictmultiobject::ObjectKeyHashFn,
    ) -> PyObjectRef {
        let s = w_set_new();
        let items = SetItemsStorage::with_hasher(
            crate::dictmultiobject::ObjectKeyBuildHasher::with_callbacks(eq, hash),
        );
        let storage = crate::gc_storage::gc_alloc_storage_box(items, set_items_gc_type_id());
        {
            let set = &mut *(s as *mut W_SetObject);
            set.sstorage = storage as GCREF;
            set.strategy = object_set_strategy_ref();
        }
        set_write_barrier(s);
        s
    }

    unsafe fn collision_hash_42(_obj: PyObjectRef) -> i64 {
        42
    }

    fn huge_long(n: i64) -> PyObjectRef {
        use crate::longobject::w_long_new;
        use majit_rlib::rbigint::RBigInt as BigInt;
        w_long_new(BigInt::from(i64::MAX) * BigInt::from(2) + BigInt::from(n))
    }

    #[test]
    fn table_owned_eq_is_stored_key_first() {
        use std::sync::atomic::{AtomicPtr, Ordering};

        static FIRST: AtomicPtr<crate::PyObject> = AtomicPtr::new(std::ptr::null_mut());
        static SECOND: AtomicPtr<crate::PyObject> = AtomicPtr::new(std::ptr::null_mut());

        unsafe fn record_eq(a: PyObjectRef, b: PyObjectRef) -> bool {
            FIRST.store(a, Ordering::Relaxed);
            SECOND.store(b, Ordering::Relaxed);
            false
        }

        crate::interp_exceptions::install_test_rpyexc();
        unsafe {
            let set = set_with_key_callbacks(record_eq, collision_hash_42);
            let k1 = huge_long(0);
            let k2 = huge_long(1);
            assert_eq!(w_set_add_checked(set, k1), SET_ADD_OK);
            assert!(!w_set_contains(set, k2));
            assert_eq!(FIRST.load(Ordering::Relaxed), k1);
            assert_eq!(SECOND.load(Ordering::Relaxed), k2);
        }
    }

    #[test]
    fn two_live_sets_use_their_own_eq_callbacks() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static EQ_A: AtomicUsize = AtomicUsize::new(0);
        static EQ_B: AtomicUsize = AtomicUsize::new(0);

        unsafe fn eq_a(_a: PyObjectRef, _b: PyObjectRef) -> bool {
            EQ_A.fetch_add(1, Ordering::Relaxed);
            true
        }
        unsafe fn eq_b(_a: PyObjectRef, _b: PyObjectRef) -> bool {
            EQ_B.fetch_add(1, Ordering::Relaxed);
            false
        }

        crate::interp_exceptions::install_test_rpyexc();
        unsafe {
            let set_a = set_with_key_callbacks(eq_a, collision_hash_42);
            let set_b = set_with_key_callbacks(eq_b, collision_hash_42);
            let ka = huge_long(0);
            let kb = huge_long(1);
            let probe = huge_long(2);
            assert_eq!(w_set_add_checked(set_a, ka), SET_ADD_OK);
            assert_eq!(w_set_add_checked(set_b, kb), SET_ADD_OK);
            EQ_A.store(0, Ordering::Relaxed);
            EQ_B.store(0, Ordering::Relaxed);
            assert!(w_set_contains(set_a, probe));
            assert!(!w_set_contains(set_b, probe));
            assert!(EQ_A.load(Ordering::Relaxed) >= 1);
            assert!(EQ_B.load(Ordering::Relaxed) >= 1);
            assert!(w_set_contains(set_b, kb));
        }
    }

    thread_local! {
        static EQ_CLEAR_SET: std::cell::Cell<PyObjectRef> =
            const { std::cell::Cell::new(std::ptr::null_mut()) };
    }

    unsafe fn eq_clears_set(_a: PyObjectRef, _b: PyObjectRef) -> bool {
        let set = EQ_CLEAR_SET.with(std::cell::Cell::get);
        if !set.is_null() {
            w_set_clear(set);
        }
        false
    }

    #[test]
    fn table_owned_eq_that_clears_set_mid_lookup_misses() {
        crate::interp_exceptions::install_test_rpyexc();
        unsafe {
            let set = set_with_key_callbacks(eq_clears_set, collision_hash_42);
            EQ_CLEAR_SET.with(|c| c.set(set));
            let k1 = huge_long(0);
            let k2 = huge_long(1);
            assert_eq!(w_set_add_checked(set, k1), SET_ADD_OK);
            assert_eq!(w_set_len(set), 1);
            assert!(!w_set_contains(set, k2));
            assert_eq!(w_set_len(set), 0);
            EQ_CLEAR_SET.with(|c| c.set(std::ptr::null_mut()));
        }
    }

    #[test]
    fn table_owned_eq_that_raises_leaves_set_unchanged() {
        crate::interp_exceptions::install_test_rpyexc();
        unsafe fn raising_table_eq(a: PyObjectRef, _b: PyObjectRef) -> bool {
            crate::interp_exceptions::rpyexc_raise(a);
            false
        }
        unsafe {
            let set = set_with_key_callbacks(raising_table_eq, collision_hash_42);
            let k1 = huge_long(0);
            let k2 = huge_long(1);
            assert_eq!(w_set_add_checked(set, k1), SET_ADD_OK);
            let err = w_set_add_checked(set, k2);
            assert_eq!(err, SET_ADD_KEY);
            assert!(crate::interp_exceptions::rpyexc_occurred());
            let _ = crate::interp_exceptions::rpyexc_fetch();
            assert_eq!(w_set_len(set), 1);
            assert!(w_set_contains(set, k1));
            assert!(!w_set_contains(set, k2));
            if crate::interp_exceptions::rpyexc_occurred() {
                let _ = crate::interp_exceptions::rpyexc_fetch();
            }
        }
    }

    #[test]
    fn strategy_issubset_and_isdisjoint_respect_strategy_dispatch() {
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        unsafe {
            let empty = w_set_new();
            let ints = w_set_new();
            let ints_big = w_set_new();
            let bytes = w_set_new();
            let ascii = w_set_new();
            let ident = w_set_new();
            let obj = w_set_new();

            assert_eq!(w_set_add_checked(ints, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints, crate::w_int_new(2)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints_big, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints_big, crate::w_int_new(2)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints_big, crate::w_int_new(3)), SET_ADD_OK);
            assert_eq!(
                w_set_add_checked(bytes, crate::w_bytes_from_bytes(b"a")),
                SET_ADD_OK
            );
            assert_eq!(w_set_add_checked(ascii, crate::w_str_new("a")), SET_ADD_OK);
            let ident_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
            let o1 = crate::w_instance_new(ident_type);
            assert_eq!(w_set_add_checked(ident, o1), SET_ADD_OK);
            assert_eq!(w_set_add_checked(obj, huge_long(1)), SET_ADD_OK);

            assert_eq!(w_set_issubset(empty, ints).unwrap(), true);
            assert_eq!(w_set_issubset(ints, empty).unwrap(), false);
            assert_eq!(w_set_issubset(ints, ints_big).unwrap(), true);
            assert_eq!(w_set_issubset(ints_big, ints).unwrap(), false);
            assert_eq!(w_set_isdisjoint(empty, ints).unwrap(), true);
            assert_eq!(w_set_isdisjoint(ints, ints_big).unwrap(), false);

            // Incompatible unwrapped strategies answer without switching.
            assert_eq!(w_set_issubset(ints, bytes).unwrap(), false);
            assert_eq!(w_set_issubset(ints, ascii).unwrap(), false);
            assert_eq!(w_set_issubset(ints, ident).unwrap(), false);
            assert_eq!(w_set_isdisjoint(ints, bytes).unwrap(), true);
            assert_eq!(w_set_isdisjoint(ints, ascii).unwrap(), true);
            assert_eq!(w_set_isdisjoint(ints, ident).unwrap(), true);
            assert_eq!(w_set_isdisjoint(bytes, ident).unwrap(), true);
            assert_eq!(w_set_isdisjoint(ascii, ident).unwrap(), true);
            assert_eq!(
                (*(ints as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Int
            );
            assert_eq!(
                (*(bytes as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Bytes
            );
            assert_eq!(
                (*(ascii as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Ascii
            );
            assert_eq!(
                (*(ident as *const W_SetObject)).strategy.kind,
                SetStrategyKind::Identity
            );

            // Object vs Empty and Object vs Object.
            assert_eq!(w_set_issubset(obj, empty).unwrap(), false);
            assert_eq!(w_set_isdisjoint(obj, empty).unwrap(), true);
            assert_eq!(w_set_issubset(obj, obj).unwrap(), true);
            assert_eq!(w_set_isdisjoint(obj, obj).unwrap(), false);
        }
    }

    unsafe fn eq_custom_matches_int_one(a: PyObjectRef, b: PyObjectRef) -> bool {
        if a == b {
            return true;
        }
        let a_is_one = crate::py_type_check(a, &crate::INT_TYPE) && crate::w_int_get_value(a) == 1;
        let b_is_one = crate::py_type_check(b, &crate::INT_TYPE) && crate::w_int_get_value(b) == 1;
        let a_is_int = crate::py_type_check(a, &crate::INT_TYPE);
        let b_is_int = crate::py_type_check(b, &crate::INT_TYPE);
        (a_is_one && !b_is_int) || (b_is_one && !a_is_int)
    }

    #[test]
    fn wrapped_probe_captures_destination_before_hashing() {
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        _hooks.set_eq_w(Some(eq_custom_matches_int_one));
        INSTANCE_HASH.with(|cell| cell.set(1));
        unsafe {
            let key_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
            let key = crate::w_instance_new(key_type);

            let left = w_set_new();
            assert_eq!(w_set_add_checked(left, key), SET_ADD_OK);
            assert_eq!(strategy_kind(left), SetStrategyKind::Object);

            let right = w_set_new();
            assert_eq!(w_set_add_checked(right, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(strategy_kind(right), SetStrategyKind::Int);

            CLEAR_SET.with(|cell| cell.set(right));
            assert_eq!(w_set_issubset(left, right).unwrap(), true);
            assert_eq!(w_set_len(right), 0);
            assert_eq!(strategy_kind(right), SetStrategyKind::Empty);

            let right = w_set_new();
            assert_eq!(w_set_add_checked(right, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(strategy_kind(right), SetStrategyKind::Int);

            CLEAR_SET.with(|cell| cell.set(right));
            assert_eq!(w_set_isdisjoint(left, right).unwrap(), false);
            assert_eq!(w_set_len(right), 0);
            assert_eq!(strategy_kind(right), SetStrategyKind::Empty);

            CLEAR_SET.with(|cell| cell.set(std::ptr::null_mut()));
        }
    }

    thread_local! {
        static PROBE_LOG: std::cell::RefCell<Vec<PyObjectRef>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    unsafe fn eq_record_false(stored: PyObjectRef, _probe: PyObjectRef) -> bool {
        PROBE_LOG.with(|log| log.borrow_mut().push(stored));
        false
    }

    #[test]
    fn reentrant_lookup_follows_hash_probe_order_after_delete_and_reinsert() {
        crate::interp_exceptions::install_test_rpyexc();
        unsafe {
            let set = set_with_key_callbacks(eq_record_false, collision_hash_42);
            let sq = set_with_key_callbacks(eq_record_false, collision_hash_42);
            let a = huge_long(0);
            let b = huge_long(1);
            let c = huge_long(2);
            let d = huge_long(3);
            let q = huge_long(4);
            assert_eq!(w_set_add_checked(set, a), SET_ADD_OK);
            assert_eq!(w_set_add_checked(set, b), SET_ADD_OK);
            assert_eq!(w_set_add_checked(set, c), SET_ADD_OK);
            assert!(w_set_discard(set, a));
            assert_eq!(w_set_add_checked(set, d), SET_ADD_OK);
            assert_eq!(w_set_add_checked(sq, q), SET_ADD_OK);

            PROBE_LOG.with(|log| log.borrow_mut().clear());
            assert!(!w_set_contains(set, q));
            assert_eq!(PROBE_LOG.with(|log| log.borrow().clone()), vec![d, b, c]);

            PROBE_LOG.with(|log| log.borrow_mut().clear());
            assert_eq!(w_set_issubset(sq, set).unwrap(), false);
            assert_eq!(PROBE_LOG.with(|log| log.borrow().clone()), vec![d, b, c]);

            PROBE_LOG.with(|log| log.borrow_mut().clear());
            assert_eq!(w_set_isdisjoint(sq, set).unwrap(), true);
            assert_eq!(PROBE_LOG.with(|log| log.borrow().clone()), vec![d, b, c]);
        }
    }

    #[test]
    fn reentrant_lookup_checks_identity_before_hash() {
        crate::interp_exceptions::install_test_rpyexc();
        unsafe {
            let set = set_with_key_callbacks(eq_record_false, collision_hash_42);
            let trigger = huge_long(0);
            let m = huge_long(1);
            // On DICT_INITSIZE = 16, 17 & 15 == 1 == 1 & 15; `trigger` takes
            // index 1 and `m` takes index (5*1 + 1 + 1) & 15 == 7, which is
            // also (5*1 + 1 + 17) & 15 == 7 when probing `m` under hash 17.
            assert!(
                w_set_insert_key_checked(set, crate::dictmultiobject::ObjectKey(trigger), 17)
                    .is_ok()
            );
            assert!(w_set_insert_key_checked(set, crate::dictmultiobject::ObjectKey(m), 1).is_ok());

            PROBE_LOG.with(|log| log.borrow_mut().clear());
            assert_eq!(
                w_set_contains_key_checked(set, crate::dictmultiobject::ObjectKey(m), 17).unwrap(),
                true
            );
            assert_eq!(PROBE_LOG.with(|log| log.borrow().clone()), vec![trigger]);

            assert_eq!(
                w_set_discard_key_checked(set, crate::dictmultiobject::ObjectKey(m), 17).unwrap(),
                true
            );
            assert_eq!(w_set_len(set), 1);
        }
    }

    thread_local! {
        static REMOVE_A_SET: Cell<PyObjectRef> = const { Cell::new(std::ptr::null_mut()) };
        static REMOVE_A_KEY: Cell<PyObjectRef> = const { Cell::new(std::ptr::null_mut()) };
        static REMOVE_A_TRIGGER: Cell<PyObjectRef> = const { Cell::new(std::ptr::null_mut()) };
    }

    unsafe fn eq_remove_a_on_b(stored: PyObjectRef, _probe: PyObjectRef) -> bool {
        PROBE_LOG.with(|log| log.borrow_mut().push(stored));
        let trigger = REMOVE_A_TRIGGER.with(Cell::get);
        if !trigger.is_null() && stored == trigger {
            REMOVE_A_TRIGGER.with(|c| c.set(std::ptr::null_mut()));
            let set = REMOVE_A_SET.with(Cell::get);
            let a = REMOVE_A_KEY.with(Cell::get);
            w_set_discard(set, a);
        }
        false
    }

    #[test]
    fn reentrant_insert_does_not_revisit_tombstone_created_behind_probe() {
        crate::interp_exceptions::install_test_rpyexc();
        unsafe {
            let set = set_with_key_callbacks(eq_remove_a_on_b, collision_hash_42);
            let a = huge_long(0);
            let b = huge_long(1);
            let c = huge_long(2);
            let q = huge_long(3);
            REMOVE_A_SET.with(|cell| cell.set(std::ptr::null_mut()));
            REMOVE_A_KEY.with(|cell| cell.set(std::ptr::null_mut()));
            REMOVE_A_TRIGGER.with(|cell| cell.set(std::ptr::null_mut()));
            assert_eq!(w_set_add_checked(set, a), SET_ADD_OK);
            assert_eq!(w_set_add_checked(set, b), SET_ADD_OK);
            assert_eq!(w_set_add_checked(set, c), SET_ADD_OK);

            // Comparing `b` against `q` removes `a` behind the probe; `q` must
            // land at the terminating FREE slot instead of reusing `a`'s slot.
            REMOVE_A_SET.with(|cell| cell.set(set));
            REMOVE_A_KEY.with(|cell| cell.set(a));
            REMOVE_A_TRIGGER.with(|cell| cell.set(b));
            assert_eq!(w_set_add_checked(set, q), SET_ADD_OK);
            assert_eq!(w_set_len(set), 3);

            PROBE_LOG.with(|log| log.borrow_mut().clear());
            assert!(w_set_contains(set, q));
            assert_eq!(PROBE_LOG.with(|log| log.borrow().clone()), vec![b, c]);

            REMOVE_A_SET.with(|cell| cell.set(std::ptr::null_mut()));
            REMOVE_A_KEY.with(|cell| cell.set(std::ptr::null_mut()));
            REMOVE_A_TRIGGER.with(|cell| cell.set(std::ptr::null_mut()));
        }
    }

    #[test]
    fn strategy_intersect_preserves_strategy_and_avoids_switching_incompatible() {
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        unsafe {
            let empty = w_set_new();
            let ints = w_set_new();
            let ints2 = w_set_new();
            let ints_disj = w_set_new();
            let ints_big = w_set_new();
            let bytes = w_set_new();
            let bytes2 = w_set_new();
            let ascii = w_set_new();
            let ascii2 = w_set_new();
            let ident = w_set_new();
            let ident2 = w_set_new();

            assert_eq!(w_set_add_checked(ints, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints, crate::w_int_new(2)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints2, crate::w_int_new(2)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints2, crate::w_int_new(3)), SET_ADD_OK);
            assert_eq!(
                w_set_add_checked(ints_disj, crate::w_int_new(3)),
                SET_ADD_OK
            );
            assert_eq!(
                w_set_add_checked(ints_disj, crate::w_int_new(4)),
                SET_ADD_OK
            );
            assert_eq!(w_set_add_checked(ints_big, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints_big, crate::w_int_new(2)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints_big, crate::w_int_new(5)), SET_ADD_OK);

            assert_eq!(
                w_set_add_checked(bytes, crate::w_bytes_from_bytes(b"a")),
                SET_ADD_OK
            );
            assert_eq!(
                w_set_add_checked(bytes, crate::w_bytes_from_bytes(b"b")),
                SET_ADD_OK
            );
            assert_eq!(
                w_set_add_checked(bytes2, crate::w_bytes_from_bytes(b"b")),
                SET_ADD_OK
            );

            assert_eq!(w_set_add_checked(ascii, crate::w_str_new("a")), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ascii, crate::w_str_new("b")), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ascii2, crate::w_str_new("b")), SET_ADD_OK);

            let ident_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
            let o1 = crate::w_instance_new(ident_type);
            let o2 = crate::w_instance_new(ident_type);
            assert_eq!(w_set_add_checked(ident, o1), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ident, o2), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ident2, o2), SET_ADD_OK);

            let r_int = w_set_intersect(ints, ints2).ok().unwrap();
            assert_eq!(strategy_kind(r_int), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_int), 1);

            let r_int_empty = w_set_intersect(ints, ints_disj).ok().unwrap();
            assert_eq!(strategy_kind(r_int_empty), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_int_empty), 0);

            let r_bytes = w_set_intersect(bytes, bytes2).ok().unwrap();
            assert_eq!(strategy_kind(r_bytes), SetStrategyKind::Bytes);
            assert_eq!(w_set_len(r_bytes), 1);

            let r_ascii = w_set_intersect(ascii, ascii2).ok().unwrap();
            assert_eq!(strategy_kind(r_ascii), SetStrategyKind::Ascii);
            assert_eq!(w_set_len(r_ascii), 1);

            let r_ident = w_set_intersect(ident, ident2).ok().unwrap();
            assert_eq!(strategy_kind(r_ident), SetStrategyKind::Identity);
            assert_eq!(w_set_len(r_ident), 1);

            // Incompatible unwrapped strategies return Empty without switching either side.
            for other in [ascii2, bytes2, ident2] {
                let r = w_set_intersect(ints, other).ok().unwrap();
                assert_eq!(strategy_kind(r), SetStrategyKind::Empty);
                assert_eq!(w_set_len(r), 0);
            }
            assert_eq!(strategy_kind(ints), SetStrategyKind::Int);
            assert_eq!(strategy_kind(ascii2), SetStrategyKind::Ascii);
            assert_eq!(strategy_kind(bytes2), SetStrategyKind::Bytes);
            assert_eq!(strategy_kind(ident2), SetStrategyKind::Identity);

            // Empty operands.
            let r_ei = w_set_intersect(empty, ints).ok().unwrap();
            assert_eq!(strategy_kind(r_ei), SetStrategyKind::Empty);
            let r_ie = w_set_intersect(ints, empty).ok().unwrap();
            assert_eq!(strategy_kind(r_ie), SetStrategyKind::Empty);
            assert!(w_set_intersect_update(empty, ints).is_ok());
            assert_eq!(strategy_kind(empty), SetStrategyKind::Empty);
            let ints_clear = w_set_new();
            assert_eq!(
                w_set_add_checked(ints_clear, crate::w_int_new(1)),
                SET_ADD_OK
            );
            assert!(w_set_intersect_update(ints_clear, empty).is_ok());
            assert_eq!(strategy_kind(ints_clear), SetStrategyKind::Empty);
            assert_eq!(w_set_len(ints_clear), 0);

            // Result class follows left operand.
            let fset = w_frozenset_new();
            assert_eq!(w_set_add_checked(fset, crate::w_int_new(1)), SET_ADD_OK);
            assert!(is_frozenset(w_set_intersect(fset, ints).ok().unwrap()));
            assert!(!is_frozenset(w_set_intersect(ints, fset).ok().unwrap()));

            // intersect_update swaps when self is longer.
            assert!(w_set_intersect_update(ints_big, ints).is_ok());
            assert_eq!(strategy_kind(ints_big), SetStrategyKind::Int);
            assert_eq!(w_set_len(ints_big), 2);
        }
    }

    #[test]
    fn strategy_intersect_wrapped_reentrant_hash_clear() {
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        _hooks.set_eq_w(Some(eq_custom_matches_int_one));
        INSTANCE_HASH.with(|cell| cell.set(1));
        unsafe {
            let key_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
            let key = crate::w_instance_new(key_type);

            let left = w_set_new();
            assert_eq!(w_set_add_checked(left, key), SET_ADD_OK);
            assert_eq!(strategy_kind(left), SetStrategyKind::Object);

            let right = w_set_new();
            assert_eq!(w_set_add_checked(right, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(right, crate::w_int_new(2)), SET_ADD_OK);
            assert_eq!(strategy_kind(right), SetStrategyKind::Int);

            CLEAR_SET.with(|cell| cell.set(right));
            let res = w_set_intersect(left, right).ok().unwrap();
            assert_eq!(strategy_kind(res), SetStrategyKind::Object);
            assert_eq!(w_set_len(res), 1);
            assert_eq!(w_set_items(res), vec![key]);
            assert_eq!(w_set_len(right), 0);
            assert_eq!(strategy_kind(right), SetStrategyKind::Empty);

            CLEAR_SET.with(|cell| cell.set(std::ptr::null_mut()));
        }
    }

    #[test]
    fn strategy_symmetric_difference_preserves_strategy_and_base_type() {
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        unsafe {
            let empty = w_set_new();
            let empty_frozen = w_frozenset_new();
            let ints = w_set_new();
            let ints2 = w_set_new();
            let ints_same = w_set_new();
            let bytes = w_set_new();
            let bytes2 = w_set_new();
            let ascii = w_set_new();
            let ascii2 = w_set_new();
            let ident = w_set_new();
            let ident2 = w_set_new();
            let fset = w_frozenset_new();
            let id_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
            let o1 = crate::w_instance_new(id_type);
            let o2 = crate::w_instance_new(id_type);
            let o3 = crate::w_instance_new(id_type);

            assert_eq!(w_set_add_checked(ints, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints, crate::w_int_new(2)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints2, crate::w_int_new(2)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints2, crate::w_int_new(3)), SET_ADD_OK);
            assert_eq!(
                w_set_add_checked(ints_same, crate::w_int_new(1)),
                SET_ADD_OK
            );
            assert_eq!(
                w_set_add_checked(ints_same, crate::w_int_new(2)),
                SET_ADD_OK
            );
            assert_eq!(
                w_set_add_checked(bytes, crate::w_bytes_from_bytes(b"a")),
                SET_ADD_OK
            );
            assert_eq!(
                w_set_add_checked(bytes2, crate::w_bytes_from_bytes(b"b")),
                SET_ADD_OK
            );
            assert_eq!(w_set_add_checked(ascii, crate::w_str_new("a")), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ascii2, crate::w_str_new("b")), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ident, o1), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ident, o2), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ident2, o2), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ident2, o3), SET_ADD_OK);
            assert_eq!(w_set_add_checked(fset, crate::w_int_new(1)), SET_ADD_OK);

            // Same-strategy symmetric difference preserves strategy (even when empty).
            let r_int = w_set_symmetric_difference(ints, ints2).ok().unwrap();
            assert_eq!(strategy_kind(r_int), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_int), 2);
            let r_int_empty = w_set_symmetric_difference(ints, ints_same).ok().unwrap();
            assert_eq!(strategy_kind(r_int_empty), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_int_empty), 0);
            let r_bytes = w_set_symmetric_difference(bytes, bytes2).ok().unwrap();
            assert_eq!(strategy_kind(r_bytes), SetStrategyKind::Bytes);
            assert_eq!(w_set_len(r_bytes), 2);
            let r_ascii = w_set_symmetric_difference(ascii, ascii2).ok().unwrap();
            assert_eq!(strategy_kind(r_ascii), SetStrategyKind::Ascii);
            assert_eq!(w_set_len(r_ascii), 2);
            let r_ident = w_set_symmetric_difference(ident, ident2).ok().unwrap();
            assert_eq!(strategy_kind(r_ident), SetStrategyKind::Identity);
            assert_eq!(w_set_len(r_ident), 2);

            // Empty receiver preserves w_other's strategy and w_set's base type
            // ([3.15-spec] TestJointOps.test_symmetric_difference).
            let r_ei = w_set_symmetric_difference(empty, ints).ok().unwrap();
            assert!(!is_frozenset(r_ei));
            assert_eq!(strategy_kind(r_ei), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_ei), 2);
            let r_fi = w_set_symmetric_difference(empty_frozen, ints).ok().unwrap();
            assert!(is_frozenset(r_fi));
            assert_eq!(strategy_kind(r_fi), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_fi), 2);
            let r_sf = w_set_symmetric_difference(empty, fset).ok().unwrap();
            assert!(!is_frozenset(r_sf));
            assert_eq!(strategy_kind(r_sf), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_sf), 1);
            let r_ie = w_set_symmetric_difference(ints, empty).ok().unwrap();
            assert!(!is_frozenset(r_ie));
            assert_eq!(strategy_kind(r_ie), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_ie), 2);

            // symmetric_difference_update on empty adopts other's strategy.
            assert!(w_set_symmetric_difference_update(empty, ints).is_ok());
            assert_eq!(strategy_kind(empty), SetStrategyKind::Int);
            assert_eq!(w_set_len(empty), 2);
            // Self symmetric_difference_update empties while keeping strategy.
            assert!(w_set_symmetric_difference_update(empty, empty).is_ok());
            assert_eq!(strategy_kind(empty), SetStrategyKind::Int);
            assert_eq!(w_set_len(empty), 0);

            // Cross-strategy produces ObjectSetStrategy and switches both
            // operands via `has_key`, matching `pypy3`.
            let r_mixed = w_set_symmetric_difference(ints, ascii).ok().unwrap();
            assert_eq!(strategy_kind(r_mixed), SetStrategyKind::Object);
            assert_eq!(w_set_len(r_mixed), 3);
            assert_eq!(strategy_kind(ints), SetStrategyKind::Object);
            assert_eq!(strategy_kind(ascii), SetStrategyKind::Object);
        }
    }

    #[test]
    fn strategy_symmetric_difference_wrapped_reentrant_hash_clear() {
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        _hooks.set_eq_w(Some(eq_custom_matches_int_one));
        INSTANCE_HASH.with(|cell| cell.set(1));
        unsafe {
            let key_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
            let key = crate::w_instance_new(key_type);

            let left = w_set_new();
            assert_eq!(w_set_add_checked(left, key), SET_ADD_OK);
            assert_eq!(strategy_kind(left), SetStrategyKind::Object);

            let right = w_set_new();
            assert_eq!(w_set_add_checked(right, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(right, crate::w_int_new(2)), SET_ADD_OK);
            assert_eq!(strategy_kind(right), SetStrategyKind::Int);

            CLEAR_SET.with(|cell| cell.set(right));
            let res = w_set_symmetric_difference(left, right).ok().unwrap();
            assert_eq!(strategy_kind(res), SetStrategyKind::Object);
            assert_eq!(w_set_len(res), 0);
            assert_eq!(w_set_len(right), 0);
            assert_eq!(strategy_kind(right), SetStrategyKind::Empty);

            CLEAR_SET.with(|cell| cell.set(std::ptr::null_mut()));
        }
    }

    #[test]
    fn strategy_symmetric_difference_wrapped_pass2_reentrant_clear() {
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        _hooks.set_eq_w(Some(eq_custom_matches_int_one));
        INSTANCE_HASH.with(|cell| cell.set(7));
        unsafe {
            let key_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
            let a = crate::w_instance_new(key_type);
            let b = crate::w_instance_new(key_type);

            let left = w_set_new();
            assert_eq!(w_set_add_checked(left, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(strategy_kind(left), SetStrategyKind::Int);

            let right = w_set_new();
            assert_eq!(w_set_add_checked(right, a), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(8));
            assert_eq!(w_set_add_checked(right, b), SET_ADD_OK);
            assert_eq!(strategy_kind(right), SetStrategyKind::Object);

            // Clearing `right` during Pass 2's first `__hash__` must not
            // truncate the captured iterator over `right`'s backing table.
            CLEAR_SET.with(|cell| cell.set(right));
            let res = w_set_symmetric_difference(left, right).ok().unwrap();
            assert_eq!(strategy_kind(res), SetStrategyKind::Object);
            assert_eq!(w_set_len(res), 3);
            assert_eq!(w_set_len(right), 0);
            assert_eq!(strategy_kind(right), SetStrategyKind::Empty);

            CLEAR_SET.with(|cell| cell.set(std::ptr::null_mut()));
        }
    }

    #[test]
    fn strategy_difference_preserves_strategy_and_base_type() {
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        unsafe {
            let ident_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
            let obj_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
            let o1 = crate::w_instance_new(ident_type);
            let o2 = crate::w_instance_new(ident_type);
            let o3 = crate::w_instance_new(ident_type);
            let obj1 = crate::w_instance_new(obj_type);
            let obj2 = crate::w_instance_new(obj_type);

            let empty = w_set_new();
            let empty_frozen = w_frozenset_new();
            let ints = w_set_new();
            let ints2 = w_set_new();
            let bytes = w_set_new();
            let bytes2 = w_set_new();
            let ascii = w_set_new();
            let ascii2 = w_set_new();
            let ident = w_set_new();
            let ident2 = w_set_new();
            let objs = w_set_new();
            let objs2 = w_set_new();
            let fset = w_frozenset_new();

            assert_eq!(w_set_add_checked(ints, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints, crate::w_int_new(2)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints2, crate::w_int_new(2)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints2, crate::w_int_new(3)), SET_ADD_OK);
            assert_eq!(
                w_set_add_checked(bytes, crate::w_bytes_from_bytes(b"a")),
                SET_ADD_OK
            );
            assert_eq!(
                w_set_add_checked(bytes, crate::w_bytes_from_bytes(b"b")),
                SET_ADD_OK
            );
            assert_eq!(
                w_set_add_checked(bytes2, crate::w_bytes_from_bytes(b"b")),
                SET_ADD_OK
            );
            assert_eq!(w_set_add_checked(ascii, crate::w_str_new("a")), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ascii, crate::w_str_new("b")), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ascii2, crate::w_str_new("b")), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ident, o1), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ident, o2), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ident2, o2), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ident2, o3), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(1));
            assert_eq!(w_set_add_checked(objs, obj1), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(2));
            assert_eq!(w_set_add_checked(objs, obj2), SET_ADD_OK);
            assert_eq!(w_set_add_checked(objs2, obj2), SET_ADD_OK);
            assert_eq!(w_set_add_checked(fset, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(fset, crate::w_int_new(2)), SET_ADD_OK);

            // Same-strategy difference preserves strategy (even when empty).
            let r_int = w_set_difference(ints, ints2).ok().unwrap();
            assert_eq!(strategy_kind(r_int), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_int), 1);
            let r_int_self = w_set_difference(ints, ints).ok().unwrap();
            assert_eq!(strategy_kind(r_int_self), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_int_self), 0);
            let r_bytes = w_set_difference(bytes, bytes2).ok().unwrap();
            assert_eq!(strategy_kind(r_bytes), SetStrategyKind::Bytes);
            assert_eq!(w_set_len(r_bytes), 1);
            let r_ascii = w_set_difference(ascii, ascii2).ok().unwrap();
            assert_eq!(strategy_kind(r_ascii), SetStrategyKind::Ascii);
            assert_eq!(w_set_len(r_ascii), 1);
            let r_ident = w_set_difference(ident, ident2).ok().unwrap();
            assert_eq!(strategy_kind(r_ident), SetStrategyKind::Identity);
            assert_eq!(w_set_len(r_ident), 1);
            let r_obj = w_set_difference(objs, objs2).ok().unwrap();
            assert_eq!(strategy_kind(r_obj), SetStrategyKind::Object);
            assert_eq!(w_set_len(r_obj), 1);

            // Incompatible strategies copy left directly without switching either side.
            let r_ia = w_set_difference(ints, ascii).ok().unwrap();
            assert_eq!(strategy_kind(r_ia), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_ia), 2);
            assert_eq!(strategy_kind(ints), SetStrategyKind::Int);
            assert_eq!(strategy_kind(ascii), SetStrategyKind::Ascii);
            let r_ib = w_set_difference(ints, bytes).ok().unwrap();
            assert_eq!(strategy_kind(r_ib), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_ib), 2);
            assert_eq!(strategy_kind(bytes), SetStrategyKind::Bytes);
            let r_ba = w_set_difference(bytes, ascii).ok().unwrap();
            assert_eq!(strategy_kind(r_ba), SetStrategyKind::Bytes);
            assert_eq!(w_set_len(r_ba), 2);
            let r_ie = w_set_difference(ints, empty).ok().unwrap();
            assert_eq!(strategy_kind(r_ie), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_ie), 2);

            // Empty receiver and frozenset preserve left's base type.
            let r_ei = w_set_difference(empty, ints).ok().unwrap();
            assert!(!is_frozenset(r_ei));
            assert_eq!(strategy_kind(r_ei), SetStrategyKind::Empty);
            assert_eq!(w_set_len(r_ei), 0);
            let r_fi = w_set_difference(empty_frozen, ints).ok().unwrap();
            assert!(is_frozenset(r_fi));
            assert_eq!(strategy_kind(r_fi), SetStrategyKind::Empty);
            assert_eq!(w_set_len(r_fi), 0);
            let r_fset = w_set_difference(fset, ints2).ok().unwrap();
            assert!(is_frozenset(r_fset));
            assert_eq!(strategy_kind(r_fset), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_fset), 1);
            let r_sf = w_set_difference(ints, fset).ok().unwrap();
            assert!(!is_frozenset(r_sf));
            assert_eq!(strategy_kind(r_sf), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_sf), 0);

            // Compatible different strategies keep left's strategy.
            // `INSTANCE_HASH` is 1, so both `obj1` and `obj2` match `1` under
            // `eq_custom_matches_int_one` when re-hashed against `ints`.
            _hooks.set_eq_w(Some(eq_custom_matches_int_one));
            INSTANCE_HASH.with(|cell| cell.set(1));
            let r_io = w_set_difference(ints, objs).ok().unwrap();
            assert_eq!(strategy_kind(r_io), SetStrategyKind::Int);
            assert_eq!(w_set_len(r_io), 1);
            let r_oi = w_set_difference(objs, ints).ok().unwrap();
            assert_eq!(strategy_kind(r_oi), SetStrategyKind::Object);
            assert_eq!(w_set_len(r_oi), 0);
        }
    }

    #[test]
    fn strategy_difference_wrapped_reentrant_clear() {
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        _hooks.set_eq_w(Some(eq_custom_matches_int_one));
        INSTANCE_HASH.with(|cell| cell.set(1));
        unsafe {
            let key_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
            let a = crate::w_instance_new(key_type);
            let b = crate::w_instance_new(key_type);

            // Object - Int: clearing `left` during __hash__ keeps the
            // captured `left` walk and `ObjectSetStrategy` result valid.
            let left = w_set_new();
            assert_eq!(w_set_add_checked(left, a), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(2));
            assert_eq!(w_set_add_checked(left, b), SET_ADD_OK);
            let right = w_set_new();
            assert_eq!(w_set_add_checked(right, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(right, crate::w_int_new(3)), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(1));
            CLEAR_SET.with(|cell| cell.set(left));
            let res_oi = w_set_difference(left, right).ok().unwrap();
            assert_eq!(strategy_kind(res_oi), SetStrategyKind::Empty);
            assert_eq!(w_set_len(res_oi), 0);
            assert_eq!(strategy_kind(left), SetStrategyKind::Empty);

            // Object - Int: clearing `right` during __hash__ keeps the
            // captured `left` walk and `ObjectSetStrategy` result valid.
            let left2 = w_set_new();
            assert_eq!(w_set_add_checked(left2, a), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(2));
            assert_eq!(w_set_add_checked(left2, b), SET_ADD_OK);
            let right2 = w_set_new();
            assert_eq!(w_set_add_checked(right2, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(right2, crate::w_int_new(3)), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(1));
            CLEAR_SET.with(|cell| cell.set(right2));
            let res_or = w_set_difference(left2, right2).ok().unwrap();
            assert_eq!(strategy_kind(res_or), SetStrategyKind::Object);
            assert_eq!(w_set_len(res_or), 1);
            assert_eq!(strategy_kind(right2), SetStrategyKind::Empty);

            CLEAR_SET.with(|cell| cell.set(std::ptr::null_mut()));
        }
    }

    #[test]
    fn strategy_difference_reentrant_strategy_switch_keeps_storage_consistent() {
        thread_local! {
            static SWITCH_TARGET: std::cell::Cell<PyObjectRef> =
                const { std::cell::Cell::new(std::ptr::null_mut()) };
        }
        unsafe fn eq_switch_to_object_on_int_one(a: PyObjectRef, b: PyObjectRef) -> bool {
            let target = SWITCH_TARGET.with(|cell| cell.get());
            if !target.is_null() {
                SWITCH_TARGET.with(|cell| cell.set(std::ptr::null_mut()));
                assert_eq!(w_set_add_checked(target, crate::w_str_new("x")), SET_ADD_OK);
            }
            eq_custom_matches_int_one(a, b)
        }
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        _hooks.set_eq_w(Some(eq_switch_to_object_on_int_one));
        INSTANCE_HASH.with(|cell| cell.set(1));
        unsafe {
            let key_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
            let obj = crate::w_instance_new(key_type);

            let ints = w_set_new();
            assert_eq!(w_set_add_checked(ints, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints, crate::w_int_new(2)), SET_ADD_OK);
            assert_eq!(strategy_kind(ints), SetStrategyKind::Int);

            let objs = w_set_new();
            assert_eq!(w_set_add_checked(objs, obj), SET_ADD_OK);
            assert_eq!(strategy_kind(objs), SetStrategyKind::Object);

            // Switching `ints` from `IntegerSetStrategy` to `ObjectSetStrategy`
            // during `w_set_difference` must not tag the `IntegerSetStrategy`
            // result storage as `ObjectSetStrategy` (`[3.15-spec]` + memory safety).
            SWITCH_TARGET.with(|cell| cell.set(ints));
            let res = w_set_difference(ints, objs).ok().unwrap();
            assert_eq!(strategy_kind(ints), SetStrategyKind::Object);
            assert_eq!(strategy_kind(res), SetStrategyKind::Int);
            assert_eq!(w_set_len(res), 1);
            let keys = w_set_items(res);
            assert_eq!(keys.len(), 1);
            assert_eq!(crate::w_int_get_value(keys[0]), 2);
            SWITCH_TARGET.with(|cell| cell.set(std::ptr::null_mut()));
        }
    }

    #[test]
    fn strategy_difference_update_preserves_strategy_and_reentrant_clear() {
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        _hooks.set_eq_w(Some(eq_custom_matches_int_one));
        unsafe {
            let key_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
            let a = crate::w_instance_new(key_type);
            let b = crate::w_instance_new(key_type);
            let c = crate::w_instance_new(key_type);
            let d = crate::w_instance_new(key_type);

            // small int -= big int keeps IntegerSetStrategy.
            let s_small = w_set_new();
            assert_eq!(w_set_add_checked(s_small, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(s_small, crate::w_int_new(2)), SET_ADD_OK);
            let s_big = w_set_new();
            for v in [2, 3, 4] {
                assert_eq!(w_set_add_checked(s_big, crate::w_int_new(v)), SET_ADD_OK);
            }
            assert!(w_set_difference_update_from_set(s_small, s_big).is_ok());
            assert_eq!(strategy_kind(s_small), SetStrategyKind::Int);
            assert_eq!(w_set_len(s_small), 1);

            // big int -= small int keeps IntegerSetStrategy.
            assert!(w_set_difference_update_from_set(s_big, s_small).is_ok());
            assert_eq!(strategy_kind(s_big), SetStrategyKind::Int);
            assert_eq!(w_set_len(s_big), 3);

            // Self difference_update empties while keeping strategy.
            assert!(w_set_difference_update_from_set(s_small, s_small).is_ok());
            assert_eq!(strategy_kind(s_small), SetStrategyKind::Int);
            assert_eq!(w_set_len(s_small), 0);

            // Incompatible small int -= big ascii keeps IntegerSetStrategy.
            let ints = w_set_new();
            assert_eq!(w_set_add_checked(ints, crate::w_int_new(1)), SET_ADD_OK);
            let ascii = w_set_new();
            for ch in ["a", "b", "c"] {
                assert_eq!(w_set_add_checked(ascii, crate::w_str_new(ch)), SET_ADD_OK);
            }
            assert!(w_set_difference_update_from_set(ints, ascii).is_ok());
            assert_eq!(strategy_kind(ints), SetStrategyKind::Int);
            assert_eq!(w_set_len(ints), 1);

            // small int -= big obj uses _difference_base and keeps IntegerSetStrategy.
            INSTANCE_HASH.with(|cell| cell.set(1));
            let ints2 = w_set_new();
            assert_eq!(w_set_add_checked(ints2, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints2, crate::w_int_new(2)), SET_ADD_OK);
            let objs3 = w_set_new();
            assert_eq!(w_set_add_checked(objs3, a), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(3));
            assert_eq!(w_set_add_checked(objs3, b), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(4));
            assert_eq!(w_set_add_checked(objs3, c), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(1));
            assert!(w_set_difference_update_from_set(ints2, objs3).is_ok());
            assert_eq!(strategy_kind(ints2), SetStrategyKind::Int);
            assert_eq!(w_set_len(ints2), 1);

            // big int -= small obj switches to ObjectSetStrategy and reuses
            // `objs1`'s stored hash without calling `__hash__` ([3.15-spec]).
            let ints3 = w_set_new();
            assert_eq!(w_set_add_checked(ints3, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints3, crate::w_int_new(2)), SET_ADD_OK);
            let objs1 = w_set_new();
            INSTANCE_HASH.with(|cell| cell.set(1));
            assert_eq!(w_set_add_checked(objs1, d), SET_ADD_OK);
            RAISE_INSTANCE_HASH.with(|cell| cell.set(true));
            assert!(w_set_difference_update_from_set(ints3, objs1).is_ok());
            RAISE_INSTANCE_HASH.with(|cell| cell.set(false));
            assert_eq!(strategy_kind(ints3), SetStrategyKind::Object);
            assert_eq!(w_set_len(ints3), 1);

            // small obj -= big obj with reentrant left.clear() uses captured
            // storage via _difference_base (no ChangedSize error).
            INSTANCE_HASH.with(|cell| cell.set(1));
            let small_obj = w_set_new();
            assert_eq!(w_set_add_checked(small_obj, a), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(2));
            assert_eq!(w_set_add_checked(small_obj, b), SET_ADD_OK);
            let big_int = w_set_new();
            for v in [1, 3, 4] {
                assert_eq!(w_set_add_checked(big_int, crate::w_int_new(v)), SET_ADD_OK);
            }
            INSTANCE_HASH.with(|cell| cell.set(1));
            CLEAR_SET.with(|cell| cell.set(small_obj));
            assert!(w_set_difference_update_from_set(small_obj, big_int).is_ok());
            assert_eq!(strategy_kind(small_obj), SetStrategyKind::Empty);
            assert_eq!(w_set_len(small_obj), 0);

            // big obj -= small obj with reentrant right.clear() during `__eq__`
            // walks captured right storage (no ChangedSize error). Same-strategy
            // `Object -= Object` uses `iterkeys_with_hash` + `delitem_with_hash`,
            // so `__hash__` is not called.
            unsafe fn eq_clear_and_match_int_one(a: PyObjectRef, b: PyObjectRef) -> bool {
                let clear = EQ_CLEAR_SET.with(|cell| cell.replace(std::ptr::null_mut()));
                if !clear.is_null() {
                    w_set_clear(clear);
                }
                eq_custom_matches_int_one(a, b)
            }
            let big_obj = w_set_new();
            assert_eq!(w_set_add_checked(big_obj, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(big_obj, crate::w_int_new(2)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(big_obj, crate::w_int_new(3)), SET_ADD_OK);
            switch_to_object_strategy(big_obj).unwrap();
            let small_other = w_set_new();
            INSTANCE_HASH.with(|cell| cell.set(1));
            assert_eq!(w_set_add_checked(small_other, c), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(9));
            assert_eq!(w_set_add_checked(small_other, d), SET_ADD_OK);
            _hooks.set_eq_w(Some(eq_clear_and_match_int_one));
            EQ_CLEAR_SET.with(|c| c.set(small_other));
            assert!(w_set_difference_update_from_set(big_obj, small_other).is_ok());
            assert_eq!(strategy_kind(small_other), SetStrategyKind::Empty);
            assert_eq!(strategy_kind(big_obj), SetStrategyKind::Object);
            assert_eq!(w_set_len(big_obj), 2);

            EQ_CLEAR_SET.with(|c| c.set(std::ptr::null_mut()));
            CLEAR_SET.with(|cell| cell.set(std::ptr::null_mut()));
        }
    }

    #[test]
    fn strategy_difference_update_reentrant_clear_and_switch() {
        thread_local! {
            static SWITCH_TARGET: std::cell::Cell<PyObjectRef> =
                const { std::cell::Cell::new(std::ptr::null_mut()) };
        }
        unsafe fn eq_clear_on_int_one(a: PyObjectRef, b: PyObjectRef) -> bool {
            let clear = EQ_CLEAR_SET.with(|cell| cell.replace(std::ptr::null_mut()));
            if !clear.is_null() {
                w_set_clear(clear);
            }
            eq_custom_matches_int_one(a, b)
        }
        unsafe fn eq_switch_on_int_one(a: PyObjectRef, b: PyObjectRef) -> bool {
            let target = SWITCH_TARGET.with(|cell| cell.replace(std::ptr::null_mut()));
            if !target.is_null() {
                assert_eq!(w_set_add_checked(target, crate::w_str_new("x")), SET_ADD_OK);
            }
            eq_custom_matches_int_one(a, b)
        }
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        unsafe {
            let key_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
            let k1 = crate::w_instance_new(key_type);
            let k3 = crate::w_instance_new(key_type);
            let k4 = crate::w_instance_new(key_type);
            let big_obj = w_set_new();
            INSTANCE_HASH.with(|cell| cell.set(1));
            assert_eq!(w_set_add_checked(big_obj, k1), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(3));
            assert_eq!(w_set_add_checked(big_obj, k3), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(4));
            assert_eq!(w_set_add_checked(big_obj, k4), SET_ADD_OK);

            // (a) Clearing small_int during __eq__ preserves EmptySetStrategy (no resurrected 2).
            let small_int = w_set_new();
            assert_eq!(
                w_set_add_checked(small_int, crate::w_int_new(1)),
                SET_ADD_OK
            );
            assert_eq!(
                w_set_add_checked(small_int, crate::w_int_new(2)),
                SET_ADD_OK
            );
            _hooks.set_eq_w(Some(eq_clear_on_int_one));
            EQ_CLEAR_SET.with(|c| c.set(small_int));
            assert!(w_set_difference_update_from_set(small_int, big_obj).is_ok());
            assert_eq!(strategy_kind(small_int), SetStrategyKind::Empty);
            assert_eq!(w_set_len(small_int), 0);

            // (b) Switching small_int to ObjectSetStrategy during __eq__ keeps
            // strategy and storage consistent (no crash like pypy3 7.3.23 rc=139).
            let small_int2 = w_set_new();
            assert_eq!(
                w_set_add_checked(small_int2, crate::w_int_new(1)),
                SET_ADD_OK
            );
            assert_eq!(
                w_set_add_checked(small_int2, crate::w_int_new(2)),
                SET_ADD_OK
            );
            _hooks.set_eq_w(Some(eq_switch_on_int_one));
            SWITCH_TARGET.with(|c| c.set(small_int2));
            assert!(w_set_difference_update_from_set(small_int2, big_obj).is_ok());
            assert_eq!(strategy_kind(small_int2), SetStrategyKind::Int);
            assert_eq!(w_set_len(small_int2), 1);

            EQ_CLEAR_SET.with(|c| c.set(std::ptr::null_mut()));
            SWITCH_TARGET.with(|c| c.set(std::ptr::null_mut()));
        }
    }

    #[test]
    fn strategy_equals_dispatches_across_strategies() {
        unsafe fn eq_clear_and_match_int_one(a: PyObjectRef, b: PyObjectRef) -> bool {
            let clear = EQ_CLEAR_SET.with(|cell| cell.replace(std::ptr::null_mut()));
            if !clear.is_null() {
                w_set_clear(clear);
            }
            eq_custom_matches_int_one(a, b)
        }
        let _hooks = install_identity_hash_hook();
        install_compares_by_identity_hook(&_hooks);
        _hooks.set_eq_w(Some(eq_custom_matches_int_one));
        unsafe {
            let key_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_NO));
            let ident_type = new_ident_type(Some(crate::COMPARES_BY_IDENTITY_YES));
            let k1 = crate::w_instance_new(key_type);
            let k2 = crate::w_instance_new(key_type);
            let id1 = crate::w_instance_new(ident_type);
            let id2 = crate::w_instance_new(ident_type);

            let empty = w_set_new();
            let empty_int = w_set_new();
            assert_eq!(
                w_set_add_checked(empty_int, crate::w_int_new(1)),
                SET_ADD_OK
            );
            assert!(w_set_difference_update_from_set(empty_int, empty_int).is_ok());
            assert_eq!(strategy_kind(empty_int), SetStrategyKind::Int);
            assert_eq!(w_set_len(empty_int), 0);

            let empty_bytes = w_set_new();
            assert_eq!(
                w_set_add_checked(empty_bytes, crate::w_bytes_from_bytes(b"a")),
                SET_ADD_OK
            );
            assert!(w_set_difference_update_from_set(empty_bytes, empty_bytes).is_ok());
            assert_eq!(strategy_kind(empty_bytes), SetStrategyKind::Bytes);
            assert_eq!(w_set_len(empty_bytes), 0);

            assert!(w_set_equals(empty, empty_int).unwrap());
            assert!(w_set_equals(empty_int, empty).unwrap());
            assert!(w_set_equals(empty_int, empty_bytes).unwrap());

            let ints = w_set_new();
            assert_eq!(w_set_add_checked(ints, crate::w_int_new(1)), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ints, crate::w_int_new(2)), SET_ADD_OK);
            let ints_same = w_set_new();
            assert_eq!(
                w_set_add_checked(ints_same, crate::w_int_new(2)),
                SET_ADD_OK
            );
            assert_eq!(
                w_set_add_checked(ints_same, crate::w_int_new(1)),
                SET_ADD_OK
            );
            let ints_diff = w_set_new();
            assert_eq!(
                w_set_add_checked(ints_diff, crate::w_int_new(1)),
                SET_ADD_OK
            );
            assert_eq!(
                w_set_add_checked(ints_diff, crate::w_int_new(3)),
                SET_ADD_OK
            );
            let ints_short = w_set_new();
            assert_eq!(
                w_set_add_checked(ints_short, crate::w_int_new(1)),
                SET_ADD_OK
            );

            assert!(w_set_equals(ints, ints_same).unwrap());
            assert!(!w_set_equals(ints, ints_diff).unwrap());
            assert!(!w_set_equals(ints, ints_short).unwrap());
            assert!(!w_set_equals(empty, ints).unwrap());
            assert!(!w_set_equals(ints, empty).unwrap());

            // Incompatible same-length pairs return false without switching strategy.
            let bytes = w_set_new();
            assert_eq!(
                w_set_add_checked(bytes, crate::w_bytes_from_bytes(b"a")),
                SET_ADD_OK
            );
            assert_eq!(
                w_set_add_checked(bytes, crate::w_bytes_from_bytes(b"b")),
                SET_ADD_OK
            );
            let ascii = w_set_new();
            assert_eq!(w_set_add_checked(ascii, crate::w_str_new("a")), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ascii, crate::w_str_new("b")), SET_ADD_OK);
            let ident = w_set_new();
            assert_eq!(w_set_add_checked(ident, id1), SET_ADD_OK);
            assert_eq!(w_set_add_checked(ident, id2), SET_ADD_OK);

            for other in [bytes, ascii, ident] {
                assert!(!w_set_equals(ints, other).unwrap());
                assert!(!w_set_equals(other, ints).unwrap());
            }
            assert_eq!(strategy_kind(ints), SetStrategyKind::Int);
            assert_eq!(strategy_kind(bytes), SetStrategyKind::Bytes);
            assert_eq!(strategy_kind(ascii), SetStrategyKind::Ascii);
            assert_eq!(strategy_kind(ident), SetStrategyKind::Identity);

            // Compatible mixed-strategy (Int vs Object) and reentrant clear during Object == Int.
            let obj = w_set_new();
            INSTANCE_HASH.with(|cell| cell.set(1));
            assert_eq!(w_set_add_checked(obj, k1), SET_ADD_OK);
            INSTANCE_HASH.with(|cell| cell.set(2));
            assert_eq!(w_set_add_checked(obj, k2), SET_ADD_OK);
            assert!(!w_set_equals(ints, obj).unwrap());

            let obj_one = w_set_new();
            INSTANCE_HASH.with(|cell| cell.set(1));
            assert_eq!(w_set_add_checked(obj_one, k1), SET_ADD_OK);
            assert!(w_set_equals(ints_short, obj_one).unwrap());
            assert!(w_set_equals(obj_one, ints_short).unwrap());

            _hooks.set_eq_w(Some(eq_clear_and_match_int_one));
            EQ_CLEAR_SET.with(|c| c.set(obj_one));
            assert!(w_set_equals(obj_one, ints_short).unwrap());
            assert_eq!(strategy_kind(obj_one), SetStrategyKind::Empty);
            EQ_CLEAR_SET.with(|c| c.set(std::ptr::null_mut()));
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__setobject.rs"
    ));
}
