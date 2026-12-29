//! W_ListObject — Python `list` with a minimal PyPy-style strategy split.
//!
//! Homogeneous integer and float lists keep unboxed storage, matching PyPy's
//! `IntegerListStrategy` / `FloatListStrategy` direction. Mixed lists fall back
//! to object storage.
//! The JIT's current raw-array fast path only handles object storage.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::object_array::{
    FloatItemsBlock, ItemsBlock, TYPED_ITEMS_BLOCK_ITEMS_OFFSET, TypedItemsBlock,
    alloc_list_items_block_gc, alloc_typed_items_block, dealloc_list_items_block,
    gc_float_array_gc_type_id, gc_int_array_gc_type_id, items_block_capacity,
    items_block_items_base, items_block_set_ref, ll_arraycopy_items_block, ll_new_int_items,
    ll_new_items_array, try_alloc_typed_items_block_nursery, typed_items_block_clear,
    typed_items_block_items_base,
};
use crate::pyobject::*;
use crate::{
    FloatArray, IntArray,
    bytes_array::BytesArray,
    bytesobject::{BYTES_TYPE, w_bytes_block, w_bytes_from_block},
    floatobject::w_float_get_value,
    floatobject::w_float_new,
    intobject::{w_int_get_value, w_int_new},
    longobject::jit_bigint_to_i64_value,
    longobject::w_long_fits_int,
    longobject::w_long_get_value,
    tupleobject::is_plain_float_strict,
    unicode_array::UnicodeArray,
    unicodeobject::{w_str_from_storage, w_str_is_ascii, w_str_storage},
};
use std::sync::atomic::{AtomicUsize, Ordering};

/// `rstr.py` `AbstractStringRepr.ll_strcmp` — `StringSort.lt` is `a < b`.
#[inline(always)]
pub fn string_sort_chars_cmp(left: &[u8], right: &[u8]) -> isize {
    crate::object_array::ll_chars_strcmp(left, right)
}

// PyPy's list strategy/storage transitions are indivisible under its GIL.
// Pyre keeps the list itself as the sole semantic owner and uses only narrow
// address-striped reentrant synchronization around those transitions.
static LIST_LOCKS: crate::objlock::LockFamily = crate::objlock::LockFamily::new();

pub type ListGuard = crate::objlock::ObjectLockGuard;

/// PyPy runs every list operation under the GIL and has no per-list lock
/// (`pypy/objspace/std/listobject.py`). `gil.py` `GILThreadLocals.gil_ready`
/// (`_immutable_fields_ = ['gil_ready?']`) stays 0 until `setup_threads`, so
/// while the process has no other thread the guard holds the zero word and
/// its release does nothing: a traced body records no lock call and a list
/// the trace allocated stays virtual across it.  Publication fails the guard
/// on the folded zero; the retrace calls [`w_list_lock_acquire`], which is
/// still a no-op while the calling thread holds the GIL.
pub unsafe fn w_list_lock(obj: PyObjectRef) -> ListGuard {
    let ready = crate::gil_ready::gil_ready_word();
    let lock = if ready != 0 {
        w_list_lock_acquire(obj)
    } else {
        0
    };
    crate::objlock::ObjectLockGuard::from_word(lock)
}

/// [`w_list_lock`] for the residual-call ABI: the guard's lock word.
/// Arguments and the result are descr words (`'r'`/`'i'` → i64;
/// `descr.py` `CallDescr.create_call_stub`, `callbuilder.py` `emit_raw_call`).
/// Conversion matches `helper_arg_from_i64` / `helper_return_to_i64` on the
/// macro trampoline (`emit_helper_fnaddr_registration`). The jitcode's drop
/// of the guard releases it through [`w_list_lock_release`].
/// `obj` must be a live list, as for [`w_list_lock_acquire`].
pub extern "C" fn w_list_lock_jit_abi(obj: i64) -> i64 {
    let obj = obj as usize as PyObjectRef;
    unsafe { w_list_lock(obj) }.into_word() as i64
}

// The traced call names `w_list_lock`. Its return is `ListGuard`, which the
// residual trampoline cannot project, so publish the word-returning entry
// under that path.
#[cfg(not(target_arch = "wasm32"))]
#[majit_ir::linkme::distributed_slice(majit_ir::helper_fnaddr::HELPER_FNADDRS)]
#[linkme(crate = majit_ir::linkme)]
#[allow(non_upper_case_globals)]
static W_LIST_LOCK_JIT_ABI: majit_ir::helper_fnaddr::HelperFnAddr =
    majit_ir::helper_fnaddr::HelperFnAddr::new(
        "pyre_object::listobject::w_list_lock",
        w_list_lock_jit_abi as *const (),
        1,
        "w>w",
    );

#[cfg(target_arch = "wasm32")]
#[ctor::ctor(unsafe)]
fn register_w_list_lock_jit_abi() {
    majit_ir::helper_fnaddr::register(
        "pyre_object::listobject::w_list_lock",
        w_list_lock_jit_abi as *const (),
        1,
        "w>w",
    );
}

/// `rthread.py` `Lock.acquire`: acquire one recursion level and return its
/// opaque owner. No parking_lot aggregate crosses this boundary.
///
/// # Safety
/// `obj` must be a live list. The caller must release the returned handle
/// exactly once on the acquiring thread, including on exception exits.
#[majit_macros::dont_look_inside]
pub unsafe fn w_list_lock_acquire(obj: PyObjectRef) -> usize {
    // Key the stripe on the class's identity hash, which survives a move of
    // the instance or of a heap class, so every operation on one list
    // continues to acquire the same lock after collection.
    let w_class = crate::mapdict::instance_getclass(obj);
    LIST_LOCKS.acquire(w_class as usize)
}

/// `rthread.py` `Lock.release`: discharge one acquisition, not every recursive
/// level. The lock is process-owned; this does not free the synchronization
/// object or change its identity.
///
/// # Safety
/// `lock` must be an unreleased handle from w_list_lock_acquire on this thread.
///
/// The zero word is the guard [`w_list_lock`] holds while `gil_ready` is
/// unpublished; it releases nothing.
pub unsafe fn w_list_lock_release(lock: usize) {
    unsafe { crate::objlock::object_lock_release(lock) };
}

pub fn list_locks_after_fork_child() {
    LIST_LOCKS.after_fork_child();
}

/// `llmemory.itemoffsetof(ARRAY, 0)` of a length-prefixed `GcArray` whose
/// item is `item_size` bytes: the length word rounded up to the item's
/// alignment (a scalar or pointer aligns to its width, at most 8), the
/// rule the codewriter's `arraydescrof` uses for the same ARRAY.
const fn itemoffsetof(item_size: usize) -> usize {
    let align = if item_size >= 8 {
        8
    } else {
        item_size.next_power_of_two()
    };
    std::mem::size_of::<usize>().next_multiple_of(align)
}

const _: () = assert!(
    itemoffsetof(std::mem::size_of::<PyObjectRef>())
        == crate::object_array::ITEMS_BLOCK_ITEMS_OFFSET
);
const _: () = assert!(itemoffsetof(8) == TYPED_ITEMS_BLOCK_ITEMS_OFFSET);

/// Items and `len(p)` of one ARRAY. `rgc.py ll_arrayclear` /
/// `ll_arrayfill` are `@specialize.ll()`: `len(p)` is the word at
/// offset 0 (`TypeInfo.length_offset`), and items start at
/// `llmemory.itemoffsetof(ARRAY, 0)`, a constant of the specialization.
/// Follow a forwarding word with `try_gc_current_object_address`.
struct ArrayItems {
    address: usize,
    items: *mut u8,
    length: usize,
}

fn array_items(p: i64, item_size: usize) -> Option<ArrayItems> {
    if p == 0 {
        return None;
    }
    let address =
        crate::gc_hook::try_gc_current_object_address(p as crate::gc_hook::GCREF) as usize;
    if address == 0 {
        return None;
    }
    let length = unsafe { *(address as *const usize) };
    let items = unsafe { (address as *mut u8).add(itemoffsetof(item_size)) };
    Some(ArrayItems {
        address,
        items,
        length,
    })
}

/// `rgc.py ll_arrayclear`: `raw_memclear` of `sizeof(ARRAY.OF) * length`.
/// No write barrier: writing NULL never creates an old->young reference.
fn ll_arrayclear_body(p: i64, item_size: usize) {
    let Some(arr) = array_items(p, item_size) else {
        return;
    };
    let nbytes = arr
        .length
        .checked_mul(item_size)
        .expect("ll_arrayclear byte length overflow");
    unsafe { std::ptr::write_bytes(arr.items, 0, nbytes) };
}

/// `rgc.py ll_arrayfill`: one `gc_writebarrier`, then
/// `bare_setarrayitem` at `sizeof(T)` for every slot.
fn ll_arrayfill_copy<T: Copy>(p: i64, item: T) {
    let Some(arr) = array_items(p, std::mem::size_of::<T>()) else {
        return;
    };
    unsafe {
        crate::gc_hook::try_gc_write_barrier(arr.address as crate::gc_hook::GCREF);
        let mut i = 0usize;
        while i < arr.length {
            let dest = arr.items.add(
                i.checked_mul(std::mem::size_of::<T>())
                    .expect("ll_arrayfill item offset overflow"),
            ) as *mut T;
            *dest = item;
            i += 1;
        }
    }
}

/// `rgc.py ll_arrayclear` for a 1-byte integer ARRAY (`sizeof(ARRAY.OF)`).
#[majit_macros::dont_look_inside]
pub fn ll_arrayclear_i1(p: i64) {
    ll_arrayclear_body(p, 1);
}

/// `rgc.py ll_arrayfill` for a 1-byte integer ARRAY: one `gc_writebarrier`
/// then `bare_setarrayitem` at a 1-byte stride.
#[majit_macros::dont_look_inside]
pub fn ll_arrayfill_i1(p: i64, item: i64) {
    ll_arrayfill_copy(p, item as u8);
}

/// `rgc.py ll_arrayclear` for a 2-byte integer ARRAY (`sizeof(ARRAY.OF)`).
#[majit_macros::dont_look_inside]
pub fn ll_arrayclear_i2(p: i64) {
    ll_arrayclear_body(p, 2);
}

/// `rgc.py ll_arrayfill` for a 2-byte integer ARRAY: one `gc_writebarrier`
/// then `bare_setarrayitem` at a 2-byte stride.
#[majit_macros::dont_look_inside]
pub fn ll_arrayfill_i2(p: i64, item: i64) {
    ll_arrayfill_copy(p, item as u16);
}

/// `rgc.py ll_arrayclear` for a 4-byte integer ARRAY (`sizeof(ARRAY.OF)`).
#[majit_macros::dont_look_inside]
pub fn ll_arrayclear_i4(p: i64) {
    ll_arrayclear_body(p, 4);
}

/// `rgc.py ll_arrayfill` for a 4-byte integer ARRAY: one `gc_writebarrier`
/// then `bare_setarrayitem` at a 4-byte stride.
#[majit_macros::dont_look_inside]
pub fn ll_arrayfill_i4(p: i64, item: i64) {
    ll_arrayfill_copy(p, item as u32);
}

/// `rgc.py ll_arrayclear` for an 8-byte integer ARRAY (`sizeof(ARRAY.OF)`).
#[majit_macros::dont_look_inside]
pub fn ll_arrayclear_i8(p: i64) {
    ll_arrayclear_body(p, 8);
}

/// `rgc.py ll_arrayfill` for an 8-byte integer ARRAY: one `gc_writebarrier`
/// then `bare_setarrayitem` at an 8-byte stride.
#[majit_macros::dont_look_inside]
pub fn ll_arrayfill_i8(p: i64, item: i64) {
    ll_arrayfill_copy(p, item);
}

/// `rgc.py ll_arrayclear` for `GcArray(Float)`.
#[majit_macros::dont_look_inside]
pub fn ll_arrayclear_f(p: i64) {
    ll_arrayclear_body(p, 8);
}

/// `rgc.py ll_arrayfill` for `GcArray(Float)`: one `gc_writebarrier`
/// then `bare_setarrayitem` for every slot.
#[majit_macros::dont_look_inside]
pub fn ll_arrayfill_f(p: i64, item: f64) {
    ll_arrayfill_copy(p, item);
}

/// `rgc.py ll_arrayclear` for `GcArray(SingleFloat)`.
#[majit_macros::dont_look_inside]
pub fn ll_arrayclear_s(p: i64) {
    ll_arrayclear_body(p, 4);
}

/// `rgc.py ll_arrayfill` for `GcArray(SingleFloat)`: one `gc_writebarrier`
/// then `bare_setarrayitem` at a 4-byte stride. The residual ABI is the
/// call stub's C `float` (`descr.py CallDescr.create_call_stub` `'S'`).
pub extern "C" fn ll_arrayfill_s(p: i64, item: f32) {
    ll_arrayfill_copy(p, item);
}

#[cfg(not(target_arch = "wasm32"))]
#[majit_ir::linkme::distributed_slice(majit_ir::helper_fnaddr::HELPER_FNADDRS)]
#[linkme(crate = majit_ir::linkme)]
#[allow(non_upper_case_globals)]
static LL_ARRAYFILL_S: majit_ir::helper_fnaddr::HelperFnAddr =
    majit_ir::helper_fnaddr::HelperFnAddr::new(
        "pyre_object::listobject::ll_arrayfill_s",
        ll_arrayfill_s as *const (),
        2,
        "ww>v",
    );

#[cfg(target_arch = "wasm32")]
#[ctor::ctor(unsafe)]
fn register_ll_arrayfill_s() {
    majit_ir::helper_fnaddr::register(
        "pyre_object::listobject::ll_arrayfill_s",
        ll_arrayfill_s as *const (),
        2,
        "ww>v",
    );
}

/// `rgc.py ll_arrayclear` for `GcArray(OBJECTPTR)`: writing NULL never
/// creates an old->young reference, so no write barrier is needed when
/// zeroing.
#[majit_macros::dont_look_inside]
pub fn ll_arrayclear_r(p: i64) {
    ll_arrayclear_body(p, std::mem::size_of::<PyObjectRef>());
}

/// `rgc.py ll_arrayfill` for `GcArray(OBJECTPTR)`: one `gc_writebarrier`
/// then `bare_setarrayitem` for every slot.
#[majit_macros::dont_look_inside]
pub fn ll_arrayfill_r(p: i64, item: i64) {
    ll_arrayfill_copy(p, item as usize as PyObjectRef);
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListStrategy {
    Object = 0,
    Integer = 1,
    Float = 2,
    /// listobject.py EmptyListStrategy — newly created list without any
    /// storage yet. First append picks a typed strategy via
    /// switch_to_correct_strategy. `W_ListObject.clear` does not switch
    /// back here ([3.15-spec]); sort detaches with `__init__([])`.
    Empty = 3,
    /// listobject.py IntOrFloatListStrategy.  Entries share the
    /// `int_items` signed-longlong array: int32 values use RPython's
    /// 0xfffffffe NaN payload and floats keep their raw IEEE-754 bits.
    IntOrFloat = 4,
    /// listobject.py BytesListStrategy — erased `[rpython str]` payloads.
    Bytes = 5,
    /// listobject.py AsciiListStrategy — erased UTF-8 `[rpython str]`
    /// payloads, restricted to exact ASCII strings.
    Ascii = 6,
    /// listobject.py SizeListStrategy — empty list whose sizehint cell is the
    /// reported 3.15 allocation (`w_list_allocated`). `Empty` is `ob_item == NULL`.
    Size = 7,
    /// listobject.py SimpleRangeListStrategy — the immutable storage tuple
    /// contains only the positive length for the sequence 0..length.
    SimpleRange = 8,
    /// listobject.py RangeListStrategy — the immutable storage tuple contains
    /// start, step, and positive length.
    Range = 9,
    /// `cpyext/sequence.py CPyListStrategy` -- the C references
    /// `PyList_GET_ITEM` hands out, in a [`CPyListStorage`].
    CPy = 10,
}

impl ListStrategy {
    /// `interp_magic.py strategy` reads the concrete strategy class name.
    /// Keep the spelling beside the representation discriminant so adding a
    /// PyPy list strategy cannot silently leave the diagnostic surface stale.
    #[inline]
    pub const fn class_name(self) -> &'static str {
        match self {
            Self::Object => "ObjectListStrategy",
            Self::Integer => "IntegerListStrategy",
            Self::Float => "FloatListStrategy",
            Self::Empty => "EmptyListStrategy",
            Self::IntOrFloat => "IntOrFloatListStrategy",
            Self::Bytes => "BytesListStrategy",
            Self::Ascii => "AsciiListStrategy",
            Self::Size => "SizeListStrategy",
            Self::SimpleRange => "SimpleRangeListStrategy",
            Self::Range => "RangeListStrategy",
            Self::CPy => "CPyListStrategy",
        }
    }
}

/// `cpyext/sequence.py CPyListStorage` -- the references a list holds while C
/// reads and writes its slots, and how many there are.
///
/// Upstream's is an object of its own, released by its `__del__`.  Here it is
/// the tail of the list's own mirror (`PyListObject.ob_item` and `allocated`),
/// which lives exactly as long as the list, so the mirror's teardown is the
/// `__del__`.
#[repr(C)]
pub struct CPyListStorage {
    pub elems: *mut usize,
    pub length: usize,
}

majit_gc::global_hook!(
    /// `cpyext/pyobject.py from_ref`.
    static CPY_LIST_FROM_REF_HOOK: fn(usize) -> PyObjectRef
);
majit_gc::global_hook!(
    /// `cpyext/pyobject.py make_ref`.
    static CPY_LIST_MAKE_REF_HOOK: fn(PyObjectRef) -> usize
);
majit_gc::global_hook!(
    /// `cpyext/pyobject.py decref`.
    static CPY_LIST_DECREF_HOOK: fn(usize)
);
majit_gc::global_hook!(
    /// `CPyListStorage.__del__`: gives back every reference and the array.
    static CPY_LIST_RELEASE_HOOK: fn(*mut CPyListStorage)
);

/// What `CPyListStrategy` needs of the C API layer, which this crate is below.
pub fn register_cpy_list_hooks(
    from_ref: fn(usize) -> PyObjectRef,
    make_ref: fn(PyObjectRef) -> usize,
    decref: fn(usize),
    release: fn(*mut CPyListStorage),
) {
    CPY_LIST_FROM_REF_HOOK.set(Some(from_ref));
    CPY_LIST_MAKE_REF_HOOK.set(Some(make_ref));
    CPY_LIST_DECREF_HOOK.set(Some(decref));
    CPY_LIST_RELEASE_HOOK.set(Some(release));
}

/// `CPyListStrategy.unerase(w_list.lstorage)`.
///
/// The storage is outside the collector's heap, so the `items` edge names a
/// box of one Signed cell that holds its address, as it does the state of
/// `SizeListStrategy`.
///
/// # Safety
/// `list` must be under the CPy strategy, with its lock held.
#[inline]
unsafe fn cpy_list_storage(list: &W_ListObject) -> *mut CPyListStorage {
    let state = list.items as *mut TypedItemsBlock;
    *(typed_items_block_items_base(state) as *const i64) as usize as *mut CPyListStorage
}

/// `cpyext/pyobject.py from_ref`, a call in a trace (`@jit.dont_look_inside`).
#[majit_macros::dont_look_inside]
pub fn cpy_from_ref(entry: usize) -> PyObjectRef {
    match CPY_LIST_FROM_REF_HOOK.get() {
        Some(from_ref) if entry != 0 => from_ref(entry),
        _ => PY_NULL,
    }
}

/// `cpyext/pyobject.py make_ref`, a call in a trace: the hook leaves this crate.
#[majit_macros::dont_look_inside]
pub fn cpy_make_ref(w_item: PyObjectRef) -> usize {
    CPY_LIST_MAKE_REF_HOOK
        .get()
        .map_or(0, |make_ref| make_ref(w_item))
}

/// `cpyext/pyobject.py decref`, a call in a trace: the hook leaves this crate.
#[majit_macros::dont_look_inside]
pub fn cpy_decref(entry: usize) {
    if let Some(decref) = CPY_LIST_DECREF_HOOK.get() {
        decref(entry);
    }
}

/// `CPyListStrategy.length`.
///
/// Read off the list and not off the storage: `len` takes no lock, and another
/// thread can take the items back between its two loads.  The number of slots
/// does not change while the list is under the strategy.
#[inline]
pub fn cpy_list_length(list: &W_ListObject) -> usize {
    list.length_relaxed()
}

/// `CPyListStrategy.getitem`, past the index check.
///
/// Null for a slot nothing was stored in, and for an item whose object cannot
/// be made; what that raises is then pending, as after a failed allocation.
///
/// # Safety
/// `obj` must be a list under the CPy strategy, and `index` within it.
pub unsafe fn cpy_list_getitem(obj: PyObjectRef, index: usize) -> PyObjectRef {
    let storage = cpy_list_storage(&*(obj as *const W_ListObject));
    cpy_from_ref(*(*storage).elems.add(index))
}

/// `CPyListStrategy.setitem`, past the index check.
///
/// # Safety
/// `obj` must be a list under the CPy strategy, and `index` within it.
pub unsafe fn cpy_list_setitem(mut obj: PyObjectRef, index: usize, w_item: PyObjectRef) {
    let entry = crate::with_roots!(obj => cpy_make_ref(w_item));
    let storage = cpy_list_storage(&*(obj as *const W_ListObject));
    let slot = (*storage).elems.add(index);
    let old = *slot;
    *slot = entry;
    cpy_decref(old);
}

/// `CPyListStrategy.getitems`: every item, read back off the shadow stack
/// after the last of them has been made.  `Err` when one of them cannot be,
/// with the exception pending.
///
/// A call in a trace: upstream's body is a loop without `@jit.unroll_safe`
/// (`policy.py look_inside_graph`).
///
/// # Safety
/// `obj` must be a list under the CPy strategy.
#[majit_macros::dont_look_inside]
unsafe fn cpy_list_getitems(obj: PyObjectRef) -> Result<Vec<PyObjectRef>, ()> {
    let roots = crate::gc_roots::push_roots();
    let obj_slot = roots.base();
    let _ = roots.pin_root(obj);
    let length = cpy_list_length(&*(roots.get(obj_slot) as *const W_ListObject));
    let base = crate::gc_roots::shadow_stack_len();
    for index in 0..length {
        let item = cpy_list_getitem(roots.get(obj_slot), index);
        if item.is_null() && crate::gc_hook::gc_alloc_failed_pending() {
            return Err(());
        }
        let _ = roots.pin_root(item);
    }
    Ok((0..length).map(|index| roots.get(base + index)).collect())
}

/// `CPyListStrategy.clone`.
///
/// Upstream's clone holds a `CPyListStorage` of its own.  Here that is the
/// tail of the list's mirror, and a new list has none, so the clone holds the
/// items themselves.  Null when an item cannot be made, with the exception
/// pending.
///
/// A call in a trace, as the loops of `getitems` and `CPyListStorage.__init__`
/// it consists of are.
///
/// # Safety
/// `obj` must be a list under the CPy strategy.
#[majit_macros::dont_look_inside]
pub unsafe fn cpy_list_clone(obj: PyObjectRef) -> PyObjectRef {
    match cpy_list_getitems(obj) {
        Ok(items) => w_list_new_with_strategy(items, ListStrategy::Object),
        Err(()) => PY_NULL,
    }
}

/// `W_ListObject.convert_to_cpy_strategy`'s last two lines: the list reads its
/// items out of `storage` from here on, and what it held before is dropped.
///
/// `false`, with the exception pending and the list as it was, when there is no
/// memory.
///
/// # Safety
/// `obj` must be a list under another strategy, with its lock held, and
/// `storage` must hold its items and outlive it.
pub unsafe fn w_list_install_cpy_storage(obj: PyObjectRef, storage: *mut CPyListStorage) -> bool {
    let roots = crate::gc_roots::push_roots();
    let obj_slot = roots.base();
    let _ = roots.pin_root(obj);
    let state = alloc_typed_items_block(1, gc_int_array_gc_type_id());
    if state.is_null() {
        return false;
    }
    *(typed_items_block_items_base(state) as *mut i64) = storage as usize as i64;
    let state_slot = crate::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(state as PyObjectRef);
    list_write_barrier(roots.get(obj_slot));
    let list = &mut *(roots.get(obj_slot) as *mut W_ListObject);
    if list.strategy == ListStrategy::Object {
        list.drop_object_items();
    } else {
        list.items = std::ptr::null_mut();
    }
    list.items = roots.get(state_slot) as *mut ItemsBlock;
    list.set_length_relaxed((*storage).length);
    list.strategy = ListStrategy::CPy;
    install_rooted_int_items(obj_slot, IntArray::empty());
    install_rooted_float_items(obj_slot, FloatArray::empty());
    let list = &mut *(roots.get(obj_slot) as *mut W_ListObject);
    list.bytes_items.install(BytesArray::empty());
    let list = &mut *(roots.get(obj_slot) as *mut W_ListObject);
    list.ascii_items.install(UnicodeArray::empty());
    true
}

/// Python list object.
///
/// Layout matches upstream `rpython/rtyper/lltypesystem/rlist.py:116`
/// `GcStruct("list", ("length", Signed), ("items",
/// Ptr(GcArray(OBJECTPTR))))`. The JIT parity-field pair is
/// `(length, items)`; `items` points at an `ItemsBlock` whose
/// offset-0 header holds the allocated capacity
/// (upstream `len(l.items)` per rlist.py:251).
///
/// `strategy`, `int_items`, `float_items`, `bytes_items`, `ascii_items`
/// implement PyPy's list
/// strategy split (`pypy/objspace/std/listobject.py`). Only the Object strategy
/// Host constructor for the 3.14t length cell. Upstream `l.length`
/// (`rlist.py`) is a plain int; minting the atomic word is residual.
#[majit_macros::dont_look_inside]
fn list_length_cell(n: usize) -> AtomicUsize {
    AtomicUsize::new(n)
}

/// reads/writes `length` + `items`; Integer/IntOrFloat/Float/Bytes strategies
/// operate on their own typed arrays and keep `length = 0`, `items = null`.
#[repr(C)]
pub struct W_ListObject {
    pub ob_header: PyObject,
    /// Live length under the Object strategy. Upstream `l.length`
    /// (rlist.py:116). Under Integer/Float strategies this mirrors
    /// `int_items.len()` / `float_items.len()` only when a strategy
    /// switch rewrites both together — typed-strategy operations do
    /// NOT update this field. Callers must read length via
    /// `w_list_len()` which dispatches on strategy.
    ///
    /// Read WITHOUT the list lock, so the slot is an atomic rather than a plain
    /// `usize`.  `Include/cpython/listobject.h PyList_GET_SIZE` answers a length
    /// under `Py_GIL_DISABLED` as `_Py_atomic_load_ssize_relaxed(&ob_size)` — a
    /// relaxed atomic load and no critical section — so a reader is entitled to
    /// a value from either side of a concurrent mutation but never to a torn
    /// one.  The JIT's `len` fold lowers to exactly that load through
    /// `list_length_descr`, and the mutators below write it while a compiled
    /// loop is reading; only an atomic makes that pair defined.  The writes are
    /// relaxed stores for the same reason — `&mut self` bounds no raw-pointer
    /// reader, so `get_mut()` would put the plain store straight back.
    ///
    /// Same size and bit validity as `usize`, so `offset_of!` and the JIT's
    /// `Type::Int` read are unchanged.
    pub length: AtomicUsize,
    /// `Ptr(GcArray(OBJECTPTR))` — rlist.py:116 `l.items`. Points at
    /// the `ItemsBlock` whose offset-0 header is the allocated
    /// capacity (= upstream `len(l.items)` per rlist.py:251). Null
    /// when the list is in a non-Object strategy (Empty/Integer/
    /// IntOrFloat/Float/Bytes); lazily allocated on strategy switch.
    /// SizeListStrategy instead uses this otherwise inactive traced slot for
    /// its shared strategy-state box, matching `EmptyListStrategy.clone`
    /// retaining the same `SizeListStrategy` instance, and CPyListStrategy for
    /// the box that names its `CPyListStorage`.
    pub items: *mut ItemsBlock,
    pub strategy: ListStrategy,
    pub int_items: IntArray,
    pub float_items: FloatArray,
    pub bytes_items: BytesArray,
    pub ascii_items: UnicodeArray,
}

/// The translated user-subclass layout selected by `typedef.py _getusercls`.
/// `W_ListObject` remains the base payload; `MapdictStorageMixin`
/// contributes its fields only to the generated user class.
#[repr(C)]
pub struct W_ListObjectUser {
    pub base: W_ListObject,
    pub map: crate::mapdict::MapRef,
    pub storage: *mut ItemsBlock,
}

const _: () = {
    assert!(
        std::mem::offset_of!(W_ListObjectUser, storage)
            == std::mem::offset_of!(W_ListObjectUser, map)
                + std::mem::size_of::<crate::mapdict::MapRef>()
    );
};

crate::mapdict_mixin_access! {
    /// Typed mixin accessors (`typedef.py` `_getusercls` `import_from_mixin`).
    pub static W_LIST_USER_MAPDICT_ACCESS for W_ListObjectUser;
}

/// GC type id assigned to `W_ListObject` at `JitDriver` init time.
/// Held as a constant here (rather than runtime-queried) so
/// pyre-object's host-side allocator can reach it without a
/// back-channel; `pyre-jit/src/eval.rs` asserts the same id is
/// returned by `gc.register_type(...)` so any drift panics on
/// startup. Re-exported from `pyre_jit_trace::descr` for existing
/// call sites.
pub const W_LIST_GC_TYPE_ID: u32 = 7;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_ListObject`.
pub static W_LIST_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_LIST_GC_TYPE_ID);
pub const W_LIST_OBJECT_SIZE: usize = std::mem::size_of::<W_ListObject>();
/// User-subclass list layout (`typedef.py` `_getusercls`). Unconditional,
/// so its tid sits with the other closed ids (164) ahead of the
/// target-gated tail.
pub const W_LIST_USER_GC_TYPE_ID: u32 = 165;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_ListObjectUser`.
pub static W_LIST_USER_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_LIST_USER_GC_TYPE_ID);
pub const W_LIST_USER_OBJECT_SIZE: usize = std::mem::size_of::<W_ListObjectUser>();

impl crate::lltype::GcType for W_ListObject {
    #[inline(always)]
    fn type_id() -> u32 {
        W_LIST_GC_TYPE_ID
    }
    const SIZE: usize = W_LIST_OBJECT_SIZE;
}

impl crate::lltype::GcType for W_ListObjectUser {
    #[inline(always)]
    fn type_id() -> u32 {
        W_LIST_USER_GC_TYPE_ID
    }
    const SIZE: usize = W_LIST_USER_OBJECT_SIZE;
}

/// listobject.py `class KeyContainer(W_Root)`.
///
/// `KeyContainer.__init__(w_key, w_item)` stores both refs; `CustomKeySort.lt`
/// compares `w_key`, and `descr_sort`'s finally restores `w_item`.
#[repr(C)]
pub struct KeyContainer {
    pub ob: PyObject,
    pub w_key: PyObjectRef,
    pub w_item: PyObjectRef,
}

/// listobject.py `KeyContainer` — RPython class identity, not an app type.
pub static KEY_CONTAINER_TYPE: PyType = new_pytype("KeyContainer");

/// GC tid for [`KeyContainer`], assigned at `register_type`.
pub static KEY_CONTAINER_GC_TYPE_ID: crate::lltype::TypeIdCell = crate::lltype::TypeIdCell::auto();

impl crate::lltype::GcType for KeyContainer {
    fn type_id() -> u32 {
        KEY_CONTAINER_GC_TYPE_ID.get()
    }
    const SIZE: usize = std::mem::size_of::<Self>();
}

/// listobject.py `KeyContainer(w_keyitem, w_item)`.
///
/// `malloc_typed_managed` does not collect, so the two values it stores are
/// the addresses the caller passed (`w_specialised_tuple_oo_new`).
pub fn key_container_new(w_key: PyObjectRef, w_item: PyObjectRef) -> PyObjectRef {
    crate::lltype::malloc_typed_managed(KeyContainer {
        ob: PyObject {
            ob_type: &KEY_CONTAINER_TYPE,
            w_class: std::ptr::null_mut(),
        },
        w_key,
        w_item,
    }) as PyObjectRef
}

/// listobject.py `isinstance(w_obj, KeyContainer)`.
#[inline]
pub unsafe fn is_key_container(obj: PyObjectRef) -> bool {
    !obj.is_null() && (*obj).ob_type == &KEY_CONTAINER_TYPE as *const PyType
}

/// listobject.py `KeyContainer.w_key`.
#[inline]
pub unsafe fn key_container_w_key(obj: PyObjectRef) -> PyObjectRef {
    (*(obj as *const KeyContainer)).w_key
}

/// listobject.py `KeyContainer.w_item`.
#[inline]
pub unsafe fn key_container_w_item(obj: PyObjectRef) -> PyObjectRef {
    (*(obj as *const KeyContainer)).w_item
}

/// Allocate the translated `SizeListStrategy` instance payload.  The object
/// space reference is process-global in pyre, leaving its sole per-instance
/// field (`sizehint`) as one Signed cell.  This is GC state, not a Python int:
/// diagnostic APIs must not expose the strategy implementation as a W_Root.
///
/// `ll_new_int_items` carries `oopspec("newlist(length)")`, so a traced
/// `EmptyListStrategy._resize_hint` records `new_array` rather than a
/// residual `alloc_typed_items_block`.
#[inline(always)]
unsafe fn alloc_sizehint_state(sizehint: i64) -> *mut TypedItemsBlock {
    let state = ll_new_int_items(1);
    if crate::gc_hook::gc_alloc_failed_pending() && state.is_null() {
        return state;
    }
    *(typed_items_block_items_base(state) as *mut i64) = sizehint;
    state
}

#[inline]
unsafe fn sizehint_state_value(state: *mut ItemsBlock) -> i64 {
    *(typed_items_block_items_base(state as *mut TypedItemsBlock) as *const i64)
}

#[inline]
unsafe fn set_sizehint_state_value(state: *mut ItemsBlock, sizehint: i64) {
    *(typed_items_block_items_base(state as *mut TypedItemsBlock) as *mut i64) = sizehint;
}

/// Allocate the immutable erased tuple used by PyPy's range list strategies.
/// `SimpleRangeListStrategy` stores `(length,)`; `RangeListStrategy` stores
/// `(start, step, length)`.  These are RPython Signed cells, not Python ints.
///
/// The members are passed by value: an array of them would be a movable
/// object, whose address no `&[i64]` parameter may hold where `i64` is wider
/// than a word.
unsafe fn alloc_range_state(
    strategy: ListStrategy,
    start: i64,
    step: i64,
    length: i64,
) -> *mut TypedItemsBlock {
    let simple = strategy == ListStrategy::SimpleRange;
    let cells = if simple { 1 } else { 3 };
    let state = alloc_typed_items_block(cells, gc_int_array_gc_type_id());
    if crate::gc_hook::gc_alloc_failed_pending() && state.is_null() {
        return state;
    }
    let base = typed_items_block_items_base(state) as *mut i64;
    if simple {
        *base = length;
    } else {
        *base = start;
        *base.add(1) = step;
        *base.add(2) = length;
    }
    state
}

#[inline]
unsafe fn range_state_value(state: *mut ItemsBlock, index: usize) -> i64 {
    *((typed_items_block_items_base(state as *mut TypedItemsBlock) as *const i64).add(index))
}

#[inline]
unsafe fn range_list_length(list: &W_ListObject) -> usize {
    let index = if list.strategy == ListStrategy::SimpleRange {
        0
    } else {
        2
    };
    usize::try_from(range_state_value(list.items, index)).unwrap()
}

#[inline]
unsafe fn range_list_start_step(list: &W_ListObject) -> (i64, i64) {
    if list.strategy == ListStrategy::SimpleRange {
        (0, 1)
    } else {
        (
            range_state_value(list.items, 0),
            range_state_value(list.items, 1),
        )
    }
}

#[inline]
unsafe fn range_list_item_unchecked(list: &W_ListObject, index: usize) -> i64 {
    let (start, step) = range_list_start_step(list);
    start + (index as i64) * step
}

unsafe fn range_list_values(list: &W_ListObject) -> Vec<i64> {
    let length = range_list_length(list);
    (0..length)
        .map(|index| range_list_item_unchecked(list, index))
        .collect()
}

/// `BaseRangeListStrategy._getitems_range(w_list, False)`: one Signed block of
/// `length` slots, filled from start/step.
///
/// `dont_look_inside`: the fill is a loop (`SimpleRangeListStrategy` /
/// `RangeListStrategy._getitems_range`).
///
/// # Safety
/// `obj` is a live SimpleRange or Range list.
#[majit_macros::dont_look_inside]
pub unsafe fn getitems_range_int(obj: PyObjectRef) -> *mut TypedItemsBlock {
    let _roots = crate::gc_roots::push_roots();
    let obj = crate::gc_roots::pin_root(obj);
    let list = &*(obj as *const W_ListObject);
    let length = range_list_length(list) as i64;
    let (start, step) = range_list_start_step(list);
    // `r = [0] * length`.
    let dest = ll_alloc_and_set_int(length, 0);
    if length > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return dest;
    }
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock;
    if length > 0 {
        let base = typed_items_block_items_base(dest_now) as *mut i64;
        let mut i = start;
        let mut n = 0i64;
        while n < length {
            *base.add(n as usize) = i;
            // The value past the last item can leave the Signed range.
            i = i.wrapping_add(step);
            n += 1;
        }
    }
    crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock
}

/// The donor `IntegerListStrategy.setslice` builds from a
/// `RangeListStrategy` list: `W_ListObject.from_storage_and_strategy(space,
/// self.erase(w_other.getitems_int()), self)`. Null after a failed allocation.
/// # Safety
/// `w_list` is a live `RangeListStrategy` list.
pub unsafe fn w_list_range_as_integer(w_list: PyObjectRef) -> PyObjectRef {
    let length = range_list_length(&*(w_list as *const W_ListObject));
    w_list_adopt_int_items(getitems_range_int(w_list), length, ListStrategy::Integer)
}

impl W_ListObject {
    /// `_Py_atomic_load_ssize_relaxed(&ob_size)` on the Object-strategy length.
    ///
    /// Not the list's length — that is `w_list_len`, which dispatches on the
    /// strategy.  This is the raw slot, valid only where the caller has already
    /// established the Object strategy.
    #[inline]
    pub fn length_relaxed(&self) -> usize {
        self.length.load(Ordering::Relaxed)
    }

    /// `_Py_atomic_store_ssize_relaxed(&ob_size, n)` on the same slot.
    #[inline]
    pub fn set_length_relaxed(&self, n: usize) {
        self.length.store(n, Ordering::Relaxed);
    }

    /// Object-strategy item array as a slice. Null storage is empty.
    ///
    /// # Safety
    /// The caller must have established the Object strategy. The returned
    /// slice aliases `items` and is valid only until that block moves.
    #[inline]
    pub unsafe fn object_items_as_slice(&self) -> &[PyObjectRef] {
        let len = self.length_relaxed();
        if len == 0 || self.items.is_null() {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(items_block_items_base(self.items), len) }
    }

    /// Blackhole `bhimpl_inline_call_*` native-calls `jitcode.fnaddr`
    /// (`call.py getfunctionptr`); `jit_fnaddr.rs` publishes this method.
    #[inline]
    pub fn live_len(&self) -> usize {
        match self.strategy {
            ListStrategy::Empty | ListStrategy::Size => 0,
            ListStrategy::SimpleRange | ListStrategy::Range => unsafe { range_list_length(self) },
            ListStrategy::Object => ll_list_obj_length(self),
            // rlist.py `ll_length` is the `list.int_len` / `list.float_len` /
            // `list.bytes_len` / `list.ascii_len` oopspec leaf.  Keep that call
            // boundary: jtransform lowers the nested `<strategy>_items.len` path
            // to one field read off the list owner.  Inlining the Rust field
            // path instead first materialises the by-value storage struct as a
            // GC Ref and then reads through it, which is neither an RPython
            // getsubstruct nor a valid pointer.
            ListStrategy::Integer | ListStrategy::IntOrFloat => ll_list_int_length(self),
            ListStrategy::Float => ll_list_float_length(self),
            ListStrategy::Bytes => ll_list_bytes_length(self),
            ListStrategy::Ascii => ll_list_ascii_length(self),
            ListStrategy::CPy => cpy_list_length(self),
        }
    }

    #[inline]
    unsafe fn object_items_capacity(&self) -> usize {
        items_block_capacity(self.items)
    }

    #[inline]
    unsafe fn object_spare_capacity(&self) -> usize {
        self.object_items_capacity()
            .saturating_sub(self.length_relaxed())
    }

    /// Grow `items` to accommodate at least `min_cap` slots.
    /// `rlist.py _ll_list_resize_hint_really(l, min_cap, True)` with the
    /// v3.15.0 `list_resize` overallocation.
    unsafe fn object_grow(obj: PyObjectRef, min_cap: usize) -> PyObjectRef {
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        let obj = crate::gc_roots::pin_root(obj);
        ll_list_obj_resize_hint_really(obj, min_cap as i64, true);
        crate::gc_roots::shadow_stack_get(obj_slot)
    }

    /// `AbstractUnwrappedStrategy.get_empty_storage(sizehint)` for the Object
    /// strategy: publish an exact-capacity, zero-length RPython list backing.
    unsafe fn object_resize_capacity(obj: PyObjectRef, capacity: usize) -> PyObjectRef {
        match Self::try_object_resize_capacity(obj, capacity) {
            Some(obj) => obj,
            None if crate::gc_hook::gc_alloc_failed_pending() => crate::PY_NULL,
            None => crate::object_array::items_block_alloc_failed(capacity),
        }
    }

    /// [`W_ListObject::object_resize_capacity`] for a capacity that came from
    /// Python: the fresh block is the only fallible step and it precedes every
    /// store, so a refusal leaves the list on the block it already had.
    unsafe fn try_object_resize_capacity(obj: PyObjectRef, capacity: usize) -> Option<PyObjectRef> {
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        let obj = crate::gc_roots::pin_root(obj);
        let list = &*(obj as *const W_ListObject);
        assert!(capacity >= list.length_relaxed());
        if capacity == list.object_items_capacity() {
            return Some(obj);
        }
        if capacity == 0 {
            list_write_barrier(obj);
            let obj = crate::gc_roots::shadow_stack_get(obj_slot);
            let list = &mut *(obj as *mut W_ListObject);
            let old = list.items;
            list.items = crate::object_array::ll_prebuilt_empty_items_block();
            if !majit_rlib::jit::we_are_jitted() {
                dealloc_list_items_block(old);
            }
            return Some(crate::gc_roots::shadow_stack_get(obj_slot));
        }
        list_write_barrier(obj);
        let block_slot = crate::gc_roots::shadow_stack_len();
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let list = &*(obj as *const W_ListObject);
        // A refusal here leaves the barrier above spent on a list that keeps
        // its old block: one extra remembered-set entry, and nothing else.
        let block = crate::object_array::try_grow_list_items_block_gc(
            list.items,
            capacity,
            list.length_relaxed(),
        )?;
        let _ = crate::gc_roots::pin_root(block as PyObjectRef);
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        list_write_barrier(obj);
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let list = &mut *(obj as *mut W_ListObject);
        let old = list.items;
        list.items = crate::gc_roots::shadow_stack_get(block_slot) as *mut ItemsBlock;
        // A block outside the collector's heap has no other owner to free it; a
        // collector-owned one is left to the collector.
        if !majit_rlib::jit::we_are_jitted() {
            dealloc_list_items_block(old);
        }
        Some(crate::gc_roots::shadow_stack_get(obj_slot))
    }

    /// Grow `bytes_items` to accommodate at least `min_cap` slots — the
    /// Bytes-strategy counterpart of [`W_ListObject::object_grow`], and the
    /// only place a fresh `bytes_items` block may be published.
    ///
    /// The grow has to be driven from the list. `BytesArray` cannot reach its
    /// owner, so growing from inside it allocates the block and stores it into
    /// the list as one step, with no way to barrier the list in between. A
    /// barrier the caller ran before the call is spent by the collection that
    /// allocation itself starts: the list leaves the remembered set again, and
    /// the young block then reaches an old list that the next minor collection
    /// never visits, which drops the block and every `BytesBlock` reachable
    /// only through it. Barrier on both sides of the allocation, with the fresh
    /// block rooted across the second one, exactly as `object_grow` does.
    unsafe fn bytes_grow(obj: PyObjectRef, min_cap: usize) -> PyObjectRef {
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        let obj = crate::gc_roots::pin_root(obj);
        ll_list_bytes_resize_hint_really(obj, min_cap as i64, true);
        crate::gc_roots::shadow_stack_get(obj_slot)
    }

    /// [`W_ListObject::bytes_resize_capacity`] for a capacity that came from
    /// Python: the fresh block is the only fallible step and it precedes every
    /// store, so a refusal leaves the list on the block it already had.
    unsafe fn try_bytes_resize_capacity(obj: PyObjectRef, capacity: usize) -> Option<PyObjectRef> {
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        let obj = crate::gc_roots::pin_root(obj);
        let list = &*(obj as *const W_ListObject);
        assert!(capacity >= list.bytes_items.len());
        if capacity == list.bytes_items.heap_capacity() {
            return Some(obj);
        }
        if capacity == 0 {
            // rlist._ll_list_resize_hint_really newsize <= 0 / _ll_new_empty_item_array
            let list = &mut *(obj as *mut W_ListObject);
            let old = list.bytes_items.block;
            list.bytes_items.block = crate::object_array::ll_prebuilt_empty_items_block();
            list.bytes_items.set_len(0);
            if !majit_rlib::jit::we_are_jitted() {
                dealloc_list_items_block(old);
            }
            return Some(crate::gc_roots::shadow_stack_get(obj_slot));
        }
        list_write_barrier(obj);
        let block_slot = crate::gc_roots::shadow_stack_len();
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let list = &*(obj as *const W_ListObject);
        // A refusal here leaves the barrier above spent on a list that keeps
        // its old block: one extra remembered-set entry, and nothing else.
        let block = crate::object_array::try_grow_list_items_block_gc(
            list.bytes_items.block,
            capacity,
            list.bytes_items.len(),
        )?;
        let _ = crate::gc_roots::pin_root(block as PyObjectRef);
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        list_write_barrier(obj);
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let list = &mut *(obj as *mut W_ListObject);
        let old = list.bytes_items.block;
        list.bytes_items.block = crate::gc_roots::shadow_stack_get(block_slot) as *mut ItemsBlock;
        // A block outside the collector's heap has no other owner to free it; a
        // collector-owned one is left to the collector.
        if !majit_rlib::jit::we_are_jitted() {
            dealloc_list_items_block(old);
        }
        Some(crate::gc_roots::shadow_stack_get(obj_slot))
    }

    /// Publish an already-built `BytesArray` as this list's `bytes_items`.
    ///
    /// Forwards to the module helper so the `dont_look_inside` trampoline is a
    /// free function the call-target macro can register.
    unsafe fn install_bytes_items(
        obj: PyObjectRef,
        block: *mut ItemsBlock,
        len: usize,
    ) -> PyObjectRef {
        crate::listobject::install_bytes_items(obj, block, len)
    }

    /// AsciiListStrategy counterpart of [`W_ListObject::bytes_grow`].
    unsafe fn ascii_grow(obj: PyObjectRef, min_cap: usize) -> PyObjectRef {
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        let obj = crate::gc_roots::pin_root(obj);
        ll_list_ascii_resize_hint_really(obj, min_cap as i64, true);
        crate::gc_roots::shadow_stack_get(obj_slot)
    }

    /// RPython `_ll_list_resize_hint_really` for AsciiListStrategy.
    unsafe fn ascii_resize_capacity(obj: PyObjectRef, capacity: usize) -> PyObjectRef {
        match Self::try_ascii_resize_capacity(obj, capacity) {
            Some(obj) => obj,
            None if crate::gc_hook::gc_alloc_failed_pending() => crate::PY_NULL,
            None => crate::object_array::items_block_alloc_failed(capacity),
        }
    }

    /// [`W_ListObject::ascii_resize_capacity`] for a capacity that came from
    /// Python: the fresh block is the only fallible step and it precedes every
    /// store, so a refusal leaves the list on the block it already had.
    unsafe fn try_ascii_resize_capacity(obj: PyObjectRef, capacity: usize) -> Option<PyObjectRef> {
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        let obj = crate::gc_roots::pin_root(obj);
        let list = &*(obj as *const W_ListObject);
        assert!(capacity >= list.ascii_items.len());
        if capacity == list.ascii_items.heap_capacity() {
            return Some(obj);
        }
        if capacity == 0 {
            // rlist._ll_list_resize_hint_really newsize <= 0 / _ll_new_empty_item_array
            let list = &mut *(obj as *mut W_ListObject);
            let old = ll_list_ascii_items(list);
            ll_list_ascii_set_items(list, crate::object_array::ll_prebuilt_empty_items_block());
            ll_list_ascii_set_len(list, 0);
            if !majit_rlib::jit::we_are_jitted() {
                dealloc_list_items_block(old);
            }
            return Some(crate::gc_roots::shadow_stack_get(obj_slot));
        }
        list_write_barrier(obj);
        let block_slot = crate::gc_roots::shadow_stack_len();
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let list = &*(obj as *const W_ListObject);
        // A refusal here leaves the barrier above spent on a list that keeps
        // its old block: one extra remembered-set entry, and nothing else.
        let block = crate::object_array::try_grow_list_items_block_gc(
            ll_list_ascii_items(list),
            capacity,
            ll_list_ascii_length(list),
        )?;
        let _ = crate::gc_roots::pin_root(block as PyObjectRef);
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        list_write_barrier(obj);
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let list = &mut *(obj as *mut W_ListObject);
        let old = ll_list_ascii_items(list);
        ll_list_ascii_set_items(
            list,
            crate::gc_roots::shadow_stack_get(block_slot) as *mut ItemsBlock,
        );
        // A block outside the collector's heap has no other owner to free it; a
        // collector-owned one is left to the collector.
        if !majit_rlib::jit::we_are_jitted() {
            dealloc_list_items_block(old);
        }
        Some(crate::gc_roots::shadow_stack_get(obj_slot))
    }

    /// Publish an already-built AsciiListStrategy backing array.
    ///
    /// Forwards to the module helper so the `dont_look_inside` trampoline is a
    /// free function the call-target macro can register.
    unsafe fn install_ascii_items(
        obj: PyObjectRef,
        block: *mut ItemsBlock,
        len: usize,
    ) -> PyObjectRef {
        crate::listobject::install_ascii_items(obj, block, len)
    }

    /// Upstream list.append equivalent for the object strategy.
    /// (listobject.py `AbstractUnwrappedStrategy.append` for the
    /// Object case: no unwrap, just append.)
    /// `pub` because the blackhole calls it by address: the #171 fold descends
    /// `w_list_append`, so a guard exit inside that body resumes in its jitcode
    /// and re-executes this store as a `residual_call`, whose funcptr comes
    /// from the `jit_fnaddr.rs` binding (pyre's stand-in for `call.py:181-183
    /// getfunctionptr(graph)`).
    ///
    /// # Safety
    /// `self` must be an Object-strategy list.
    pub unsafe fn object_push(&mut self, value: PyObjectRef) {
        let _roots = crate::gc_roots::push_roots();
        let root_base = crate::gc_roots::shadow_stack_len();
        crate::gc_roots::publish_roots(&[self as *mut W_ListObject as PyObjectRef, value]);
        crate::gc_roots::normalize_roots(root_base, 2);
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let list = &mut *(obj as *mut W_ListObject);
        // At capacity, route the grow through the `dont_look_inside`
        // boundary: it roots `value` across the (collecting) resize and
        // returns it relocated. The in-place store below stays outside the
        // boundary so the spare-capacity fold still lowers it. No-op grow
        // under the std::alloc fallback.
        if list.length_relaxed() == list.object_items_capacity() {
            let _ = w_list_grow_items_block(obj, crate::gc_roots::shadow_stack_get(root_base + 1));
            if crate::gc_hook::gc_alloc_failed_pending() {
                return;
            }
        }
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let _ = prepare_list_ref_store(obj, crate::gc_roots::shadow_stack_get(root_base + 1));
        // `prepare_list_ref_store` does not collect; the store reads both
        // words back from their slots, the livevar reload of `ll_append`.
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let value = crate::gc_roots::shadow_stack_get(root_base + 1);
        let list = &mut *(obj as *mut W_ListObject);
        items_block_set_ref(list.items, list.length_relaxed(), value);
        list.set_length_relaxed(list.length_relaxed() + 1);
    }

    unsafe fn object_insert(&mut self, index: usize, value: PyObjectRef) {
        let _roots = crate::gc_roots::push_roots();
        let root_base = crate::gc_roots::shadow_stack_len();
        crate::gc_roots::publish_roots(&[self as *mut W_ListObject as PyObjectRef, value]);
        crate::gc_roots::normalize_roots(root_base, 2);
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let list = &mut *(obj as *mut W_ListObject);
        assert!(index <= list.length_relaxed());
        // Same grow-then-store shape as `object_push`: at capacity, route the
        // grow through the `dont_look_inside` boundary, which roots `value`
        // across the (collecting) resize and returns it relocated.
        if list.length_relaxed() == list.object_items_capacity() {
            let _ = w_list_grow_items_block(obj, crate::gc_roots::shadow_stack_get(root_base + 1));
            if crate::gc_hook::gc_alloc_failed_pending() {
                return;
            }
        }
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let _ = prepare_list_ref_store(obj, crate::gc_roots::shadow_stack_get(root_base + 1));
        // The shift below moves items across card pages; generalize first.
        // The barrier now lives in `ll_arraymove` (rgc.py `gc_writebarrier_before_move`).
        // `value` is the same livevar: `prepare_list_ref_store` is a
        // safepoint, so the store takes the slot, not the pre-barrier local.
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let value = crate::gc_roots::shadow_stack_get(root_base + 1);
        let list = &mut *(obj as *mut W_ListObject);
        // rlist.py ll_insert_nonneg: ll_arraymove(l.items, index, index + 1, length - index).
        crate::object_array::ll_arraymove_items_block(
            list.items,
            index as i64,
            index as i64 + 1,
            (list.length_relaxed() - index) as i64,
        );
        items_block_set_ref(list.items, index, value);
        list.set_length_relaxed(list.length_relaxed() + 1);
    }

    unsafe fn object_remove(&mut self, index: usize, empty_clears: bool) -> PyObjectRef {
        assert!(index < self.length_relaxed());
        // rlist.py `ll_pop_nonneg`: `ll_getitem_fast` then `ll_delitem_nonneg`.
        let value = ll_list_obj_getitem_fast(self, index);
        let newlength = self.length_relaxed() - 1;
        // `rlist.py ll_delitem_nonneg`: `ll_arraymove` then
        // `ll_setitem_fast(newlength, null)` then `_ll_resize_le`.
        crate::object_array::ll_arraymove_items_block(
            self.items,
            index as i64 + 1,
            index as i64,
            (newlength - index) as i64,
        );
        ll_list_obj_setitem_fast(self, newlength, PY_NULL);
        let obj = self as *mut W_ListObject as PyObjectRef;
        let roots = crate::gc_roots::push_roots();
        let obj_slot = roots.base();
        let _ = roots.pin_root(obj);
        let _ = roots.pin_root(value);
        ll_list_obj_resize_le(roots.get(obj_slot), newlength, empty_clears);
        roots.get(obj_slot + 1)
    }

    unsafe fn object_reverse(&mut self) {
        // `rlist.py ll_reverse`: `ll_getitem_fast` / `ll_setitem_fast`.
        // `w_list_reverse` owns the look_inside_iff and the pin.
        let mut i = 0;
        let mut length_1_i = self.length_relaxed() as isize - 1;
        while i < length_1_i {
            let tmp = ll_list_obj_getitem_fast(self, i as usize);
            let other = ll_list_obj_getitem_fast(self, length_1_i as usize);
            ll_list_obj_setitem_fast(self, i as usize, other);
            ll_list_obj_setitem_fast(self, length_1_i as usize, tmp);
            i += 1;
            length_1_i -= 1;
        }
    }

    unsafe fn object_drain(&mut self, range: std::ops::Range<usize>) {
        let start = range.start;
        let end = range.end;
        assert!(start <= end && end <= self.length_relaxed());
        let count = end - start;
        if count == 0 {
            return;
        }
        let obj = self as *mut W_ListObject as PyObjectRef;
        let this = &mut *(obj as *mut W_ListObject);
        // rlist.py ll_listdelslice_startstop: ll_arraymove(l.items, stop, start, length - stop).
        crate::object_array::ll_arraymove_items_block(
            this.items,
            (start + count) as i64,
            start as i64,
            (this.length_relaxed() - end) as i64,
        );
        let old_len = this.length_relaxed();
        this.set_length_relaxed(this.length_relaxed() - count);
        // `rlist.py ll_listdelslice_startstop`: `ll_arraymove` then
        // `ll_setitem_fast` of null on the vacated tail.
        for i in this.length_relaxed()..old_len {
            items_block_set_ref(this.items, i, PY_NULL);
        }
    }

    unsafe fn object_splice(
        &mut self,
        start: usize,
        remove_count: usize,
        new_values: &[PyObjectRef],
    ) {
        let old_len = self.length_relaxed();
        let s = start.min(old_len);
        let slicelength = remove_count.min(old_len - s);
        let len2 = new_values.len();
        let new_len = old_len - slicelength + len2;
        // Root the incoming values across a possible (collecting) grow, then
        // write them from the relocated slots. No-op under the std::alloc
        // fallback; covers both the grow and no-grow branches uniformly.
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        crate::gc_roots::publish_roots(&[self as *mut W_ListObject as PyObjectRef]);
        let save = crate::gc_roots::shadow_stack_len();
        crate::gc_roots::publish_roots(new_values);
        crate::gc_roots::normalize_roots(obj_slot, new_values.len() + 1);
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        list_write_barrier(obj);
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let list = &mut *(obj as *mut W_ListObject);
        if len2 > slicelength {
            if new_len > list.object_items_capacity() {
                let obj = W_ListObject::object_grow(obj, new_len);
                if crate::gc_hook::gc_alloc_failed_pending() {
                    return;
                }
                let list = &mut *(obj as *mut W_ListObject);
                // rlist.py ll_listsetslice: ll_arraymove(l.items, s + slicelength, s + len2, old_len - s - slicelength).
                crate::object_array::ll_arraymove_items_block(
                    list.items,
                    (s + slicelength) as i64,
                    (s + len2) as i64,
                    (old_len - s - slicelength) as i64,
                );
                list.set_length_relaxed(new_len);
            } else {
                let obj = crate::gc_roots::shadow_stack_get(obj_slot);
                let list = &mut *(obj as *mut W_ListObject);
                // rlist.py ll_listsetslice: ll_arraymove(l.items, s + slicelength, s + len2, old_len - s - slicelength).
                crate::object_array::ll_arraymove_items_block(
                    list.items,
                    (s + slicelength) as i64,
                    (s + len2) as i64,
                    (old_len - s - slicelength) as i64,
                );
                list.set_length_relaxed(new_len);
            }
        } else if slicelength > len2 {
            let obj = crate::gc_roots::shadow_stack_get(obj_slot);
            let list = &mut *(obj as *mut W_ListObject);
            // rlist.py ll_listsetslice: ll_arraymove(l.items, s + slicelength, s + len2, old_len - s - slicelength).
            crate::object_array::ll_arraymove_items_block(
                list.items,
                (s + slicelength) as i64,
                (s + len2) as i64,
                (old_len - s - slicelength) as i64,
            );
            // Shrinking splice: `ll_setitem_fast` of null on the vacated tail.
            for i in new_len..old_len {
                items_block_set_ref(list.items, i, PY_NULL);
            }
            list.set_length_relaxed(new_len);
        }
        if len2 > 0 {
            let obj = crate::gc_roots::shadow_stack_get(obj_slot);
            let list = &mut *(obj as *mut W_ListObject);
            for i in 0..len2 {
                items_block_set_ref(
                    list.items,
                    s + i,
                    crate::gc_roots::shadow_stack_get(save + i),
                );
            }
        }
    }

    unsafe fn object_to_vec(&self) -> Vec<PyObjectRef> {
        let base = items_block_items_base(self.items);
        let length = self.length_relaxed();
        let mut result = Vec::with_capacity(length);
        for i in 0..length {
            result.push(*base.add(i));
        }
        result
    }

    /// Free the current `items` block and install a freshly allocated
    /// one populated with `values`. `length` is reset to `values.len()`.
    /// `_ll_list_resize_really` installs only a successful allocation.
    unsafe fn set_object_items_from_vec(&mut self, values: Vec<PyObjectRef>) -> bool {
        let _roots = crate::gc_roots::push_roots();
        let root_base = crate::gc_roots::shadow_stack_len();
        crate::gc_roots::publish_roots(&[self as *mut W_ListObject as PyObjectRef]);
        crate::gc_roots::publish_roots(&values);
        crate::gc_roots::normalize_roots(root_base, values.len() + 1);
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        list_write_barrier(obj);
        // The pre-store barrier may wait behind a moving collection.  The
        // shadow slots are authoritative afterwards; the input Vec still
        // contains the pre-collection copies.
        let mut rooted_values = Vec::with_capacity(values.len());
        for i in 0..values.len() {
            rooted_values.push(crate::gc_roots::shadow_stack_get(root_base + 1 + i));
        }
        // `PyList_New(0)` / `list_new_prealloc(0)`: `ob_item == NULL`, cap 0.
        // `alloc_list_items_block_gc([])` would clamp to one slot.
        if rooted_values.is_empty() {
            let obj = crate::gc_roots::shadow_stack_get(root_base);
            let list = &mut *(obj as *mut W_ListObject);
            let old_items = list.items;
            list.items = crate::object_array::ll_prebuilt_empty_items_block();
            list.set_length_relaxed(0);
            dealloc_list_items_block(old_items);
            return true;
        }
        let new_items_slot = crate::gc_roots::shadow_stack_len();
        let new_items = alloc_list_items_block_gc(&rooted_values);
        if crate::gc_hook::gc_alloc_failed_pending() && new_items.is_null() {
            return false;
        }
        let _ = crate::gc_roots::pin_root(new_items as PyObjectRef);
        // `_ll_list_resize_really` installs the freshly allocated GcArray
        // through SETFIELD_GC.  Run the owner barrier before publishing the
        // edge, the same direction the transform emits: an old object on the
        // remembered set without the young pointer yet is harmless, an old
        // object holding it without being remembered is not.
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        list_write_barrier(obj);
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let list = &mut *(obj as *mut W_ListObject);
        let old_items = list.items;
        let was_object = list.strategy == ListStrategy::Object;
        list.items = crate::gc_roots::shadow_stack_get(new_items_slot) as *mut ItemsBlock;
        list.set_length_relaxed(rooted_values.len());
        if was_object {
            dealloc_list_items_block(old_items);
        }
        true
    }

    /// Drop the object-strategy backing (used when switching to a typed
    /// strategy). Sets `items = null` and `length = 0`.
    unsafe fn drop_object_items(&mut self) {
        dealloc_list_items_block(self.items);
        self.items = std::ptr::null_mut();
        self.set_length_relaxed(0);
    }
}

/// Publish an already-built `BytesArray` as this list's `bytes_items`,
/// under [`W_ListObject::bytes_grow`]'s barrier discipline.
///
/// The block is not rooted yet, so it travels on the shadow stack across
/// the owner barrier — the barrier waits on the GC operation gate and can
/// therefore let a collection move the block before the store.
///
/// Not looked inside: the store writes the inline `bytes_items` of a GC
/// object, an interior address the codewriter refuses (`jtransform.py`
/// `rewrite_op_getsubstruct` is raw-only).
///
/// The array arrives as its block word and length (word-ABI residual
/// target) and is stored field by field, so the read/write analyzer
/// records the `block` and `len` stores (`_ll_list_resize_hint_really`).
#[majit_macros::dont_look_inside]
unsafe fn install_bytes_items(obj: PyObjectRef, block: *mut ItemsBlock, len: usize) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let block_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(block as PyObjectRef);
    list_write_barrier(crate::gc_roots::shadow_stack_get(obj_slot));
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    let old_block = list.bytes_items.block;
    list.bytes_items.block = crate::gc_roots::shadow_stack_get(block_slot) as *mut ItemsBlock;
    list.bytes_items.set_len(len);
    dealloc_list_items_block(old_block);
    crate::gc_roots::shadow_stack_get(obj_slot)
}

/// Publish an already-built AsciiListStrategy backing array with the
/// owner barrier directly before its field store.
/// The array arrives as its block word and length (word-ABI residual
/// target) and is stored field by field, so the read/write analyzer
/// records the `block` and `len` stores (`_ll_list_resize_hint_really`).
#[majit_macros::dont_look_inside]
unsafe fn install_ascii_items(obj: PyObjectRef, block: *mut ItemsBlock, len: usize) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let block_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(block as PyObjectRef);
    list_write_barrier(crate::gc_roots::shadow_stack_get(obj_slot));
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    let old_block = list.ascii_items.block;
    list.ascii_items.block = crate::gc_roots::shadow_stack_get(block_slot) as *mut ItemsBlock;
    list.ascii_items.set_len(len);
    dealloc_list_items_block(old_block);
    crate::gc_roots::shadow_stack_get(obj_slot)
}

/// `interp_magic.py strategy` — concrete list strategy class name.
///
/// # Safety
/// `obj` must point to a live `W_ListObject`.
#[inline]
pub unsafe fn w_list_strategy_name(obj: PyObjectRef) -> &'static str {
    unsafe { (*(obj as *const W_ListObject)).strategy.class_name() }
}

/// Grow the Object-strategy backing of `obj` to hold at least one more
/// element and return `value` relocated to its post-collection address.
///
/// Residualized: the grow drives the moving collector through `object_grow`
/// → `grow_list_items_block_gc`'s `push_roots` / `pin_root` /
/// `shadow_stack_get` / `alloc_items_block_gc` — shadow-stack and moving-GC
/// plumbing the tracer cannot model, the same reason `w_list_new`
/// residualizes. The JIT leaves the call as a residual returning the
/// relocated value pointer rather than tracing into the resize allocator.
/// The in-place store (`items[len] = value; length += 1`) stays with the
/// caller, outside this boundary, so the spare-capacity fold still lowers
/// it to `setarrayitem` + `set_len`.
///
/// `_ll_list_resize_ge`'s realloc case (rlist.py): `value` is pinned
/// across the (collecting) grow and read back from its relocated
/// shadow-stack slot — `grow_list_items_block_gc` may move it during its
/// collection, so the returned pointer, not the stale argument, is what the
/// caller must store.
///
/// # Safety
/// `obj` must point to a valid Object-strategy `W_ListObject`; `value` must
/// be a live `PyObjectRef`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_list_grow_items_block(obj: PyObjectRef, value: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let save = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let _ = crate::gc_roots::pin_root(value);
    let obj = crate::gc_roots::shadow_stack_get(save);
    let list = &mut *(obj as *mut W_ListObject);
    W_ListObject::object_grow(obj, list.length_relaxed() + 1);
    crate::gc_roots::shadow_stack_get(save + 1)
}

/// [`w_list_grow_items_block`] for the Bytes strategy: makes room for one more
/// erased `rpython str` and returns `value` at its post-grow address.
///
/// `value` is pinned across the grow for the same reason the object arm pins
/// it — [`W_ListObject::bytes_grow`] allocates in the moving nursery and may
/// collect, so the caller must store the returned pointer, not the argument it
/// passed.
///
/// # Safety
/// `obj` must point to a valid Bytes-strategy `W_ListObject`; `value` must be
/// a live `PyObjectRef`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_list_grow_bytes_block(obj: PyObjectRef, value: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let save = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let _ = crate::gc_roots::pin_root(value);
    let obj = crate::gc_roots::shadow_stack_get(save);
    let list = &*(obj as *const W_ListObject);
    W_ListObject::bytes_grow(obj, list.bytes_items.len() + 1);
    crate::gc_roots::shadow_stack_get(save + 1)
}

/// [`w_list_grow_items_block`] for AsciiListStrategy's erased UTF-8 storage.
#[majit_macros::dont_look_inside]
pub unsafe fn w_list_grow_ascii_block(obj: PyObjectRef, value: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let save = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let _ = crate::gc_roots::pin_root(value);
    let obj = crate::gc_roots::shadow_stack_get(save);
    let list = &*(obj as *const W_ListObject);
    W_ListObject::ascii_grow(obj, list.ascii_items.len() + 1);
    crate::gc_roots::shadow_stack_get(save + 1)
}

/// listobject.py is_plain_int1(w_obj)
///
/// Accepts exact W_IntObject (not bool, not int subclass) or W_LongObject
/// whose value fits in a machine-word integer. Shared with
/// `specialisedtupleobject.py makespecialisedtuple2` and the
/// `IntegerListStrategy.is_correct_type` strategy gate
/// (`listobject.py:1957-1958`).
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn is_plain_int1(item: PyObjectRef) -> bool {
    if item.is_null() {
        return false;
    }
    // A tagged immediate is always an exact `int` (never a subclass and
    // never a bool), so it is a plain int without the `w_class` deref
    // below. Gated on `CAN_BE_TAGGED` (default false).
    if crate::tagged_int::CAN_BE_TAGGED && crate::tagged_int::is_tagged_int(item) {
        return true;
    }
    // listobject.py `is_plain_int1`: `type(w_obj) is W_IntObject or
    // (type(w_obj) is W_LongObject and w_obj._fits_int())`. Layout identity
    // first (`is_int` is W_IntObject, `is_long` is W_LongObject); they do
    // not overlap. A non-fitting bigint stays off IntegerListStrategy.
    // `type(w_obj) is W_IntObject`: an int subclass instance is a
    // `W_IntObjectUser` (`INT_USER_TYPE`) and a bool a `W_BoolObject`.
    if py_type_check(item, &INT_TYPE) {
        return true;
    }
    if is_int(item) {
        return false;
    }
    if is_long(item) {
        let int_typeobj = get_instantiate(&INT_TYPE);
        let w_class = crate::mapdict::instance_getclass(item);
        if int_typeobj.is_null() {
            return w_class.is_null() && w_long_fits_int(item);
        }
        if !w_class.is_null() && !std::ptr::eq(w_class, int_typeobj) {
            return false;
        }
        return w_long_fits_int(item);
    }
    false
}

/// listobject.py `plain_int_w(space, w_obj)`. Unwraps a plain
/// int value from W_IntObject or W_LongObject. Caller must ensure
/// `is_plain_int1(item)` returned true (which for `W_LongObject`
/// implies `_fits_int()`). RPython routes through `w_obj._int_w(space)`
/// (`longobject.py:157`) which raises `OverflowError` on out-of-range
/// values; pyre treats that path as unreachable and panics on
/// precondition violation rather than silently returning 0.
///
/// # Safety
/// `item` must be a live object for which [`is_plain_int1`] answered true.
#[inline]
pub unsafe fn plain_int_w(item: PyObjectRef) -> i64 {
    if is_int(item) {
        w_int_get_value(item)
    } else {
        // `is_plain_int1` has already performed the upstream `_fits_int`
        // guard.  Keep the same guard→`toint` split used by
        // `W_LongObject._int_w`; in particular, do not expose Rust's
        // `Result<i64, RBigIntError>` carrier to the translated graph.
        jit_bigint_to_i64_value(w_long_get_value(item))
    }
}

/// Check if all items are plain ints for IntegerListStrategy.
fn all_ints(items: &[PyObjectRef]) -> bool {
    items.iter().all(|&item| unsafe { is_plain_int1(item) })
}

/// Whether an item may enter PyPy's unboxed FloatListStrategy.
///
/// PyPy accepts every exact float because `W_FloatObject.is_w` treats equal
/// bit patterns as identical.  Python 3.14 instead uses pointer identity:
/// containers must retain the original NaN object so `[nan] == [nan]` is true
/// for one shared object while two freshly-created NaNs still compare false.
/// Keep NaNs in Object storage; ordinary exact floats retain PyPy's strategy.
///
/// Shared with JIT list stores so traced and concrete strategies agree.
///
/// # Safety
/// `item` must be null or point to a live object.
#[inline]
pub unsafe fn is_float_strategy_item(item: PyObjectRef) -> bool {
    !item.is_null() && is_plain_float_strict(item) && !w_float_get_value(item).is_nan()
}

/// Check if all items can use FloatListStrategy.
fn all_floats(items: &[PyObjectRef]) -> bool {
    items
        .iter()
        .all(|&item| unsafe { is_float_strategy_item(item) })
}

// rpython/rlib/longlong2float.py.  Keep these bit operations local to
// IntOrFloatListStrategy: the signed-longlong storage representation is part
// of the upstream strategy, not a general numeric coercion.
const INT_OR_FLOAT_INT_HIGH_WORD: u32 = 0xffff_fffe;

#[inline]
fn int_or_float_is_int(value: i64) -> bool {
    // `longlong2float.py` `is_int32_from_longlong_nan`: unsigned shift of
    // the longlong, then the high word compared with `0xfffffffe`.
    ((value as u64) >> 32) as u32 == INT_OR_FLOAT_INT_HIGH_WORD
}

/// `longlong2float.py can_encode_int32`.
#[inline]
fn can_encode_int32(value: i64) -> bool {
    value == value as i32 as i64
}

/// `longlong2float.py encode_int32_into_longlong_nan`.
#[inline]
fn encode_int32_into_longlong_nan(value: i64) -> i64 {
    ((INT_OR_FLOAT_INT_HIGH_WORD as u64) << 32 | value as u32 as u64) as i64
}

/// `longlong2float.py can_encode_float`.
#[inline]
fn can_encode_float(value: f64) -> bool {
    !int_or_float_is_int(value.to_bits() as i64)
}

#[inline]
fn int_or_float_encode_int(value: i64) -> Option<i64> {
    if !can_encode_int32(value) {
        return None;
    }
    Some(encode_int32_into_longlong_nan(value))
}

#[inline]
fn int_or_float_encode_float(value: f64) -> Option<i64> {
    if !can_encode_float(value) {
        return None;
    }
    Some(value.to_bits() as i64)
}

/// `None` when any item has no `IntOrFloatListStrategy` encoding.
fn int_or_float_encode_ints(values: &[i64]) -> Option<Vec<i64>> {
    let mut encoded = Vec::with_capacity(values.len());
    for &value in values {
        encoded.push(int_or_float_encode_int(value)?);
    }
    Some(encoded)
}

/// `None` when any item has no `IntOrFloatListStrategy` encoding.
fn int_or_float_encode_floats(values: &[f64]) -> Option<Vec<i64>> {
    let mut encoded = Vec::with_capacity(values.len());
    for &value in values {
        encoded.push(int_or_float_encode_float(value)?);
    }
    Some(encoded)
}

#[inline]
fn int_or_float_decode_int(value: i64) -> i64 {
    // `longlong2float.py` `decode_int32_from_longlong_nan`:
    // `rffi.cast(Signed, rffi.cast(INT, value))` — truncate to 4 bytes,
    // then sign-extend.
    value as u32 as i32 as i64
}

#[inline]
fn int_or_float_as_float(value: i64) -> f64 {
    if int_or_float_is_int(value) {
        int_or_float_decode_int(value) as f64
    } else {
        f64::from_bits(value as u64)
    }
}

#[inline]
unsafe fn int_or_float_encode_item(item: PyObjectRef) -> Option<i64> {
    if is_plain_int1(item) {
        int_or_float_encode_int(plain_int_w(item))
    } else if is_float_strategy_item(item) {
        int_or_float_encode_float(w_float_get_value(item))
    } else {
        None
    }
}

fn all_int_or_float(items: &[PyObjectRef]) -> bool {
    items
        .iter()
        .all(|&item| unsafe { int_or_float_encode_item(item).is_some() })
}

fn boxed_from_int_or_float(values: &[i64], we_are_jitted: bool) -> Vec<PyObjectRef> {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let mut previous = None;
    for &value in values {
        // listobject.py AbstractUnwrappedStrategy.getitems_copy reuses the
        // previous wrapper when IntOrFloatListStrategy._quick_cmp succeeds.
        let item = if !we_are_jitted && previous == Some(value) {
            crate::gc_roots::shadow_stack_get(crate::gc_roots::shadow_stack_len() - 1)
        } else if int_or_float_is_int(value) {
            w_int_new(int_or_float_decode_int(value))
        } else {
            w_float_new(f64::from_bits(value as u64))
        };
        // `AbstractUnwrappedStrategy.getitems_copy` / `IntOrFloatListStrategy.wrap`:
        // a failed `newint`/`newfloat` stays pending; the snapshot is empty so a
        // caller cannot treat wrap failure as a successful empty list.
        if crate::gc_hook::gc_alloc_failed_pending() && item.is_null() {
            return Vec::new();
        }
        let _ = crate::gc_roots::pin_root(item);
        previous = Some(value);
    }
    let mut items = Vec::with_capacity(values.len());
    for i in 0..values.len() {
        items.push(crate::gc_roots::shadow_stack_get(root_base + i));
    }
    items
}

/// `IntegerListStrategy.int_2_float_or_int`: a fresh Signed block of exactly
/// `n` encoded slots. Null without a pending MemoryError is the upstream
/// `ValueError` (an int that `can_encode_int32` rejects). Checks every item
/// before it allocates.
///
/// `dont_look_inside`: the conversion loops.
///
/// # Safety
/// `obj` is a live Integer-strategy list.
#[majit_macros::dont_look_inside]
pub unsafe fn int_2_float_or_int(obj: PyObjectRef) -> *mut TypedItemsBlock {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let list = &*(obj as *const W_ListObject);
    let n = ll_list_int_length(list);
    let mut i = 0usize;
    while i < n {
        if !can_encode_int32(ll_list_int_getitem_fast(list, i)) {
            return std::ptr::null_mut();
        }
        i += 1;
    }
    let dest = int_ll_newlist(n as i64);
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return dest;
    }
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if n > 0 {
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let list = &*(obj as *const W_ListObject);
        let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock;
        let src_base = typed_items_block_items_base(ll_list_int_items(list)) as *const i64;
        let dest_base = typed_items_block_items_base(dest_now) as *mut i64;
        i = 0;
        while i < n {
            *dest_base.add(i) = encode_int32_into_longlong_nan(*src_base.add(i));
            i += 1;
        }
    }
    crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock
}

/// `FloatListStrategy.float_2_float_or_int`: a fresh Signed block of exactly
/// `n` encoded slots. Null without a pending MemoryError is the upstream
/// `ValueError` (a float that `can_encode_float` rejects). One loop checks
/// and stores each item. `ListComprehensionDetector` (`simplify.py`) gives
/// the upstream `append` loop a `maxlength` hint before the first item, so
/// it too allocates `len(l)` slots up front.
///
/// `dont_look_inside`: the conversion loops.
///
/// # Safety
/// `obj` is a live Float-strategy list.
#[majit_macros::dont_look_inside]
pub unsafe fn float_2_float_or_int(obj: PyObjectRef) -> *mut TypedItemsBlock {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let list = &*(obj as *const W_ListObject);
    let n = ll_list_float_length(list);
    let dest = int_ll_newlist(n as i64);
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return dest;
    }
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if n > 0 {
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let list = &*(obj as *const W_ListObject);
        let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock;
        let src_base = typed_items_block_items_base(ll_list_float_items(list)) as *const f64;
        let dest_base = typed_items_block_items_base(dest_now) as *mut i64;
        let mut i = 0usize;
        while i < n {
            let floatval = *src_base.add(i);
            if !can_encode_float(floatval) {
                return std::ptr::null_mut();
            }
            *dest_base.add(i) = floatval.to_bits() as i64;
            i += 1;
        }
    }
    crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock
}

/// listobject.py IntegerListStrategy.switch_to_int_or_float_strategy.
/// Conversion is [`int_2_float_or_int`]; installation stays residual because
/// `IntArray::install` tears down the outgoing block at a GC safepoint.
#[majit_macros::dont_look_inside]
pub unsafe fn integer_to_int_or_float(obj: PyObjectRef) -> bool {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let list = &mut *(obj as *mut W_ListObject);
    let old_cap = strategy_capacity(list).unwrap_or(0);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let items = int_2_float_or_int(obj);
    if items.is_null() {
        return false;
    }
    let items_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(items as PyObjectRef);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let n = w_list_len(obj);
    let mut fresh = IntArray::empty();
    fresh.block = crate::gc_roots::shadow_stack_get(items_slot) as *mut TypedItemsBlock;
    fresh.set_len(n);
    install_rooted_int_items(obj_slot, fresh);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    list.strategy = ListStrategy::IntOrFloat;
    carry_capacity_on_strategy_switch(obj, old_cap);
    true
}

/// listobject.py FloatListStrategy.switch_to_int_or_float_strategy.
/// Conversion is [`float_2_float_or_int`]; installation stays residual because
/// the outgoing int/float blocks are torn down at a GC safepoint.
#[majit_macros::dont_look_inside]
pub unsafe fn float_to_int_or_float(obj: PyObjectRef) -> bool {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let list = &mut *(obj as *mut W_ListObject);
    let old_cap = strategy_capacity(list).unwrap_or(0);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let items = float_2_float_or_int(obj);
    if items.is_null() {
        return false;
    }
    let items_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(items as PyObjectRef);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let n = w_list_len(obj);
    let mut fresh = IntArray::empty();
    fresh.block = crate::gc_roots::shadow_stack_get(items_slot) as *mut TypedItemsBlock;
    fresh.set_len(n);
    install_rooted_int_items(obj_slot, fresh);
    install_rooted_float_items(obj_slot, FloatArray::empty());
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    list.strategy = ListStrategy::IntOrFloat;
    carry_capacity_on_strategy_switch(obj, old_cap);
    true
}

/// listobject.py AbstractUnwrappedStrategy.getitems_copy.
///
/// `listobject.py AbstractUnwrappedStrategy.getitems_copy`:
/// `getitems_copy = jit.look_inside_iff(lambda self, w_list: w_list._unrolling_heuristic())`.
/// `AbstractUnwrappedStrategy._unrolling_heuristic` is
/// `loop_unrolling_heuristic(storage, len(storage), UNROLL_CUTOFF)`.
fn boxed_from_ints_iff(values: &[i64], _we_are_jitted: bool) -> bool {
    majit_rlib::jit::loop_unrolling_heuristic(values, values.len(), UNROLL_CUTOFF)
}

#[majit_macros::look_inside_iff(boxed_from_ints_iff)]
fn boxed_from_ints(values: &[i64], we_are_jitted: bool) -> Vec<PyObjectRef> {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let mut previous = None;
    for &value in values {
        // IntegerListStrategy._quick_cmp compares the unboxed values.
        let item = if !we_are_jitted && previous == Some(value) {
            crate::gc_roots::shadow_stack_get(crate::gc_roots::shadow_stack_len() - 1)
        } else {
            w_int_new(value)
        };
        // `AbstractUnwrappedStrategy.getitems_copy` / `IntegerListStrategy.wrap`
        // (`space.newint`): wrap failure stays pending and this snapshot is empty.
        if crate::gc_hook::gc_alloc_failed_pending() && item.is_null() {
            return Vec::new();
        }
        let _ = crate::gc_roots::pin_root(item);
        previous = Some(value);
    }
    let mut items = Vec::with_capacity(values.len());
    for i in 0..values.len() {
        items.push(crate::gc_roots::shadow_stack_get(root_base + i));
    }
    items
}

fn boxed_from_floats(values: &[f64], we_are_jitted: bool) -> Vec<PyObjectRef> {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let mut previous_bits = None;
    for &value in values {
        // FloatListStrategy._quick_cmp compares the raw IEEE-754 payload.
        let bits = value.to_bits();
        let item = if !we_are_jitted && previous_bits == Some(bits) {
            crate::gc_roots::shadow_stack_get(crate::gc_roots::shadow_stack_len() - 1)
        } else {
            w_float_new(value)
        };
        // `AbstractUnwrappedStrategy.getitems_copy` / `FloatListStrategy.wrap`
        // (`space.newfloat`): wrap failure stays pending and this snapshot is empty.
        if crate::gc_hook::gc_alloc_failed_pending() && item.is_null() {
            return Vec::new();
        }
        let _ = crate::gc_roots::pin_root(item);
        previous_bits = Some(bits);
    }
    let mut items = Vec::with_capacity(values.len());
    for i in 0..values.len() {
        items.push(crate::gc_roots::shadow_stack_get(root_base + i));
    }
    items
}

/// `listobject.py EmptyListStrategy.switch_to_correct_strategy` /
/// `BytesListStrategy.is_correct_type`: `type(w_item) is W_BytesObject`.
/// Layout identity (`py_type_check` of `BYTES_TYPE`) so a constant item
/// folds to `guard_class`; a `w_class` walk (`is_exact_type`) residualizes
/// a nullness guard inside the helper after `allocated` has been stored.
#[inline]
pub fn is_bytes_strategy_item(item: PyObjectRef) -> bool {
    unsafe { py_type_check(item, &BYTES_TYPE) }
}

fn all_bytes(items: &[PyObjectRef]) -> bool {
    items.iter().all(|&item| is_bytes_strategy_item(item))
}

/// `listobject.py`: `type(w_item) is W_UnicodeObject and w_item.is_ascii()`.
#[inline]
pub fn is_ascii_strategy_item(item: PyObjectRef) -> bool {
    unsafe { py_type_check(item, &STR_TYPE) && w_str_is_ascii(item) }
}

fn all_ascii(items: &[PyObjectRef]) -> bool {
    items.iter().all(|&item| is_ascii_strategy_item(item))
}

/// Box each erased `rpython str` of the list pinned at `obj_slot`.
///
/// Unlike the int/float pair this cannot walk a slice taken once: every
/// `w_bytes_from_block` allocates, and a collection inside the loop forwards
/// `bytes_items.block`, so a base pointer captured up front goes on naming the
/// outgoing block.  Re-read the array from the pinned list at each step.
///
/// # Safety
/// `obj_slot` must hold a live `W_ListObject` in the Bytes strategy.
unsafe fn boxed_from_bytes(obj_slot: usize, we_are_jitted: bool) -> Result<Vec<PyObjectRef>, ()> {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let bytes_items = |slot: usize| -> &BytesArray {
        &(*(crate::gc_roots::shadow_stack_get(slot) as *const W_ListObject)).bytes_items
    };
    let len = bytes_items(obj_slot).len();
    for i in 0..len {
        // BytesListStrategy._quick_cmp is storage identity. Re-read both
        // slots through the rooted list because wrapping may move its block.
        let repeated = !we_are_jitted
            && i > 0
            && std::ptr::eq(
                bytes_items(obj_slot).as_slice()[i],
                bytes_items(obj_slot).as_slice()[i - 1],
            );
        let item = if repeated {
            crate::gc_roots::shadow_stack_get(crate::gc_roots::shadow_stack_len() - 1)
        } else {
            let value = bytes_items(obj_slot).as_slice()[i];
            w_bytes_from_block(value)
        };
        if crate::gc_hook::gc_alloc_failed_pending() && item.is_null() {
            return Err(());
        }
        let _ = crate::gc_roots::pin_root(item);
    }
    Ok((0..len)
        .map(|i| crate::gc_roots::shadow_stack_get(root_base + i))
        .collect())
}

/// Box each erased UTF-8 `rpython str` of the Ascii strategy, re-reading the
/// array through the rooted list after every allocating wrap.
unsafe fn boxed_from_ascii(obj_slot: usize, we_are_jitted: bool) -> Result<Vec<PyObjectRef>, ()> {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let ascii_items = |slot: usize| -> &UnicodeArray {
        &(*(crate::gc_roots::shadow_stack_get(slot) as *const W_ListObject)).ascii_items
    };
    let len = ascii_items(obj_slot).len();
    for i in 0..len {
        // AsciiListStrategy._quick_cmp is storage identity.
        let repeated = !we_are_jitted
            && i > 0
            && std::ptr::eq(
                ascii_items(obj_slot).as_slice()[i],
                ascii_items(obj_slot).as_slice()[i - 1],
            );
        let item = if repeated {
            crate::gc_roots::shadow_stack_get(crate::gc_roots::shadow_stack_len() - 1)
        } else {
            let value = ascii_items(obj_slot).getitem_unerased(i);
            w_str_from_storage(value as *mut _)
        };
        if crate::gc_hook::gc_alloc_failed_pending() && item.is_null() {
            return Err(());
        }
        let _ = crate::gc_roots::pin_root(item);
    }
    Ok((0..len)
        .map(|i| crate::gc_roots::shadow_stack_get(root_base + i))
        .collect())
}

/// Cold list strategy dehomogenization: a typed int/float list gained a
/// non-numeric element, so its unboxed backing storage is bulk re-boxed into
/// an Object-strategy items block one time.
///
/// `dont_look_inside`: the transition drives bulk backing-storage replacement;
/// `set_object_items_from_vec` / `IntArray::from_vec` / `FloatArray::from_vec`
/// tear down the typed storage through raw-Vec construction. Residualize the
/// whole cold transition via the registered fnaddr so the hot append/setitem
/// paths that call it stay traceable.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
#[majit_macros::dont_look_inside]
pub unsafe fn switch_to_object_strategy(list: &mut W_ListObject) -> PyObjectRef {
    if list.strategy == ListStrategy::Object {
        return list as *mut W_ListObject as PyObjectRef;
    }
    let old_cap = strategy_capacity(list).unwrap_or(0);
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(list as *mut W_ListObject as PyObjectRef);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    let seed: Result<Vec<PyObjectRef>, ()> = match list.strategy {
        ListStrategy::SimpleRange | ListStrategy::Range => {
            let values = range_list_values(list);
            Ok(boxed_from_ints(&values, false))
        }
        ListStrategy::Integer => {
            let values = list.int_items.as_slice().to_vec();
            Ok(boxed_from_ints(&values, false))
        }
        ListStrategy::IntOrFloat => {
            let values = list.int_items.as_slice().to_vec();
            Ok(boxed_from_int_or_float(&values, false))
        }
        ListStrategy::Float => {
            let values = list.float_items.as_slice().to_vec();
            Ok(boxed_from_floats(&values, false))
        }
        ListStrategy::Bytes => boxed_from_bytes(obj_slot, false),
        ListStrategy::Ascii => boxed_from_ascii(obj_slot, false),
        ListStrategy::CPy => cpy_list_getitems(crate::gc_roots::shadow_stack_get(obj_slot)),
        ListStrategy::Object | ListStrategy::Empty | ListStrategy::Size => Ok(Vec::new()),
    };
    let seed = match seed {
        Ok(values) => values,
        Err(()) => return crate::PY_NULL,
    };
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    // The storage is named by the `items` edge the next store overwrites.
    let cpy_storage = match list.strategy {
        ListStrategy::CPy => cpy_list_storage(list),
        _ => std::ptr::null_mut(),
    };
    if !list.set_object_items_from_vec(seed) {
        return crate::PY_NULL;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    // Take the strategy together with the block, ahead of the two `install`
    // calls below.  `list_object_custom_trace` reaches `items` only under the
    // Object strategy, and `IntArray::install` drops the outgoing storage
    // through `dealloc_typed_items_block`, whose ownership query is a
    // safepoint.  `set_object_items_from_vec` closed its own root scope on the
    // way out, so between its store and this line the fresh block's only
    // reference is the `items` edge the trace is still skipping — a collection
    // in that window reclaims it and leaves `items` naming reused nursery.
    list.strategy = ListStrategy::Object;
    // Object strategy reads none of the typed arrays again, so drop all three
    // to the empty form instead of installing fresh single-slot blocks.  The
    // list is read back from its slot before each `install`, the livevar
    // reload of the rooted list.
    install_rooted_int_items(obj_slot, IntArray::empty());
    install_rooted_float_items(obj_slot, FloatArray::empty());
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    list.bytes_items.install(BytesArray::empty());
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    list.ascii_items.install(UnicodeArray::empty());
    // `CPyListStorage.__del__`, once the items are the list's again.
    if let Some(release) = CPY_LIST_RELEASE_HOOK.get()
        && !cpy_storage.is_null()
    {
        release(cpy_storage);
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    carry_capacity_on_strategy_switch(obj, old_cap);
    crate::gc_roots::shadow_stack_get(obj_slot)
}

/// `BaseRangeListStrategy.switch_to_integer_strategy`: materialise the
/// arithmetic progression into IntegerListStrategy exactly once before an
/// operation that destroys the range representation.
#[majit_macros::dont_look_inside]
pub unsafe fn switch_range_to_integer_strategy(list: &mut W_ListObject) -> PyObjectRef {
    debug_assert!(matches!(
        list.strategy,
        ListStrategy::SimpleRange | ListStrategy::Range
    ));
    let old_cap = strategy_capacity(list).unwrap_or(0);
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(list as *mut W_ListObject as PyObjectRef);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let n = range_list_length(&*(obj as *const W_ListObject)) as i64;
    let items = getitems_range_int(obj);
    if crate::gc_hook::gc_alloc_failed_pending() && items.is_null() {
        return crate::PY_NULL;
    }
    let items_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(items as PyObjectRef);
    let mut fresh = IntArray::empty();
    fresh.block = crate::gc_roots::shadow_stack_get(items_slot) as *mut TypedItemsBlock;
    fresh.set_len(n as usize);
    install_rooted_int_items(obj_slot, fresh);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    list.items = std::ptr::null_mut();
    list.strategy = ListStrategy::Integer;
    carry_capacity_on_strategy_switch(obj, old_cap);
    crate::gc_roots::shadow_stack_get(obj_slot)
}

/// Public `BaseRangeListStrategy.switch_to_integer_strategy` dispatch used by
/// interpreter-level operations whose generic body otherwise only reads the
/// list (slice, empty extend, and in-place repeat). Returns the possibly moved
/// list header after materialisation.
#[majit_macros::dont_look_inside]
pub unsafe fn w_list_materialize_range(obj: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let list = &mut *(obj as *mut W_ListObject);
    if matches!(
        list.strategy,
        ListStrategy::SimpleRange | ListStrategy::Range
    ) {
        switch_range_to_integer_strategy(list)
    } else {
        obj
    }
}

/// Replace a range strategy's immutable erased tuple.  Sharing means the old
/// tuple is never mutated; a pop publishes a fresh tuple on this list only.
/// `SimpleRangeListStrategy.pop_end` / `RangeListStrategy.pop_end` assign
/// `lstorage` only after the tuple exists.
///
/// `SimpleRange` stores `length` alone; its `start` and `step` are 0 and 1.
unsafe fn install_range_state(
    obj: PyObjectRef,
    strategy: ListStrategy,
    start: i64,
    step: i64,
    length: i64,
) -> bool {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let state_slot = crate::gc_roots::shadow_stack_len();
    let state = alloc_range_state(strategy, start, step, length);
    if crate::gc_hook::gc_alloc_failed_pending() && state.is_null() {
        return false;
    }
    let _ = crate::gc_roots::pin_root(state as PyObjectRef);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    list_write_barrier(obj);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    list.strategy = strategy;
    list.items = crate::gc_roots::shadow_stack_get(state_slot) as *mut ItemsBlock;
    true
}

/// listobject.py EmptyListStrategy.switch_to_correct_strategy.
///
/// First append on an empty list picks the typed strategy that matches
/// the appended item, then installs an empty typed storage. Caller is
/// expected to perform the actual append immediately afterward.
/// `pub` because the blackhole calls it by address (`call.py getfunctionptr`).
pub unsafe fn switch_to_correct_strategy(
    list: &mut W_ListObject,
    w_item: PyObjectRef,
) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    crate::gc_roots::publish_roots(&[list as *mut W_ListObject as PyObjectRef, w_item]);
    crate::gc_roots::normalize_roots(root_base, 2);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let w_item = crate::gc_roots::shadow_stack_get(root_base + 1);
    let list = &mut *(obj as *mut W_ListObject);
    // SizeListStrategy.get_sizehint; EmptyListStrategy inherits the zero
    // default. The strategy object is replaced below, so consume the hint.
    // Empty-dest `list_preallocate_exact` / `list_resize` install a Size
    // sizehint (`publish_physical_capacity`) before the first item picks
    // a strategy.
    let sizehint = if list.strategy == ListStrategy::Size {
        usize::try_from(sizehint_state_value(list.items)).unwrap_or(0)
    } else {
        0
    };
    if is_plain_int1(w_item) {
        // `get_empty_storage(sizehint)`: `ll_newemptylist` when there is no
        // hint, else `ll_newlist_hint`'s `malloc(ITEMS, lengthhint)`.
        let items = if sizehint == 0 {
            crate::object_array::ll_prebuilt_empty_int_items_block()
        } else {
            crate::object_array::ll_new_int_items(sizehint as i64)
        };
        if crate::gc_hook::gc_alloc_failed_pending() && items.is_null() {
            return crate::gc_roots::shadow_stack_get(root_base);
        }
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let list = &mut *(obj as *mut W_ListObject);
        list.set_length_relaxed(0);
        list.items = std::ptr::null_mut();
        ll_list_int_set_items(list, items);
        ll_list_int_set_len(list, 0);
        list.strategy = ListStrategy::Integer;
    } else if is_float_strategy_item(w_item) {
        let items = if sizehint == 0 {
            crate::object_array::ll_prebuilt_empty_float_items_block()
        } else {
            crate::object_array::ll_new_float_items(sizehint as i64) as *mut TypedItemsBlock
        };
        if crate::gc_hook::gc_alloc_failed_pending() && items.is_null() {
            return crate::gc_roots::shadow_stack_get(root_base);
        }
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let list = &mut *(obj as *mut W_ListObject);
        list.set_length_relaxed(0);
        list.items = std::ptr::null_mut();
        ll_list_float_set_items(list, items);
        ll_list_float_set_len(list, 0);
        list.strategy = ListStrategy::Float;
    } else if is_bytes_strategy_item(w_item) {
        // `get_empty_storage(sizehint)`: `ll_newemptylist`'s prebuilt empty
        // array when there is no hint, else a fresh block of `sizehint`
        // slots. `l.items` is never null, so the following append reads a
        // zero capacity off the block and grows it. Avoiding a bulk Vec
        // conversion here keeps the generated append graph on PyPy's
        // look-inside path.
        let (block, len) = if sizehint == 0 {
            (crate::object_array::ll_prebuilt_empty_items_block(), 0)
        } else {
            let fresh = BytesArray::with_capacity(sizehint);
            if crate::gc_hook::gc_alloc_failed_pending() && fresh.block.is_null() {
                return crate::gc_roots::shadow_stack_get(root_base);
            }
            fresh.into_raw_parts()
        };
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let list = &mut *(obj as *mut W_ListObject);
        list.set_length_relaxed(0);
        list.items = std::ptr::null_mut();
        let _ = W_ListObject::install_bytes_items(obj, block, len);
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let list = &mut *(obj as *mut W_ListObject);
        list.strategy = ListStrategy::Bytes;
    } else if is_ascii_strategy_item(w_item) {
        // As the bytes arm: `ll_newemptylist`'s prebuilt empty array.
        let (block, len) = if sizehint == 0 {
            (crate::object_array::ll_prebuilt_empty_items_block(), 0)
        } else {
            let fresh = UnicodeArray::with_capacity(sizehint);
            if crate::gc_hook::gc_alloc_failed_pending() && fresh.block.is_null() {
                return crate::gc_roots::shadow_stack_get(root_base);
            }
            fresh.into_raw_parts()
        };
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let list = &mut *(obj as *mut W_ListObject);
        list.set_length_relaxed(0);
        list.items = std::ptr::null_mut();
        let _ = W_ListObject::install_ascii_items(obj, block, len);
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let list = &mut *(obj as *mut W_ListObject);
        list.strategy = ListStrategy::Ascii;
    } else {
        // `ObjectListStrategy.get_empty_storage(sizehint)` is
        // `erase(newlist_hint(sizehint))`: `sizehint` fresh slots, or the
        // prebuilt empty array (`ll_newemptylist`) for no hint.
        let block = if sizehint == 0 {
            crate::object_array::ll_prebuilt_empty_items_block()
        } else {
            crate::object_array::ll_new_items_array(sizehint as i64)
        };
        if crate::gc_hook::gc_alloc_failed_pending() && block.is_null() {
            return crate::gc_roots::shadow_stack_get(root_base);
        }
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        list_write_barrier(obj);
        let list = &mut *(obj as *mut W_ListObject);
        list.set_length_relaxed(0);
        list.items = block;
        list.strategy = ListStrategy::Object;
    }
    crate::gc_roots::shadow_stack_get(root_base)
}

/// Residual-call target for [`switch_to_correct_strategy`].
///
/// `call.py getfunctionptr(graph)` gives every jitcode a real `fnaddr`;
/// `blackhole.py bhimpl_inline_call_*` then
/// `cpu.bh_call_*(adr2int(jitcode.fnaddr), ...)`. The picker is crate-private,
/// so this wrapper is the address `jit_trace_fnaddrs` publishes under that
/// graph's path (`pyre_object::listobject::switch_to_correct_strategy`).
///
/// # Safety
/// `list` must point to a valid `W_ListObject`.
#[inline(never)]
pub unsafe fn switch_to_correct_strategy_word(
    list: PyObjectRef,
    w_item: PyObjectRef,
) -> PyObjectRef {
    majit_ir::icf_identity!(concat!(
        module_path!(),
        "::",
        "switch_to_correct_strategy_word"
    ));
    switch_to_correct_strategy(&mut *(list as *mut W_ListObject), w_item)
}

/// The strategy `w_list_new` picks for a given item set.
///
/// `listobject.py UNROLL_CUTOFF`.
const UNROLL_CUTOFF: usize = 5;

/// `listobject.py _get_strategy_from_list_object_*`:
/// `@jit.look_inside_iff(lambda space, list_w: jit.loop_unrolling_heuristic(list_w, len(list_w), UNROLL_CUTOFF))`.
fn list_strategy_for_iff(items: &[PyObjectRef]) -> bool {
    majit_rlib::jit::loop_unrolling_heuristic(items, items.len(), UNROLL_CUTOFF)
}

/// listobject.py EmptyListStrategy: a freshly created list with no
/// items uses Empty until first append picks a typed strategy.
#[majit_macros::look_inside_iff(list_strategy_for_iff)]
pub fn list_strategy_for(items: &[PyObjectRef]) -> ListStrategy {
    if items.is_empty() {
        ListStrategy::Empty
    } else if all_ints(items) {
        ListStrategy::Integer
    } else if all_floats(items) {
        ListStrategy::Float
    } else if all_int_or_float(items) {
        ListStrategy::IntOrFloat
    } else if all_bytes(items) {
        ListStrategy::Bytes
    } else if all_ascii(items) {
        ListStrategy::Ascii
    } else {
        ListStrategy::Object
    }
}

/// Fire the GC write barrier for an Object-strategy list whose `items`
/// block just gained a possibly-young element. RPython's GC transform
/// emits `ll_writebarrier` (rgc.py) automatically after a pointer
/// store into a structure behind a custom tracer; pyre has no transform
/// pass, so the barrier runs here by hand. `list_object_custom_trace`
/// only forwards the off-GC `ItemsBlock` slots when the list is reached by
/// a collection; an old-gen list that stored a young element is reached on
/// a minor GC only if it sits in the remembered set, so the barrier must
/// run after every ref store. Mirrors `set_write_barrier` / `dict_write_barrier`.
///
/// `dont_look_inside`: the barrier is opaque to the JIT — the orthodox
/// append fold descends `w_list_append` and folds the store leaves to
/// native ops, but this barrier residualizes via the registered fnaddr so
/// the dropped-by-fold write barrier survives as a residual call (the off-GC
/// `ItemsBlock` is reached by the collector only through the remembered
/// `W_ListObject`, so the barrier must run for every appended ref).
#[majit_macros::dont_look_inside]
pub extern "C" fn list_write_barrier(obj: PyObjectRef) {
    list_write_barrier_impl(obj, false);
}

/// The GcArray of GC pointers the current strategy stores into, or null.
///
/// Object `items`, Ascii `ascii_items.block`, and Bytes `bytes_items.block`
/// are the same tid-9 `ItemsBlock` shape (`list_object_custom_trace`
/// forwards the owner slot; the varsize walker scans the entries).
/// Integer/Float blocks are leaf arrays. Empty ascii/bytes keep a null
/// block until the first `resize_ge`.
fn list_gc_ref_items_block(list: &W_ListObject) -> crate::gc_hook::GCREF {
    match list.strategy {
        ListStrategy::Object => list.items as crate::gc_hook::GCREF,
        ListStrategy::Ascii => list.ascii_items.block as crate::gc_hook::GCREF,
        ListStrategy::Bytes => list.bytes_items.block as crate::gc_hook::GCREF,
        _ => std::ptr::null_mut(),
    }
}

fn list_write_barrier_impl(obj: PyObjectRef, managed: bool) {
    // `write_barrier` is not a collection (`incminimark.py remember_young_pointer`):
    // the list pointer is stable across it, so the list is not a shadow-stack
    // livevar here.
    if managed {
        crate::gc_hook::try_gc_write_barrier_managed(obj as crate::gc_hook::GCREF);
    } else {
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
    }
    // Phase L2: when the block is a GC-managed array, the list-ptr forward in
    // `list_object_custom_trace` relocates a young block but does NOT re-scan an
    // already-old block's items — a young element just stored into an old block
    // would be missed. Barrier the block too so its varsize walker re-runs; the
    // collector no-ops the barrier on a still-young block (`TRACK_YOUNG_PTRS`
    // unset) or a std::alloc fallback. Empty ascii/bytes keep a null block.
    let list = unsafe { &*(obj as *const W_ListObject) };
    let block = list_gc_ref_items_block(list);
    if !block.is_null() {
        // `write_barrier` no-ops a young or unmanaged block (`incminimark.py`
        // nursery return / hybrid-heap membership). Asking `owns_object`
        // first would hash the rawmalloced set on every list store.
        crate::gc_hook::try_gc_write_barrier(block);
    }
}

/// Run the list's pre-write barrier and answer with `value`.
///
/// `dont_look_inside`: the barrier residualizes via the registered fnaddr so
/// the Object arm's `set_len` / `setitem_fast` leaves stay foldable to native
/// ops (`framework.py` emits `ll_writebarrier` with no shadow-stack bracket).
///
/// Returns `value`. The barrier is not a collection point
/// (`remember_young_pointer`), so the returned word is the one passed in.
///
/// The signature spells `*mut PyObject` rather than the identical `PyObjectRef`
/// alias so that `emit_helper_call_target_fn` recognises the parameters and the
/// result as raw pointers and emits the `extern "C" fn(i64, i64) -> i64` call
/// trampoline. `jit_fnaddr.rs` registers that trampoline: a residual call's
/// target must carry the uniform word ABI, because the wasm backend lowers an
/// `Int`/`Ref`-result residual to a `call_indirect` whose static type comes from
/// the descr alone, and a raw `(*mut PyObject, *mut PyObject) -> *mut PyObject`
/// is `(i32, i32) -> i32` on wasm32.
#[majit_macros::dont_look_inside]
pub fn prepare_list_ref_store(obj: *mut PyObject, value: *mut PyObject) -> *mut PyObject {
    list_write_barrier(obj);
    value
}

/// Resolve a GC reference after a residual safepoint may have moved it.
/// RPython's GC transform reloads every livevar from the shadow stack; this is
/// the one-word residual form used by the descended list-append body.
#[majit_macros::dont_look_inside]
pub fn current_gc_ref(obj: *mut PyObject) -> *mut PyObject {
    let _roots = crate::gc_roots::push_roots();
    let obj = crate::gc_roots::pin_root(obj);
    crate::gc_hook::try_gc_current_object_address(obj as crate::gc_hook::GCREF) as *mut PyObject
}

/// `listobject.py make_empty_list`: `EmptyListStrategy` plus `erase(None)`,
/// then `W_ListObject.from_storage_and_strategy`.
///
/// `#[inline(never)]` is load-bearing: rustc otherwise folds this body into
/// `w_list_new` and the codewriter never mints the graph a BUILD_LIST
/// descent looks up (`specialize.rs try_walker_orthodox_empty_newlist`).
/// Same split as `w_range_iter`.
#[inline(never)]
pub fn w_list_make_empty() -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let full = W_ListObject {
        ob_header: PyObject {
            ob_type: &LIST_TYPE as *const PyType,
            w_class: get_instantiate(&LIST_TYPE),
        },
        length: AtomicUsize::new(0),
        items: std::ptr::null_mut(),
        strategy: ListStrategy::Empty,
        int_items: IntArray::empty(),
        float_items: FloatArray::empty(),
        bytes_items: BytesArray::empty(),
        ascii_items: UnicodeArray::empty(),
    };
    crate::lltype::malloc_typed_managed(full) as PyObjectRef
}

/// One-item Object-strategy list. `listobject.py from_storage_and_strategy`
/// plus `rlist.py ll_newlist` of length 1. `w_list_new` is
/// `dont_look_inside`; this body is `new_array_clear(1)`
/// (`jtransform.py do_fixed_newlist` / `@jit.oopspec("newlist_clear(count)")`)
/// then `new_with_vtable` of `W_ListObject`. `build_iterators_from_args`
/// calls it for `len(args_w)==1`.
///
/// `ll_new_items_array` is `malloc_varsize` (`rlist.py` `ll_newlist`) and
/// runs `collect_and_reserve`. `framework.py` `gct_fv_gc_malloc` reloads
/// the item livevar after that malloc (`pop_roots`); the setarrayitem
/// below uses the reloaded word, not the pre-collection copy.
#[inline(never)]
pub fn w_list_new_one(a: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let base = _roots.pin_roots(&[a]);
    let block = unsafe { ll_new_items_array(1) } as PyObjectRef;
    if block.is_null() {
        return crate::PY_NULL;
    }
    let block_slot = _roots.pin_roots(&[block]);
    unsafe {
        items_block_set_ref(
            crate::gc_roots::shadow_stack_get(block_slot) as *mut ItemsBlock,
            0,
            _roots.get(base),
        );
    }
    let obj = crate::lltype::malloc_typed_managed(W_ListObject {
        ob_header: PyObject {
            ob_type: &LIST_TYPE as *const PyType,
            w_class: get_instantiate(&LIST_TYPE),
        },
        length: AtomicUsize::new(1),
        items: std::ptr::null_mut(),
        strategy: ListStrategy::Object,
        int_items: IntArray::empty(),
        float_items: FloatArray::empty(),
        bytes_items: BytesArray::empty(),
        ascii_items: UnicodeArray::empty(),
    }) as PyObjectRef;
    if obj.is_null() {
        return crate::PY_NULL;
    }
    unsafe {
        (*(obj as *mut W_ListObject)).items =
            crate::gc_roots::shadow_stack_get(block_slot) as *mut ItemsBlock;
    }
    list_write_barrier_impl(obj, true);
    obj
}

/// Two-item Object-strategy list. `listobject.py from_storage_and_strategy`
/// plus `rlist.py ll_newlist` of length 2. `w_list_new` is
/// `dont_look_inside`; this body is `new_array_clear(2)`
/// (`jtransform.py do_fixed_newlist` / `@jit.oopspec("newlist_clear(count)")`)
/// then `new_with_vtable` of `W_ListObject`. `build_iterators_from_args`
/// calls it for `len(args_w)==2`.
///
/// The struct literal captured `block` before the collecting header malloc, so
/// `items` held the pre-move nursery address; `items` is now stored from the
/// block's root after the malloc (`framework.py` `push_roots`/`pop_roots`).
#[inline(never)]
pub fn w_list_new_two(a: PyObjectRef, b: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let base = _roots.pin_roots(&[a, b]);
    let block = unsafe { ll_new_items_array(2) } as PyObjectRef;
    if block.is_null() {
        return crate::PY_NULL;
    }
    let block_slot = _roots.pin_roots(&[block]);
    unsafe {
        items_block_set_ref(
            crate::gc_roots::shadow_stack_get(block_slot) as *mut ItemsBlock,
            0,
            _roots.get(base),
        );
        items_block_set_ref(
            crate::gc_roots::shadow_stack_get(block_slot) as *mut ItemsBlock,
            1,
            _roots.get(base + 1),
        );
    }
    let obj = crate::lltype::malloc_typed_managed(W_ListObject {
        ob_header: PyObject {
            ob_type: &LIST_TYPE as *const PyType,
            w_class: get_instantiate(&LIST_TYPE),
        },
        length: AtomicUsize::new(2),
        items: std::ptr::null_mut(),
        strategy: ListStrategy::Object,
        int_items: IntArray::empty(),
        float_items: FloatArray::empty(),
        bytes_items: BytesArray::empty(),
        ascii_items: UnicodeArray::empty(),
    }) as PyObjectRef;
    if obj.is_null() {
        return crate::PY_NULL;
    }
    unsafe {
        (*(obj as *mut W_ListObject)).items =
            crate::gc_roots::shadow_stack_get(block_slot) as *mut ItemsBlock;
    }
    list_write_barrier_impl(obj, true);
    obj
}

/// Object-strategy list from a fixed item slice. `rlist.py ll_newlist` /
/// `listobject.py from_storage_and_strategy`. `w_list_new` is
/// `dont_look_inside`; this body is `new_array_clear(n)`
/// (`jtransform.py do_fixed_newlist` / `@jit.oopspec("newlist_clear(count)")`)
/// then `new_with_vtable` of `W_ListObject`. Empty is `make_empty_list`.
/// Length 2 is [`w_list_new_two`]. Length 1 stays on this generic arm:
/// it publishes the item, then fills from the rewritten shadow-stack
/// slot (`framework.py` `gct_fv_gc_malloc` `pop_roots`). [`w_list_new_one`]
/// is the recordable leaf for `functional.py` `build_iterators_from_args`.
#[inline(never)]
pub fn w_list_from_object_items(items: &[PyObjectRef]) -> PyObjectRef {
    match items.len() {
        0 => w_list_make_empty(),
        2 => w_list_new_two(items[0], items[1]),
        n => {
            let _roots = crate::gc_roots::push_roots();
            let items_base = crate::gc_roots::publish_roots(items);
            crate::gc_roots::normalize_roots(items_base, n);
            let block = unsafe { ll_new_items_array(n as i64) } as PyObjectRef;
            if block.is_null() {
                return crate::PY_NULL;
            }
            let block_slot = _roots.pin_roots(&[block]);
            for i in 0..n {
                let block = crate::gc_roots::shadow_stack_get(block_slot);
                let item = crate::gc_roots::shadow_stack_get(items_base + i);
                unsafe {
                    items_block_set_ref(block as *mut ItemsBlock, i, item);
                }
            }
            let obj = crate::lltype::malloc_typed_managed(W_ListObject {
                ob_header: PyObject {
                    ob_type: &LIST_TYPE as *const PyType,
                    w_class: get_instantiate(&LIST_TYPE),
                },
                length: AtomicUsize::new(n),
                items: std::ptr::null_mut(),
                strategy: ListStrategy::Object,
                int_items: IntArray::empty(),
                float_items: FloatArray::empty(),
                bytes_items: BytesArray::empty(),
                ascii_items: UnicodeArray::empty(),
            }) as PyObjectRef;
            if obj.is_null() {
                return crate::PY_NULL;
            }
            unsafe {
                (*(obj as *mut W_ListObject)).items =
                    crate::gc_roots::shadow_stack_get(block_slot) as *mut ItemsBlock;
            }
            list_write_barrier_impl(obj, true);
            obj
        }
    }
}

/// Allocate a new W_ListObject from a Vec of items.
///
/// Residualized: the storage construction below
/// (`w_list_new_with_strategy`) drives the moving collector through
/// `push_roots` / `pin_root` / `alloc_list_items_block_gc` /
/// the collecting header allocator — shadow-stack and `box_assume_init` plumbing
/// the tracer cannot model. The JIT leaves the call as a residual
/// returning the fresh object pointer rather than tracing into the GC
/// allocator. An empty item set is `make_empty_list` and has its own graph.
#[majit_macros::dont_look_inside]
pub fn w_list_new(items: Vec<PyObjectRef>) -> PyObjectRef {
    if items.is_empty() {
        return w_list_make_empty();
    }
    let strategy = list_strategy_for(&items);
    w_list_new_with_strategy(items, strategy)
}

/// Like `w_list_new` but pins the Object strategy regardless of contents, so
/// every element stays boxed by pointer identity (an all-int item set is NOT
/// unboxed into `int_items`). Used where element identity must survive, e.g. the
/// unpickler memo array.
///
/// Residualized for the same GC-allocator reason as `w_list_new`.
#[majit_macros::dont_look_inside]
pub fn w_list_new_object(items: Vec<PyObjectRef>) -> PyObjectRef {
    w_list_new_with_strategy(items, ListStrategy::Object)
}

/// Construct an empty list. Residualized so the `Vec::new()` backing-store
/// construction stays inside the opaque call rather than surfacing as a
/// separate residual funcptr at the caller's trace/blackhole level.
#[majit_macros::dont_look_inside]
pub fn w_list_new_empty() -> PyObjectRef {
    w_list_new_object(Vec::new())
}

/// `objspace.py allocate_instance(W_ListObject, w_listtype)` then
/// `W_ListObject.clear`.  The empty-strategy header is the cleared instance;
/// a subtype stamps `w_class` and joins the user-finalizer queue the way
/// `allocate_instance` does after `user_setup`.  Residualized so `Vec::new`
/// and the atomic length cell stay inside the opaque call — `descr_new`
/// records this as its last helper, matching a looked-into malloc.
#[majit_macros::dont_look_inside]
pub fn w_list_allocate_instance(w_listtype: PyObjectRef) -> PyObjectRef {
    // The header allocation below can collect, and a user subtype is an
    // ordinary movable object, so the class word has to survive it on the
    // shadow stack and be re-read afterwards.
    let _roots = crate::gc_roots::push_roots();
    let type_slot = crate::gc_roots::pin_roots(&[w_listtype]);
    let list_class = get_instantiate(&LIST_TYPE);
    let w_listtype = crate::gc_roots::shadow_stack_get(type_slot);
    if !w_listtype.is_null() && w_listtype != list_class {
        let obj = w_list_user_new_empty(w_listtype);
        if obj.is_null() {
            return obj;
        }
        crate::gc_hook::maybe_register_finalizer(obj);
        return obj;
    }
    w_list_new_with_strategy(Vec::new(), ListStrategy::Empty)
}

/// `allocate_instance(W_ListObjectUser, w_listtype)`: empty strategy, with
/// `map`/`storage` as `MapdictStorageMixin.user_setup` leaves them.
pub fn w_list_user_new_empty(w_class: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let class_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_class);
    let raw =
        crate::gc_hook::try_gc_alloc_collecting(W_LIST_USER_GC_TYPE_ID, W_LIST_USER_OBJECT_SIZE);
    let raw = crate::gc_hook::GcAllocOutcome::from_hook(raw)
        .allocated_or_raise()
        .unwrap_or(std::ptr::null_mut());
    let body = W_ListObjectUser {
        base: W_ListObject {
            ob_header: PyObject {
                ob_type: &LIST_USER_TYPE as *const PyType,
                w_class: crate::gc_roots::shadow_stack_get(class_slot),
            },
            length: list_length_cell(0),
            items: std::ptr::null_mut(),
            strategy: ListStrategy::Empty,
            int_items: IntArray::empty(),
            float_items: FloatArray::empty(),
            bytes_items: BytesArray::empty(),
            ascii_items: UnicodeArray::empty(),
        },
        map: unsafe {
            crate::mapdict::user_setup_map(crate::gc_roots::shadow_stack_get(class_slot))
        },
        storage: std::ptr::null_mut(),
    };
    if raw.is_null() {
        if crate::gc_hook::gc_alloc_failed_pending() {
            return std::ptr::null_mut();
        }
        return crate::lltype::malloc_typed(body) as PyObjectRef;
    }
    unsafe {
        std::ptr::write(raw as *mut W_ListObjectUser, body);
        crate::gc_hook::try_gc_write_barrier_managed(raw);
    }
    raw as PyObjectRef
}

/// `rpython.rlib.objectmodel.newlist_hint` for interpreter-level temporary
/// lists of wrapped objects.
///
/// This is deliberately an Object-strategy list, not a Size-strategy list:
/// `BaseObjSpace._unpackiterable_unknown_length` builds an RPython
/// `list[W_Root]`, whereas [`w_list_new_with_sizehint`] implements PyPy's
/// separate `space.newlist_hint` / `SizeListStrategy` object-space API.  An
/// unrepresentable allocation mirrors the upstream `except MemoryError:
/// items = []` fallback by returning an exact zero-capacity temporary.
#[majit_macros::dont_look_inside]
pub fn w_list_new_object_with_sizehint(sizehint: i64) -> PyObjectRef {
    let obj = w_list_new_object(Vec::new());
    let capacity = usize::try_from(sizehint)
        .ok()
        .filter(|&capacity| capacity <= (isize::MAX as usize) / std::mem::size_of::<PyObjectRef>())
        .unwrap_or(0);
    unsafe { W_ListObject::object_resize_capacity(obj, capacity) }
}

/// listobject.py `make_empty_list_with_size` / `SizeListStrategy`.
/// The hint belongs to the strategy while the list has no backing storage;
/// the first append consumes it when selecting the concrete strategy.
#[majit_macros::dont_look_inside]
pub fn w_list_new_with_sizehint(sizehint: i64) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let state_slot = crate::gc_roots::shadow_stack_len();
    let state = unsafe { alloc_sizehint_state(sizehint) };
    if crate::gc_hook::gc_alloc_failed_pending() && state.is_null() {
        return crate::PY_NULL;
    }
    let _ = crate::gc_roots::pin_root(state as PyObjectRef);
    let obj = w_list_new_with_strategy(Vec::new(), ListStrategy::Size);
    if obj.is_null() {
        return obj;
    }
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    unsafe {
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        list_write_barrier(obj);
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        (*(obj as *mut W_ListObject)).items =
            crate::gc_roots::shadow_stack_get(state_slot) as *mut ItemsBlock;
        obj
    }
}

/// `listobject.py make_range_list`: build the erased immutable storage used by
/// `SimpleRangeListStrategy` or `RangeListStrategy` without materialising its
/// integer elements.
#[majit_macros::dont_look_inside]
pub fn w_list_new_range(start: i64, step: i64, length: i64) -> PyObjectRef {
    if length <= 0 {
        return w_list_new(Vec::new());
    }
    let strategy = if start == 0 && step == 1 {
        ListStrategy::SimpleRange
    } else {
        ListStrategy::Range
    };
    let _roots = crate::gc_roots::push_roots();
    let state_slot = crate::gc_roots::shadow_stack_len();
    let state = unsafe { alloc_range_state(strategy, start, step, length) };
    if crate::gc_hook::gc_alloc_failed_pending() && state.is_null() {
        return crate::PY_NULL;
    }
    let _ = crate::gc_roots::pin_root(state as PyObjectRef);
    let obj = w_list_new_with_strategy(Vec::new(), strategy);
    if obj.is_null() {
        return obj;
    }
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    unsafe {
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        list_write_barrier(obj);
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        (*(obj as *mut W_ListObject)).items =
            crate::gc_roots::shadow_stack_get(state_slot) as *mut ItemsBlock;
        obj
    }
}

/// Build the backing storage a `strategy`-strategy list holding `items` needs,
/// without installing it anywhere: the typed blocks (empty unless the matching
/// strategy) first, then the Object-strategy items block.
///
/// The caller must have pinned every element of `items` — the unboxing and the
/// block allocation below can both collect.  The returned block is young; the
/// caller must pin it across any further allocation before storing it.
///
/// Each typed block stays a bare Rust local until the caller installs it, so
/// every one of them is pinned across the allocations that follow it: a small
/// nursery block can move and a large external block still needs liveness
/// (`IntArray::pin_block`). The caller owns the `push_roots`
/// scope those pins live in and closes the bracket with
/// [`ListStorage::reload_typed_blocks`] after its last allocation.
unsafe fn build_list_storage(items: &[PyObjectRef], strategy: ListStrategy) -> ListStorage {
    // Only the array matching `strategy` is ever read, so the other takes the
    // empty form rather than a block it will never address — the shape
    // `emit_typed_list_inline` / `emit_object_list_inline` already leave behind
    // for traced code, where the unused typed fields stay null from
    // `clear_gc_fields`.
    let int_items = match strategy {
        ListStrategy::Integer => {
            IntArray::from_vec(items.iter().map(|&item| plain_int_w(item)).collect())
        }
        ListStrategy::IntOrFloat => IntArray::from_vec(
            items
                .iter()
                .map(|&item| int_or_float_encode_item(item).unwrap())
                .collect(),
        ),
        _ => IntArray::empty(),
    };
    let int_block_root = int_items.pin_block();
    let float_items = if let ListStrategy::Float = strategy {
        FloatArray::from_vec(items.iter().map(|&item| w_float_get_value(item)).collect())
    } else {
        FloatArray::empty()
    };
    let float_block_root = float_items.pin_block();
    let bytes_items = if let ListStrategy::Bytes = strategy {
        BytesArray::from_vec(items.iter().map(|&item| w_bytes_block(item)).collect())
    } else {
        BytesArray::empty()
    };
    let bytes_block_root = bytes_items.pin_block();
    let ascii_items = if let ListStrategy::Ascii = strategy {
        UnicodeArray::from_vec(
            items
                .iter()
                .map(|&item| w_str_storage(item) as *const _)
                .collect(),
        )
    } else {
        UnicodeArray::empty()
    };
    let ascii_block_root = ascii_items.pin_block();
    let (length, block) = if let ListStrategy::Object = strategy {
        // `PyList_New` / `list_new_prealloc`: exact n; empty is cap 0.
        if items.is_empty() {
            (0usize, crate::object_array::ll_prebuilt_empty_items_block())
        } else {
            (items.len(), alloc_list_items_block_gc(items))
        }
    } else {
        (0usize, std::ptr::null_mut())
    };
    ListStorage {
        length,
        block,
        int_items,
        float_items,
        bytes_items,
        ascii_items,
        int_block_root,
        float_block_root,
        bytes_block_root,
        ascii_block_root,
    }
}

/// Backing storage built but not yet installed, plus the shadow-stack slots the
/// typed blocks are pinned in.
struct ListStorage {
    length: usize,
    block: *mut ItemsBlock,
    int_items: IntArray,
    float_items: FloatArray,
    bytes_items: BytesArray,
    ascii_items: UnicodeArray,
    int_block_root: usize,
    float_block_root: usize,
    bytes_block_root: usize,
    ascii_block_root: usize,
}

impl ListStorage {
    /// The `pop_roots` half of [`IntArray::pin_block`]'s bracket: re-read both
    /// typed blocks once the caller's last allocation is behind them, since
    /// both take their heap edge from the store that follows.
    fn reload_typed_blocks(&mut self) {
        self.int_items.reload_block(self.int_block_root);
        self.float_items.reload_block(self.float_block_root);
        self.bytes_items.reload_block(self.bytes_block_root);
        self.ascii_items.reload_block(self.ascii_block_root);
    }
}

/// Construct a list with an explicitly selected storage strategy.
///
/// An interpreter-internal seam: Python-visible constructors go through
/// [`w_list_new`], which picks the strategy with [`list_strategy_for`]. The
/// JIT's strategy tests use this to pin one representation instead of
/// depending on that inference.
pub fn w_list_new_with_strategy(items: Vec<PyObjectRef>, strategy: ListStrategy) -> PyObjectRef {
    // `build_list_storage` unboxes each item the way `strategy` names, so a
    // strategy narrower than the items support reaches `plain_int_w` /
    // `w_float_get_value` on the wrong payload. A wider one is always sound —
    // `Object` keeps the pointers — so this admits every widening the seam
    // exists to express and only rejects the unboxing that has no payload.
    debug_assert!(
        match strategy {
            ListStrategy::Empty
            | ListStrategy::Size
            | ListStrategy::SimpleRange
            | ListStrategy::Range => items.is_empty(),
            ListStrategy::Integer => all_ints(&items),
            ListStrategy::Float => all_floats(&items),
            ListStrategy::IntOrFloat => all_int_or_float(&items),
            ListStrategy::Bytes => all_bytes(&items),
            ListStrategy::Ascii => all_ascii(&items),
            ListStrategy::Object => true,
            // Only a list C has a reference to has a storage of this kind.
            ListStrategy::CPy => false,
        },
        "list items do not support the requested storage strategy",
    );
    // `gct_fv_gc_malloc` bracket pattern (`framework.py`):
    // pin every PyObjectRef in `items` before the GC malloc paths
    // below (`alloc_list_items_block_gc`, the collecting header allocation) so the
    // shadow stack walker sees them if a collection fires inside the
    // allocator. The Empty / Integer / Float / Bytes strategies still hold
    // PyObjectRef pointers in `items` until each element is unboxed
    // (`plain_int_w`, `w_float_get_value`); pinning all of them at
    // function entry covers every strategy uniformly.
    let _roots = crate::gc_roots::push_roots();
    // Publish every item, then normalize once: sequential `pin_root` would
    // query after the first write and leave later values invisible to a
    // collection. Reload the Vec from the slots so `build_list_storage` does
    // not copy pre-move addresses into the items block.
    let items_base = crate::gc_roots::pin_roots(&items);
    let items: Vec<PyObjectRef> = (0..items.len())
        .map(|i| crate::gc_roots::shadow_stack_get(items_base + i))
        .collect();

    // The nursery `items_block` is allocated last and pinned across the
    // collecting header allocation — the only later allocation that can
    // relocate it, since the typed-block allocs precede it.  The typed blocks
    // carry their own pins out of `build_list_storage`.
    let mut storage = unsafe { build_list_storage(&items, strategy) };
    if crate::gc_hook::gc_alloc_failed_pending() {
        return crate::PY_NULL;
    }
    let (length, mut items_block) = (storage.length, storage.block);
    // Phase L2: pin the (possibly young, GC-managed) items block across the
    // W_ListObject header allocation below may trigger a collection that
    // relocates the nursery block, so re-read its moved address
    // before storing it into the wrapper. Inert for a null or std::alloc block.
    let block_root: Option<usize> = if !items_block.is_null() {
        let s = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(items_block as PyObjectRef);
        Some(s)
    } else {
        None
    };
    let header = PyObject {
        ob_type: &LIST_TYPE as *const PyType,
        w_class: get_instantiate(&LIST_TYPE),
    };
    // rlist.py:116 `LIST = GcStruct(...)`: the list header is an ordinary
    // movable GC allocation, just like its `GcArray` items block.  Keeping the
    // header in old-gen would put every short-lived Object-strategy list in
    // `old_objects_pointing_to_young`; a minor collection must conservatively
    // trace those old headers and promote their item blocks, so a loop such as
    // `d = ["0"]` accumulates both allocations until the next major cycle.
    //
    // The items/typed block is the one GC child manufactured before its parent.
    // Pass it through the rooted collecting allocator, which performs
    // framework.py:853-856's collect-and-reserve bracket if the nursery is
    // full.  The surrounding shadow-stack roots remain authoritative for all
    // item values and reload every block below; `allocation_root` supplies the
    // allocator's direct translated-livevar slot as well.
    // Reload from the pin before that walk: the local is not rewritten by
    // `pin_root` / `get_instantiate`.
    if let Some(s) = block_root {
        items_block = crate::gc_roots::shadow_stack_get(s) as *mut ItemsBlock;
    }
    storage.reload_typed_blocks();
    let raw = crate::gc_hook::try_gc_alloc_collecting(W_LIST_GC_TYPE_ID, W_LIST_OBJECT_SIZE);
    // The `malloc_typed` header below is the answer for a missing hook, not
    // for a GC that owns the heap and refused: that one raises MemoryError
    // (`_ll_malloc_fixedsize`) and this returns PY_NULL.
    let raw = crate::gc_hook::GcAllocOutcome::from_hook(raw)
        .allocated_or_raise()
        .unwrap_or(std::ptr::null_mut());
    // `pop_roots` for the two typed blocks: this was the last allocation they
    // had to survive, and both take their heap edge from the struct built below.
    storage.reload_typed_blocks();
    let ListStorage {
        int_items,
        float_items,
        bytes_items,
        ascii_items,
        ..
    } = storage;
    // Re-read the (possibly relocated) nursery items block before either the
    // GC-owned or `malloc_typed` fallback header takes ownership of the edge.
    if let Some(s) = block_root {
        items_block = crate::gc_roots::shadow_stack_get(s) as *mut ItemsBlock;
    }
    let body = W_ListObject {
        ob_header: header,
        length: list_length_cell(length),
        items: items_block,
        strategy,
        int_items,
        float_items,
        bytes_items,
        ascii_items,
    };
    if raw.is_null() {
        if crate::gc_hook::gc_alloc_failed_pending() {
            return std::ptr::null_mut();
        }
        // No collector hook: `malloc_typed` is `alloc_with_gc_header`, so
        // `grey_child` can read `header_of` (`IncrementalMiniMarkGC.visit`).
        return crate::lltype::malloc_typed(body) as PyObjectRef;
    }
    unsafe {
        std::ptr::write(raw as *mut W_ListObject, body);
    }
    // A nursery header needs no creation barrier. The collecting allocator can
    // spill to old-gen (for example around pinned nursery gaps); only that
    // placement needs remembering for any young backing-array edge.
    if matches!(
        strategy,
        ListStrategy::Object
            | ListStrategy::Integer
            | ListStrategy::IntOrFloat
            | ListStrategy::Float
            | ListStrategy::Bytes
            | ListStrategy::Ascii
    ) {
        list_write_barrier_impl(raw as PyObjectRef, true);
    }
    raw as PyObjectRef
}

/// `W_ListObject.clone`. Opaque: acquire, copy, and release finish inside
/// this call, matching [`ll_listslice`]. Callers pick [`w_list_clone_inner`]
/// while `gil_ready` is still unpublished.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_list_clone(obj: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    w_list_clone_inner(obj)
}

/// [`w_list_clone`]'s body, run with the list's guard already held, or
/// with `gil_ready` still unpublished.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`. The caller holds
/// `w_list_lock(obj)`, or no other thread can run (`gil_ready` is 0).
pub unsafe fn w_list_clone_inner(obj: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj = crate::gc_roots::pin_root(obj);
    let strategy = (*(obj as *const W_ListObject)).strategy;
    match strategy {
        ListStrategy::Empty => w_list_make_empty(),
        ListStrategy::Size | ListStrategy::SimpleRange | ListStrategy::Range => {
            w_list_share_lstorage(obj)
        }
        ListStrategy::Integer | ListStrategy::IntOrFloat => ll_copy_int(obj),
        ListStrategy::Float => ll_copy_float(obj),
        ListStrategy::Object | ListStrategy::Bytes | ListStrategy::Ascii => ll_copy_items(obj),
        ListStrategy::CPy => cpy_list_clone(obj),
    }
}

/// `W_ListObject.clone` with `sizehint`. `AbstractUnwrappedStrategy.clone` uses
/// `newlist_hint(sizehint)` then `ll_extend` when `sizehint` is nonzero;
/// Empty / Size / range ignore it (`EmptyListStrategy.clone`,
/// `BaseRangeListStrategy.clone`). `sizehint == 0` is [`w_list_clone_inner`].
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`. The caller holds
/// `w_list_lock(obj)`, or no other thread can run (`gil_ready` is 0).
pub unsafe fn w_list_clone_hint_inner(obj: PyObjectRef, sizehint: i64) -> PyObjectRef {
    if sizehint == 0 {
        return w_list_clone_inner(obj);
    }
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let strategy = (*(obj as *const W_ListObject)).strategy;
    match strategy {
        ListStrategy::Empty => w_list_make_empty(),
        ListStrategy::Size | ListStrategy::SimpleRange | ListStrategy::Range => {
            w_list_share_lstorage(obj)
        }
        ListStrategy::Integer | ListStrategy::IntOrFloat => {
            let dest = int_ll_newlist(sizehint);
            let dest_slot = crate::gc_roots::shadow_stack_len();
            let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
            if sizehint > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
                return crate::PY_NULL;
            }
            let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock;
            let clone = w_list_adopt_int_items(dest_now, 0, strategy);
            if clone.is_null() {
                return clone;
            }
            let clone_slot = crate::gc_roots::shadow_stack_len();
            let _ = crate::gc_roots::pin_root(clone);
            let clone = crate::gc_roots::shadow_stack_get(clone_slot);
            let obj = crate::gc_roots::shadow_stack_get(obj_slot);
            ll_extend_int(clone, obj);
            if crate::gc_hook::gc_alloc_failed_pending() {
                return crate::PY_NULL;
            }
            crate::gc_roots::shadow_stack_get(clone_slot)
        }
        ListStrategy::Float => {
            let dest = float_ll_newlist(sizehint);
            let dest_slot = crate::gc_roots::shadow_stack_len();
            let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
            if sizehint > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
                return crate::PY_NULL;
            }
            let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut FloatItemsBlock;
            let clone = w_list_adopt_float_items(dest_now, 0);
            if clone.is_null() {
                return clone;
            }
            let clone_slot = crate::gc_roots::shadow_stack_len();
            let _ = crate::gc_roots::pin_root(clone);
            let clone = crate::gc_roots::shadow_stack_get(clone_slot);
            let obj = crate::gc_roots::shadow_stack_get(obj_slot);
            ll_extend_float(clone, obj);
            if crate::gc_hook::gc_alloc_failed_pending() {
                return crate::PY_NULL;
            }
            crate::gc_roots::shadow_stack_get(clone_slot)
        }
        ListStrategy::Object | ListStrategy::Bytes | ListStrategy::Ascii => {
            let dest = ll_new_items_array(sizehint);
            let dest_slot = crate::gc_roots::shadow_stack_len();
            let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
            if sizehint > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
                return crate::PY_NULL;
            }
            let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock;
            let clone = adopt_ref_items(dest_now, 0, strategy);
            if clone.is_null() {
                return clone;
            }
            let clone_slot = crate::gc_roots::shadow_stack_len();
            let _ = crate::gc_roots::pin_root(clone);
            let clone = crate::gc_roots::shadow_stack_get(clone_slot);
            let obj = crate::gc_roots::shadow_stack_get(obj_slot);
            ll_extend_items(clone, obj);
            if crate::gc_hook::gc_alloc_failed_pending() {
                return crate::PY_NULL;
            }
            crate::gc_roots::shadow_stack_get(clone_slot)
        }
        ListStrategy::CPy => {
            let boxed = cpy_list_clone(obj);
            if boxed.is_null() {
                return boxed;
            }
            w_list_clone_hint_inner(boxed, sizehint)
        }
    }
}

/// `W_ListObject.mul` / `AbstractUnwrappedStrategy.mul`. Opaque wrapper
/// matching [`ll_listslice`]. `factor` is already an index-sized count;
/// a negative factor becomes 0 inside [`w_list_mul_inner`].
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_list_mul(obj: PyObjectRef, factor: i64) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    w_list_mul_inner(obj, factor)
}

/// [`w_list_mul`]'s body, run with the list's guard already held, or
/// with `gil_ready` still unpublished.
///
/// A range takes `ListStrategy.mul`: clone, then
/// `BaseRangeListStrategy.inplace_mul` switches the clone to Integer storage
/// and repeats it in place. The receiver keeps its range.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`. The caller holds
/// `w_list_lock(obj)`, or no other thread can run (`gil_ready` is 0).
pub unsafe fn w_list_mul_inner(obj: PyObjectRef, factor: i64) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let strategy = (*(obj as *const W_ListObject)).strategy;
    match strategy {
        ListStrategy::Empty => w_list_make_empty(),
        // `SizeListStrategy.mul` is a no-op: an empty list with a hint.
        ListStrategy::Size => w_list_share_lstorage(obj),
        ListStrategy::SimpleRange | ListStrategy::Range => {
            let clone = w_list_share_lstorage(obj);
            if clone.is_null() {
                return clone;
            }
            let clone_slot = crate::gc_roots::shadow_stack_len();
            let _ = crate::gc_roots::pin_root(clone);
            let clone = crate::gc_roots::shadow_stack_get(clone_slot);
            let clone = switch_range_to_integer_strategy(&mut *(clone as *mut W_ListObject));
            if crate::gc_hook::gc_alloc_failed_pending() && clone.is_null() {
                return crate::PY_NULL;
            }
            crate::gc_roots::shadow_stack_set(clone_slot, clone);
            ll_inplace_mul_int(clone, factor);
            if crate::gc_hook::gc_alloc_failed_pending() {
                return crate::PY_NULL;
            }
            crate::gc_roots::shadow_stack_get(clone_slot)
        }
        ListStrategy::Integer | ListStrategy::IntOrFloat => {
            let obj = crate::gc_roots::shadow_stack_get(obj_slot);
            ll_mul_int(obj, factor)
        }
        ListStrategy::Float => {
            let obj = crate::gc_roots::shadow_stack_get(obj_slot);
            ll_mul_float(obj, factor)
        }
        ListStrategy::Object | ListStrategy::Bytes | ListStrategy::Ascii => {
            let obj = crate::gc_roots::shadow_stack_get(obj_slot);
            ll_mul_items(obj, factor)
        }
        // `ListStrategy.mul`: the clone is what is repeated.
        ListStrategy::CPy => {
            let clone = cpy_list_clone(obj);
            if clone.is_null() {
                return clone;
            }
            ll_mul_items(clone, factor)
        }
    }
}

/// Share Size / range `lstorage` onto a fresh header. The source list is
/// already locked (or `gil_ready` is unpublished). Opaque: the header is
/// `w_list_new_with_strategy`, the same residual `clone_if_shared` uses.
#[inline(never)]
#[majit_macros::dont_look_inside]
pub unsafe fn w_list_share_lstorage(obj: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &*(obj as *const W_ListObject);
    let strategy = list.strategy;
    let state_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(list.items as PyObjectRef);
    let clone = w_list_new_with_strategy(Vec::new(), strategy);
    if clone.is_null() {
        return clone;
    }
    let clone_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(clone);
    let clone = crate::gc_roots::shadow_stack_get(clone_slot);
    list_write_barrier(clone);
    let clone = crate::gc_roots::shadow_stack_get(clone_slot);
    (*(clone as *mut W_ListObject)).items =
        crate::gc_roots::shadow_stack_get(state_slot) as *mut ItemsBlock;
    clone
}

/// Lock two lists in stripe order; a shared stripe is acquired once.
/// Keys are computed before the first wait because a wait can move either list or its class.
pub unsafe fn lock_lists(a: PyObjectRef, b: PyObjectRef) -> (ListGuard, ListGuard) {
    if !crate::objlock::stripes_taken() {
        return (w_list_lock(a), w_list_lock(b));
    }
    let a_key = crate::gc_hook::gc_id(crate::mapdict::instance_getclass(a) as usize);
    let b_key = crate::gc_hook::gc_id(crate::mapdict::instance_getclass(b) as usize);
    let a_index = crate::objlock::stripe_index(a_key);
    let b_index = crate::objlock::stripe_index(b_key);
    if a_index == b_index {
        return (
            crate::objlock::ObjectLockGuard::from_word(LIST_LOCKS.acquire_unconditionally(a_key)),
            crate::objlock::ObjectLockGuard::from_word(0),
        );
    }
    let (first_key, second_key) = if a_index < b_index {
        (a_key, b_key)
    } else {
        (b_key, a_key)
    };
    (
        crate::objlock::ObjectLockGuard::from_word(LIST_LOCKS.acquire_unconditionally(first_key)),
        crate::objlock::ObjectLockGuard::from_word(LIST_LOCKS.acquire_unconditionally(second_key)),
    )
}

/// `W_ListObject.descr_add`. Opaque wrapper matching [`ll_listslice`].
/// A clone is private: this locks only the source operands.
///
/// # Safety
/// `a` and `b` must point to valid `W_ListObject`s.
#[majit_macros::dont_look_inside]
pub unsafe fn w_list_add(a: PyObjectRef, b: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let a_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(a);
    let b_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(b);
    let _guards = lock_lists(
        crate::gc_roots::shadow_stack_get(a_slot),
        crate::gc_roots::shadow_stack_get(b_slot),
    );
    let a = crate::gc_roots::shadow_stack_get(a_slot);
    let b = crate::gc_roots::shadow_stack_get(b_slot);
    w_list_add_inner(a, b)
}

/// [`w_list_add`]'s body, run with both sources' guards already held, or
/// with `gil_ready` still unpublished.
///
/// Empty left operand clones the right (`W_ListObject.descr_add`). Else the
/// left is cloned with `sizehint = len1 + len2`, then the clone is extended.
/// A sizehint overflow is MemoryError.
///
/// # Safety
/// `a` and `b` must point to valid `W_ListObject`s. The caller holds
/// `lock_lists(a, b)`, or no other thread can run (`gil_ready` is 0).
pub unsafe fn w_list_add_inner(a: PyObjectRef, b: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let a_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(a);
    let b_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(b);
    let a = crate::gc_roots::shadow_stack_get(a_slot);
    let len1 = w_list_len(a);
    if len1 == 0 {
        return w_list_clone_inner(crate::gc_roots::shadow_stack_get(b_slot));
    }
    let b = crate::gc_roots::shadow_stack_get(b_slot);
    let len2 = w_list_len(b);
    // [3.15-spec] `list_concat_lock_held` (Objects/listobject.c, v3.15.0)
    // allocates exactly `Py_SIZE(a) + Py_SIZE(b)` slots; `sys.getsizeof(a + b)`
    // measured on 3.15.2t for all pairs of int, float, str, bytes, object,
    // range and int-or-float lists; `descr_add` passes the hint only when both
    // strategies match.
    let Some(sizehint) = (len1 as i64).checked_add(len2 as i64) else {
        majit_gc::raise_memory_error();
        return crate::PY_NULL;
    };
    let a = crate::gc_roots::shadow_stack_get(a_slot);
    let clone = w_list_clone_hint_inner(a, sizehint);
    if clone.is_null() {
        return clone;
    }
    let clone_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(clone);
    let clone = crate::gc_roots::shadow_stack_get(clone_slot);
    let strategy = (*(clone as *const W_ListObject)).strategy;
    if matches!(strategy, ListStrategy::SimpleRange | ListStrategy::Range) {
        // `BaseRangeListStrategy.clone` ignores the sizehint; apply it to the
        // storage `BaseRangeListStrategy.extend` switches to.
        let clone = switch_range_to_integer_strategy(&mut *(clone as *mut W_ListObject));
        if crate::gc_hook::gc_alloc_failed_pending() && clone.is_null() {
            return clone;
        }
        crate::gc_roots::shadow_stack_set(clone_slot, clone);
        ll_list_int_resize_hint_really(clone, sizehint, false);
        if crate::gc_hook::gc_alloc_failed_pending() {
            return crate::PY_NULL;
        }
    }
    if len2 != 0 {
        let clone = crate::gc_roots::shadow_stack_get(clone_slot);
        let b = crate::gc_roots::shadow_stack_get(b_slot);
        extend_from_list_storage(clone, b);
    }
    if crate::gc_hook::gc_alloc_failed_pending() {
        return crate::PY_NULL;
    }
    crate::gc_roots::shadow_stack_get(clone_slot)
}

/// `ListStrategy._extend_from_list`. Opaque wrapper matching [`ll_listslice`].
///
/// # Safety
/// `list` and `other` must point to valid `W_ListObject`s.
#[majit_macros::dont_look_inside]
pub unsafe fn w_list_extend_from_list(list: PyObjectRef, other: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let list_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(list);
    let other_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(other);
    let _guards = lock_lists(
        crate::gc_roots::shadow_stack_get(list_slot),
        crate::gc_roots::shadow_stack_get(other_slot),
    );
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    w_list_extend_from_list_inner(list, other)
}

/// [`w_list_extend_from_list`]'s body, run with both lists' guards already
/// held, or with `gil_ready` still unpublished.
///
/// `BaseRangeListStrategy.extend` materialises the receiver first, including
/// an empty donor. An empty donor is then a no-op. Empty / Size receivers
/// take `w_other.copy_into(w_list)` (`EmptyListStrategy._extend_from_list`).
/// Same ARRAY storage is `ll_extend`. Integer / Float / IntOrFloat mixes
/// follow the strategy overrides. Anything else is
/// `_temporarily_as_objects` on the donor then `switch_to_object_strategy`
/// on the receiver then the Object `ll_extend`.
///
/// # Safety
/// `list` and `other` must point to valid `W_ListObject`s. The caller holds
/// `lock_lists(list, other)`, or no other thread can run (`gil_ready` is 0).
pub unsafe fn w_list_extend_from_list_inner(list: PyObjectRef, other: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let list_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(list);
    let other_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(other);
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let strategy = (*(list as *const W_ListObject)).strategy;
    if matches!(strategy, ListStrategy::SimpleRange | ListStrategy::Range) {
        let list = switch_range_to_integer_strategy(&mut *(list as *mut W_ListObject));
        if crate::gc_hook::gc_alloc_failed_pending() && list.is_null() {
            return;
        }
        crate::gc_roots::shadow_stack_set(list_slot, list);
    }
    // `CPyListStrategy._extend_from_list`.
    if strategy == ListStrategy::CPy
        && !take_back_cpy_items(crate::gc_roots::shadow_stack_get(list_slot))
    {
        return;
    }
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    let n = w_list_len(other);
    // [3.15-spec] `list_extend_fast`: empty iterable is a no-op and does
    // not go through `list_ass_slice_lock_held` / `list_clear`.
    if n == 0 {
        return;
    }
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    w_list_reserve_for_extend(list, n);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    extend_from_list_storage(list, other)
}

/// The strategy's `_extend_from_list`, for a receiver that is not a range and
/// a donor that is not empty.
///
/// # Safety
/// As [`w_list_extend_from_list_inner`].
unsafe fn extend_from_list_storage(list: PyObjectRef, other: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let list_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(list);
    let other_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(other);
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    let list_strategy = (*(list as *const W_ListObject)).strategy;
    let other_strategy = (*(other as *const W_ListObject)).strategy;
    if matches!(list_strategy, ListStrategy::Empty | ListStrategy::Size) {
        copy_into(list, other);
        return;
    }
    if list_strategy == other_strategy
        && matches!(
            list_strategy,
            ListStrategy::Integer
                | ListStrategy::IntOrFloat
                | ListStrategy::Float
                | ListStrategy::Object
                | ListStrategy::Bytes
                | ListStrategy::Ascii
        )
    {
        match list_strategy {
            ListStrategy::Integer | ListStrategy::IntOrFloat => ll_extend_int(list, other),
            ListStrategy::Float => ll_extend_float(list, other),
            _ => ll_extend_items(list, other),
        }
        return;
    }
    if list_strategy == ListStrategy::Integer
        && matches!(
            other_strategy,
            ListStrategy::SimpleRange | ListStrategy::Range
        )
    {
        let other = crate::gc_roots::shadow_stack_get(other_slot);
        let n = w_list_len(other);
        let items = getitems_range_int(other);
        if crate::gc_hook::gc_alloc_failed_pending() && items.is_null() {
            return;
        }
        let items_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(items as PyObjectRef);
        let list = crate::gc_roots::shadow_stack_get(list_slot);
        let items_now = crate::gc_roots::shadow_stack_get(items_slot) as *mut TypedItemsBlock;
        ll_extend_int_items(list, items_now, n as i64);
        return;
    }
    if list_strategy == ListStrategy::Integer
        && matches!(
            other_strategy,
            ListStrategy::Float | ListStrategy::IntOrFloat
        )
    {
        if integer_to_int_or_float(list) {
            let list = crate::gc_roots::shadow_stack_get(list_slot);
            let other = crate::gc_roots::shadow_stack_get(other_slot);
            extend_from_list_storage(list, other);
            return;
        }
        if crate::gc_hook::gc_alloc_failed_pending() {
            return;
        }
    } else if list_strategy == ListStrategy::Float
        && matches!(
            other_strategy,
            ListStrategy::Integer | ListStrategy::IntOrFloat
        )
    {
        if float_to_int_or_float(list) {
            let list = crate::gc_roots::shadow_stack_get(list_slot);
            let other = crate::gc_roots::shadow_stack_get(other_slot);
            extend_from_list_storage(list, other);
            return;
        }
        if crate::gc_hook::gc_alloc_failed_pending() {
            return;
        }
    } else if list_strategy == ListStrategy::IntOrFloat
        && matches!(other_strategy, ListStrategy::Integer | ListStrategy::Float)
    {
        let other = crate::gc_roots::shadow_stack_get(other_slot);
        let items = if other_strategy == ListStrategy::Integer {
            int_2_float_or_int(other)
        } else {
            float_2_float_or_int(other)
        };
        if !items.is_null() {
            let items_slot = crate::gc_roots::shadow_stack_len();
            let _ = crate::gc_roots::pin_root(items as PyObjectRef);
            let other = crate::gc_roots::shadow_stack_get(other_slot);
            let n = w_list_len(other);
            let list = crate::gc_roots::shadow_stack_get(list_slot);
            let items_now = crate::gc_roots::shadow_stack_get(items_slot) as *mut TypedItemsBlock;
            ll_extend_int_items(list, items_now, n as i64);
            return;
        }
        if crate::gc_hook::gc_alloc_failed_pending() {
            return;
        }
    }
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    let boxed = w_list_temporarily_as_objects(other);
    if boxed.is_null() {
        return;
    }
    let boxed_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(boxed);
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let list = switch_to_object_strategy(&mut *(list as *mut W_ListObject));
    if crate::gc_hook::gc_alloc_failed_pending() && list.is_null() {
        return;
    }
    let boxed = crate::gc_roots::shadow_stack_get(boxed_slot);
    ll_extend_items(list, boxed);
}

/// Slots [`copy_into`] allocates for `n` donor items: exactly `n`
/// (`items[:]`) when the receiver is Empty.
/// [3.15-spec] `list_extend_fast` copies into the `list_preallocate_exact`
/// buffer, so a Size receiver keeps its reserved capacity through the
/// `list_resize` keep-band.
#[inline(always)]
unsafe fn copy_into_capacity(list: PyObjectRef, n: usize) -> usize {
    let list = &*(list as *const W_ListObject);
    if list.strategy == ListStrategy::Size {
        let sizehint = sizehint_state_value(list.items);
        let sizehint = if sizehint < 0 { 0 } else { sizehint as usize };
        list_resize_target(sizehint, 0, n)
    } else {
        n
    }
}

/// `W_ListObject.copy_into` / `EmptyListStrategy._extend_from_list`:
/// `w_other.copy_into(w_list)`. Empty / Size donors are
/// `EmptyListStrategy.copy_into` (no-op). Range donors share the erased
/// tuple (`BaseRangeListStrategy.copy_into`). Integer / IntOrFloat, Float,
/// and Object / Bytes / Ascii each copy through one ARRAY body
/// (`AbstractUnwrappedStrategy.copy_into`).
///
/// # Safety
/// `list` and `other` are live lists. `list` is Empty or Size. The caller
/// holds both lists' guards, or `gil_ready` is 0.
#[inline(never)]
pub unsafe fn copy_into(list: PyObjectRef, other: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let list_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(list);
    let other_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(other);
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    let other_strategy = (*(other as *const W_ListObject)).strategy;
    if matches!(other_strategy, ListStrategy::Empty | ListStrategy::Size) {
        return;
    }
    if matches!(
        other_strategy,
        ListStrategy::SimpleRange | ListStrategy::Range
    ) {
        let list = crate::gc_roots::shadow_stack_get(list_slot);
        list_write_barrier(list);
        let list = crate::gc_roots::shadow_stack_get(list_slot);
        let other = crate::gc_roots::shadow_stack_get(other_slot);
        let list = &mut *(list as *mut W_ListObject);
        let other = &*(other as *const W_ListObject);
        list.strategy = other.strategy;
        list.items = other.items;
        return;
    }
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    if matches!(
        other_strategy,
        ListStrategy::Integer | ListStrategy::IntOrFloat
    ) {
        copy_into_int(list, other);
        return;
    }
    if other_strategy == ListStrategy::Float {
        copy_into_float(list, other);
        return;
    }
    if other_strategy == ListStrategy::CPy {
        let clone = cpy_list_clone(other);
        if clone.is_null() {
            return;
        }
        copy_into_items(crate::gc_roots::shadow_stack_get(list_slot), clone);
        return;
    }
    copy_into_items(list, other);
}

/// `AbstractUnwrappedStrategy.copy_into` for Integer / IntOrFloat storage.
///
/// # Safety
/// As [`copy_into`]. `other` stores a Signed items block.
#[inline(never)]
pub unsafe fn copy_into_int(list: PyObjectRef, other: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let list_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(list);
    let other_slot = crate::gc_roots::shadow_stack_len();
    let other = crate::gc_roots::pin_root(other);
    let strategy = (*(other as *const W_ListObject)).strategy;
    let n = w_list_len(other);
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let capacity = copy_into_capacity(list, n);
    let dest = int_ll_newlist(capacity as i64);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if capacity > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return;
    }
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    let src = ll_list_int_items(&*(other as *const W_ListObject));
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot);
    crate::object_array::ll_arraycopy_int_items_block(
        src,
        dest_now as *mut TypedItemsBlock,
        0,
        0,
        n as i64,
    );
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock;
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    if (*(list as *const W_ListObject)).strategy == ListStrategy::Size {
        (*(list as *mut W_ListObject)).items = std::ptr::null_mut();
    }
    ll_list_int_set_items(&mut *(list as *mut W_ListObject), dest_now);
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    ll_list_int_set_len(&mut *(list as *mut W_ListObject), n);
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    (*(list as *mut W_ListObject)).strategy = strategy;
}

/// `AbstractUnwrappedStrategy.copy_into` for Float storage.
///
/// # Safety
/// As [`copy_into`]. `other` is a Float-strategy list.
#[inline(never)]
pub unsafe fn copy_into_float(list: PyObjectRef, other: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let list_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(list);
    let other_slot = crate::gc_roots::shadow_stack_len();
    let other = crate::gc_roots::pin_root(other);
    let n = w_list_len(other);
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let capacity = copy_into_capacity(list, n);
    let strategy = (*(other as *const W_ListObject)).strategy;
    let dest = float_ll_newlist(capacity as i64);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if capacity > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return;
    }
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    let src = ll_list_float_items(&*(other as *const W_ListObject)) as *mut FloatItemsBlock;
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot);
    crate::object_array::ll_arraycopy_float_items_block(
        src,
        dest_now as *mut FloatItemsBlock,
        0,
        0,
        n as i64,
    );
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut FloatItemsBlock;
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    if (*(list as *const W_ListObject)).strategy == ListStrategy::Size {
        (*(list as *mut W_ListObject)).items = std::ptr::null_mut();
    }
    ll_list_float_set_items(
        &mut *(list as *mut W_ListObject),
        dest_now as *mut TypedItemsBlock,
    );
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    ll_list_float_set_len(&mut *(list as *mut W_ListObject), n);
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    (*(list as *mut W_ListObject)).strategy = strategy;
}

/// `AbstractUnwrappedStrategy.copy_into` for Object / Bytes / Ascii storage.
///
/// # Safety
/// As [`copy_into`]. `other` stores an `ItemsBlock`.
#[inline(never)]
pub unsafe fn copy_into_items(list: PyObjectRef, other: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let list_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(list);
    let other_slot = crate::gc_roots::shadow_stack_len();
    let other = crate::gc_roots::pin_root(other);
    let strategy = (*(other as *const W_ListObject)).strategy;
    let n = w_list_len(other);
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let capacity = copy_into_capacity(list, n);
    let dest = ll_new_items_array(capacity as i64);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if capacity > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return;
    }
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    let src = match strategy {
        ListStrategy::Bytes => ll_list_bytes_items(&*(other as *const W_ListObject)),
        ListStrategy::Ascii => ll_list_ascii_items(&*(other as *const W_ListObject)),
        _ => (*(other as *const W_ListObject)).items,
    };
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot);
    crate::object_array::ll_arraycopy_items_block(src, dest_now as *mut ItemsBlock, 0, 0, n as i64);
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock;
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let drop_size_hint = (*(list as *const W_ListObject)).strategy == ListStrategy::Size;
    let list = &mut *(list as *mut W_ListObject);
    match strategy {
        ListStrategy::Bytes => {
            if drop_size_hint {
                list.items = std::ptr::null_mut();
            }
            ll_list_bytes_set_items(list, dest_now);
            ll_list_bytes_set_len(list, n);
        }
        ListStrategy::Ascii => {
            if drop_size_hint {
                list.items = std::ptr::null_mut();
            }
            ll_list_ascii_set_items(list, dest_now);
            ll_list_ascii_set_len(list, n);
        }
        _ => {
            list.items = dest_now;
            ll_list_obj_set_len(list, n);
        }
    }
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    (*(list as *mut W_ListObject)).strategy = strategy;
    list_write_barrier(list);
}

/// `getitems_copy = jit.look_inside_iff(lambda self, w_list:
/// w_list._unrolling_heuristic())(getitems_copy)`. A range list's `getitems`
/// is `_getitems_range`, a loop without a hint, so it stays a residual call.
///
/// `AbstractUnwrappedStrategy._unrolling_heuristic` asks about
/// `w_list.lstorage`, the RPython list. The length and the items pointer of
/// that list are fields of [`W_ListObject`] here, so the list object is the
/// struct `isvirtual` reports on.
fn w_list_getitems_iff(obj: PyObjectRef) -> bool {
    unsafe {
        let list = &*(obj as *const W_ListObject);
        if matches!(
            list.strategy,
            ListStrategy::SimpleRange | ListStrategy::Range
        ) {
            return false;
        }
        majit_rlib::jit::loop_unrolling_heuristic(list, w_list_len(obj), UNROLL_CUTOFF)
    }
}

/// `W_ListObject.getitems` for a strategy other than Object: every item
/// wrapped into one fresh items block of exactly `n` slots. The loop is
/// [`w_list_getitems_unroll`]'s. Null with a pending MemoryError on failure.
///
/// # Safety
/// `obj` is a live list whose strategy is not Object. The caller holds its
/// lock, or no other thread can run (`gil_ready` is 0).
#[majit_macros::look_inside_iff(w_list_getitems_iff)]
pub unsafe fn w_list_getitems(obj: PyObjectRef) -> *mut ItemsBlock {
    let n = w_list_len(obj);
    if n == 0 {
        return crate::object_array::ll_prebuilt_empty_items_block();
    }
    w_list_getitems_unroll(obj, n, majit_rlib::jit::we_are_jitted())
}

/// `W_ListObject._temporarily_as_objects`: an Object list returns itself.
/// Otherwise `getitems`, then `from_storage_and_strategy` via
/// [`w_list_adopt_object_items`]. The donor keeps its strategy.
///
/// # Safety
/// `obj` is a live list.
#[inline(never)]
pub unsafe fn w_list_temporarily_as_objects(obj: PyObjectRef) -> PyObjectRef {
    let strategy = (*(obj as *const W_ListObject)).strategy;
    if strategy == ListStrategy::Object {
        return obj;
    }
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let n = w_list_len(obj);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list_w = w_list_getitems(obj);
    let list_w_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(list_w as PyObjectRef);
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && list_w.is_null() {
        return crate::PY_NULL;
    }
    let list_w = crate::gc_roots::shadow_stack_get(list_w_slot) as *mut ItemsBlock;
    w_list_adopt_object_items(list_w, n)
}

/// `W_ListObject.getslice` → `strategy.getslice`, run with the list's guard
/// already held, or with `gil_ready` still unpublished.
///
/// `EmptyListStrategy.getslice` / `SizeListStrategy.getslice` return
/// `make_empty_list`. `BaseRangeListStrategy.getslice` materialises, then
/// `IntegerListStrategy.getslice`. `AbstractUnwrappedStrategy.getslice`
/// copies `l[start:stop]` when `step == 1` and `0 <= start <= stop`, and
/// otherwise `_fill_in_with_sliced_items`.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`. `start`/`stop`/`step`/`length`
/// are the `W_SliceObject.adjust_indices` result for its current length. The
/// caller holds `w_list_lock(obj)`, or no other thread can run (`gil_ready`
/// is 0).
#[inline(never)]
pub unsafe fn w_list_getslice_inner(
    obj: PyObjectRef,
    start: i64,
    stop: i64,
    step: i64,
    length: i64,
) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let strategy = (*(obj as *const W_ListObject)).strategy;
    if matches!(strategy, ListStrategy::Empty | ListStrategy::Size) {
        return w_list_make_empty();
    }
    let obj = if matches!(strategy, ListStrategy::SimpleRange | ListStrategy::Range) {
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let obj = switch_range_to_integer_strategy(&mut *(obj as *mut W_ListObject));
        if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
            return crate::PY_NULL;
        }
        let moved_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(obj);
        crate::gc_roots::shadow_stack_get(moved_slot)
    } else if strategy == ListStrategy::CPy {
        // `CPyListStrategy.getslice`.
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let obj = switch_to_object_strategy(&mut *(obj as *mut W_ListObject));
        if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
            return crate::PY_NULL;
        }
        crate::gc_roots::shadow_stack_set(obj_slot, obj);
        crate::gc_roots::shadow_stack_get(obj_slot)
    } else {
        obj
    };
    let strategy = (*(obj as *const W_ListObject)).strategy;
    if step == 1 && start >= 0 && start <= stop {
        let start = start as usize;
        let n = length as usize;
        if matches!(strategy, ListStrategy::Integer | ListStrategy::IntOrFloat) {
            ll_listslice_int(obj, start, n)
        } else if strategy == ListStrategy::Float {
            ll_listslice_float(obj, start, n)
        } else {
            ll_listslice_items(obj, start, n)
        }
    } else if matches!(strategy, ListStrategy::Integer | ListStrategy::IntOrFloat) {
        getslice_step_int(obj, start, step, length)
    } else if strategy == ListStrategy::Float {
        getslice_step_float(obj, start, step, length)
    } else {
        getslice_step_items(obj, start, step, length)
    }
}

// Integer-strategy low-level access primitives, mirroring the rlist.py
// oopspec leaves the JIT codewriter substitutes for clean array operations.
// The runtime bodies below are the fallback when the call is not looked into;
// the codewriter recognises the `#[oopspec("list.int_*")]` tag and emits
// `GetfieldGcR(int_items.block) → GetarrayitemGcI` / `SetarrayitemGcI` /
// `GetfieldGcI(int_items.len)` instead (see int_array.rs). The `_fast`
// accessors take a non-negative, in-bounds `index`; the caller normalises
// negative indices and checks the bound, as `ll_getitem`/`ll_setitem` wrap
// `ll_getitem_fast`/`ll_setitem_fast` in rlist.py.

/// `ll_length` for the Integer strategy (rlist.py `'list.len(l)'`).
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `getfield_gc_i(int_items.len)`. rustc otherwise
/// inlines the load as `FieldRead(len)` on the nested `IntArray`.
#[inline(never)]
#[majit_macros::oopspec("list.int_len(l)")]
pub fn ll_list_int_length(l: &W_ListObject) -> usize {
    l.int_items.len()
}

/// `ll_getitem_fast` for the Integer strategy (rlist.py:375
/// `'list.getitem(l, index)'`): raw unboxed read at a known-in-bounds index.
#[majit_macros::oopspec("list.int_getitem(l, index)")]
pub fn ll_list_int_getitem_fast(l: &W_ListObject, index: usize) -> i64 {
    l.int_items.as_slice()[index]
}

/// `ll_setitem_fast` for the Integer strategy (rlist.py
/// `'list.setitem(l, index, item)'`): raw unboxed write at a known-in-bounds
/// index.
#[majit_macros::oopspec("list.int_setitem(l, index, item)")]
pub fn ll_list_int_setitem_fast(l: &mut W_ListObject, index: usize, item: i64) {
    l.int_items.as_mut_slice()[index] = item;
}

/// Allocated capacity for the Integer strategy. `ll_append`'s resize-ge
/// fast case (rlist.py:285) inlines the append only while
/// `len(items) >= length + 1`, i.e. spare capacity exists.
#[majit_macros::oopspec("list.int_capacity(l)")]
pub fn ll_list_int_capacity(l: &W_ListObject) -> usize {
    l.int_items.heap_capacity()
}

/// Store the Integer-strategy live length (`_ll_list_resize_ge`'s
/// `l.length = newsize`, rlist.py:293). The caller has already ensured
/// the block has room, so this only bumps the length field.
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `setfield_gc_i(int_items.len)`. rustc otherwise
/// inlines the store as `FieldWrite(len)` on the nested `IntArray`.
#[inline(never)]
#[majit_macros::oopspec("list.int_set_len(l, n)")]
pub fn ll_list_int_set_len(l: &mut W_ListObject, n: usize) {
    l.int_items.set_len(n);
}

/// `_ll_list_resize_hint_really` `l.items = newitems` for Integer storage.
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `setfield_gc_r(int_items.block)`. rustc otherwise
/// inlines the store as `FieldWrite(block)` on the nested `IntArray`.
#[inline(never)]
#[majit_macros::oopspec("list.int_set_items(l, items)")]
pub fn ll_list_int_set_items(l: &mut W_ListObject, items: *mut TypedItemsBlock) {
    l.int_items.block = items;
    // `l.items = newitems`: the GC transform's remembered-set barrier for a
    // nursery `GcArray(Signed)` published into a promoted list.
    crate::gc_hook::try_gc_write_barrier(l as *mut W_ListObject as crate::gc_hook::GCREF);
}

/// `rlist.py LIST.ll_items` for Integer storage (`l.items`).
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `getfield_gc_r(int_items.block)`. rustc otherwise
/// inlines the load as `FieldRead(block)` on a nested `IntArray` copy.
#[inline(never)]
#[majit_macros::oopspec("list.int_items(l)")]
pub fn ll_list_int_items(l: &W_ListObject) -> *mut TypedItemsBlock {
    l.int_items.block
}

/// `rlist.py _ll_list_resize_hint_really` for Integer storage.
///
/// `@signature(types.any(), types.int(), types.bool(), returns=types.none())`
/// — `newsize` is Signed so `some = 3|6; some += newsize >> 3` stays one
/// signedness.
///
/// `@jit.look_inside_iff(lambda l, newsize, overallocate: jit.isconstant(len(l.items)) and jit.isconstant(newsize))`.
fn ll_list_int_resize_hint_really_iff(obj: PyObjectRef, newsize: i64, _overallocate: bool) -> bool {
    unsafe {
        let cap = ll_list_int_capacity(&*(obj as *const W_ListObject));
        majit_rlib::jit::isconstant(&cap) && majit_rlib::jit::isconstant(&newsize)
    }
}

#[majit_macros::look_inside_iff(ll_list_int_resize_hint_really_iff)]
pub unsafe fn ll_list_int_resize_hint_really(obj: PyObjectRef, newsize: i64, overallocate: bool) {
    // rlist.py `_ll_list_resize_hint_really`: malloc then `l.items = newitems`.
    // `grow_int_items_block` is a collecting allocation; pin the owner
    // the way `object_grow` does and reload it before the setfield.
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    if newsize <= 0 {
        debug_assert!(newsize == 0, "negative list length");
        let list = &mut *(obj as *mut W_ListObject);
        let old = ll_list_int_items(list);
        let old_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(old as crate::PyObjectRef);
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let list = &mut *(obj as *mut W_ListObject);
        ll_list_int_set_len(list, 0);
        ll_list_int_set_items(
            list,
            crate::object_array::ll_prebuilt_empty_int_items_block(),
        );
        if !majit_rlib::jit::we_are_jitted() {
            let old = crate::gc_roots::shadow_stack_get(old_slot) as *mut TypedItemsBlock;
            crate::object_array::dealloc_typed_items_block(old);
        }
        return;
    }
    let list = &*(obj as *const W_ListObject);
    let before_len = ll_list_int_length(list);
    let new_allocated = if overallocate {
        crate::object_array::list_resize_new_allocated(before_len as i64, newsize)
    } else {
        newsize
    };
    // `_ll_list_resize_hint_really`: `items = l.items` then
    // `newitems = malloc(...)`. Pin `l` and `items` before malloc, pin
    // `newitems` immediately after; `pin_root` normalizes and can collect.
    let old = ll_list_int_items(list);
    let old_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(old as crate::PyObjectRef);
    let newitems = int_ll_newlist(new_allocated);
    if crate::gc_hook::gc_alloc_failed_pending() && newitems.is_null() {
        return;
    }
    let new_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(newitems as crate::PyObjectRef);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    let old = crate::gc_roots::shadow_stack_get(old_slot) as *mut TypedItemsBlock;
    let newitems = crate::gc_roots::shadow_stack_get(new_slot) as *mut TypedItemsBlock;
    // `if before_len:` — skip `ll_arraycopy` on the prebuilt empty array.
    if before_len > 0 {
        let p = if (before_len as i64) < newsize {
            before_len
        } else {
            newsize as usize
        };
        // `rgc.ll_arraycopy(l.items, newitems, 0, 0, p)`.
        crate::object_array::ll_arraycopy_int_items_block(old, newitems, 0, 0, p as i64);
    }
    // Publish before the remembered-set barrier. The rooted owner then
    // forwards `newitems` in place, and the outgoing array remains live in
    // `old_slot`.
    ll_list_int_set_items(list, newitems);
    // A block outside the collector's heap (no GC installed) has no other
    // owner to free it; a collector-owned one is left to the collector.
    if !majit_rlib::jit::we_are_jitted() {
        let old = crate::gc_roots::shadow_stack_get(old_slot) as *mut TypedItemsBlock;
        crate::object_array::dealloc_typed_items_block(old);
    }
}

/// `rlist.py _ll_list_resize_ge` for Integer storage.
///
/// `cond = len(l.items) < newsize`; a constant pair inlines the realloc,
/// otherwise `jit.conditional_call` keeps the fast path bridge-free.
pub unsafe fn ll_list_int_resize_ge(obj: PyObjectRef, newsize: usize) {
    let list = &*(obj as *const W_ListObject);
    let allocated = ll_list_int_capacity(list);
    let cond = allocated < newsize;
    // `l` is a livevar across `_ll_list_resize_hint_really`, which may malloc.
    let roots = crate::gc_roots::push_roots();
    let _ = roots.pin_root(obj);
    if majit_rlib::jit::isconstant(&allocated) && majit_rlib::jit::isconstant(&newsize) {
        if cond {
            ll_list_int_resize_hint_really(obj, newsize as i64, true);
        }
    } else {
        // No branch on `cond` after `jit.conditional_call`: rlist.py
        // `_ll_list_resize_ge` has none, and one here records a
        // `guard_false(cond)` that fails on every grow.
        majit_rlib::jit::conditional_call3(
            cond,
            ll_list_int_resize_hint_really,
            obj,
            newsize as i64,
            true,
        );
    }
    // `exceptiontransform.py` `gen_exc_check` after the call.
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    let list = &mut *(roots.get(roots.base()) as *mut W_ListObject);
    ll_list_int_set_len(list, newsize);
}

/// `rlist.py _ll_list_resize_le` for Integer storage.
///
/// [3.15-spec] `cond = newsize < (len(l.items) >> 1)` (v3.15.2 `list_resize`
/// keep-band `allocated >= newsize && (newsize >= (allocated >> 1) || allocated <= LIST_SMALL_ALLOCATED)`); PyPy's
/// `_ll_list_resize_le` subtracts 5; and `_ll_list_resize_hint_really(l, newsize, True)`
/// — v3.15.2 `py_list_resize` recomputes the over-allocation on shrink; PyPy passes False (exact).
/// [3.15-spec] `list_pop_impl`: popping the only item is `list_clear`.
pub unsafe fn ll_list_int_resize_le(obj: PyObjectRef, newsize: usize, empty_clears: bool) {
    let list = &*(obj as *const W_ListObject);
    let allocated = ll_list_int_capacity(list);
    let cond = ((newsize < (allocated >> 1)) & (allocated > LIST_SMALL_ALLOCATED))
        | (empty_clears & (newsize == 0) & (allocated != 0));
    // `l` is a livevar across `_ll_list_resize_hint_really`, which may malloc.
    let roots = crate::gc_roots::push_roots();
    let _ = roots.pin_root(obj);
    if majit_rlib::jit::isconstant(&allocated) && majit_rlib::jit::isconstant(&newsize) {
        if cond {
            ll_list_int_resize_hint_really(obj, newsize as i64, true);
        }
    } else {
        // No branch on `cond` after `jit.conditional_call`: rlist.py
        // `_ll_list_resize_le` has none, and one here records a
        // `guard_false(cond)` that fails on every shrink.
        majit_rlib::jit::conditional_call3(
            cond,
            ll_list_int_resize_hint_really,
            obj,
            newsize as i64,
            true,
        );
    }
    let list = &mut *(roots.get(roots.base()) as *mut W_ListObject);
    ll_list_int_set_len(list, newsize);
}

// Float-strategy storage leaves, mirroring the Integer leaves above but
// addressing `float_items.{len,block}` and holding unboxed `f64` scalars.
// The codewriter recognises the `#[oopspec("list.float_*")]` tag and emits
// `GetfieldGcR(float_items.block) → GetarrayitemGcF` / `SetarrayitemGcF` /
// `GetfieldGcI(float_items.len)` (see float_array.rs).

/// `ll_length` for the Float strategy (rlist.py `'list.len(l)'`).
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `getfield_gc_i(float_items.len)`.
#[inline(never)]
#[majit_macros::oopspec("list.float_len(l)")]
pub fn ll_list_float_length(l: &W_ListObject) -> usize {
    l.float_items.len()
}

/// `ll_getitem_fast` for the Float strategy (rlist.py:375
/// `'list.getitem(l, index)'`): raw unboxed read at a known-in-bounds index.
#[majit_macros::oopspec("list.float_getitem(l, index)")]
pub fn ll_list_float_getitem_fast(l: &W_ListObject, index: usize) -> f64 {
    l.float_items.as_slice()[index]
}

/// `ll_setitem_fast` for the Float strategy (rlist.py
/// `'list.setitem(l, index, item)'`): raw unboxed write at a known-in-bounds
/// index.
#[majit_macros::oopspec("list.float_setitem(l, index, item)")]
pub fn ll_list_float_setitem_fast(l: &mut W_ListObject, index: usize, item: f64) {
    l.float_items.as_mut_slice()[index] = item;
}

/// Allocated capacity for the Float strategy. `ll_append`'s resize-ge
/// fast case (rlist.py:285) inlines the append only while
/// `len(items) >= length + 1`, i.e. spare capacity exists.
#[majit_macros::oopspec("list.float_capacity(l)")]
pub fn ll_list_float_capacity(l: &W_ListObject) -> usize {
    l.float_items.heap_capacity()
}

/// Store the Float-strategy live length (`_ll_list_resize_ge`'s
/// `l.length = newsize`, rlist.py:293). The caller has already ensured
/// the block has room, so this only bumps the length field.
#[majit_macros::oopspec("list.float_set_len(l, n)")]
pub fn ll_list_float_set_len(l: &mut W_ListObject, n: usize) {
    l.float_items.set_len(n);
}

/// `_ll_list_resize_hint_really` `l.items = newitems` for Float storage.
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `setfield_gc_r(float_items.block)`.
#[inline(never)]
#[majit_macros::oopspec("list.float_set_items(l, items)")]
pub fn ll_list_float_set_items(l: &mut W_ListObject, items: *mut TypedItemsBlock) {
    l.float_items.block = items;
    // `l.items = newitems`: the `GcArray(Float)` twin of the Integer store.
    crate::gc_hook::try_gc_write_barrier(l as *mut W_ListObject as crate::gc_hook::GCREF);
}

/// `rlist.py LIST.ll_items` for Float storage (`l.items`); see
/// [`ll_list_int_items`].
#[inline(never)]
#[majit_macros::oopspec("list.float_items(l)")]
pub fn ll_list_float_items(l: &W_ListObject) -> *mut TypedItemsBlock {
    l.float_items.block
}

/// `rlist.py _ll_list_resize_hint_really` for Float storage.
///
/// `@jit.look_inside_iff(lambda l, newsize, overallocate: jit.isconstant(len(l.items)) and jit.isconstant(newsize))`.
fn ll_list_float_resize_hint_really_iff(
    obj: PyObjectRef,
    newsize: i64,
    _overallocate: bool,
) -> bool {
    unsafe {
        let cap = ll_list_float_capacity(&*(obj as *const W_ListObject));
        majit_rlib::jit::isconstant(&cap) && majit_rlib::jit::isconstant(&newsize)
    }
}

#[majit_macros::look_inside_iff(ll_list_float_resize_hint_really_iff)]
pub unsafe fn ll_list_float_resize_hint_really(obj: PyObjectRef, newsize: i64, overallocate: bool) {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    if newsize <= 0 {
        debug_assert!(newsize == 0, "negative list length");
        let list = &mut *(obj as *mut W_ListObject);
        let old = ll_list_float_items(list);
        let old_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(old as crate::PyObjectRef);
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let list = &mut *(obj as *mut W_ListObject);
        ll_list_float_set_len(list, 0);
        ll_list_float_set_items(
            list,
            crate::object_array::ll_prebuilt_empty_float_items_block(),
        );
        if !majit_rlib::jit::we_are_jitted() {
            let old = crate::gc_roots::shadow_stack_get(old_slot) as *mut TypedItemsBlock;
            crate::object_array::dealloc_typed_items_block(old);
        }
        return;
    }
    let list = &*(obj as *const W_ListObject);
    let before_len = ll_list_float_length(list);
    let new_allocated = if overallocate {
        crate::object_array::list_resize_new_allocated(before_len as i64, newsize)
    } else {
        newsize
    };
    // `_ll_list_resize_hint_really`: `items = l.items` then
    // `newitems = malloc(...)`. Pin `l` and `items` before malloc, pin
    // `newitems` immediately after; `pin_root` normalizes and can collect.
    let old = ll_list_float_items(list);
    let old_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(old as crate::PyObjectRef);
    let newitems = float_ll_newlist(new_allocated);
    if crate::gc_hook::gc_alloc_failed_pending() && newitems.is_null() {
        return;
    }
    let new_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(newitems as crate::PyObjectRef);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    let old = crate::gc_roots::shadow_stack_get(old_slot) as *mut TypedItemsBlock;
    let newitems = crate::gc_roots::shadow_stack_get(new_slot) as *mut FloatItemsBlock;
    // `if before_len:` — skip `ll_arraycopy` on the prebuilt empty array.
    if before_len > 0 {
        let p = if (before_len as i64) < newsize {
            before_len
        } else {
            newsize as usize
        };
        // `rgc.ll_arraycopy(l.items, newitems, 0, 0, p)`.
        crate::object_array::ll_arraycopy_float_items_block(
            old as *mut FloatItemsBlock,
            newitems,
            0,
            0,
            p as i64,
        );
    }
    // See the Integer twin: store first so owner tracing can forward the new
    // block. The remembered-set barrier is not a collection point.
    ll_list_float_set_items(list, newitems as *mut TypedItemsBlock);
    // A block outside the collector's heap (no GC installed) has no other
    // owner to free it; a collector-owned one is left to the collector.
    if !majit_rlib::jit::we_are_jitted() {
        let old = crate::gc_roots::shadow_stack_get(old_slot) as *mut TypedItemsBlock;
        crate::object_array::dealloc_typed_items_block(old);
    }
}

/// `rlist.py _ll_list_resize_ge` for Float storage.
pub unsafe fn ll_list_float_resize_ge(obj: PyObjectRef, newsize: usize) {
    let list = &*(obj as *const W_ListObject);
    let allocated = ll_list_float_capacity(list);
    let cond = allocated < newsize;
    // `l` is a livevar across `_ll_list_resize_hint_really`, which may malloc.
    let roots = crate::gc_roots::push_roots();
    let _ = roots.pin_root(obj);
    if majit_rlib::jit::isconstant(&allocated) && majit_rlib::jit::isconstant(&newsize) {
        if cond {
            ll_list_float_resize_hint_really(obj, newsize as i64, true);
        }
    } else {
        // No branch on `cond` after `jit.conditional_call`: rlist.py
        // `_ll_list_resize_ge` has none, and one here records a
        // `guard_false(cond)` that fails on every grow.
        majit_rlib::jit::conditional_call3(
            cond,
            ll_list_float_resize_hint_really,
            obj,
            newsize as i64,
            true,
        );
    }
    // `exceptiontransform.py` `gen_exc_check` after the call.
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    let list = &mut *(roots.get(roots.base()) as *mut W_ListObject);
    ll_list_float_set_len(list, newsize);
}

/// `rlist.py _ll_list_resize_le` for Float storage.
///
/// [3.15-spec] `cond = newsize < (len(l.items) >> 1)` (v3.15.2 `list_resize`
/// keep-band `allocated >= newsize && (newsize >= (allocated >> 1) || allocated <= LIST_SMALL_ALLOCATED)`); PyPy's
/// `_ll_list_resize_le` subtracts 5; and
/// `_ll_list_resize_hint_really(l, newsize, True)` — v3.15.2 `py_list_resize`
/// recomputes the over-allocation on shrink; PyPy passes False (exact).
/// [3.15-spec] `list_pop_impl`: popping the only item is `list_clear`.
pub unsafe fn ll_list_float_resize_le(obj: PyObjectRef, newsize: usize, empty_clears: bool) {
    let list = &*(obj as *const W_ListObject);
    let allocated = ll_list_float_capacity(list);
    let cond = ((newsize < (allocated >> 1)) & (allocated > LIST_SMALL_ALLOCATED))
        | (empty_clears & (newsize == 0) & (allocated != 0));
    // `l` is a livevar across `_ll_list_resize_hint_really`, which may malloc.
    let roots = crate::gc_roots::push_roots();
    let _ = roots.pin_root(obj);
    if majit_rlib::jit::isconstant(&allocated) && majit_rlib::jit::isconstant(&newsize) {
        if cond {
            ll_list_float_resize_hint_really(obj, newsize as i64, true);
        }
    } else {
        // No branch on `cond` after `jit.conditional_call`: rlist.py
        // `_ll_list_resize_le` has none, and one here records a
        // `guard_false(cond)` that fails on every shrink.
        majit_rlib::jit::conditional_call3(
            cond,
            ll_list_float_resize_hint_really,
            obj,
            newsize as i64,
            true,
        );
    }
    let list = &mut *(roots.get(roots.base()) as *mut W_ListObject);
    ll_list_float_set_len(list, newsize);
}

// Object-strategy storage leaves, mirroring the Integer leaves above but
// addressing the `length` header + the `items` GcArray block (`Ptr(GcArray
// (OBJECTPTR))`). The element is a GC pointer, so the store carries the
// list write barrier — the only structural difference from the unboxed
// Integer/Float scalar stores.

/// `ll_length` for the Object strategy: the live `length` header
/// (rlist.py:116 `l.length`).
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `getfield_gc_i(length)`.
#[inline(never)]
#[majit_macros::oopspec("list.obj_len(l)")]
pub fn ll_list_obj_length(l: &W_ListObject) -> usize {
    l.length_relaxed()
}

/// Allocated capacity for the Object strategy — the `items` block's
/// offset-0 GcArray length header (rlist.py:251 `len(l.items)`).
#[majit_macros::oopspec("list.obj_capacity(l)")]
pub fn ll_list_obj_capacity(l: &W_ListObject) -> usize {
    unsafe { items_block_capacity(l.items) }
}

/// Store the Object-strategy live length (`_ll_list_resize_ge`'s
/// `l.length = newsize`, rlist.py:293).
#[majit_macros::oopspec("list.obj_set_len(l, n)")]
pub fn ll_list_obj_set_len(l: &mut W_ListObject, n: usize) {
    l.set_length_relaxed(n);
}

/// `ll_length` for BytesListStrategy. The length word sits at the same
/// offset as `bytes_items`; the oopspec reads that word.
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `getfield_gc_i(bytes_items.len)`.
#[inline(never)]
#[majit_macros::oopspec("list.bytes_len(l)")]
pub fn ll_list_bytes_length(l: &W_ListObject) -> usize {
    l.bytes_items.len()
}

/// `ll_getitem_fast` for BytesListStrategy: the erased bytes payload at a
/// known-in-bounds index. The oopspec is `getfield_gc_r(bytes_items.block)`
/// plus `getarrayitem_gc_r`.
#[majit_macros::oopspec("list.bytes_getitem(l, index)")]
pub fn ll_list_bytes_getitem_fast(
    l: &W_ListObject,
    index: usize,
) -> *const crate::bytesobject::BytesBlock {
    l.bytes_items[index]
}

/// `_ll_list_resize_hint_really` `l.items = newitems` for Bytes storage.
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `setfield_gc_r(bytes_items.block)`. rustc otherwise
/// inlines the store as `FieldWrite(block)` on the nested `BytesArray`.
#[inline(never)]
#[majit_macros::oopspec("list.bytes_set_items(l, items)")]
pub fn ll_list_bytes_set_items(l: &mut W_ListObject, items: *mut ItemsBlock) {
    l.bytes_items.block = items;
}

/// `rlist.py LIST.ll_items` for Bytes storage (`l.items`).
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `getfield_gc_r(bytes_items.block)`. rustc otherwise
/// inlines the load as `FieldRead(block)` on a nested `BytesArray` copy.
#[inline(never)]
#[majit_macros::oopspec("list.bytes_items(l)")]
pub fn ll_list_bytes_items(l: &W_ListObject) -> *mut ItemsBlock {
    l.bytes_items.block
}

/// `ll_setitem_fast` for BytesListStrategy: store the erased bytes payload
/// at a known-in-bounds index. The host body is `setarrayitem_gc`. The fold
/// replaces this leaf with `getfield_gc_r(bytes_items.block)` +
/// `setarrayitem_gc_r`.
///
/// `rlist.py ll_setitem_fast` stores `item` into a same-type `GcArray`.
/// Bytes items are `*const STR`; the store is typed through
/// [`BytesArray`]'s STR slot after the array barrier so the annotator
/// never sees a STR→PyObject cast.
///
/// The barrier is `gc_hook::try_gc_write_barrier_from_array`
/// (`dont_look_inside`), the same spelling `items_block_set_ref` uses:
/// `GCFLAG_TRACK_YOUNG_PTRS` is mutable, and looking inside
/// `majit_gc::gc_write_barrier_from_array` can fold the clear bit from a
/// young birth and skip the barrier after the array is promoted
/// (`incminimark.py write_barrier_from_array`). The nursery / flag /
/// forwarded tests live first inside that hook. The from_array call stays
/// residual: `framework.py transform_generic_set` emits it as
/// `direct_call` and `jtransform.py` does not drop it.
#[majit_macros::oopspec("list.bytes_setitem(l, index, item)")]
pub fn ll_list_bytes_setitem_fast(
    l: &mut W_ListObject,
    index: usize,
    item: *const crate::bytesobject::BytesBlock,
) {
    let block = l.bytes_items.block;
    debug_assert!(!block.is_null(), "setarrayitem_gc on a null ItemsBlock");
    crate::gc_hook::try_gc_write_barrier_from_array(block as crate::gc_hook::GCREF, index);
    l.bytes_items[index] = item;
}

/// Allocated capacity for BytesListStrategy. `ll_append`'s resize-ge fast
/// case (`rlist.py`) inlines the store only while `len(items) >= length + 1`.
#[majit_macros::oopspec("list.bytes_capacity(l)")]
pub fn ll_list_bytes_capacity(l: &W_ListObject) -> usize {
    l.bytes_items.heap_capacity()
}

/// Store the Bytes-strategy live length (`_ll_list_resize_ge`'s
/// `l.length = newsize`, `rlist.py`). The caller has already ensured the
/// block has room.
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `setfield_gc_i(bytes_items.len)`. rustc otherwise
/// inlines the store as `FieldWrite(len)` on the nested `BytesArray`.
#[inline(never)]
#[majit_macros::oopspec("list.bytes_set_len(l, n)")]
pub fn ll_list_bytes_set_len(l: &mut W_ListObject, n: usize) {
    l.bytes_items.set_len(n);
}

/// `ll_length` for AsciiListStrategy. The length word sits at the same
/// offset as `ascii_items`; the oopspec reads that word.
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `getfield_gc_i(ascii_items.len)`.
#[inline(never)]
#[majit_macros::oopspec("list.ascii_len(l)")]
pub fn ll_list_ascii_length(l: &W_ListObject) -> usize {
    l.ascii_items.len()
}

/// `ll_getitem_fast` for AsciiListStrategy: the erased `STR` payload at a
/// known-in-bounds index. The oopspec is `getfield_gc_r(ascii_items.block)`
/// plus `getarrayitem_gc_r`.
#[majit_macros::oopspec("list.ascii_getitem(l, index)")]
pub fn ll_list_ascii_getitem_fast(
    l: &W_ListObject,
    index: usize,
) -> *const crate::unicodeobject::UnicodeValueStorage {
    l.ascii_items.getitem_unerased(index)
}

/// Allocated capacity for AsciiListStrategy. `ll_append`'s resize-ge fast
/// case (`rlist.py`) inlines the store only while `len(items) >= length + 1`.
#[majit_macros::oopspec("list.ascii_capacity(l)")]
pub fn ll_list_ascii_capacity(l: &W_ListObject) -> usize {
    l.ascii_items.heap_capacity()
}

/// Store the Ascii-strategy live length (`_ll_list_resize_ge`'s
/// `l.length = newsize`, `rlist.py`). The caller has already ensured the
/// block has room.
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `setfield_gc_i(ascii_items.len)`. rustc otherwise
/// inlines the store as `FieldWrite(len)` on the nested `UnicodeArray`.
#[inline(never)]
#[majit_macros::oopspec("list.ascii_set_len(l, n)")]
pub fn ll_list_ascii_set_len(l: &mut W_ListObject, n: usize) {
    l.ascii_items.set_len(n);
}

/// `_ll_list_resize_hint_really` `l.items = newitems` for Ascii storage.
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `setfield_gc_r(ascii_items.block)`. rustc otherwise
/// inlines the store as `FieldWrite(block)` on the nested `UnicodeArray`.
#[inline(never)]
#[majit_macros::oopspec("list.ascii_set_items(l, items)")]
pub fn ll_list_ascii_set_items(l: &mut W_ListObject, items: *mut ItemsBlock) {
    l.ascii_items.block = items;
}

/// `rlist.py LIST.ll_items` for Ascii storage (`l.items`).
///
/// `#[inline(never)]` keeps the oopspec call in the caller's graph so
/// jtransform can emit `getfield_gc_r(ascii_items.block)`. rustc otherwise
/// inlines the load as `FieldRead(block)` on a nested `UnicodeArray` copy.
#[inline(never)]
#[majit_macros::oopspec("list.ascii_items(l)")]
pub fn ll_list_ascii_items(l: &W_ListObject) -> *mut ItemsBlock {
    l.ascii_items.block
}

/// `ll_setitem_fast` for AsciiListStrategy: store the erased `STR` at a
/// known-in-bounds index. The host body is `setarrayitem_gc`. The fold
/// replaces this leaf with `getfield_gc_r(ascii_items.block)` +
/// `setarrayitem_gc_r`.
///
/// `rlist.py ll_setitem_fast` stores `item` into a same-type `GcArray`.
/// Ascii items are `*const STR`; the store is typed through
/// [`UnicodeArray`]'s STR slot after the array barrier so the annotator
/// never sees a STR→PyObject cast.
///
/// The barrier is `gc_hook::try_gc_write_barrier_from_array`
/// (`dont_look_inside`), the same spelling `items_block_set_ref` uses:
/// `GCFLAG_TRACK_YOUNG_PTRS` is mutable, and looking inside
/// `majit_gc::gc_write_barrier_from_array` can fold the clear bit from a
/// young birth and skip the barrier after the array is promoted
/// (`incminimark.py write_barrier_from_array`). The nursery / flag /
/// forwarded tests live first inside that hook. The from_array call stays
/// residual: `framework.py transform_generic_set` emits it as
/// `direct_call` and `jtransform.py` does not drop it.
#[majit_macros::oopspec("list.ascii_setitem(l, index, item)")]
pub fn ll_list_ascii_setitem_fast(
    l: &mut W_ListObject,
    index: usize,
    item: *const crate::unicodeobject::UnicodeValueStorage,
) {
    let block = l.ascii_items.block;
    debug_assert!(!block.is_null(), "setarrayitem_gc on a null ItemsBlock");
    crate::gc_hook::try_gc_write_barrier_from_array(block as crate::gc_hook::GCREF, index);
    l.ascii_items[index] = item;
}

/// `rlist.py _ll_list_resize_hint_really` for Ascii storage.
///
/// `@jit.look_inside_iff(lambda l, newsize, overallocate: jit.isconstant(len(l.items)) and jit.isconstant(newsize))`.
fn ll_list_ascii_resize_hint_really_iff(
    obj: PyObjectRef,
    newsize: i64,
    _overallocate: bool,
) -> bool {
    unsafe {
        let cap = ll_list_ascii_capacity(&*(obj as *const W_ListObject));
        majit_rlib::jit::isconstant(&cap) && majit_rlib::jit::isconstant(&newsize)
    }
}

/// `rlist.py _ll_list_resize_hint_really` — reallocate the erased `STR` block
/// to `newsize` slots, over-allocated (0, 4, 8, 16, 24, …) when `overallocate`.
/// Same shape as [`ll_list_bytes_resize_hint_really`].
#[majit_macros::look_inside_iff(ll_list_ascii_resize_hint_really_iff)]
pub unsafe fn ll_list_ascii_resize_hint_really(obj: PyObjectRef, newsize: i64, overallocate: bool) {
    // rlist.py `_ll_list_resize_hint_really`: malloc then `l.items = newitems`.
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    if newsize <= 0 {
        debug_assert!(newsize == 0, "negative list length");
        let list = &mut *(obj as *mut W_ListObject);
        let old = ll_list_ascii_items(list);
        ll_list_ascii_set_len(list, 0);
        ll_list_ascii_set_items(list, crate::object_array::ll_prebuilt_empty_items_block());
        if !majit_rlib::jit::we_are_jitted() {
            dealloc_list_items_block(old);
        }
        return;
    }
    let list = &*(obj as *const W_ListObject);
    let before_len = ll_list_ascii_length(list);
    let new_allocated = if overallocate {
        crate::object_array::list_resize_new_allocated(before_len as i64, newsize)
    } else {
        newsize
    };
    let newitems = crate::object_array::ll_new_items_array(new_allocated);
    if crate::gc_hook::gc_alloc_failed_pending() && newitems.is_null() {
        return;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    let old = ll_list_ascii_items(list);
    if before_len > 0 {
        let p = if (before_len as i64) < newsize {
            before_len
        } else {
            newsize as usize
        };
        crate::object_array::ll_arraycopy_items_block(old, newitems, 0, 0, p as i64);
    }
    crate::gc_hook::try_gc_write_barrier(list as *mut W_ListObject as crate::gc_hook::GCREF);
    ll_list_ascii_set_items(list, newitems);
    if !majit_rlib::jit::we_are_jitted() {
        dealloc_list_items_block(old);
    }
}

/// `rlist.py _ll_list_resize_ge` for Ascii storage.
///
/// `cond = len(l.items) < newsize`; a constant pair inlines the realloc,
/// otherwise `jit.conditional_call` keeps the fast path bridge-free.
pub unsafe fn ll_list_ascii_resize_ge(obj: PyObjectRef, newsize: usize) {
    let list = &*(obj as *const W_ListObject);
    let allocated = ll_list_ascii_capacity(list);
    let cond = allocated < newsize;
    // `l` is a livevar across `_ll_list_resize_hint_really`, which may malloc.
    let roots = crate::gc_roots::push_roots();
    let _ = roots.pin_root(obj);
    if majit_rlib::jit::isconstant(&allocated) && majit_rlib::jit::isconstant(&newsize) {
        if cond {
            ll_list_ascii_resize_hint_really(obj, newsize as i64, true);
        }
    } else {
        // No branch on `cond` after `jit.conditional_call`: rlist.py
        // `_ll_list_resize_ge` has none, and one here records a
        // `guard_false(cond)` that fails on every grow.
        majit_rlib::jit::conditional_call3(
            cond,
            ll_list_ascii_resize_hint_really,
            obj,
            newsize as i64,
            true,
        );
    }
    // `exceptiontransform.py` `gen_exc_check` after the call.
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    let list = &mut *(roots.get(roots.base()) as *mut W_ListObject);
    ll_list_ascii_set_len(list, newsize);
}

/// `rlist.py _ll_list_resize_le` for Ascii storage.
///
/// [3.15-spec] `cond = newsize < (len(l.items) >> 1)` (v3.15.2 `list_resize`
/// keep-band `allocated >= newsize && (newsize >= (allocated >> 1) || allocated <= LIST_SMALL_ALLOCATED)`); PyPy's
/// `_ll_list_resize_le` subtracts 5; and
/// `_ll_list_resize_hint_really(l, newsize, True)` — v3.15.2 `py_list_resize`
/// recomputes the over-allocation on shrink; PyPy passes False (exact).
/// [3.15-spec] `list_pop_impl`: popping the only item is `list_clear`.
pub unsafe fn ll_list_ascii_resize_le(obj: PyObjectRef, newsize: usize, empty_clears: bool) {
    let list = &*(obj as *const W_ListObject);
    let allocated = ll_list_ascii_capacity(list);
    let cond = ((newsize < (allocated >> 1)) & (allocated > LIST_SMALL_ALLOCATED))
        | (empty_clears & (newsize == 0) & (allocated != 0));
    // `l` is a livevar across `_ll_list_resize_hint_really`, which may malloc.
    let roots = crate::gc_roots::push_roots();
    let _ = roots.pin_root(obj);
    if majit_rlib::jit::isconstant(&allocated) && majit_rlib::jit::isconstant(&newsize) {
        if cond {
            ll_list_ascii_resize_hint_really(obj, newsize as i64, true);
        }
    } else {
        // No branch on `cond` after `jit.conditional_call`: rlist.py
        // `_ll_list_resize_le` has none, and one here records a
        // `guard_false(cond)` that fails on every shrink.
        majit_rlib::jit::conditional_call3(
            cond,
            ll_list_ascii_resize_hint_really,
            obj,
            newsize as i64,
            true,
        );
    }
    let list = &mut *(roots.get(roots.base()) as *mut W_ListObject);
    ll_list_ascii_set_len(list, newsize);
}

/// `rlist.py _ll_list_resize_hint_really` for Bytes storage.
///
/// `@jit.look_inside_iff(lambda l, newsize, overallocate: jit.isconstant(len(l.items)) and jit.isconstant(newsize))`.
fn ll_list_bytes_resize_hint_really_iff(
    obj: PyObjectRef,
    newsize: i64,
    _overallocate: bool,
) -> bool {
    unsafe {
        let cap = ll_list_bytes_capacity(&*(obj as *const W_ListObject));
        majit_rlib::jit::isconstant(&cap) && majit_rlib::jit::isconstant(&newsize)
    }
}

/// `rlist.py _ll_list_resize_hint_really` — reallocate the erased bytes block
/// to `newsize` slots, over-allocated (0, 4, 8, 16, 24, …) when `overallocate`.
/// The items/set_items oopspecs keep the block field on `W_ListObject` so the
/// nested `BytesArray` copy does not record `getfield` + `abort/>r`.
#[majit_macros::look_inside_iff(ll_list_bytes_resize_hint_really_iff)]
pub unsafe fn ll_list_bytes_resize_hint_really(obj: PyObjectRef, newsize: i64, overallocate: bool) {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    if newsize <= 0 {
        debug_assert!(newsize == 0, "negative list length");
        let list = &mut *(obj as *mut W_ListObject);
        let old = ll_list_bytes_items(list);
        ll_list_bytes_set_len(list, 0);
        ll_list_bytes_set_items(list, crate::object_array::ll_prebuilt_empty_items_block());
        if !majit_rlib::jit::we_are_jitted() {
            dealloc_list_items_block(old);
        }
        return;
    }
    let list = &*(obj as *const W_ListObject);
    let before_len = ll_list_bytes_length(list);
    let new_allocated = if overallocate {
        crate::object_array::list_resize_new_allocated(before_len as i64, newsize)
    } else {
        newsize
    };
    let newitems = crate::object_array::ll_new_items_array(new_allocated);
    if crate::gc_hook::gc_alloc_failed_pending() && newitems.is_null() {
        return;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    let old = ll_list_bytes_items(list);
    if before_len > 0 {
        let p = if (before_len as i64) < newsize {
            before_len
        } else {
            newsize as usize
        };
        crate::object_array::ll_arraycopy_items_block(old, newitems, 0, 0, p as i64);
    }
    crate::gc_hook::try_gc_write_barrier(list as *mut W_ListObject as crate::gc_hook::GCREF);
    ll_list_bytes_set_items(list, newitems);
    if !majit_rlib::jit::we_are_jitted() {
        dealloc_list_items_block(old);
    }
}

/// `rlist.py _ll_list_resize_ge` for Bytes storage.
///
/// `cond = len(l.items) < newsize`; a constant pair inlines the realloc,
/// otherwise `jit.conditional_call` keeps the fast path bridge-free.
pub unsafe fn ll_list_bytes_resize_ge(obj: PyObjectRef, newsize: usize) {
    let list = &*(obj as *const W_ListObject);
    let allocated = ll_list_bytes_capacity(list);
    let cond = allocated < newsize;
    // `l` is a livevar across `_ll_list_resize_hint_really`, which may malloc.
    let roots = crate::gc_roots::push_roots();
    let _ = roots.pin_root(obj);
    if majit_rlib::jit::isconstant(&allocated) && majit_rlib::jit::isconstant(&newsize) {
        if cond {
            ll_list_bytes_resize_hint_really(obj, newsize as i64, true);
        }
    } else {
        // No branch on `cond` after `jit.conditional_call`: rlist.py
        // `_ll_list_resize_ge` has none, and one here records a
        // `guard_false(cond)` that fails on every grow.
        majit_rlib::jit::conditional_call3(
            cond,
            ll_list_bytes_resize_hint_really,
            obj,
            newsize as i64,
            true,
        );
    }
    // `exceptiontransform.py` `gen_exc_check` after the call.
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    let list = &mut *(roots.get(roots.base()) as *mut W_ListObject);
    ll_list_bytes_set_len(list, newsize);
}

/// `rlist.py _ll_list_resize_le` for Bytes storage.
///
/// [3.15-spec] `cond = newsize < (len(l.items) >> 1)` (v3.15.2 `list_resize`
/// keep-band `allocated >= newsize && (newsize >= (allocated >> 1) || allocated <= LIST_SMALL_ALLOCATED)`); PyPy's
/// `_ll_list_resize_le` subtracts 5; and
/// `_ll_list_resize_hint_really(l, newsize, True)` — v3.15.2 `py_list_resize`
/// recomputes the over-allocation on shrink; PyPy passes False (exact).
/// [3.15-spec] `list_pop_impl`: popping the only item is `list_clear`.
pub unsafe fn ll_list_bytes_resize_le(obj: PyObjectRef, newsize: usize, empty_clears: bool) {
    let list = &*(obj as *const W_ListObject);
    let allocated = ll_list_bytes_capacity(list);
    let cond = ((newsize < (allocated >> 1)) & (allocated > LIST_SMALL_ALLOCATED))
        | (empty_clears & (newsize == 0) & (allocated != 0));
    // `l` is a livevar across `_ll_list_resize_hint_really`, which may malloc.
    let roots = crate::gc_roots::push_roots();
    let _ = roots.pin_root(obj);
    if majit_rlib::jit::isconstant(&allocated) && majit_rlib::jit::isconstant(&newsize) {
        if cond {
            ll_list_bytes_resize_hint_really(obj, newsize as i64, true);
        }
    } else {
        // No branch on `cond` after `jit.conditional_call`: rlist.py
        // `_ll_list_resize_le` has none, and one here records a
        // `guard_false(cond)` that fails on every shrink.
        majit_rlib::jit::conditional_call3(
            cond,
            ll_list_bytes_resize_hint_really,
            obj,
            newsize as i64,
            true,
        );
    }
    let list = &mut *(roots.get(roots.base()) as *mut W_ListObject);
    ll_list_bytes_set_len(list, newsize);
}

/// `ll_getitem_fast` for the Object strategy: a GC-ref read at a
/// known-in-bounds index (`ll_pop_default`'s read, rlist.py).
#[majit_macros::oopspec("list.obj_getitem(l, index)")]
pub fn ll_list_obj_getitem_fast(l: &W_ListObject, index: usize) -> PyObjectRef {
    unsafe {
        let base = items_block_items_base(l.items);
        *base.add(index)
    }
}

/// `ll_setitem_fast` for the Object strategy: a GC-ref store at a
/// known-in-bounds index (the spare-capacity append's element write).
/// The host body is `setarrayitem_gc` (`items_block_set_ref`). The
/// orthodox fold replaces this leaf with `getfield_gc_r(items) +
/// setarrayitem_gc_r`, which carries its own barrier.
#[majit_macros::oopspec("list.obj_setitem(l, index, item)")]
pub fn ll_list_obj_setitem_fast(l: &mut W_ListObject, index: usize, item: PyObjectRef) {
    unsafe { items_block_set_ref(l.items, index, item) };
}

/// `rlist.py _ll_list_resize_hint_really` for Object storage.
///
/// `@jit.look_inside_iff(lambda l, newsize, overallocate: jit.isconstant(len(l.items)) and jit.isconstant(newsize))`.
fn ll_list_obj_resize_hint_really_iff(obj: PyObjectRef, newsize: i64, _overallocate: bool) -> bool {
    unsafe {
        let cap = ll_list_obj_capacity(&*(obj as *const W_ListObject));
        majit_rlib::jit::isconstant(&cap) && majit_rlib::jit::isconstant(&newsize)
    }
}

/// `rlist.py _ll_list_resize_hint_really` — reallocate `l.items` to
/// `newsize` slots, over-allocated (0, 4, 8, 16, 24, …) when `overallocate`.
#[majit_macros::look_inside_iff(ll_list_obj_resize_hint_really_iff)]
pub unsafe fn ll_list_obj_resize_hint_really(obj: PyObjectRef, newsize: i64, overallocate: bool) {
    // rlist.py `_ll_list_resize_hint_really`: malloc then `l.items = newitems`.
    // `ll_new_items_array` allocates; pin the owner and reload it before the setfield.
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    if newsize <= 0 {
        debug_assert!(newsize == 0, "negative list length");
        let list = &mut *(obj as *mut W_ListObject);
        let old = list.items;
        ll_list_obj_set_len(list, 0);
        list.items = crate::object_array::ll_prebuilt_empty_items_block();
        if !majit_rlib::jit::we_are_jitted() {
            dealloc_list_items_block(old);
        }
        return;
    }
    let list = &*(obj as *const W_ListObject);
    let before_len = ll_list_obj_length(list);
    let new_allocated = if overallocate {
        crate::object_array::list_resize_new_allocated(before_len as i64, newsize)
    } else {
        newsize
    };
    // `newitems = malloc(LIST.items.TO, new_allocated)`: nothing between the
    // malloc and `l.items = newitems` collects, so `newitems` needs no root.
    let newitems = crate::object_array::ll_new_items_array(new_allocated);
    if crate::gc_hook::gc_alloc_failed_pending() && newitems.is_null() {
        return;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    let old = list.items;
    // `if before_len:` — an empty list's block may be the prebuilt empty array.
    if before_len > 0 {
        let p = if (before_len as i64) < newsize {
            before_len
        } else {
            newsize as usize
        };
        // `rgc.ll_arraycopy(l.items, newitems, 0, 0, p)`.
        crate::object_array::ll_arraycopy_items_block(old, newitems, 0, 0, p as i64);
    }
    // `l.items = newitems`. gctransform inserts `gc_writebarrier` on that
    // setfield (`framework.py gct_gc_writebarrier`); the codewriter reads
    // pre-gctransform graphs, so the JIT never sees it, and
    // `rewrite.py handle_write_barrier_setfield` emits `COND_CALL_GC_WB` on
    // the traced store. Spell the interpreter barrier as
    // `gc_hook::try_gc_write_barrier` on the same `list` pointer the store
    // uses, immediately before it; `drop_guarded_gc_write_barriers` drops
    // it when that GC-ref setfield follows.
    crate::gc_hook::try_gc_write_barrier(list as *mut W_ListObject as crate::gc_hook::GCREF);
    list.items = newitems;
    // A block outside the collector's heap has no other owner to free it; a
    // collector-owned one is left to the collector.
    if !majit_rlib::jit::we_are_jitted() {
        dealloc_list_items_block(old);
    }
}

/// `rlist.py _ll_list_resize_ge` for Object storage.
///
/// `cond = len(l.items) < newsize`; a constant pair inlines the realloc,
/// otherwise `jit.conditional_call` keeps the fast path bridge-free.
///
/// `_ll_list_resize_hint_really` may `malloc` (`rlist.py`). RPython's
/// gctransform keeps `l` a live root across that call and reloads it
/// before `l.length = newsize`; here that is the explicit shadow-stack pin
/// and slot reload.
pub unsafe fn ll_list_obj_resize_ge(obj: PyObjectRef, newsize: usize) {
    let list = &*(obj as *const W_ListObject);
    let allocated = ll_list_obj_capacity(list);
    let cond = allocated < newsize;
    // `l` is a livevar across `_ll_list_resize_hint_really`, which may malloc.
    let roots = crate::gc_roots::push_roots();
    let _ = roots.pin_root(obj);
    if majit_rlib::jit::isconstant(&allocated) && majit_rlib::jit::isconstant(&newsize) {
        if cond {
            ll_list_obj_resize_hint_really(obj, newsize as i64, true);
        }
    } else {
        // No branch on `cond` after `jit.conditional_call`: rlist.py
        // `_ll_list_resize_ge` has none, and one here records a
        // `guard_false(cond)` that fails on every grow.
        majit_rlib::jit::conditional_call3(
            cond,
            ll_list_obj_resize_hint_really,
            obj,
            newsize as i64,
            true,
        );
    }
    // `exceptiontransform.py` `gen_exc_check` after the call.
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    let list = &mut *(roots.get(roots.base()) as *mut W_ListObject);
    ll_list_obj_set_len(list, newsize);
}

/// `rlist.py _ll_list_resize_le` for Object storage.
///
/// [3.15-spec] `cond = newsize < (len(l.items) >> 1)` (v3.15.2 `list_resize`
/// keep-band `allocated >= newsize && (newsize >= (allocated >> 1) || allocated <= LIST_SMALL_ALLOCATED)`); PyPy's
/// `_ll_list_resize_le` subtracts 5; and
/// `_ll_list_resize_hint_really(l, newsize, True)` — v3.15.2 `py_list_resize`
/// recomputes the over-allocation on shrink; PyPy passes False (exact).
/// [3.15-spec] `list_pop_impl`: popping the only item is `list_clear`.
pub unsafe fn ll_list_obj_resize_le(obj: PyObjectRef, newsize: usize, empty_clears: bool) {
    let list = &*(obj as *const W_ListObject);
    let allocated = ll_list_obj_capacity(list);
    let cond = ((newsize < (allocated >> 1)) & (allocated > LIST_SMALL_ALLOCATED))
        | (empty_clears & (newsize == 0) & (allocated != 0));
    // `l` is a livevar across `_ll_list_resize_hint_really`, which may malloc.
    let roots = crate::gc_roots::push_roots();
    let _ = roots.pin_root(obj);
    if majit_rlib::jit::isconstant(&allocated) && majit_rlib::jit::isconstant(&newsize) {
        if cond {
            ll_list_obj_resize_hint_really(obj, newsize as i64, true);
        }
    } else {
        // No branch on `cond` after `jit.conditional_call`: rlist.py
        // `_ll_list_resize_le` has none, and one here records a
        // `guard_false(cond)` that fails on every shrink.
        majit_rlib::jit::conditional_call3(
            cond,
            ll_list_obj_resize_hint_really,
            obj,
            newsize as i64,
            true,
        );
    }
    let list = &mut *(roots.get(roots.base()) as *mut W_ListObject);
    ll_list_obj_set_len(list, newsize);
}

/// Get the item at the given index from a list.
///
/// Supports negative indexing. Returns None if out of bounds.
///
/// Opaque to the tracer: the stripe acquire and its release both finish
/// inside this one residual call. A walked body records the acquire, then the
/// strategy and bounds guards of [`w_list_getitem_inner`], then the release;
/// a guard failing between the two resumes at the opcode boundary, which runs
/// the whole subscript again and leaves the traced acquire unreleased.
/// `getitem_list` calls the inner while `gil_ready` is still 0, and the
/// BINARY_OP walker descends `getitem_list` (`getitem_list_jitcode`) so
/// a guard inside this body still resumes through getitem_list's match.
/// The locked iterator arm (`list_iter_getitem_locked`) is a separate
/// opaque residual for the same lock-vs-trace-guard reason.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_list_getitem(obj: PyObjectRef, index: i64) -> Option<PyObjectRef> {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    // `AbstractUnwrappedStrategy.getitem`: a wrap allocation failure stays
    // pending on `None`; callers that map `None` to `IndexError` must fetch
    // that pending value first.
    w_list_getitem_inner(obj, index)
}

/// `rlist.py` `ll_getitem` / `ll_setitem` with `func is dum_checkidx`: one
/// unsigned comparison for the common case `0 <= index < length`. A miss adds
/// the length and compares again; the second miss leaves the caller with
/// `$miss`, where upstream raises IndexError.
macro_rules! ll_checked_index {
    ($index:expr, $length:expr, $miss:expr) => {{
        let length = $length as u64;
        let mut index = $index as u64;
        if index >= length {
            index = index.wrapping_add(length);
            if index >= length {
                return $miss;
            }
        }
        index as usize
    }};
}

/// `AbstractUnwrappedStrategy.getitem`: after `wrap`, a collector failure
/// stays pending on `None`. A `ll_checked_index!` miss is the bounds
/// `None`.
#[inline(always)]
fn list_boxed_getitem(wrapped: PyObjectRef) -> Option<PyObjectRef> {
    if crate::gc_hook::gc_alloc_failed_pending() && wrapped.is_null() {
        None
    } else {
        Some(wrapped)
    }
}

/// [`w_list_getitem`]'s body, run with the list's guard already held.
///
/// `#[inline(never)]` keeps a unique Charon leaf so
/// `array_descr_identity` can name `w_list_getitem_inner` the way
/// `list_setitem_jitcode()` resolves `w_list_setitem_inner`.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`, and the caller must hold
/// `w_list_lock(obj)`.
#[inline(never)]
pub unsafe fn w_list_getitem_inner(obj: PyObjectRef, index: i64) -> Option<PyObjectRef> {
    let list = &*(obj as *const W_ListObject);
    match list.strategy {
        // listobject.py EmptyListStrategy.getitem raises IndexError.
        ListStrategy::Empty | ListStrategy::Size => None,
        ListStrategy::SimpleRange | ListStrategy::Range => {
            let idx = ll_checked_index!(index, range_list_length(list), None);
            list_boxed_getitem(w_int_new(range_list_item_unchecked(list, idx)))
        }
        ListStrategy::Object => {
            let idx = ll_checked_index!(index, list.length_relaxed(), None);
            Some(ll_list_obj_getitem_fast(list, idx))
        }
        ListStrategy::CPy => {
            let idx = ll_checked_index!(index, cpy_list_length(list), None);
            list_boxed_getitem(cpy_list_getitem(obj, idx))
        }
        ListStrategy::Integer => {
            let idx = ll_checked_index!(index, ll_list_int_length(list), None);
            list_boxed_getitem(w_int_new(ll_list_int_getitem_fast(list, idx)))
        }
        ListStrategy::IntOrFloat => {
            let idx = ll_checked_index!(index, ll_list_int_length(list), None);
            let value = ll_list_int_getitem_fast(list, idx);
            let wrapped = if int_or_float_is_int(value) {
                w_int_new(int_or_float_decode_int(value))
            } else {
                w_float_new(f64::from_bits(value as u64))
            };
            list_boxed_getitem(wrapped)
        }
        ListStrategy::Float => {
            let idx = ll_checked_index!(index, ll_list_float_length(list), None);
            list_boxed_getitem(w_float_new(ll_list_float_getitem_fast(list, idx)))
        }
        ListStrategy::Bytes => {
            let idx = ll_checked_index!(index, ll_list_bytes_length(list), None);
            list_boxed_getitem(w_bytes_from_block(ll_list_bytes_getitem_fast(list, idx)))
        }
        ListStrategy::Ascii => {
            let idx = ll_checked_index!(index, ll_list_ascii_length(list), None);
            list_boxed_getitem(w_str_from_storage(
                ll_list_ascii_getitem_fast(list, idx) as *mut _
            ))
        }
    }
}

/// The loop of `AbstractUnwrappedStrategy.getitems_copy` over one strategy's
/// storage: `prevvalue` / `w_item` carry the last wrapped item, and an equal
/// neighbour reuses the wrapper unless `$we_are_jitted`.
///
/// The storage is embedded in the list, so an item is read through `$obj`.
/// `$root` is `prevvalue` for a storage of GC pointers.
macro_rules! getitems_unroll_loop {
    (
        $obj:ident, $items:ident, $length:ident, $we_are_jitted:ident,
        roots($($root:ident)?), $prevvalue:ident,
        getitem($l:ident, $index:ident) $getitem:expr,
        quick_cmp($item:ident) $quick_cmp:expr,
        wrap $wrap:expr
    ) => {{
        let mut $prevvalue = {
            let $l = &*($obj as *const W_ListObject);
            let $index = 0usize;
            $getitem
        };
        let mut w_item = crate::with_roots!($obj, $items $(, $root)? => $wrap);
        if w_item.is_null() {
            return std::ptr::null_mut();
        }
        items_block_set_ref($items as *mut ItemsBlock, 0, w_item);
        let mut $index = 1usize;
        while $index < $length {
            let $item = {
                let $l = &*($obj as *const W_ListObject);
                $getitem
            };
            if $we_are_jitted || !$quick_cmp {
                $prevvalue = $item;
                w_item = crate::with_roots!($obj, $items $(, $root)? => $wrap);
                if w_item.is_null() {
                    return std::ptr::null_mut();
                }
            }
            items_block_set_ref($items as *mut ItemsBlock, $index, w_item);
            $index += 1;
        }
    }};
}

/// `W_ListObject.getitems_unroll`: "Returns a fixed-size list of all items
/// after wrapping them. The JIT will fully unroll this function."
///
/// `length` is the length the caller read. `we_are_jitted` is
/// `jit.we_are_jitted()`: a trace wraps every item, the interpreter reuses the
/// wrapper of an equal neighbour. While `gil_ready` is 0 no other thread
/// exists and the items are read without the list lock.
///
/// Null is a refused allocation, left pending, or a list another thread
/// shortened after `length` was read.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject` of `length` items.
#[majit_macros::unroll_safe]
pub unsafe fn w_list_getitems_unroll(
    mut obj: PyObjectRef,
    length: usize,
    we_are_jitted: bool,
) -> *mut ItemsBlock {
    let mut items = crate::with_roots!(obj => ll_new_items_array(length as i64) as PyObjectRef);
    if items.is_null() {
        return std::ptr::null_mut();
    }
    if length == 0 {
        return items as *mut ItemsBlock;
    }
    if crate::gil_ready::gil_ready_word() != 0 {
        let mut index = 0usize;
        while index < length {
            let w_item = match crate::with_roots!(obj, items => w_list_getitem(obj, index as i64)) {
                Some(w_item) => w_item,
                None => return std::ptr::null_mut(),
            };
            items_block_set_ref(items as *mut ItemsBlock, index, w_item);
            index += 1;
        }
        return items as *mut ItemsBlock;
    }
    match (*(obj as *const W_ListObject)).strategy {
        ListStrategy::Empty | ListStrategy::Size => return std::ptr::null_mut(),
        // `BaseRangeListStrategy._getitems_range`.
        ListStrategy::SimpleRange | ListStrategy::Range => {
            let (start, step) = range_list_start_step(&*(obj as *const W_ListObject));
            let mut i = start;
            let mut n = 0usize;
            while n < length {
                let w_item = crate::with_roots!(items => w_int_new(i));
                if w_item.is_null() {
                    return std::ptr::null_mut();
                }
                items_block_set_ref(items as *mut ItemsBlock, n, w_item);
                // `i` is not read after the last item; `i += step` may wrap there.
                i = i.wrapping_add(step);
                n += 1;
            }
        }
        // `ObjectListStrategy.getitems_unroll`: `storage[:]`.
        ListStrategy::Object => {
            let list = &*(obj as *const W_ListObject);
            let mut index = 0usize;
            while index < length {
                items_block_set_ref(
                    items as *mut ItemsBlock,
                    index,
                    ll_list_obj_getitem_fast(list, index),
                );
                index += 1;
            }
        }
        // `CPyListStrategy.getitems_unroll`.
        ListStrategy::CPy => {
            let mut index = 0usize;
            while index < length {
                let w_item = crate::with_roots!(obj, items => cpy_list_getitem(obj, index));
                if w_item.is_null() && crate::gc_hook::gc_alloc_failed_pending() {
                    return std::ptr::null_mut();
                }
                items_block_set_ref(items as *mut ItemsBlock, index, w_item);
                index += 1;
            }
        }
        ListStrategy::Integer => getitems_unroll_loop!(
            obj, items, length, we_are_jitted, roots(), prevvalue,
            getitem(l, index) ll_list_int_getitem_fast(l, index),
            quick_cmp(item) (item == prevvalue),
            wrap w_int_new(prevvalue)
        ),
        ListStrategy::IntOrFloat => getitems_unroll_loop!(
            obj, items, length, we_are_jitted, roots(), prevvalue,
            getitem(l, index) ll_list_int_getitem_fast(l, index),
            quick_cmp(item) (item == prevvalue),
            wrap if int_or_float_is_int(prevvalue) {
                w_int_new(int_or_float_decode_int(prevvalue))
            } else {
                w_float_new(f64::from_bits(prevvalue as u64))
            }
        ),
        ListStrategy::Float => getitems_unroll_loop!(
            obj, items, length, we_are_jitted, roots(), prevvalue,
            getitem(l, index) ll_list_float_getitem_fast(l, index),
            quick_cmp(item) (item.to_bits() == prevvalue.to_bits()),
            wrap w_float_new(prevvalue)
        ),
        ListStrategy::Bytes => getitems_unroll_loop!(
            obj, items, length, we_are_jitted, roots(prevvalue), prevvalue,
            getitem(l, index) ll_list_bytes_getitem_fast(l, index) as PyObjectRef,
            quick_cmp(item) std::ptr::eq(item, prevvalue),
            wrap w_bytes_from_block(prevvalue as *const _)
        ),
        ListStrategy::Ascii => getitems_unroll_loop!(
            obj, items, length, we_are_jitted, roots(prevvalue), prevvalue,
            getitem(l, index) ll_list_ascii_getitem_fast(l, index) as PyObjectRef,
            quick_cmp(item) std::ptr::eq(item, prevvalue),
            wrap w_str_from_storage(prevvalue as *mut _)
        ),
    }
    items as *mut ItemsBlock
}

/// `W_ListObject._unrolling_heuristic` for
/// `AbstractUnwrappedStrategy.getitems_fixedsize`.
fn w_list_getitems_fixedsize_unwrapped_iff(obj: PyObjectRef, _we_are_jitted: bool) -> bool {
    unsafe {
        let list = &*(obj as *const W_ListObject);
        match list.strategy {
            ListStrategy::Integer | ListStrategy::IntOrFloat => {
                let storage = list.int_items.as_slice();
                majit_rlib::jit::loop_unrolling_heuristic(storage, storage.len(), UNROLL_CUTOFF)
            }
            ListStrategy::Float => {
                let storage = list.float_items.as_slice();
                majit_rlib::jit::loop_unrolling_heuristic(storage, storage.len(), UNROLL_CUTOFF)
            }
            ListStrategy::Bytes => {
                let storage = list.bytes_items.as_slice();
                majit_rlib::jit::loop_unrolling_heuristic(storage, storage.len(), UNROLL_CUTOFF)
            }
            ListStrategy::Ascii => {
                let storage = list.ascii_items.as_slice();
                majit_rlib::jit::loop_unrolling_heuristic(storage, storage.len(), UNROLL_CUTOFF)
            }
            _ => {
                let size = w_list_len(obj);
                size == 0 || (majit_rlib::jit::isconstant(&size) && size <= UNROLL_CUTOFF)
            }
        }
    }
}

/// `AbstractUnwrappedStrategy.getitems_fixedsize`:
/// `@jit.look_inside_iff(lambda self, w_list: w_list._unrolling_heuristic())`,
/// body `return self.getitems_unroll(w_list)`.
#[majit_macros::look_inside_iff(w_list_getitems_fixedsize_unwrapped_iff)]
unsafe fn w_list_getitems_fixedsize_unwrapped(
    obj: PyObjectRef,
    we_are_jitted: bool,
) -> *mut ItemsBlock {
    let length = w_list_len(obj);
    w_list_getitems_unroll(obj, length, we_are_jitted)
}

/// `BaseRangeListStrategy.getitems_fixedsize` (`@jit.dont_look_inside`).
#[majit_macros::dont_look_inside]
unsafe fn w_list_getitems_fixedsize_range(
    obj: PyObjectRef,
    we_are_jitted: bool,
) -> *mut ItemsBlock {
    let length = w_list_len(obj);
    w_list_getitems_unroll(obj, length, we_are_jitted)
}

/// Another thread changed the length after it was read, so the length is
/// read again.
#[majit_macros::dont_look_inside]
unsafe fn w_list_getitems_fixedsize_retry(
    mut obj: PyObjectRef,
    we_are_jitted: bool,
) -> *mut ItemsBlock {
    loop {
        let length = w_list_len(obj);
        let items = crate::with_roots!(obj => w_list_getitems_unroll(obj, length, we_are_jitted));
        if !items.is_null() || crate::gc_hook::gc_alloc_failed_pending() {
            return items;
        }
    }
}

/// `W_ListObject.getitems_fixedsize`: a fixed-size list of wrapped items.
///
/// `ObjectListStrategy.getitems_fixedsize` is `storage[:]`.
/// `EmptyListStrategy.getitems_fixedsize` is `[]`.
/// `BaseRangeListStrategy.getitems_fixedsize` is `@jit.dont_look_inside`.
/// `AbstractUnwrappedStrategy.getitems_fixedsize` returns `getitems_unroll`.
///
/// Null with `gc_alloc_failed_pending` is a refused allocation. Null without
/// that pending flag is a list another thread shortened after the length was
/// read; this function retries.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_getitems_fixedsize(
    mut obj: PyObjectRef,
    we_are_jitted: bool,
) -> *mut ItemsBlock {
    let items = match (*(obj as *const W_ListObject)).strategy {
        ListStrategy::Object => {
            // While `gil_ready` is 0 no other thread exists (`w_list_getitems_unroll`).
            if crate::gil_ready::gil_ready_word() == 0 {
                let length = w_list_len(obj);
                let dest =
                    crate::with_roots!(obj => ll_new_items_array(length as i64) as PyObjectRef);
                if dest.is_null() {
                    dest as *mut ItemsBlock
                } else {
                    let source = (*(obj as *const W_ListObject)).items;
                    ll_arraycopy_items_block(source, dest as *mut ItemsBlock, 0, 0, length as i64);
                    dest as *mut ItemsBlock
                }
            } else {
                crate::with_roots!(obj => {
                    w_list_getitems_fixedsize_unwrapped(obj, we_are_jitted)
                })
            }
        }
        ListStrategy::Empty | ListStrategy::Size => ll_new_items_array(0),
        ListStrategy::SimpleRange | ListStrategy::Range => crate::with_roots!(obj => {
            w_list_getitems_fixedsize_range(obj, we_are_jitted)
        }),
        _ => crate::with_roots!(obj => {
            w_list_getitems_fixedsize_unwrapped(obj, we_are_jitted)
        }),
    };
    if items.is_null() && !crate::gc_hook::gc_alloc_failed_pending() {
        return w_list_getitems_fixedsize_retry(obj, we_are_jitted);
    }
    items
}

/// `rlist.py` `ll_getitem`'s unsigned miss, without the negative wrap.
/// A negative cursor fails the same test: `r_uint(index) >= r_uint(length)`.
#[inline(always)]
fn list_iter_index_misses(index: i64, length: usize) -> bool {
    (index as u64) >= (length as u64)
}

/// Item for `W_FastListIterObject.descr_next`.
///
/// `ll_getitem` wraps a negative index (`ll_checked_index!`). This cursor does
/// not: a negative value is the iterator's exhausted sentinel, so null means
/// `list_iter_index_misses`. Empty and Size answer null the way
/// `EmptyListStrategy.getitem` does. An in-bounds Object slot that is null is
/// the same miss.
///
/// # Safety
/// `obj` must point at a list. `index` is the iterator cursor, not a wrapped
/// Python subscript.
#[inline(always)]
pub unsafe fn w_list_iter_item(obj: PyObjectRef, index: i64) -> PyObjectRef {
    let list = &*(obj as *const W_ListObject);
    match list.strategy {
        ListStrategy::Empty | ListStrategy::Size => PY_NULL,
        ListStrategy::SimpleRange | ListStrategy::Range => {
            if list_iter_index_misses(index, range_list_length(list)) {
                return PY_NULL;
            }
            w_int_new(range_list_item_unchecked(list, index as usize))
        }
        ListStrategy::Object => {
            if list_iter_index_misses(index, list.length_relaxed()) {
                return PY_NULL;
            }
            ll_list_obj_getitem_fast(list, index as usize)
        }
        ListStrategy::CPy => {
            if list_iter_index_misses(index, cpy_list_length(list)) {
                return PY_NULL;
            }
            cpy_list_getitem(obj, index as usize)
        }
        ListStrategy::Integer => {
            if list_iter_index_misses(index, ll_list_int_length(list)) {
                return PY_NULL;
            }
            w_int_new(ll_list_int_getitem_fast(list, index as usize))
        }
        ListStrategy::IntOrFloat => {
            if list_iter_index_misses(index, ll_list_int_length(list)) {
                return PY_NULL;
            }
            let value = ll_list_int_getitem_fast(list, index as usize);
            if int_or_float_is_int(value) {
                w_int_new(int_or_float_decode_int(value))
            } else {
                w_float_new(f64::from_bits(value as u64))
            }
        }
        ListStrategy::Float => {
            if list_iter_index_misses(index, ll_list_float_length(list)) {
                return PY_NULL;
            }
            w_float_new(ll_list_float_getitem_fast(list, index as usize))
        }
        ListStrategy::Bytes => {
            if list_iter_index_misses(index, ll_list_bytes_length(list)) {
                return PY_NULL;
            }
            w_bytes_from_block(ll_list_bytes_getitem_fast(list, index as usize))
        }
        ListStrategy::Ascii => {
            if list_iter_index_misses(index, ll_list_ascii_length(list)) {
                return PY_NULL;
            }
            w_str_from_storage(ll_list_ascii_getitem_fast(list, index as usize) as *mut _)
        }
    }
}

/// `ll_listslice_startstop`: `newlength = stop - start`, one `ll_newlist`,
/// then `ll_arraycopy`. `descr_getslice` normalises the bounds in the caller
/// — a user `__index__` must not run inside this leaf.
///
/// Clamps the bounds, returns `make_empty_list` for a zero-length result,
/// and otherwise [`w_list_getslice_inner`] with `step == 1`.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`. `start` and `stop` are
/// already normalised machine bounds (a `stop` past the length is clamped).
///
/// Opaque: acquire, copy, and release finish inside this call, matching
/// `list_iter_getitem_locked`. The BINARY_SLICE descent walks
/// [`ll_listslice_inner`] while `gil_ready` is still unpublished and
/// residualizes this wrapper once threads exist.
#[majit_macros::dont_look_inside]
pub unsafe fn ll_listslice(obj: PyObjectRef, start: usize, stop: usize) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    ll_listslice_inner(obj, start, stop)
}

/// [`ll_listslice`]'s body, run with the list's guard already held, or
/// with `gil_ready` still unpublished (`list_iter_descr_next`).
///
/// Clamps `stop` as `rlist.py ll_listslice_startstop`, returns
/// `make_empty_list` for a zero-length result, and otherwise
/// [`w_list_getslice_inner`] with `step == 1`.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`. The caller holds
/// `w_list_lock(obj)`, or no other thread can run (`gil_ready` is 0).
/// `start` and `stop` are already normalised machine bounds (a `stop`
/// past the length is clamped).
pub unsafe fn ll_listslice_inner(obj: PyObjectRef, start: usize, stop: usize) -> PyObjectRef {
    // Own RootScope so a BINARY_SLICE caller can erase its bracket:
    // this body is depth-neutral even though strategy helpers are in
    // the sensitive set. One return so the Drop is a regular close.
    let _roots = crate::gc_roots::push_roots();
    let obj = crate::gc_roots::pin_root(obj);
    let length = w_list_len(obj);
    let start = start.min(length);
    let stop = if stop > length { length } else { stop };
    let newlength = stop.saturating_sub(start);
    if newlength == 0 {
        w_list_make_empty()
    } else {
        w_list_getslice_inner(
            obj,
            start as i64,
            (start + newlength) as i64,
            1,
            newlength as i64,
        )
    }
}

/// `rlist.py ll_newlist` for IntegerListStrategy storage (`GcArray(Signed)`).
///
/// `@jit.oopspec("newlist(length)")`: `do_fixed_newlist` rewrites a Signed
/// ARRAY to `new_array` (items stay uninitialized). The slice caller writes
/// every slot through `ll_arraycopy`. Zeroed allocation is
/// [`int_ll_newlist_clear`] (`newlist_clear`); both oopspecs take ARRAY from
/// the result type (`do_fixed_newlist`). This block is
/// `gc_int_array_gc_type_id`.
///
/// The interpreter body is nursery `malloc_fast`
/// (`Digits::new` / `alloc_typed_items_block_nursery`). No root bracket:
/// `gct_fv_gc_malloc.push_roots` belongs on the malloc rewrite, and
/// `push_roots` is `dont_look_inside` with no jitcode, which aborts the
/// BINARY_SLICE subwalk. Live vars stay in the caller's scope
/// (`binary_slice_values` / `ll_listslice`) or the JIT gcmap.
#[inline(never)]
#[majit_macros::oopspec("newlist(length)")]
unsafe fn int_ll_newlist(length: i64) -> *mut TypedItemsBlock {
    let length = length as usize;
    if length == 0 {
        // rlist.py `_ll_prebuilt_empty_array`: `ll_newlist(0)` mallocs a
        // length-0 items array, never a null. A null dest made the slice
        // helper's `dest.is_null()` a GuardNonNull after `ll_arraycopy`,
        // and numbering that guard after the applied residual aborted
        // BINARY_SLICE (`ll_listslice_startstop` has no such test).
        return crate::object_array::ll_prebuilt_empty_int_items_block();
    }
    typed_ll_newlist(length, gc_int_array_gc_type_id())
}

/// The body shared by [`int_ll_newlist`] and [`float_ll_newlist`].
///
/// With no collector installed, `try_alloc_typed_items_block_nursery` hands back
/// a header-less `std::alloc` block, while every free of a typed block here
/// (`dealloc_typed_items_block`) expects the header-prefixed block
/// `alloc_typed_items_block` makes; such a block would reach `dealloc` at the
/// wrong address. So the no-collector case takes the latter.
#[inline]
unsafe fn typed_ll_newlist(count: usize, tid: u32) -> *mut TypedItemsBlock {
    if majit_gc::gc_allocator_installed() {
        crate::object_array::typed_items_block_or_raise(try_alloc_typed_items_block_nursery(
            count, tid,
        ))
    } else {
        alloc_typed_items_block(count, tid)
    }
}

/// [`int_ll_newlist`] for FloatListStrategy storage (`GcArray(Float)`).
/// The result type is `GcArray(Float)` so `do_fixed_newlist` picks the float array descr.
#[inline(never)]
#[majit_macros::oopspec("newlist(length)")]
unsafe fn float_ll_newlist(length: i64) -> *mut FloatItemsBlock {
    let length = length as usize;
    if length == 0 {
        return crate::object_array::ll_prebuilt_empty_float_items_block() as *mut FloatItemsBlock;
    }
    typed_ll_newlist(length, gc_float_array_gc_type_id()) as *mut FloatItemsBlock
}

/// `rlist.py _ll_alloc_and_clear` for Integer storage.
/// `@jit.oopspec("newlist_clear(count)")`: `do_fixed_newlist_clear` emits
/// `new_array_clear` of the Signed ARRAY recovered from the result type.
#[inline(never)]
#[majit_macros::oopspec("newlist_clear(count)")]
unsafe fn int_ll_newlist_clear(count: i64) -> *mut TypedItemsBlock {
    let dest = int_ll_newlist(count);
    if count > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return dest;
    }
    if count > 0 && !dest.is_null() {
        typed_items_block_clear(dest);
    }
    dest
}

/// [`int_ll_newlist_clear`] for Float storage (`GcArray(Float)`).
#[inline(never)]
#[majit_macros::oopspec("newlist_clear(count)")]
unsafe fn float_ll_newlist_clear(count: i64) -> *mut FloatItemsBlock {
    let dest = float_ll_newlist(count);
    if count > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return dest;
    }
    if count > 0 && !dest.is_null() {
        typed_items_block_clear(dest as *mut TypedItemsBlock);
    }
    dest
}

/// `W_ListObject.from_storage_and_strategy` for IntegerListStrategy: the
/// header adopts an already-allocated Signed items block, the way
/// `wraptuple` adopts `tuple_ll_newlist`'s array. Typed strategies keep
/// `length == 0` and a null object `items` block.
///
/// Look-inside: `from_storage_and_strategy` is `instantiate` plus field
/// stores (`listobject.py`), which records `new_with_vtable` +
/// `setfield_gc`. `malloc_typed_managed` is the boxing primitive
/// `w_str_from_storage_and_length` / specialised-tuple constructors
/// expose so `fuse_boxing_alloc` emits that cluster. Nested typed
/// storage is not a by-value `IntArray` store: rustc would write that
/// with the inner struct's offsets on the list, overlaying `ob_header`.
/// `list.int_set_items` / `list.int_set_len` keep the oopspec call so
/// jtransform emits `setfield_gc` of `int_items.block` / `int_items.len`.
/// `NewWithVtable` zero-fills the unused typed arrays. It does not
/// collect, so the nursery items block the caller allocated stays the
/// address passed in. A list born old by the allocator's fallback leaves
/// `malloc_typed_managed` already on `old_objects_pointing_to_young`
/// (`remember_young_pointer` clears `GCFLAG_TRACK_YOUNG_PTRS` once per
/// object, not per store), and neither store below can collect, so the
/// next minor traces `int_items.block` from that entry.
#[inline(never)]
unsafe fn w_list_adopt_int_items(
    block: *mut TypedItemsBlock,
    n: usize,
    strategy: ListStrategy,
) -> PyObjectRef {
    // `from_storage_and_strategy` is not reached when `ll_newlist` failed.
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && block.is_null() {
        return crate::PY_NULL;
    }
    let list = crate::lltype::malloc_typed_managed(W_ListObject {
        ob_header: PyObject {
            ob_type: &LIST_TYPE as *const PyType,
            w_class: get_instantiate(&LIST_TYPE),
        },
        length: AtomicUsize::new(0),
        items: std::ptr::null_mut(),
        strategy,
        int_items: IntArray::empty(),
        float_items: FloatArray::empty(),
        bytes_items: BytesArray::empty(),
        ascii_items: UnicodeArray::empty(),
    });
    // `CHECK_MEMORY_ERROR` after `malloc_fixedsize`: a Failed header is
    // PY_NULL with MemoryError already stored (`allocated_or_raise`).
    if list.is_null() {
        return std::ptr::null_mut();
    }
    ll_list_int_set_items(&mut *list, block);
    ll_list_int_set_len(&mut *list, n);
    list as PyObjectRef
}

/// [`w_list_adopt_int_items`] for FloatListStrategy.
#[inline(never)]
unsafe fn w_list_adopt_float_items(block: *mut FloatItemsBlock, n: usize) -> PyObjectRef {
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && block.is_null() {
        return crate::PY_NULL;
    }
    let list = crate::lltype::malloc_typed_managed(W_ListObject {
        ob_header: PyObject {
            ob_type: &LIST_TYPE as *const PyType,
            w_class: get_instantiate(&LIST_TYPE),
        },
        length: AtomicUsize::new(0),
        items: std::ptr::null_mut(),
        strategy: ListStrategy::Float,
        int_items: IntArray::empty(),
        float_items: FloatArray::empty(),
        bytes_items: BytesArray::empty(),
        ascii_items: UnicodeArray::empty(),
    });
    if list.is_null() {
        return std::ptr::null_mut();
    }
    ll_list_float_set_items(&mut *list, block as *mut TypedItemsBlock);
    ll_list_float_set_len(&mut *list, n);
    list as PyObjectRef
}

/// [`w_list_adopt_int_items`] for ObjectListStrategy. Field stores match
/// [`w_list_new_one`]: the items pointer then the write barrier.
#[inline(never)]
unsafe fn w_list_adopt_object_items(block: *mut ItemsBlock, n: usize) -> PyObjectRef {
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && block.is_null() {
        return crate::PY_NULL;
    }
    let list = crate::lltype::malloc_typed_managed(W_ListObject {
        ob_header: PyObject {
            ob_type: &LIST_TYPE as *const PyType,
            w_class: get_instantiate(&LIST_TYPE),
        },
        length: AtomicUsize::new(0),
        items: std::ptr::null_mut(),
        strategy: ListStrategy::Object,
        int_items: IntArray::empty(),
        float_items: FloatArray::empty(),
        bytes_items: BytesArray::empty(),
        ascii_items: UnicodeArray::empty(),
    });
    if list.is_null() {
        return std::ptr::null_mut();
    }
    let obj = list as PyObjectRef;
    (*(obj as *mut W_ListObject)).items = block;
    ll_list_obj_set_len(&mut *list, n);
    list_write_barrier_impl(obj, true);
    obj
}

/// [`w_list_adopt_int_items`] for BytesListStrategy.
#[inline(never)]
unsafe fn w_list_adopt_bytes_items(block: *mut ItemsBlock, n: usize) -> PyObjectRef {
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && block.is_null() {
        return crate::PY_NULL;
    }
    let list = crate::lltype::malloc_typed_managed(W_ListObject {
        ob_header: PyObject {
            ob_type: &LIST_TYPE as *const PyType,
            w_class: get_instantiate(&LIST_TYPE),
        },
        length: AtomicUsize::new(0),
        items: std::ptr::null_mut(),
        strategy: ListStrategy::Bytes,
        int_items: IntArray::empty(),
        float_items: FloatArray::empty(),
        bytes_items: BytesArray::empty(),
        ascii_items: UnicodeArray::empty(),
    });
    if list.is_null() {
        return std::ptr::null_mut();
    }
    ll_list_bytes_set_items(&mut *list, block);
    ll_list_bytes_set_len(&mut *list, n);
    list as PyObjectRef
}

/// [`w_list_adopt_int_items`] for AsciiListStrategy.
#[inline(never)]
unsafe fn w_list_adopt_ascii_items(block: *mut ItemsBlock, n: usize) -> PyObjectRef {
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && block.is_null() {
        return crate::PY_NULL;
    }
    let list = crate::lltype::malloc_typed_managed(W_ListObject {
        ob_header: PyObject {
            ob_type: &LIST_TYPE as *const PyType,
            w_class: get_instantiate(&LIST_TYPE),
        },
        length: AtomicUsize::new(0),
        items: std::ptr::null_mut(),
        strategy: ListStrategy::Ascii,
        int_items: IntArray::empty(),
        float_items: FloatArray::empty(),
        bytes_items: BytesArray::empty(),
        ascii_items: UnicodeArray::empty(),
    });
    if list.is_null() {
        return std::ptr::null_mut();
    }
    ll_list_ascii_set_items(&mut *list, block);
    ll_list_ascii_set_len(&mut *list, n);
    list as PyObjectRef
}

/// `rlist.py ll_listslice_startstop` for Integer / IntOrFloat storage:
/// [`ll_copy_int`] with a source start.
///
/// No oopspec — the JIT inlines this body. Word ABI `(obj, start, n)` so a
/// declined sub-walk can residualize through `jitcode.fnaddr`.
///
/// Native path opens a RootScope so the source/dest pins pop on return.
/// `rlist.py ll_listslice_startstop` has no bracket (gctransform inserts
/// it); `shadow_stack_erase` scalar-replaces this one the same way it
/// does `binary_slice_values_inner`, so the walked jitcode is
/// `newlist` + `ll_items` + `OS_ARRAYCOPY` with no residual root calls.
#[inline(never)]
pub unsafe fn ll_listslice_int(obj: PyObjectRef, start: usize, n: usize) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let strategy = (*(obj as *const W_ListObject)).strategy;
    let dest = int_ll_newlist(n as i64);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return crate::PY_NULL;
    }
    // rlist.py `ll_listslice_startstop`: always `ll_newlist` then
    // `ll_arraycopy`, including length 0 (`rgc.ll_arraycopy` is a no-op
    // then).
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let src = ll_list_int_items(&*(obj as *const W_ListObject));
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot);
    crate::object_array::ll_arraycopy_int_items_block(
        src,
        dest_now as *mut TypedItemsBlock,
        start as i64,
        0,
        n as i64,
    );
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock;
    w_list_adopt_int_items(dest_now, n, strategy)
}

fn list_ref_items_block(list: &W_ListObject, strategy: ListStrategy) -> *mut ItemsBlock {
    match strategy {
        ListStrategy::Bytes => ll_list_bytes_items(list),
        ListStrategy::Ascii => ll_list_ascii_items(list),
        _ => list.items,
    }
}

unsafe fn adopt_ref_items(dest: *mut ItemsBlock, n: usize, strategy: ListStrategy) -> PyObjectRef {
    match strategy {
        ListStrategy::Bytes => w_list_adopt_bytes_items(dest, n),
        ListStrategy::Ascii => w_list_adopt_ascii_items(dest, n),
        _ => w_list_adopt_object_items(dest, n),
    }
}

/// `rlist.py ll_copy` for Integer / IntOrFloat storage.
///
/// # Safety
/// `obj` is a live list whose strategy stores a Signed items block.
#[inline(never)]
pub unsafe fn ll_copy_int(obj: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let strategy = (*(obj as *const W_ListObject)).strategy;
    let n = w_list_len(obj);
    let dest = int_ll_newlist(n as i64);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return crate::PY_NULL;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let src = ll_list_int_items(&*(obj as *const W_ListObject));
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot);
    crate::object_array::ll_arraycopy_int_items_block(
        src,
        dest_now as *mut TypedItemsBlock,
        0,
        0,
        n as i64,
    );
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock;
    w_list_adopt_int_items(dest_now, n, strategy)
}

/// `rlist.py ll_copy` for Float storage.
///
/// # Safety
/// `obj` is a live Float-strategy list.
#[inline(never)]
pub unsafe fn ll_copy_float(obj: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _obj = crate::gc_roots::pin_root(obj);
    let n = w_list_len(obj);
    let dest = float_ll_newlist(n as i64);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return crate::PY_NULL;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let src = ll_list_float_items(&*(obj as *const W_ListObject)) as *mut FloatItemsBlock;
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot);
    crate::object_array::ll_arraycopy_float_items_block(
        src,
        dest_now as *mut FloatItemsBlock,
        0,
        0,
        n as i64,
    );
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut FloatItemsBlock;
    w_list_adopt_float_items(dest_now, n)
}

/// `rlist.py ll_copy` for Object / Bytes / Ascii `ItemsBlock` storage.
///
/// # Safety
/// `obj` is a live list whose strategy stores an `ItemsBlock`.
#[inline(never)]
pub unsafe fn ll_copy_items(obj: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let strategy = (*(obj as *const W_ListObject)).strategy;
    let n = w_list_len(obj);
    let dest = ll_new_items_array(n as i64);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return crate::PY_NULL;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let src = list_ref_items_block(&*(obj as *const W_ListObject), strategy);
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot);
    crate::object_array::ll_arraycopy_items_block(src, dest_now as *mut ItemsBlock, 0, 0, n as i64);
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock;
    adopt_ref_items(dest_now, n, strategy)
}

/// `rlist.py ll_listslice_startstop` for Float storage: [`ll_copy_float`]
/// with a source start.
///
/// # Safety
/// `obj` is a live Float-strategy list.
#[inline(never)]
pub unsafe fn ll_listslice_float(obj: PyObjectRef, start: usize, n: usize) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _obj = crate::gc_roots::pin_root(obj);
    let dest = float_ll_newlist(n as i64);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return crate::PY_NULL;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let src = ll_list_float_items(&*(obj as *const W_ListObject)) as *mut FloatItemsBlock;
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot);
    crate::object_array::ll_arraycopy_float_items_block(
        src,
        dest_now as *mut FloatItemsBlock,
        start as i64,
        0,
        n as i64,
    );
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut FloatItemsBlock;
    w_list_adopt_float_items(dest_now, n)
}

/// `rlist.py ll_listslice_startstop` for Object / Bytes / Ascii storage:
/// [`ll_copy_items`] with a source start.
///
/// # Safety
/// `obj` is a live list whose strategy stores an `ItemsBlock`.
#[inline(never)]
pub unsafe fn ll_listslice_items(obj: PyObjectRef, start: usize, n: usize) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let strategy = (*(obj as *const W_ListObject)).strategy;
    let dest = ll_new_items_array(n as i64);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if n > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return crate::PY_NULL;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let src = list_ref_items_block(&*(obj as *const W_ListObject), strategy);
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot);
    crate::object_array::ll_arraycopy_items_block(
        src,
        dest_now as *mut ItemsBlock,
        start as i64,
        0,
        n as i64,
    );
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock;
    adopt_ref_items(dest_now, n, strategy)
}

/// `AbstractUnwrappedStrategy._fill_in_with_sliced_items` for Integer /
/// IntOrFloat storage. The loop is not traced, and it does not allocate.
///
/// The index past the last item is not formed: `step` can be any Signed.
///
/// # Safety
/// `dest` has `length` slots, and `start + i * step` is an index of `src` for
/// every `i` below `length`.
#[majit_macros::dont_look_inside]
#[inline(never)]
pub unsafe fn fill_in_with_sliced_int_items(
    dest: *mut TypedItemsBlock,
    src: *mut TypedItemsBlock,
    start: i64,
    step: i64,
    length: i64,
) {
    let src_base = typed_items_block_items_base(src) as *const i64;
    let dest_base = typed_items_block_items_base(dest) as *mut i64;
    let n = length as usize;
    let mut index = start;
    let mut i = 0usize;
    while i < n {
        *dest_base.add(i) = *src_base.add(index as usize);
        if i + 1 < n {
            index += step;
        }
        i += 1;
    }
}

/// [`fill_in_with_sliced_int_items`] for Float storage.
///
/// # Safety
/// As [`fill_in_with_sliced_int_items`].
#[majit_macros::dont_look_inside]
#[inline(never)]
pub unsafe fn fill_in_with_sliced_float_items(
    dest: *mut FloatItemsBlock,
    src: *mut FloatItemsBlock,
    start: i64,
    step: i64,
    length: i64,
) {
    let src_base = typed_items_block_items_base(src as *mut TypedItemsBlock) as *const f64;
    let dest_base = typed_items_block_items_base(dest as *mut TypedItemsBlock) as *mut f64;
    let n = length as usize;
    let mut index = start;
    let mut i = 0usize;
    while i < n {
        *dest_base.add(i) = *src_base.add(index as usize);
        if i + 1 < n {
            index += step;
        }
        i += 1;
    }
}

/// [`fill_in_with_sliced_int_items`] for Object / Bytes / Ascii storage.
///
/// # Safety
/// As [`fill_in_with_sliced_int_items`].
#[majit_macros::dont_look_inside]
#[inline(never)]
pub unsafe fn fill_in_with_sliced_items(
    dest: *mut ItemsBlock,
    src: *mut ItemsBlock,
    start: i64,
    step: i64,
    length: i64,
) {
    let src_base = items_block_items_base(src);
    let n = length as usize;
    let mut index = start;
    let mut i = 0usize;
    while i < n {
        items_block_set_ref(dest, i, *src_base.add(index as usize));
        if i + 1 < n {
            index += step;
        }
        i += 1;
    }
}

/// `AbstractUnwrappedStrategy.getslice`'s stepped arm for Integer /
/// IntOrFloat storage: `[self._none_value] * length`, then
/// `_fill_in_with_sliced_items`, then `from_storage_and_strategy`. The source
/// is reread after the allocation, as `unerase` follows it.
///
/// # Safety
/// `obj` stores a Signed items block, and `start + i * step` is in range
/// for every `i` below `length`.
#[inline(never)]
pub unsafe fn getslice_step_int(
    obj: PyObjectRef,
    start: i64,
    step: i64,
    length: i64,
) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let strategy = (*(obj as *const W_ListObject)).strategy;
    let dest = ll_alloc_and_set_int(length, 0);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if length > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return crate::PY_NULL;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let src = ll_list_int_items(&*(obj as *const W_ListObject));
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock;
    fill_in_with_sliced_int_items(dest_now, src, start, step, length);
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock;
    w_list_adopt_int_items(dest_now, length as usize, strategy)
}

/// [`getslice_step_int`] for Float storage.
///
/// # Safety
/// `obj` is a live Float-strategy list, and `start + i * step` is in range
/// for every `i` below `length`.
#[inline(never)]
pub unsafe fn getslice_step_float(
    obj: PyObjectRef,
    start: i64,
    step: i64,
    length: i64,
) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _obj = crate::gc_roots::pin_root(obj);
    let dest = ll_alloc_and_set_float(length, 0.0);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if length > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return crate::PY_NULL;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let src = ll_list_float_items(&*(obj as *const W_ListObject)) as *mut FloatItemsBlock;
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut FloatItemsBlock;
    fill_in_with_sliced_float_items(dest_now, src, start, step, length);
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut FloatItemsBlock;
    w_list_adopt_float_items(dest_now, length as usize)
}

/// [`getslice_step_int`] for Object / Bytes / Ascii storage.
///
/// # Safety
/// `obj` stores an `ItemsBlock`, and `start + i * step` is in range for
/// every `i` below `length`.
#[inline(never)]
pub unsafe fn getslice_step_items(
    obj: PyObjectRef,
    start: i64,
    step: i64,
    length: i64,
) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let strategy = (*(obj as *const W_ListObject)).strategy;
    let dest = ll_alloc_and_set_items(length, crate::PY_NULL);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if length > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return crate::PY_NULL;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let src = list_ref_items_block(&*(obj as *const W_ListObject), strategy);
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock;
    fill_in_with_sliced_items(dest_now, src, start, step, length);
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock;
    adopt_ref_items(dest_now, length as usize, strategy)
}

/// `rlist.py ll_extend` for Integer / IntOrFloat storage.
///
/// # Safety
/// Both arguments are live lists whose strategy stores a Signed items block.
#[inline(never)]
pub unsafe fn ll_extend_int(list: PyObjectRef, other: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let list_slot = crate::gc_roots::shadow_stack_len();
    let list = crate::gc_roots::pin_root(list);
    let other_slot = crate::gc_roots::shadow_stack_len();
    let other = crate::gc_roots::pin_root(other);
    let len1 = w_list_len(list);
    let len2 = w_list_len(other);
    let Some(newlength) = (len1 as i64).checked_add(len2 as i64) else {
        majit_gc::raise_memory_error();
        return;
    };
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    ll_list_int_resize_ge(list, newlength as usize);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    let dest = ll_list_int_items(&*(list as *const W_ListObject));
    let src = ll_list_int_items(&*(other as *const W_ListObject));
    crate::object_array::ll_arraycopy_int_items_block(src, dest, 0, len1 as i64, len2 as i64);
}

/// `rlist.py ll_extend` with the source ARRAY given directly: root it, resize,
/// reread both, one `ll_arraycopy_int_items_block`.
///
/// # Safety
/// `list` is a live Integer / IntOrFloat list. `items` is a live Signed block
/// of at least `n` slots.
#[inline(never)]
pub unsafe fn ll_extend_int_items(list: PyObjectRef, items: *mut TypedItemsBlock, n: i64) {
    let _roots = crate::gc_roots::push_roots();
    let list_slot = crate::gc_roots::shadow_stack_len();
    let list = crate::gc_roots::pin_root(list);
    let items_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(items as PyObjectRef);
    let len1 = w_list_len(list);
    let Some(newlength) = (len1 as i64).checked_add(n) else {
        majit_gc::raise_memory_error();
        return;
    };
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    ll_list_int_resize_ge(list, newlength as usize);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let src = crate::gc_roots::shadow_stack_get(items_slot) as *mut TypedItemsBlock;
    let dest = ll_list_int_items(&*(list as *const W_ListObject));
    crate::object_array::ll_arraycopy_int_items_block(src, dest, 0, len1 as i64, n);
}

/// `rlist.py ll_extend` for Float storage.
///
/// # Safety
/// Both arguments are live Float-strategy lists.
#[inline(never)]
pub unsafe fn ll_extend_float(list: PyObjectRef, other: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let list_slot = crate::gc_roots::shadow_stack_len();
    let list = crate::gc_roots::pin_root(list);
    let other_slot = crate::gc_roots::shadow_stack_len();
    let other = crate::gc_roots::pin_root(other);
    let len1 = w_list_len(list);
    let len2 = w_list_len(other);
    let Some(newlength) = (len1 as i64).checked_add(len2 as i64) else {
        majit_gc::raise_memory_error();
        return;
    };
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    ll_list_float_resize_ge(list, newlength as usize);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    let dest = ll_list_float_items(&*(list as *const W_ListObject)) as *mut FloatItemsBlock;
    let src = ll_list_float_items(&*(other as *const W_ListObject)) as *mut FloatItemsBlock;
    crate::object_array::ll_arraycopy_float_items_block(src, dest, 0, len1 as i64, len2 as i64);
}

/// `rlist.py ll_extend` for Object / Bytes / Ascii `ItemsBlock` storage.
///
/// # Safety
/// Both arguments are live lists whose strategy stores an `ItemsBlock`.
#[inline(never)]
pub unsafe fn ll_extend_items(list: PyObjectRef, other: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let list_slot = crate::gc_roots::shadow_stack_len();
    let list = crate::gc_roots::pin_root(list);
    let other_slot = crate::gc_roots::shadow_stack_len();
    let other = crate::gc_roots::pin_root(other);
    let strategy = (*(list as *const W_ListObject)).strategy;
    let len1 = w_list_len(list);
    let len2 = w_list_len(other);
    let Some(newlength) = (len1 as i64).checked_add(len2 as i64) else {
        majit_gc::raise_memory_error();
        return;
    };
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    match strategy {
        ListStrategy::Bytes => ll_list_bytes_resize_ge(list, newlength as usize),
        ListStrategy::Ascii => ll_list_ascii_resize_ge(list, newlength as usize),
        _ => ll_list_obj_resize_ge(list, newlength as usize),
    }
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    let other = crate::gc_roots::shadow_stack_get(other_slot);
    let dest = list_ref_items_block(&*(list as *const W_ListObject), strategy);
    let src = list_ref_items_block(&*(other as *const W_ListObject), strategy);
    crate::object_array::ll_arraycopy_items_block(src, dest, 0, len1 as i64, len2 as i64);
}

fn ll_mul_loop_int_iff(
    l: PyObjectRef,
    _res: *mut TypedItemsBlock,
    _resultlen: i64,
    _length: i64,
    factor: i64,
) -> bool {
    unsafe {
        majit_rlib::jit::isvirtual(&*(l as *const W_ListObject))
            && majit_rlib::jit::isconstant(&factor)
            && factor < 10
    }
}

/// `rlist.py ll_mul_loop` for a non-GC-pointer ARRAY: copy the source once,
/// then double what is already in the result.
#[majit_macros::look_inside_iff(ll_mul_loop_int_iff)]
pub unsafe fn ll_mul_loop_int(
    l: PyObjectRef,
    res: *mut TypedItemsBlock,
    resultlen: i64,
    length: i64,
    _factor: i64,
) {
    let _roots = crate::gc_roots::push_roots();
    let l_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(l);
    let res_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(res as PyObjectRef);
    let src =
        ll_list_int_items(&*(crate::gc_roots::shadow_stack_get(l_slot) as *const W_ListObject));
    let dest = crate::gc_roots::shadow_stack_get(res_slot) as *mut TypedItemsBlock;
    crate::object_array::ll_arraycopy_int_items_block(src, dest, 0, 0, length);
    let mut j = length;
    while j < resultlen {
        let dest = crate::gc_roots::shadow_stack_get(res_slot) as *mut TypedItemsBlock;
        let remaining = resultlen - j;
        let copy_length = if remaining < j { remaining } else { j };
        crate::object_array::ll_arraycopy_int_items_block(dest, dest, 0, j, copy_length);
        j += copy_length;
    }
}

fn ll_mul_loop_float_iff(
    l: PyObjectRef,
    _res: *mut FloatItemsBlock,
    _resultlen: i64,
    _length: i64,
    factor: i64,
) -> bool {
    unsafe {
        majit_rlib::jit::isvirtual(&*(l as *const W_ListObject))
            && majit_rlib::jit::isconstant(&factor)
            && factor < 10
    }
}

#[majit_macros::look_inside_iff(ll_mul_loop_float_iff)]
pub unsafe fn ll_mul_loop_float(
    l: PyObjectRef,
    res: *mut FloatItemsBlock,
    resultlen: i64,
    length: i64,
    _factor: i64,
) {
    let _roots = crate::gc_roots::push_roots();
    let l_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(l);
    let res_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(res as PyObjectRef);
    let src =
        ll_list_float_items(&*(crate::gc_roots::shadow_stack_get(l_slot) as *const W_ListObject))
            as *mut FloatItemsBlock;
    let dest = crate::gc_roots::shadow_stack_get(res_slot) as *mut FloatItemsBlock;
    crate::object_array::ll_arraycopy_float_items_block(src, dest, 0, 0, length);
    let mut j = length;
    while j < resultlen {
        let dest = crate::gc_roots::shadow_stack_get(res_slot) as *mut FloatItemsBlock;
        let remaining = resultlen - j;
        let copy_length = if remaining < j { remaining } else { j };
        crate::object_array::ll_arraycopy_float_items_block(dest, dest, 0, j, copy_length);
        j += copy_length;
    }
}

fn ll_mul_loop_items_iff(
    l: PyObjectRef,
    _res: *mut ItemsBlock,
    _resultlen: i64,
    _length: i64,
    factor: i64,
) -> bool {
    unsafe {
        majit_rlib::jit::isvirtual(&*(l as *const W_ListObject))
            && majit_rlib::jit::isconstant(&factor)
            && factor < 10
    }
}

/// `rlist.py ll_mul_loop` `_contains_gcptr` arm: copy the source each time.
#[majit_macros::look_inside_iff(ll_mul_loop_items_iff)]
pub unsafe fn ll_mul_loop_items(
    l: PyObjectRef,
    res: *mut ItemsBlock,
    resultlen: i64,
    length: i64,
    _factor: i64,
) {
    let _roots = crate::gc_roots::push_roots();
    let l_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(l);
    let res_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(res as PyObjectRef);
    let strategy = (*(crate::gc_roots::shadow_stack_get(l_slot) as *const W_ListObject)).strategy;
    let mut j = 0i64;
    while j < resultlen {
        let src = list_ref_items_block(
            &*(crate::gc_roots::shadow_stack_get(l_slot) as *const W_ListObject),
            strategy,
        );
        let dest = crate::gc_roots::shadow_stack_get(res_slot) as *mut ItemsBlock;
        crate::object_array::ll_arraycopy_items_block(src, dest, 0, j, length);
        j += length;
    }
}

fn ll_alloc_and_set_nonnull_int_iff(count: i64, _item: i64) -> bool {
    majit_rlib::jit::isconstant(&count) && count < 137
}

/// `rlist.py _ll_alloc_and_set_nonnull` for Signed items.
#[majit_macros::look_inside_iff(ll_alloc_and_set_nonnull_int_iff)]
pub unsafe fn ll_alloc_and_set_nonnull_int(count: i64, item: i64) -> *mut TypedItemsBlock {
    let dest = int_ll_newlist(count);
    if count > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return dest;
    }
    let mut i = 0i64;
    while i < count {
        *(typed_items_block_items_base(dest) as *mut i64).add(i as usize) = item;
        i += 1;
    }
    dest
}

fn ll_alloc_and_set_nonnull_float_iff(count: i64, _item: f64) -> bool {
    majit_rlib::jit::isconstant(&count) && count < 137
}

#[majit_macros::look_inside_iff(ll_alloc_and_set_nonnull_float_iff)]
pub unsafe fn ll_alloc_and_set_nonnull_float(count: i64, item: f64) -> *mut FloatItemsBlock {
    let dest = float_ll_newlist(count);
    if count > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return dest;
    }
    let mut i = 0i64;
    while i < count {
        *(typed_items_block_items_base(dest as *mut TypedItemsBlock) as *mut f64).add(i as usize) =
            item;
        i += 1;
    }
    dest
}

fn ll_alloc_and_set_nonnull_items_iff(count: i64, _item: PyObjectRef) -> bool {
    majit_rlib::jit::isconstant(&count) && count < 137
}

#[majit_macros::look_inside_iff(ll_alloc_and_set_nonnull_items_iff)]
pub unsafe fn ll_alloc_and_set_nonnull_items(count: i64, item: PyObjectRef) -> *mut ItemsBlock {
    let _roots = crate::gc_roots::push_roots();
    let item_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(item);
    let dest = ll_new_items_array(count);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if count > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return dest;
    }
    let mut i = 0i64;
    while i < count {
        let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock;
        let item_now = crate::gc_roots::shadow_stack_get(item_slot);
        items_block_set_ref(dest_now, i as usize, item_now);
        i += 1;
    }
    crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock
}

unsafe fn ll_alloc_and_set_nojit_int(count: i64, item: i64) -> *mut TypedItemsBlock {
    let dest = int_ll_newlist(count);
    if count > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return dest;
    }
    if item == 0 {
        if count > 0 && !dest.is_null() {
            typed_items_block_clear(dest);
        }
        return dest;
    }
    if count > 0 && !dest.is_null() {
        ll_arrayfill_i8(dest as usize as i64, item);
    }
    dest
}

unsafe fn ll_alloc_and_set_nojit_float(count: i64, item: f64) -> *mut FloatItemsBlock {
    let dest = float_ll_newlist(count);
    if count > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return dest;
    }
    if item.to_bits() == 0 {
        if count > 0 && !dest.is_null() {
            typed_items_block_clear(dest as *mut TypedItemsBlock);
        }
        return dest;
    }
    if count > 0 && !dest.is_null() {
        ll_arrayfill_f(dest as usize as i64, item);
    }
    dest
}

unsafe fn ll_alloc_and_set_nojit_items(count: i64, item: PyObjectRef) -> *mut ItemsBlock {
    let _roots = crate::gc_roots::push_roots();
    let item_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(item);
    let dest = ll_new_items_array(count);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if count > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return dest;
    }
    let item = crate::gc_roots::shadow_stack_get(item_slot);
    if item.is_null() {
        return crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock;
    }
    if count > 0 {
        let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock;
        crate::gc_hook::try_gc_write_barrier(dest_now as crate::gc_hook::GCREF);
        let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock;
        let item = crate::gc_roots::shadow_stack_get(item_slot);
        let base = items_block_items_base(dest_now);
        let mut i = 0i64;
        while i < count {
            *base.add(i as usize) = item;
            i += 1;
        }
    }
    crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock
}

unsafe fn ll_alloc_and_set_jit_int(count: i64, item: i64) -> *mut TypedItemsBlock {
    if item == 0 {
        int_ll_newlist_clear(count)
    } else {
        ll_alloc_and_set_nonnull_int(count, item)
    }
}

unsafe fn ll_alloc_and_set_jit_float(count: i64, item: f64) -> *mut FloatItemsBlock {
    if item.to_bits() == 0 {
        float_ll_newlist_clear(count)
    } else {
        ll_alloc_and_set_nonnull_float(count, item)
    }
}

unsafe fn ll_alloc_and_set_jit_items(count: i64, item: PyObjectRef) -> *mut ItemsBlock {
    if item.is_null() {
        ll_new_items_array(count)
    } else {
        ll_alloc_and_set_nonnull_items(count, item)
    }
}

/// `rlist.py ll_alloc_and_set` for Signed items. `we_are_jitted()` picks
/// the jit form.
#[inline(never)]
pub unsafe fn ll_alloc_and_set_int(count: i64, item: i64) -> *mut TypedItemsBlock {
    let count = if count < 0 { 0 } else { count };
    if majit_rlib::jit::we_are_jitted() {
        ll_alloc_and_set_jit_int(count, item)
    } else {
        ll_alloc_and_set_nojit_int(count, item)
    }
}

#[inline(never)]
pub unsafe fn ll_alloc_and_set_float(count: i64, item: f64) -> *mut FloatItemsBlock {
    let count = if count < 0 { 0 } else { count };
    if majit_rlib::jit::we_are_jitted() {
        ll_alloc_and_set_jit_float(count, item)
    } else {
        ll_alloc_and_set_nojit_float(count, item)
    }
}

#[inline(never)]
pub unsafe fn ll_alloc_and_set_items(count: i64, item: PyObjectRef) -> *mut ItemsBlock {
    let count = if count < 0 { 0 } else { count };
    if majit_rlib::jit::we_are_jitted() {
        ll_alloc_and_set_jit_items(count, item)
    } else {
        ll_alloc_and_set_nojit_items(count, item)
    }
}

/// `rlist.py ll_inplace_mul` for Integer / IntOrFloat storage.
///
/// `dont_look_inside`: `jtransform.py` has no lowering for the
/// `list.inplace_mul` oopspec, so the call is residual.
///
/// # Safety
/// `list` is a live list whose strategy stores a Signed items block.
#[majit_macros::dont_look_inside]
pub unsafe fn ll_inplace_mul_int(list: PyObjectRef, factor: i64) {
    if factor == 1 {
        return;
    }
    let _roots = crate::gc_roots::push_roots();
    let list_slot = crate::gc_roots::shadow_stack_len();
    let list = crate::gc_roots::pin_root(list);
    let length = w_list_len(list) as i64;
    let factor = if factor < 0 { 0 } else { factor };
    let Some(resultlen) = length.checked_mul(factor) else {
        majit_gc::raise_memory_error();
        return;
    };
    // `res._ll_resize(resultlen)` is `_ll_list_resize`: the allocated size
    // becomes exactly `resultlen`.
    let list = crate::gc_roots::shadow_stack_get(list_slot);
    ll_list_int_resize_hint_really(list, resultlen, false);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    let list = &mut *(crate::gc_roots::shadow_stack_get(list_slot) as *mut W_ListObject);
    ll_list_int_set_len(list, resultlen as usize);
    let mut j = length;
    while j < resultlen {
        let items = ll_list_int_items(
            &*(crate::gc_roots::shadow_stack_get(list_slot) as *const W_ListObject),
        );
        crate::object_array::ll_arraycopy_int_items_block(items, items, 0, j, length);
        j += length;
    }
}

/// `rlist.py ll_mul` for Integer / IntOrFloat storage.
///
/// # Safety
/// `obj` is a live list whose strategy stores a Signed items block.
#[inline(never)]
pub unsafe fn ll_mul_int(obj: PyObjectRef, factor: i64) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let strategy = (*(obj as *const W_ListObject)).strategy;
    let length = w_list_len(obj);
    let factor = if factor < 0 { 0 } else { factor };
    if length == 1 {
        let list = &*(crate::gc_roots::shadow_stack_get(obj_slot) as *const W_ListObject);
        let item = ll_list_int_getitem_fast(list, 0);
        let dest = ll_alloc_and_set_int(factor, item);
        let dest_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
        if factor > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
            return crate::PY_NULL;
        }
        let n = factor as usize;
        let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock;
        return w_list_adopt_int_items(dest_now, n, strategy);
    }
    let Some(resultlen) = (length as i64).checked_mul(factor) else {
        majit_gc::raise_memory_error();
        return crate::PY_NULL;
    };
    let n = resultlen as usize;
    let dest = int_ll_newlist(resultlen);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if resultlen > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return crate::PY_NULL;
    }
    if resultlen != 0 {
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock;
        ll_mul_loop_int(obj, dest_now, resultlen, length as i64, factor);
    }
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut TypedItemsBlock;
    w_list_adopt_int_items(dest_now, n, strategy)
}

/// `rlist.py ll_mul` for Float storage.
///
/// # Safety
/// `obj` is a live Float-strategy list.
#[inline(never)]
pub unsafe fn ll_mul_float(obj: PyObjectRef, factor: i64) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _obj = crate::gc_roots::pin_root(obj);
    let length = w_list_len(obj);
    let factor = if factor < 0 { 0 } else { factor };
    if length == 1 {
        let list = &*(crate::gc_roots::shadow_stack_get(obj_slot) as *const W_ListObject);
        let item = ll_list_float_getitem_fast(list, 0);
        let dest = ll_alloc_and_set_float(factor, item);
        let dest_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
        if factor > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
            return crate::PY_NULL;
        }
        let n = factor as usize;
        let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut FloatItemsBlock;
        return w_list_adopt_float_items(dest_now, n);
    }
    let Some(resultlen) = (length as i64).checked_mul(factor) else {
        majit_gc::raise_memory_error();
        return crate::PY_NULL;
    };
    let n = resultlen as usize;
    let dest = float_ll_newlist(resultlen);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if resultlen > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return crate::PY_NULL;
    }
    if resultlen != 0 {
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut FloatItemsBlock;
        ll_mul_loop_float(obj, dest_now, resultlen, length as i64, factor);
    }
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut FloatItemsBlock;
    w_list_adopt_float_items(dest_now, n)
}

/// `rlist.py ll_mul` for Object / Bytes / Ascii `ItemsBlock` storage.
///
/// # Safety
/// `obj` is a live list whose strategy stores an `ItemsBlock`.
#[inline(never)]
pub unsafe fn ll_mul_items(obj: PyObjectRef, factor: i64) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let strategy = (*(obj as *const W_ListObject)).strategy;
    let length = w_list_len(obj);
    let factor = if factor < 0 { 0 } else { factor };
    if length == 1 {
        let src = list_ref_items_block(
            &*(crate::gc_roots::shadow_stack_get(obj_slot) as *const W_ListObject),
            strategy,
        );
        let item = *items_block_items_base(src);
        let item_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(item);
        let item = crate::gc_roots::shadow_stack_get(item_slot);
        let dest = ll_alloc_and_set_items(factor, item);
        let dest_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
        if factor > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
            return crate::PY_NULL;
        }
        let n = factor as usize;
        let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock;
        return adopt_ref_items(dest_now, n, strategy);
    }
    let Some(resultlen) = (length as i64).checked_mul(factor) else {
        majit_gc::raise_memory_error();
        return crate::PY_NULL;
    };
    let n = resultlen as usize;
    let dest = ll_new_items_array(resultlen);
    let dest_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dest as PyObjectRef);
    if resultlen > 0 && crate::gc_hook::gc_alloc_failed_pending() && dest.is_null() {
        return crate::PY_NULL;
    }
    if resultlen != 0 {
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock;
        ll_mul_loop_items(obj, dest_now, resultlen, length as i64, factor);
    }
    let dest_now = crate::gc_roots::shadow_stack_get(dest_slot) as *mut ItemsBlock;
    adopt_ref_items(dest_now, n, strategy)
}

/// Set the item at the given index in a list.
///
/// Supports negative indexing. Returns false if out of bounds.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_setitem(obj: PyObjectRef, index: i64, value: PyObjectRef) -> bool {
    // Same wrapper/inner split as `w_list_append`: the store fold descends
    // the lock-free body.  A `w_list_lock` pair inside that body declines
    // the sub-walk, and a `dont_look_inside` wrapper would hide the inner
    // graph from `grab_initial_jitcodes`.
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    crate::gc_roots::publish_roots(&[obj, value]);
    crate::gc_roots::normalize_roots(root_base, 2);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let value = crate::gc_roots::shadow_stack_get(root_base + 1);
    w_list_setitem_inner(obj, index, value)
}

/// [`w_list_setitem`]'s body, run with the list's guard already held.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`, and the caller must hold
/// `w_list_lock(obj)`.
pub unsafe fn w_list_setitem_inner(obj: PyObjectRef, index: i64, value: PyObjectRef) -> bool {
    let list = &mut *(obj as *mut W_ListObject);
    match list.strategy {
        // listobject.py EmptyListStrategy.setitem raises IndexError.
        ListStrategy::Empty | ListStrategy::Size => false,
        ListStrategy::SimpleRange | ListStrategy::Range => {
            let roots = crate::gc_roots::push_roots();
            let _ = roots.pin_root(value);
            let obj = switch_range_to_integer_strategy(list);
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                false
            } else {
                w_list_setitem_inner(obj, index, roots.get(roots.base()))
            }
        }
        ListStrategy::Object => {
            let idx = ll_checked_index!(index, list.length_relaxed(), false);
            // `object_push`: livevars across `prepare_list_ref_store`, then
            // `ll_setitem_fast`. Reload both words from the shadow stack.
            let roots = crate::gc_roots::push_roots();
            let base = roots.base();
            let _ = roots.pin_root(obj);
            let _ = roots.pin_root(value);
            let obj = roots.get(base);
            let _ = prepare_list_ref_store(obj, roots.get(base + 1));
            let obj = roots.get(base);
            let value = roots.get(base + 1);
            let list = &mut *(obj as *mut W_ListObject);
            ll_list_obj_setitem_fast(list, idx, value);
            true
        }
        ListStrategy::CPy => {
            let idx = ll_checked_index!(index, cpy_list_length(list), false);
            cpy_list_setitem(obj, idx, value);
            true
        }
        ListStrategy::Integer => {
            // AbstractUnwrappedStrategy.setitem (listobject.py): plain_int_w (unwrap)
            if is_plain_int1(value) {
                let idx = ll_checked_index!(index, ll_list_int_length(list), false);
                ll_list_int_setitem_fast(list, idx, plain_int_w(value));
                true
            } else {
                // `integer_to_int_or_float` allocates the new storage, so the
                // list and the item are livevars across it.
                let roots = crate::gc_roots::push_roots();
                let base = roots.base();
                let _ = roots.pin_root(obj);
                let _ = roots.pin_root(value);
                if is_float_strategy_item(value)
                    && integer_to_int_or_float(list as *mut W_ListObject as PyObjectRef)
                {
                    w_list_setitem_inner(roots.get(base), index, roots.get(base + 1))
                } else if crate::gc_hook::gc_alloc_failed_pending() {
                    false
                } else {
                    let obj = switch_to_object_strategy(list);
                    if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                        false
                    } else {
                        w_list_setitem_inner(obj, index, roots.get(base + 1))
                    }
                }
            }
        }
        ListStrategy::IntOrFloat => {
            if let Some(value) = int_or_float_encode_item(value) {
                let idx = ll_checked_index!(index, ll_list_int_length(list), false);
                ll_list_int_setitem_fast(list, idx, value);
                true
            } else {
                let roots = crate::gc_roots::push_roots();
                let _ = roots.pin_root(value);
                let obj = switch_to_object_strategy(list);
                if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                    false
                } else {
                    w_list_setitem_inner(obj, index, roots.get(roots.base()))
                }
            }
        }
        ListStrategy::Float => {
            if is_float_strategy_item(value) {
                let idx = ll_checked_index!(index, ll_list_float_length(list), false);
                ll_list_float_setitem_fast(list, idx, w_float_get_value(value));
                true
            } else {
                // `float_to_int_or_float` allocates the new storage, so the
                // list and the item are livevars across it.
                let roots = crate::gc_roots::push_roots();
                let base = roots.base();
                let _ = roots.pin_root(obj);
                let _ = roots.pin_root(value);
                if is_plain_int1(value)
                    && int_or_float_encode_int(plain_int_w(value)).is_some()
                    && float_to_int_or_float(list as *mut W_ListObject as PyObjectRef)
                {
                    w_list_setitem_inner(roots.get(base), index, roots.get(base + 1))
                } else if crate::gc_hook::gc_alloc_failed_pending() {
                    false
                } else {
                    let obj = switch_to_object_strategy(list);
                    if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                        false
                    } else {
                        w_list_setitem_inner(obj, index, roots.get(base + 1))
                    }
                }
            }
        }
        ListStrategy::Bytes => {
            if is_bytes_strategy_item(value) {
                let idx = ll_checked_index!(index, list.bytes_items.len(), false);
                let value = prepare_list_ref_store(obj, value);
                let list = &mut *(obj as *mut W_ListObject);
                list.bytes_items.set(idx, w_bytes_block(value));
                true
            } else {
                let roots = crate::gc_roots::push_roots();
                let _ = roots.pin_root(value);
                let obj = switch_to_object_strategy(list);
                if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                    false
                } else {
                    w_list_setitem_inner(obj, index, roots.get(roots.base()))
                }
            }
        }
        ListStrategy::Ascii => {
            if is_ascii_strategy_item(value) {
                let idx = ll_checked_index!(index, list.ascii_items.len(), false);
                let value = prepare_list_ref_store(obj, value);
                let list = &mut *(obj as *mut W_ListObject);
                list.ascii_items.set(idx, w_str_storage(value) as *const _);
                true
            } else {
                let roots = crate::gc_roots::push_roots();
                let _ = roots.pin_root(value);
                let obj = switch_to_object_strategy(list);
                if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                    false
                } else {
                    w_list_setitem_inner(obj, index, roots.get(roots.base()))
                }
            }
        }
    }
}

/// Append an item to a list.
///
/// Splits into a guard-taking wrapper and a lock-free
/// [`w_list_append_inner`], the same shape the dict side uses
/// (`w_dict_store_checked` / `w_dict_store_checked_inner`), because the
/// append descent walks this body:
///
/// * the wrapper must stay look-inside — the codewriter only reaches graphs
///   through look-inside calls from a jitdriver portal
///   (`grab_initial_jitcodes` / `enum_pending_graphs`), so a
///   `dont_look_inside` wrapper hides the inner body from the pipeline as
///   well;
/// * the descended body must hold no lock — a `w_list_lock` acquire/release
///   pair inside it declines the sub-walk.
///
/// Either way `list_append_jitcode()` resolves to `None`, the descent
/// declines, and every `list.append` becomes a `Void` residual — a body
/// effect that refuses in-flight FOR_ITER delivery and silently drops the
/// iteration.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_append(obj: PyObjectRef, value: PyObjectRef) {
    // PyPy executes this body under the GIL.  Pyre's free-threaded list lock
    // may enter `before_external_block`, which is a GC safepoint; preserve
    // the two RPython livevars across that extra boundary and reload them
    // before entering the lock-free strategy body.
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    crate::gc_roots::publish_roots(&[obj, value]);
    crate::gc_roots::normalize_roots(root_base, 2);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let value = crate::gc_roots::shadow_stack_get(root_base + 1);
    w_list_append_inner(obj, value);
}

/// [`w_list_append`], answering the index the value landed at, read under the
/// same guard as the append itself.
///
/// A caller that needs that index cannot append and then call [`w_list_len`]:
/// the append releases the lock before the length reacquires it, so a second
/// appender can land in between, and both callers then read the same length
/// and claim the same slot.
///
/// The body is spelled out rather than shared with [`w_list_append`], whose
/// exact shape the append fold descends -- routing that wrapper through a
/// further call resolves `list_append_jitcode()` to `None` and turns every
/// `list.append` into a `Void` residual.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_append_returning_index(obj: PyObjectRef, value: PyObjectRef) -> usize {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    crate::gc_roots::publish_roots(&[obj, value]);
    crate::gc_roots::normalize_roots(root_base, 2);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let value = crate::gc_roots::shadow_stack_get(root_base + 1);
    let list = &mut *(obj as *mut W_ListObject);
    let old_size = list.live_len();
    w_list_append_inner(obj, value);
    old_size
}

/// CPython `list_extend_iter_lock_held`'s direct-store append while its
/// length-hint reservation still has a free logical slot. The physical
/// strategy append is identical; only `list_resize` is skipped.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_append_preallocated(obj: PyObjectRef, value: PyObjectRef) {
    majit_ir::icf_identity!(concat!(module_path!(), "::", "w_list_append_preallocated"));
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    crate::gc_roots::publish_roots(&[obj, value]);
    crate::gc_roots::normalize_roots(root_base, 2);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let value = crate::gc_roots::shadow_stack_get(root_base + 1);
    w_list_append_inner(obj, value);
}

/// [`w_list_append`]'s body, run with the list's guard already held.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`, and the caller must hold
/// `w_list_lock(obj)`.
pub unsafe fn w_list_append_inner(obj: PyObjectRef, value: PyObjectRef) {
    let list = &mut *(obj as *mut W_ListObject);
    match list.strategy {
        // listobject.py EmptyListStrategy.append: pick the matching
        // typed strategy first, then fall through to its append.
        ListStrategy::Empty | ListStrategy::Size => {
            let roots = crate::gc_roots::push_roots();
            let _ = roots.pin_root(value);
            let obj = switch_to_correct_strategy(list, value);
            if crate::gc_hook::gc_alloc_failed_pending() {
                return;
            }
            w_list_append_inner(obj, roots.get(roots.base()));
        }
        ListStrategy::SimpleRange | ListStrategy::Range => {
            let roots = crate::gc_roots::push_roots();
            let _ = roots.pin_root(value);
            let obj = if is_plain_int1(value) {
                switch_range_to_integer_strategy(list)
            } else {
                switch_to_object_strategy(list)
            };
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                return;
            }
            w_list_append_inner(obj, roots.get(roots.base()));
        }
        ListStrategy::CPy => {
            let roots = crate::gc_roots::push_roots();
            let _ = roots.pin_root(value);
            let obj = switch_to_object_strategy(list);
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                return;
            }
            w_list_append_inner(obj, roots.get(roots.base()));
        }
        // AbstractUnwrappedStrategy.append (listobject.py):
        //   if self.is_correct_type(w_item): l.append(self.unwrap(w_item)); return
        //   self.switch_to_next_strategy(w_list, w_item); w_list.append(w_item)
        ListStrategy::Object => {
            // ll_append (rlist.py): length = ll_length();
            // _ll_resize_ge(length+1); ll_setitem_fast(length, item).
            // `l` and `newitem` are livevars across `_ll_resize_ge`, which may
            // malloc.
            let length = ll_list_obj_length(list);
            let roots = crate::gc_roots::push_roots();
            let base = roots.base();
            let _ = roots.pin_root(obj);
            let _ = roots.pin_root(value);
            ll_list_obj_resize_ge(obj, length + 1);
            if crate::gc_hook::gc_alloc_failed_pending() {
                return;
            }
            let obj = roots.get(base);
            let _ = prepare_list_ref_store(obj, roots.get(base + 1));
            let obj = roots.get(base);
            let value = roots.get(base + 1);
            let list = &mut *(obj as *mut W_ListObject);
            ll_list_obj_setitem_fast(list, length, value);
        }
        ListStrategy::Integer => {
            if is_plain_int1(value) {
                // ll_append (rtyper/rlist.py): length = ll_length();
                // _ll_resize_ge(length+1); ll_setitem_fast(length, item).
                let item = plain_int_w(value);
                let length = ll_list_int_length(list);
                let roots = crate::gc_roots::push_roots();
                let _ = roots.pin_root(obj);
                ll_list_int_resize_ge(obj, length + 1);
                if crate::gc_hook::gc_alloc_failed_pending() {
                    return;
                }
                let list = &mut *(roots.get(roots.base()) as *mut W_ListObject);
                ll_list_int_setitem_fast(list, length, item);
            } else {
                // `integer_to_int_or_float` allocates the new storage, so the
                // list and the item are livevars across it.
                let roots = crate::gc_roots::push_roots();
                let base = roots.base();
                let _ = roots.pin_root(obj);
                let _ = roots.pin_root(value);
                if is_float_strategy_item(value)
                    && integer_to_int_or_float(list as *mut W_ListObject as PyObjectRef)
                {
                    w_list_append_inner(roots.get(base), roots.get(base + 1));
                } else if crate::gc_hook::gc_alloc_failed_pending() {
                    return;
                } else {
                    let obj = switch_to_object_strategy(list);
                    if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                        return;
                    }
                    w_list_append_inner(obj, roots.get(base + 1));
                }
            }
        }
        ListStrategy::Float => {
            // `FloatListStrategy.is_correct_type` (listobject.py) is
            // `type(w_obj) is W_FloatObject`. A float subclass instance is a
            // `W_FloatObjectUser` (`FLOAT_USER_TYPE`), so `is_plain_float_strict`
            // rejects it the same way `is_plain_int1` rejects `INT_USER_TYPE`.
            // A subclass de-specialises to Object storage rather than being
            // stored unboxed (which would lose its identity).
            if is_float_strategy_item(value) {
                // ll_append (rtyper/rlist.py): length = ll_length();
                // _ll_resize_ge(length+1); ll_setitem_fast(length, item).
                let item = w_float_get_value(value);
                let length = ll_list_float_length(list);
                let roots = crate::gc_roots::push_roots();
                let _ = roots.pin_root(obj);
                ll_list_float_resize_ge(obj, length + 1);
                if crate::gc_hook::gc_alloc_failed_pending() {
                    return;
                }
                let list = &mut *(roots.get(roots.base()) as *mut W_ListObject);
                ll_list_float_setitem_fast(list, length, item);
            } else {
                // `float_to_int_or_float` allocates the new storage, so the
                // list and the item are livevars across it.
                let roots = crate::gc_roots::push_roots();
                let base = roots.base();
                let _ = roots.pin_root(obj);
                let _ = roots.pin_root(value);
                if is_plain_int1(value)
                    && int_or_float_encode_int(plain_int_w(value)).is_some()
                    && float_to_int_or_float(list as *mut W_ListObject as PyObjectRef)
                {
                    w_list_append_inner(roots.get(base), roots.get(base + 1));
                } else if crate::gc_hook::gc_alloc_failed_pending() {
                    return;
                } else {
                    let obj = switch_to_object_strategy(list);
                    if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                        return;
                    }
                    w_list_append_inner(obj, roots.get(base + 1));
                }
            }
        }
        ListStrategy::IntOrFloat => {
            if let Some(item) = int_or_float_encode_item(value) {
                // ll_append (rlist.py): length = ll_length();
                // _ll_resize_ge(length+1); ll_setitem_fast(length, item).
                let length = ll_list_int_length(list);
                let roots = crate::gc_roots::push_roots();
                let _ = roots.pin_root(obj);
                ll_list_int_resize_ge(obj, length + 1);
                if crate::gc_hook::gc_alloc_failed_pending() {
                    return;
                }
                let list = &mut *(roots.get(roots.base()) as *mut W_ListObject);
                ll_list_int_setitem_fast(list, length, item);
            } else {
                let roots = crate::gc_roots::push_roots();
                let _ = roots.pin_root(value);
                let obj = switch_to_object_strategy(list);
                if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                    return;
                }
                w_list_append_inner(obj, roots.get(roots.base()));
            }
        }
        ListStrategy::Bytes => {
            if is_bytes_strategy_item(value) {
                // ll_append (rlist.py): length = ll_length();
                // _ll_resize_ge(length+1); ll_setitem_fast(length, item).
                let length = ll_list_bytes_length(list);
                let roots = crate::gc_roots::push_roots();
                let base = roots.base();
                let _ = roots.pin_root(obj);
                let _ = roots.pin_root(value);
                ll_list_bytes_resize_ge(obj, length + 1);
                if crate::gc_hook::gc_alloc_failed_pending() {
                    return;
                }
                let obj = roots.get(base);
                let value = prepare_list_ref_store(obj, roots.get(base + 1));
                let item = w_bytes_block(value);
                let list = &mut *(obj as *mut W_ListObject);
                ll_list_bytes_setitem_fast(list, length, item);
            } else {
                let roots = crate::gc_roots::push_roots();
                let _ = roots.pin_root(value);
                let obj = switch_to_object_strategy(list);
                if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                    return;
                }
                w_list_append_inner(obj, roots.get(roots.base()));
            }
        }
        ListStrategy::Ascii => {
            if is_ascii_strategy_item(value) {
                // AbstractUnwrappedStrategy.append (`listobject.py`):
                // `l.append(self.unwrap(w_item))` when the item is exact
                // ascii text. `ll_append` (`rlist.py`) is length, resize-ge,
                // then `ll_setitem_fast`. `unwrap` is `utf8_w`, taken after
                // the resize so the erased `STR` is read from the reloaded
                // wrapper.
                let length = ll_list_ascii_length(list);
                let roots = crate::gc_roots::push_roots();
                let base = roots.base();
                let _ = roots.pin_root(obj);
                let _ = roots.pin_root(value);
                ll_list_ascii_resize_ge(obj, length + 1);
                if crate::gc_hook::gc_alloc_failed_pending() {
                    return;
                }
                let obj = roots.get(base);
                let value = prepare_list_ref_store(obj, roots.get(base + 1));
                let item = w_str_storage(value);
                let list = &mut *(obj as *mut W_ListObject);
                ll_list_ascii_setitem_fast(list, length, item);
            } else {
                let roots = crate::gc_roots::push_roots();
                let _ = roots.pin_root(value);
                let obj = switch_to_object_strategy(list);
                if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                    return;
                }
                w_list_append_inner(obj, roots.get(roots.base()));
            }
        }
    }
}

/// Drain-only `dont_look_inside` seam over [`w_list_append`].
///
/// The jd1 `_unpackiterable_unknown_length` driver compiles its drain loop and
/// blackhole-executes it on a guard failure. An *inlined* append would surface
/// each of its strategy/grow helpers (`object_push`,
/// `switch_to_correct_strategy`, typed-array grow, …) as a separate residual
/// funcptr the blackhole must resolve; wrapping the drain's append in one
/// `dont_look_inside` residual collapses that whole subtree to a single
/// registered address (`jit_fnaddr.rs`) — the same seam the drain already draws
/// around its `w_list_new_empty` prologue and `drain_collect_items` epilogue.
/// The global `list.append` path keeps calling [`w_list_append`] directly and
/// stays traced, so the append fold and the escape-flush replay are unaffected.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
///
/// `#[inline(never)]` is load-bearing and separate from the tracing policy: the
/// body forwards verbatim to [`w_list_append`], so inlining the callee makes the
/// two functions byte-identical, and both are registered residual-call targets
/// (`jit_fnaddr.rs`). A linker that folds identical code — MSVC's `/OPT:ICF`,
/// on by default — then gives them one address, and `runtime_fnaddr_patch`
/// cannot tell which callee a `constants_i` entry meant. Keeping the forwarding
/// call keeps the two bodies distinct.
#[inline(never)]
#[majit_macros::dont_look_inside]
pub unsafe fn drain_list_append(obj: PyObjectRef, value: PyObjectRef) {
    w_list_append(obj, value)
}

/// Uniform residual-call ABI adapter for [`drain_list_append`].
///
/// Wasm function-table entries retain their physical parameter types, so the
/// raw pointer signature above is `(i32, i32) -> ()` on wasm32. JIT residual
/// calls carry Int and Ref operands in i64 locals; registering this adapter
/// gives the table target the same `(i64, i64) -> ()` signature emitted by the
/// wasm backend.
#[inline(never)]
pub extern "C" fn jit_drain_list_append(obj: PyObjectRef, value: PyObjectRef) {
    unsafe { drain_list_append(obj, value) }
}

/// Set the live length of an Integer-strategy list without reallocating
/// or boxing — the undo of a spare-capacity append (`_ll_list_resize_ge`'s
/// `l.length = newsize` run in reverse).  The backing array already has
/// room (the append that this reverses was admitted by
/// [`w_list_can_append_without_realloc`]), so this only rewinds the length
/// field.
///
/// # Safety
/// `obj` must point to a valid Integer-strategy `W_ListObject` whose
/// backing array has capacity for at least `n` elements.
pub unsafe fn w_list_int_set_len(obj: PyObjectRef, n: usize) {
    let list = &mut *(obj as *mut W_ListObject);
    debug_assert_eq!(
        list.strategy,
        ListStrategy::Integer,
        "w_list_int_set_len on non-Integer strategy"
    );
    ll_list_int_set_len(list, n);
}

/// JIT rollback leaves for IntOrFloatListStrategy's signed-longlong storage.
/// These mirror the Integer leaves but encode the restored boxed value using
/// listobject.py `IntOrFloatListStrategy.unwrap`.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_int_or_float_set_len(obj: PyObjectRef, n: usize) {
    let list = &mut *(obj as *mut W_ListObject);
    debug_assert_eq!(list.strategy, ListStrategy::IntOrFloat);
    list.int_items.set_len(n);
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_int_or_float_setitem(
    obj: PyObjectRef,
    index: usize,
    value: PyObjectRef,
) -> bool {
    let list = &mut *(obj as *mut W_ListObject);
    debug_assert_eq!(list.strategy, ListStrategy::IntOrFloat);
    let Some(value) = int_or_float_encode_item(value) else {
        return false;
    };
    list.int_items[index] = value;
    true
}

/// Get the length of a list: `W_ListObject.length()`, a strategy-dispatched
/// field read (`listobject.py EmptyListStrategy.length` returns 0).
///
/// Read without the list's lock, the way `PyList_GET_SIZE` reads `ob_size`
/// and the way the walked `w_list_*_inner` bodies already read it.  What
/// makes that sound is the GIL (`majit-gc` `rgil`), which serialises every
/// mutator against this read: the lock is a narrower scope inside it, not
/// the thing keeping a strategy switch from being observed half-applied.
/// The distinction matters because a half-applied switch is not merely a
/// stale length — the two range strategies answer through `list.items`, and
/// `switch_range_to_integer_strategy` nulls that pointer before it stores
/// the new strategy.  With no lock there is no collection point, so `obj`
/// needs no root here.  Taking the lock instead made the acquire an opaque
/// residual (`w_list_lock` is `dont_look_inside`) on every traced
/// `len(list)`, which is what kept the generic builtin descent out of `len`.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_len(obj: PyObjectRef) -> usize {
    (*(obj as *const W_ListObject)).live_len()
}

/// [3.15-spec] `list___sizeof___impl` reports the reserved allocated ↔
/// SizeListStrategy keeps the hint unallocated.
///
/// `list___sizeof___impl` (Py_GIL_DISABLED arm, v3.15.2) reads
/// `list_capacity(ob_item)` inside the list's critical section;
/// `list_descr_sizeof` takes the list lock around this read. PyPy has no `list.__sizeof__`;
/// the only allocation state is `len(l.items)` (`rlist.py`).
///
/// Empty / Range have no backing (`ob_item == NULL`) and answer 0.
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_allocated(obj: PyObjectRef) -> isize {
    let list = &*(obj as *const W_ListObject);
    if list.strategy == ListStrategy::Size {
        return sizehint_state_value(list.items).max(0) as isize;
    }
    match strategy_capacity(list) {
        Some(cap) => cap as isize,
        None => 0,
    }
}

/// listobject.py `ListStrategy.physical_size` and the strategy-specific
/// overrides used by `__pypy__.list_get_physical_size`.
pub unsafe fn w_list_physical_size(obj: PyObjectRef) -> Option<usize> {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let list = &*(obj as *const W_ListObject);
    match list.strategy {
        ListStrategy::Empty | ListStrategy::Size => Some(0),
        ListStrategy::Object => Some(list.object_items_capacity()),
        ListStrategy::Integer | ListStrategy::IntOrFloat => Some(list.int_items.heap_capacity()),
        ListStrategy::Float => Some(list.float_items.heap_capacity()),
        ListStrategy::Bytes => Some(list.bytes_items.heap_capacity()),
        ListStrategy::Ascii => Some(list.ascii_items.heap_capacity()),
        // BaseRangeListStrategy inherits ListStrategy.physical_size, whose
        // diagnostic contract is to raise rather than invent an allocation.
        // So does CPyListStrategy.
        ListStrategy::SimpleRange | ListStrategy::Range | ListStrategy::CPy => None,
    }
}

/// `W_ListObject._resize_hint` → strategy `_resize_hint`.
///
/// Returns false only when the RPython over-allocation arithmetic cannot be
/// represented. A shrink hint is clamped to the live length: translated PyPy
/// permits a lying private hint to truncate the backing below live elements,
/// but Rust slices require the same `length <= capacity` invariant that the
/// real caller is documented to uphold.
/// `rlist.py _ll_list_resize_hint`: `@jit.look_inside_iff(lambda l, newsize: jit.isconstant(len(l.items)) and jit.isconstant(newsize))`.
fn w_list_resize_hint_iff(obj: PyObjectRef, newsize: i64) -> bool {
    unsafe {
        let cap = strategy_capacity(&*(obj as *const W_ListObject)).unwrap_or(0);
        majit_rlib::jit::isconstant(&cap) && majit_rlib::jit::isconstant(&newsize)
    }
}

#[majit_macros::look_inside_iff(w_list_resize_hint_iff)]
pub unsafe fn w_list_resize_hint(obj: PyObjectRef, newsize: i64) -> bool {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let list = &mut *(obj as *mut W_ListObject);
    match list.strategy {
        ListStrategy::Empty => {
            if newsize != 0 {
                let Ok(newsize) = isize::try_from(newsize) else {
                    return false;
                };
                let state_slot = crate::gc_roots::shadow_stack_len();
                let state = alloc_sizehint_state(newsize as i64);
                if crate::gc_hook::gc_alloc_failed_pending() && state.is_null() {
                    return false;
                }
                let _ = crate::gc_roots::pin_root(state as PyObjectRef);
                let obj = crate::gc_roots::shadow_stack_get(root_base);
                list_write_barrier(obj);
                let obj = crate::gc_roots::shadow_stack_get(root_base);
                let list = &mut *(obj as *mut W_ListObject);
                list.strategy = ListStrategy::Size;
                list.items = crate::gc_roots::shadow_stack_get(state_slot) as *mut ItemsBlock;
            }
            return true;
        }
        ListStrategy::Size => {
            let Ok(newsize) = isize::try_from(newsize) else {
                return false;
            };
            set_sizehint_state_value(list.items, newsize as i64);
            return true;
        }
        // BaseRangeListStrategy._resize_hint: supported as a deliberate no-op,
        // and so is CPyListStrategy._resize_hint.
        ListStrategy::SimpleRange | ListStrategy::Range | ListStrategy::CPy => return true,
        _ => {}
    }

    let newsize = usize::try_from(newsize).unwrap_or(0);

    let current = strategy_capacity(list).expect("strategy carries a backing array");
    let requested = newsize.max(list.live_len());
    let target = if requested > current {
        let extra = if requested < 9 { 3 } else { 6 };
        // rlist.py `_ll_list_resize_hint_really`: `some += newsize >> 3`
        // then `new_allocated = newsize + some`. Overflow is a failed
        // malloc, not `checked_add`.
        let some = extra + (requested >> 3);
        let target = requested.wrapping_add(some);
        if target < requested {
            return false;
        }
        target
    } else if requested < (current >> 1).saturating_sub(5) {
        requested
    } else {
        return true;
    };

    resize_backing_to(obj, root_base, target)
}

/// The slots the list's current strategy has room for, or `None` for one that
/// carries no backing array at all.
///
/// # Safety
/// `list` must be a valid `W_ListObject`.
unsafe fn strategy_capacity(list: &W_ListObject) -> Option<usize> {
    Some(match list.strategy {
        ListStrategy::Object => ll_list_obj_capacity(list),
        ListStrategy::Integer | ListStrategy::IntOrFloat => ll_list_int_capacity(list),
        ListStrategy::Float => ll_list_float_capacity(list),
        ListStrategy::Bytes => ll_list_bytes_capacity(list),
        ListStrategy::Ascii => ll_list_ascii_capacity(list),
        ListStrategy::Empty
        | ListStrategy::Size
        | ListStrategy::SimpleRange
        | ListStrategy::Range
        | ListStrategy::CPy => return None,
    })
}

/// Publish a backing of exactly `target` slots for the list's current
/// strategy, reporting an allocation the machine cannot meet.
///
/// The shared tail of [`w_list_resize_hint`] and [`w_list_try_resize`]: those
/// two differ only in the capacity policy that picks `target`.
///
/// # Safety
/// `obj` must be a valid `W_ListObject` pinned at `root_base` with its guard
/// held, and its strategy must be one that carries a backing array.
unsafe fn resize_backing_to(obj: PyObjectRef, root_base: usize, target: usize) -> bool {
    let list = &mut *(obj as *mut W_ListObject);
    match list.strategy {
        ListStrategy::Object => W_ListObject::try_object_resize_capacity(obj, target).is_some(),
        ListStrategy::Integer | ListStrategy::IntOrFloat | ListStrategy::Float => {
            // The Integer and Float strategies share one `TypedItemsBlock`
            // resize and differ only in the field it lands in and the array
            // token it carries.
            let float = matches!(list.strategy, ListStrategy::Float);
            let (old, len) = if float {
                (list.float_items.block, list.float_items.len())
            } else {
                (list.int_items.block, list.int_items.len())
            };
            let fresh = if target == 0 {
                // rlist._ll_list_resize_hint_really newsize <= 0 / _ll_new_empty_item_array
                // A block outside the collector's heap (no GC installed) has no other
                // owner to free it; a collector-owned one is left to the collector.
                if !majit_rlib::jit::we_are_jitted() {
                    crate::object_array::dealloc_typed_items_block(old);
                }
                if float {
                    crate::object_array::ll_prebuilt_empty_float_items_block()
                } else {
                    crate::object_array::ll_prebuilt_empty_int_items_block()
                }
            } else {
                let grown = if float {
                    crate::object_array::try_grow_float_items_block(old, target, len)
                } else {
                    crate::object_array::try_grow_int_items_block(old, target, len)
                };
                let Some(fresh) = grown else {
                    return false;
                };
                fresh
            };
            let obj = crate::gc_roots::shadow_stack_get(root_base);
            let list = &mut *(obj as *mut W_ListObject);
            if float {
                ll_list_float_set_items(list, fresh);
                if target == 0 {
                    list.float_items.set_len(0);
                }
            } else {
                ll_list_int_set_items(list, fresh);
                if target == 0 {
                    list.int_items.set_len(0);
                }
            }
            true
        }
        ListStrategy::Bytes => W_ListObject::try_bytes_resize_capacity(obj, target).is_some(),
        ListStrategy::Ascii => W_ListObject::try_ascii_resize_capacity(obj, target).is_some(),
        ListStrategy::Empty
        | ListStrategy::Size
        | ListStrategy::SimpleRange
        | ListStrategy::Range
        | ListStrategy::CPy => unreachable!(),
    }
}

/// `listobject.c` `LIST_SMALL_ALLOCATED` (gh-158592): `list_resize` never
/// shrinks an allocation of this many slots or fewer.
const LIST_SMALL_ALLOCATED: usize = 32;

/// [3.15-spec] v3.15.2 `list_resize` keep-band then `py_list_resize`
/// `new_allocated`. Physical capacity is the only allocation state
/// (`rlist.py` `len(l.items)`).
pub fn list_resize_target(current_cap: usize, old_size: usize, new_size: usize) -> usize {
    if current_cap >= new_size
        && (new_size >= (current_cap >> 1) || current_cap <= LIST_SMALL_ALLOCATED)
    {
        return current_cap;
    }
    crate::object_array::list_resize_new_allocated(old_size as i64, new_size as i64) as usize
}

/// Publish a backing of exactly `target` slots for the list's current
/// strategy, reporting an allocation the machine cannot meet.
///
/// Empty dest with `target > 0` switches to SizeListStrategy with that
/// sizehint (`list_preallocate_exact` / `list_resize` reservation). Size
/// dest stores `target` into the existing sizehint cell
/// (`SizeListStrategy._resize_hint`). Range dest is `_resize_hint`'s no-op.
unsafe fn publish_physical_capacity(_obj: PyObjectRef, root_base: usize, target: usize) -> bool {
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    match (*(obj as *const W_ListObject)).strategy {
        ListStrategy::Empty => {
            if target == 0 {
                return true;
            }
            let Ok(sizehint) = isize::try_from(target) else {
                return false;
            };
            let state_slot = crate::gc_roots::shadow_stack_len();
            let state = alloc_sizehint_state(sizehint as i64);
            if crate::gc_hook::gc_alloc_failed_pending() && state.is_null() {
                return false;
            }
            let _ = crate::gc_roots::pin_root(state as PyObjectRef);
            let obj = crate::gc_roots::shadow_stack_get(root_base);
            list_write_barrier(obj);
            let obj = crate::gc_roots::shadow_stack_get(root_base);
            let list = &mut *(obj as *mut W_ListObject);
            list.strategy = ListStrategy::Size;
            list.items = crate::gc_roots::shadow_stack_get(state_slot) as *mut ItemsBlock;
            true
        }
        ListStrategy::Size => {
            // SizeListStrategy._resize_hint: store the hint into the
            // already-allocated sizehint cell. No malloc, no pin, no
            // write barrier for the int store.
            let Ok(sizehint) = isize::try_from(target) else {
                return false;
            };
            let obj = crate::gc_roots::shadow_stack_get(root_base);
            let list = &*(obj as *const W_ListObject);
            set_sizehint_state_value(list.items, sizehint as i64);
            true
        }
        ListStrategy::SimpleRange | ListStrategy::Range => true,
        _ => {
            if let Some(current) = strategy_capacity(&*(obj as *const W_ListObject)) {
                if current != target && !resize_backing_to(obj, root_base, target) {
                    return false;
                }
            }
            true
        }
    }
}

/// [3.15-spec] `list_sort_impl` restores `saved_ob_item` onto the
/// reinstalled backing so `__sizeof__` after sort equals before. Exact
/// `target` slots (`_ll_list_resize` overallocate-False / `list_new_prealloc`).
///
/// # Safety
/// `obj` must be a valid `W_ListObject`.
pub unsafe fn w_list_publish_physical_capacity(obj: PyObjectRef, target: usize) {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let _ = publish_physical_capacity(obj, root_base, target);
}

/// After a mutation that changed `ob_size`, apply one `list_resize` and
/// make the physical backing match. Range/Empty/Size stay extra 0.
unsafe fn sync_physical_after_len_change(_obj: PyObjectRef, root_base: usize, old_size: usize) {
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let list = &*(obj as *const W_ListObject);
    let Some(current) = strategy_capacity(list) else {
        return;
    };
    let new_size = list.live_len();
    let target = list_resize_target(current, old_size, new_size);
    let _ = publish_physical_capacity(obj, root_base, target);
}

/// [3.15-spec] `list___sizeof___impl`: 3.15 has one `ob_item`; a strategy
/// switch must not change extra slots beyond `list_resize`. PyPy
/// `switch_to_object_strategy` is `getitems` + `init_from_list_w` (exact n);
/// carry the old physical capacity as the new backing's capacity.
unsafe fn carry_capacity_on_strategy_switch(obj: PyObjectRef, old_cap: usize) {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let live = (*(obj as *const W_ListObject)).live_len();
    let target = old_cap.max(live);
    let _ = publish_physical_capacity(obj, root_base, target);
}

/// `list_resize` for a growth the caller must be able to refuse:
/// reserve the backing for `newsize` slots and report an allocation the
/// machine cannot meet, where the append path aborts.
///
/// `list_inplace_repeat_lock_held` sizes the whole result with one
/// `list_resize` before it copies anything, and `ll_inplace_mul` the same with
/// one `_ll_resize`; both surface a refusal as `MemoryError`, so the count is
/// never walked as a loop trip.
///
/// Returns false only for that refusal.  A `newsize` the block already covers
/// is `list_resize`'s "failure is impossible if newsize <= self.allocated"
/// case and answers true without touching the array.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_try_resize(obj: PyObjectRef, newsize: usize) -> bool {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let list = &mut *(obj as *mut W_ListObject);
    // A strategy with no backing array has nothing to size; the range ones
    // inherit `BaseRangeListStrategy._resize_hint`'s documented no-op.
    let Some(current) = strategy_capacity(list) else {
        return true;
    };
    let old_size = list.live_len();
    // `list_inplace_repeat_lock_held`: one `list_resize`.
    let target = list_resize_target(current, old_size, newsize);
    if target != current && !resize_backing_to(obj, root_base, target) {
        return false;
    }
    true
}

/// The capacity `list.extend` reserves for `extra` more items, or `None` where
/// the sum it would need does not fit and the reservation is skipped.
///
/// # Safety
/// `list` must be a valid `W_ListObject` with its guard held.
unsafe fn reserve_for_extend_target(list: &W_ListObject, extra: usize) -> Option<usize> {
    let old_size = list.live_len();
    let new_size = old_size.wrapping_add(extra);
    if new_size < old_size {
        return None;
    }
    if list.strategy == ListStrategy::Size {
        let hint = sizehint_state_value(list.items).max(0) as usize;
        return Some(list_resize_target(hint, old_size, new_size));
    }
    match strategy_capacity(list) {
        None | Some(0) => Some((extra + 1) & !1),
        Some(current) => Some(list_resize_target(current, old_size, new_size)),
    }
}

/// `rlist.py _ll_list_resize_hint`:
/// `@jit.look_inside_iff(lambda l, newsize: jit.isconstant(len(l.items)) and jit.isconstant(newsize))`.
/// Callers pass `newsize = length() + extra`; Empty dest is
/// `EmptyListStrategy._resize_hint` (SizeListStrategy, no backing alloc);
/// a typed dest is `_ll_list_resize_hint_really` with overallocate-False so
/// the 3.15 `list_resize` / `list_preallocate_exact` target is installed exactly.
fn w_list_reserve_for_extend_iff(obj: PyObjectRef, extra: usize) -> bool {
    unsafe {
        let list = &*(obj as *const W_ListObject);
        let cap = strategy_capacity(list).unwrap_or(0);
        let live_len = list.live_len();
        let newsize = live_len.wrapping_add(extra);
        majit_rlib::jit::isconstant(&cap) && majit_rlib::jit::isconstant(&newsize)
    }
}

/// Reserve slots before `list.extend` consumes its source.
///
/// Empty dest is spelled in this body (`EmptyListStrategy._resize_hint`), not
/// a helper that indexes the caller's shadow-stack slots: that callee is
/// stack-sensitive and `shadow_stack_erase` would keep `push_roots` as a
/// residual the walker cannot lower.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
#[majit_macros::look_inside_iff(w_list_reserve_for_extend_iff)]
pub unsafe fn w_list_reserve_for_extend(obj: PyObjectRef, extra: usize) {
    if extra == 0 {
        return;
    }
    // No `return` while the RootScope is live: that refuses
    // `shadow_stack_erase` (`returns-with-published-slots`) and leaves
    // `push_roots` as an address-less residual.
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let list = &mut *(obj as *mut W_ListObject);
    if let Some(target) = reserve_for_extend_target(list, extra) {
        // Empty dest: `list_preallocate_exact` `(extra+1)&~1` as SizeListStrategy
        // sizehint (`EmptyListStrategy._resize_hint`). Typed dest: `list_resize`
        // via `_ll_list_resize_hint_really` (exact `target` slots).
        match list.strategy {
            ListStrategy::Empty => {
                // `EmptyListStrategy._resize_hint`: SizeListStrategy(space, hint).
                // The sizehint cell is the `_really` `newitems` livevar: pin
                // only the list, malloc, reload, store. An extra pin in this
                // arm disagrees with Size/typed arms at the match merge
                // (`depth-disagrees-at-merge`) and leaves `push_roots` in the jitcode.
                let state = alloc_sizehint_state(target as i64);
                if !(crate::gc_hook::gc_alloc_failed_pending() && state.is_null()) {
                    let obj = crate::gc_roots::shadow_stack_get(root_base);
                    let list = &mut *(obj as *mut W_ListObject);
                    list.strategy = ListStrategy::Size;
                    list.items = state as *mut ItemsBlock;
                    // No call may sit between the nursery allocation and this
                    // owner store. Once the edge exists, the barrier can wait
                    // on the GC gate safely: tracing the rooted list forwards
                    // `items` before the owner enters the remembered set.
                    list_write_barrier(obj);
                }
            }
            ListStrategy::Size => {
                // SizeListStrategy._resize_hint: store the hint into the
                // already-allocated sizehint cell. No malloc, no extra pin.
                set_sizehint_state_value(list.items, target as i64);
            }
            ListStrategy::SimpleRange | ListStrategy::Range => {}
            _ => {
                if let Some(current) = strategy_capacity(list)
                    && current != target
                {
                    let obj = crate::gc_roots::shadow_stack_get(root_base);
                    match (*(obj as *const W_ListObject)).strategy {
                        ListStrategy::Object => {
                            ll_list_obj_resize_hint_really(obj, target as i64, false)
                        }
                        ListStrategy::Integer | ListStrategy::IntOrFloat => {
                            ll_list_int_resize_hint_really(obj, target as i64, false)
                        }
                        ListStrategy::Float => {
                            ll_list_float_resize_hint_really(obj, target as i64, false)
                        }
                        ListStrategy::Bytes => {
                            ll_list_bytes_resize_hint_really(obj, target as i64, false)
                        }
                        ListStrategy::Ascii => {
                            ll_list_ascii_resize_hint_really(obj, target as i64, false)
                        }
                        ListStrategy::Empty
                        | ListStrategy::Size
                        | ListStrategy::SimpleRange
                        | ListStrategy::Range
                        | ListStrategy::CPy => {}
                    }
                }
            }
        }
    }
}

/// [`w_list_reserve_for_extend`] for an `extra` the source chose: size the
/// backing as well, and report an allocation the machine cannot meet.
///
/// `list_extend_iter_lock_held` reserves with the ordinary `list_resize`,
/// whose failure the extend reports as `MemoryError`.  A `__length_hint__` is
/// the one input to that reservation a Python object picks, so it is the one
/// that can name a length no allocation can serve.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_try_reserve_for_extend(obj: PyObjectRef, extra: usize) -> bool {
    if extra == 0 {
        return true;
    }
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let list = &mut *(obj as *mut W_ListObject);
    let Some(target) = reserve_for_extend_target(list, extra) else {
        return true;
    };
    // `list_extend_iter_lock_held` hint reservation: `list_resize`, or
    // empty-dest `list_preallocate_exact`.
    publish_physical_capacity(obj, root_base, target)
}

/// `list_extend_set` / `list_extend_dict` use ordinary `list_resize` even
/// when the destination has no backing array; unlike sequence-fast extension
/// they do not call `list_preallocate_exact`.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_resize_for_extend(obj: PyObjectRef, extra: usize) {
    if extra == 0 {
        return;
    }
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let list = &mut *(obj as *mut W_ListObject);
    let old_size = list.live_len();
    let new_size = old_size.wrapping_add(extra);
    if new_size >= old_size {
        // `list_extend_set` / `list_extend_dict`: `list_resize`, not
        // `list_preallocate_exact`.
        let current = strategy_capacity(list).unwrap_or(0);
        let target = list_resize_target(current, old_size, new_size);
        let _ = publish_physical_capacity(obj, root_base, target);
    }
}

/// `list_extend_iter_lock_held` trims an overestimated length hint after the
/// iterator ends, using ordinary `list_resize` shrink rules.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_finish_extend(obj: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let list = &mut *(obj as *mut W_ListObject);
    if list.strategy == ListStrategy::Size {
        // ListStrategy._extend_from_iterable: if extended < length_hint,
        // `_resize_hint(w_list.length())`. SizeListStrategy._resize_hint
        // stores that live length into the sizehint cell.
        // [3.15-spec] the stored hint is `list_resize(Py_SIZE)` of the reservation.
        let hint = sizehint_state_value(list.items).max(0) as usize;
        let live = list.live_len();
        let target = list_resize_target(hint, live, live);
        set_sizehint_state_value(list.items, target as i64);
        return;
    }
    let Some(current) = strategy_capacity(list) else {
        return;
    };
    let size = list.live_len();
    if current > size {
        // `list_extend_iter_lock_held` trim: `list_resize(Py_SIZE)`.
        let target = list_resize_target(current, size, size);
        let _ = publish_physical_capacity(obj, root_base, target);
    }
}

/// Whether `obj` is a list currently backed by the Integer strategy — the
/// only shape [`w_list_int_set_len`] can rewind.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_is_integer_strategy(obj: PyObjectRef) -> bool {
    (*(obj as *const W_ListObject)).strategy == ListStrategy::Integer
}

/// Check whether appending one element can complete without reallocating.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_can_append_without_realloc(obj: PyObjectRef) -> bool {
    let list = &*(obj as *const W_ListObject);
    match list.strategy {
        // EmptyListStrategy holds no array yet — first append always reallocates.
        ListStrategy::Empty | ListStrategy::Size => false,
        ListStrategy::SimpleRange | ListStrategy::Range | ListStrategy::CPy => false,
        ListStrategy::Object => list.object_spare_capacity() > 0,
        ListStrategy::Integer => list.int_items.spare_capacity() > 0,
        ListStrategy::IntOrFloat => list.int_items.spare_capacity() > 0,
        ListStrategy::Float => list.float_items.spare_capacity() > 0,
        ListStrategy::Bytes => list.bytes_items.spare_capacity() > 0,
        ListStrategy::Ascii => list.ascii_items.spare_capacity() > 0,
    }
}

/// Check whether the list is currently using inline array storage.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_is_inline_storage(obj: PyObjectRef) -> bool {
    let list = &*(obj as *const W_ListObject);
    match list.strategy {
        // EmptyListStrategy.lstorage = self.erase(None) — no backing array.
        ListStrategy::Empty | ListStrategy::Size => false,
        ListStrategy::SimpleRange | ListStrategy::Range | ListStrategy::CPy => false,
        // Object strategy stores items in a GC-shaped `ItemsBlock`, never
        // an inline allocation — upstream rlist.py doesn't have an
        // "inline" bit either.
        ListStrategy::Object => false,
        ListStrategy::Integer => list.int_items.is_inline(),
        ListStrategy::IntOrFloat => list.int_items.is_inline(),
        ListStrategy::Float => list.float_items.is_inline(),
        ListStrategy::Bytes => list.bytes_items.is_inline(),
        ListStrategy::Ascii => list.ascii_items.is_inline(),
    }
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_uses_object_storage(obj: PyObjectRef) -> bool {
    let list = &*(obj as *const W_ListObject);
    list.strategy == ListStrategy::Object
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_uses_int_storage(obj: PyObjectRef) -> bool {
    let list = &*(obj as *const W_ListObject);
    list.strategy == ListStrategy::Integer
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_uses_float_storage(obj: PyObjectRef) -> bool {
    let list = &*(obj as *const W_ListObject);
    list.strategy == ListStrategy::Float
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_uses_ascii_storage(obj: PyObjectRef) -> bool {
    let list = &*(obj as *const W_ListObject);
    list.strategy == ListStrategy::Ascii
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_uses_bytes_storage(obj: PyObjectRef) -> bool {
    let list = &*(obj as *const W_ListObject);
    list.strategy == ListStrategy::Bytes
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_uses_int_or_float_storage(obj: PyObjectRef) -> bool {
    let list = &*(obj as *const W_ListObject);
    list.strategy == ListStrategy::IntOrFloat
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_uses_empty_storage(obj: PyObjectRef) -> bool {
    let list = &*(obj as *const W_ListObject);
    list.strategy == ListStrategy::Empty
}

/// True when the next `w_list_append` on `obj` takes the Object strategy's
/// in-place arm (`rlist.py:285` resize-ge fast case) into a GC-managed items
/// block: spare capacity, so the store is an item-slot write and the list's
/// `items` pointer does not change.
///
/// The tracer uses this to decide whether the recorded trace needs
/// `list_write_barrier` at all — see `FbwWalkMode::append_inplace_wb_covered`.
/// A `std::alloc` block (no collector installed) answers false: it has no GC
/// header for an array barrier to mark, so the barrier on the enclosing
/// `W_ListObject` is the only thing keeping the block's slots reachable.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_append_stores_into_gc_block_in_place(obj: PyObjectRef) -> bool {
    let list = &*(obj as *const W_ListObject);
    list.strategy == ListStrategy::Object
        && ll_list_obj_length(list) < ll_list_obj_capacity(list)
        && !list.items.is_null()
        && crate::gc_hook::try_gc_owns_object(list.items as crate::gc_hook::GCREF)
}

/// Snapshot all items of a list as a `Vec<PyObjectRef>`, regardless of
/// strategy. Integer/Float items are wrapped into `W_IntObject` /
/// `W_FloatObject`, and Bytes items are re-wrapped from their erased strings,
/// matching listobject.py `AbstractUnwrappedStrategy.getitems_copy` and
/// `_temporarily_as_objects()`. Used by callers outside `pyre-object`
/// (e.g. the interpreter's unpack / set-update / list-to-tuple paths)
/// that need a uniform object view.
///
/// A wrap allocation failure leaves the collector exception pending and
/// returns an empty `Vec`. Callers with an error channel must test
/// `gc_alloc_failed_pending()` before treating that snapshot as empty.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_items_copy_as_vec(obj: PyObjectRef) -> Vec<PyObjectRef> {
    w_list_items_copy_as_vec_mode(obj, false)
}

/// JIT-context form of [`w_list_items_copy_as_vec`].
///
/// `AbstractUnwrappedStrategy.getitems_copy` deliberately skips its
/// consecutive-wrapper reuse while `jit.we_are_jitted()`: identity-bearing
/// boxes stay explicit in the trace. The interpreter crate supplies that
/// symbolic boolean because `pyre-object` sits below `majit-metainterp`.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_items_copy_as_vec_mode(
    obj: PyObjectRef,
    we_are_jitted: bool,
) -> Vec<PyObjectRef> {
    let list = &*(obj as *const W_ListObject);
    temporarily_as_objects(list, we_are_jitted)
}

/// Raw `(ptr, len)` view of an Object-strategy list's `PyObjectRef` items for
/// GC root walking. Returns `None` for Empty / Integer / Float / Bytes
/// strategies: scalar strategies have no GC children, while Bytes storage is
/// walked by `list_object_custom_trace`; materialising either representation
/// would allocate — forbidden while the collector is marking.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.  The returned pointer aliases
/// the list's live backing store; the caller must not mutate the list while
/// reading through it.
pub unsafe fn w_list_object_items_ptr_len(obj: PyObjectRef) -> Option<(*const PyObjectRef, usize)> {
    let list = &*(obj as *const W_ListObject);
    match list.strategy {
        ListStrategy::Object => Some((items_block_items_base(list.items), list.length_relaxed())),
        _ => None,
    }
}

/// listobject.py _temporarily_as_objects()
///
/// Returns wrapped object items without mutating the source list's strategy.
/// PyPy creates a temporary W_ListObject with ObjectListStrategy; Rust
/// returns a Vec<PyObjectRef> copy instead.
unsafe fn temporarily_as_objects(list: &W_ListObject, we_are_jitted: bool) -> Vec<PyObjectRef> {
    match list.strategy {
        // listobject.py EmptyListStrategy.getitems returns [].
        // `AbstractUnwrappedStrategy.getitems_copy` wrap failure also yields
        // an empty Vec, with the collector exception left pending.
        ListStrategy::Empty | ListStrategy::Size => Vec::new(),
        ListStrategy::SimpleRange | ListStrategy::Range => {
            let values = range_list_values(list);
            boxed_from_ints(&values, we_are_jitted)
        }
        ListStrategy::Object => list.object_to_vec(),
        ListStrategy::CPy => {
            // Not every caller holds the lock, and another thread that takes
            // the items back gives the storage up.
            let roots = crate::gc_roots::push_roots();
            let obj_slot = roots.base();
            let obj = roots.pin_root(list as *const W_ListObject as PyObjectRef);
            let _list_guard = w_list_lock(obj);
            let list = &*(roots.get(obj_slot) as *const W_ListObject);
            if list.strategy != ListStrategy::CPy {
                return temporarily_as_objects(list, we_are_jitted);
            }
            cpy_list_getitems(roots.get(obj_slot)).unwrap_or_default()
        }
        ListStrategy::Integer => {
            // Copy scalar storage before wrapping: allocation may move the
            // typed block, while getitems_copy itself works from its stable
            // unwrapped list snapshot.
            let values = list.int_items.as_slice().to_vec();
            boxed_from_ints(&values, we_are_jitted)
        }
        ListStrategy::IntOrFloat => {
            let values = list.int_items.as_slice().to_vec();
            boxed_from_int_or_float(&values, we_are_jitted)
        }
        ListStrategy::Float => {
            let values = list.float_items.as_slice().to_vec();
            boxed_from_floats(&values, we_are_jitted)
        }
        ListStrategy::Bytes => {
            // The wraps allocate, so the list has to be reachable by slot for
            // the re-read `boxed_from_bytes` does per element.
            let _roots = crate::gc_roots::push_roots();
            let _ = crate::gc_roots::pin_root(
                (list as *const W_ListObject as *mut W_ListObject) as PyObjectRef,
            );
            let obj_slot = crate::gc_roots::shadow_stack_len() - 1;
            // wrap failure: pending stays set; empty is not a successful snapshot.
            boxed_from_bytes(obj_slot, we_are_jitted).unwrap_or_default()
        }
        ListStrategy::Ascii => {
            let _roots = crate::gc_roots::push_roots();
            let _ = crate::gc_roots::pin_root(
                (list as *const W_ListObject as *mut W_ListObject) as PyObjectRef,
            );
            let obj_slot = crate::gc_roots::shadow_stack_len() - 1;
            boxed_from_ascii(obj_slot, we_are_jitted).unwrap_or_default()
        }
    }
}

/// [`w_list_insert`] once threads exist: the list's guard covers the whole
/// operation, so that no other thread replaces or frees the storage it uses.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`, and `value` be a live object.
#[majit_macros::dont_look_inside]
pub unsafe fn w_list_insert_locked(obj: PyObjectRef, index: i64, value: PyObjectRef) {
    let roots = crate::gc_roots::push_roots();
    let base = roots.publish(&[obj, value]);
    roots.normalize(base, 2);
    let _list_guard = w_list_lock(roots.get(base));
    w_list_insert(roots.get(base), index, roots.get(base + 1));
}

fn normalize_insert_index(index: i64, len: usize) -> usize {
    if index < 0 {
        (index + len as i64).max(0) as usize
    } else {
        (index as usize).min(len)
    }
}

/// listobject.py IntegerListStrategy.insert
/// Strategy-preserving: inserts on typed storage when type matches,
/// switches to Object only when incompatible.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_insert(obj: PyObjectRef, index: i64, value: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    crate::gc_roots::publish_roots(&[obj, value]);
    crate::gc_roots::normalize_roots(root_base, 2);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let value = crate::gc_roots::shadow_stack_get(root_base + 1);
    let list = &mut *(obj as *mut W_ListObject);
    match list.strategy {
        // EmptyListStrategy doesn't override insert, so it falls through
        // ListStrategy.insert (listobject.py) → switches to typed strategy
        // via append. Mirror by switching first then re-dispatching.
        ListStrategy::Empty | ListStrategy::Size => {
            switch_to_correct_strategy(list, value);
            if crate::gc_hook::gc_alloc_failed_pending() {
                return;
            }
            w_list_insert(
                crate::gc_roots::shadow_stack_get(root_base),
                index,
                crate::gc_roots::shadow_stack_get(root_base + 1),
            );
        }
        ListStrategy::SimpleRange | ListStrategy::Range => {
            let obj = switch_range_to_integer_strategy(list);
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                return;
            }
            w_list_insert(obj, index, crate::gc_roots::shadow_stack_get(root_base + 1));
        }
        ListStrategy::CPy => {
            let obj = switch_to_object_strategy(list);
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                return;
            }
            w_list_insert(obj, index, crate::gc_roots::shadow_stack_get(root_base + 1));
        }
        ListStrategy::Integer => {
            if is_plain_int1(value) {
                // `rlist.py ll_insert_nonneg`: `_ll_resize_ge(length+1)`,
                // arraymove, `ll_setitem_fast`. `list_resize` after insert.
                let item = plain_int_w(value);
                let length = ll_list_int_length(list);
                let idx = normalize_insert_index(index, length);
                let obj = crate::gc_roots::shadow_stack_get(root_base);
                ll_list_int_resize_ge(obj, length + 1);
                if crate::gc_hook::gc_alloc_failed_pending() {
                    return;
                }
                let obj = crate::gc_roots::shadow_stack_get(root_base);
                let list = &mut *(obj as *mut W_ListObject);
                if idx < length {
                    list.int_items
                        .as_mut_slice()
                        .copy_within(idx..length, idx + 1);
                }
                ll_list_int_setitem_fast(list, idx, item);
                return;
            }
            if is_float_strategy_item(value)
                && integer_to_int_or_float(list as *mut W_ListObject as PyObjectRef)
            {
                w_list_insert(
                    crate::gc_roots::shadow_stack_get(root_base),
                    index,
                    crate::gc_roots::shadow_stack_get(root_base + 1),
                );
            } else if crate::gc_hook::gc_alloc_failed_pending() {
                return;
            } else {
                let obj = switch_to_object_strategy(list);
                if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                    return;
                }
                w_list_insert(obj, index, crate::gc_roots::shadow_stack_get(root_base + 1));
            }
        }
        ListStrategy::IntOrFloat => {
            if let Some(value) = int_or_float_encode_item(value) {
                let length = ll_list_int_length(list);
                let idx = normalize_insert_index(index, length);
                let obj = crate::gc_roots::shadow_stack_get(root_base);
                ll_list_int_resize_ge(obj, length + 1);
                if crate::gc_hook::gc_alloc_failed_pending() {
                    return;
                }
                let obj = crate::gc_roots::shadow_stack_get(root_base);
                let list = &mut *(obj as *mut W_ListObject);
                if idx < length {
                    list.int_items
                        .as_mut_slice()
                        .copy_within(idx..length, idx + 1);
                }
                ll_list_int_setitem_fast(list, idx, value);
                return;
            }
            let obj = switch_to_object_strategy(list);
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                return;
            }
            w_list_insert(obj, index, crate::gc_roots::shadow_stack_get(root_base + 1));
        }
        ListStrategy::Float => {
            if is_float_strategy_item(value) {
                let item = w_float_get_value(value);
                let length = ll_list_float_length(list);
                let idx = normalize_insert_index(index, length);
                let obj = crate::gc_roots::shadow_stack_get(root_base);
                ll_list_float_resize_ge(obj, length + 1);
                if crate::gc_hook::gc_alloc_failed_pending() {
                    return;
                }
                let obj = crate::gc_roots::shadow_stack_get(root_base);
                let list = &mut *(obj as *mut W_ListObject);
                if idx < length {
                    list.float_items
                        .as_mut_slice()
                        .copy_within(idx..length, idx + 1);
                }
                ll_list_float_setitem_fast(list, idx, item);
                return;
            }
            if is_plain_int1(value)
                && int_or_float_encode_int(plain_int_w(value)).is_some()
                && float_to_int_or_float(list as *mut W_ListObject as PyObjectRef)
            {
                w_list_insert(
                    crate::gc_roots::shadow_stack_get(root_base),
                    index,
                    crate::gc_roots::shadow_stack_get(root_base + 1),
                );
            } else if crate::gc_hook::gc_alloc_failed_pending() {
                return;
            } else {
                let obj = switch_to_object_strategy(list);
                if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                    return;
                }
                w_list_insert(obj, index, crate::gc_roots::shadow_stack_get(root_base + 1));
            }
        }
        ListStrategy::Object => {
            let idx = normalize_insert_index(index, list.length_relaxed());
            list.object_insert(idx, value);
            let obj = crate::gc_roots::shadow_stack_get(root_base);
            list_write_barrier(obj);
        }
        ListStrategy::Bytes => {
            if is_bytes_strategy_item(value) {
                let idx = normalize_insert_index(index, list.bytes_items.len());
                let value = prepare_list_ref_store(obj, value);
                let list = &*(obj as *const W_ListObject);
                // Same reservation the append arm makes: `insert` may not
                // publish a fresh block itself.
                let value = if list.bytes_items.spare_capacity() == 0 {
                    let grown = w_list_grow_bytes_block(obj, value);
                    if crate::gc_hook::gc_alloc_failed_pending() {
                        return;
                    }
                    grown
                } else {
                    value
                };
                let obj = crate::gc_roots::shadow_stack_get(root_base);
                let list = &mut *(obj as *mut W_ListObject);
                list.bytes_items.insert(idx, w_bytes_block(value));
            } else {
                let obj = switch_to_object_strategy(list);
                if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                    return;
                }
                w_list_insert(obj, index, crate::gc_roots::shadow_stack_get(root_base + 1));
            }
        }
        ListStrategy::Ascii => {
            if is_ascii_strategy_item(value) {
                let idx = normalize_insert_index(index, list.ascii_items.len());
                let value = prepare_list_ref_store(obj, value);
                let list = &*(obj as *const W_ListObject);
                let value = if list.ascii_items.spare_capacity() == 0 {
                    let grown = w_list_grow_ascii_block(obj, value);
                    if crate::gc_hook::gc_alloc_failed_pending() {
                        return;
                    }
                    grown
                } else {
                    value
                };
                let obj = crate::gc_roots::shadow_stack_get(root_base);
                let list = &mut *(obj as *mut W_ListObject);
                list.ascii_items
                    .insert(idx, w_str_storage(value) as *const _);
            } else {
                let obj = switch_to_object_strategy(list);
                if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                    return;
                }
                w_list_insert(obj, index, crate::gc_roots::shadow_stack_get(root_base + 1));
            }
        }
    }
}

/// listobject.py IntegerListStrategy.pop
/// Strategy-preserving: pops from typed storage, wraps result.
///
/// Splits into a guard-taking wrapper and a lock-free
/// [`w_list_pop_inner`], matching [`w_list_pop_end`] /
/// [`w_list_pop_end_inner`]: a `w_list_lock` acquire/release pair inside
/// the descended body declines the DELETE_SUBSCR walk, so the mutation
/// residualizes as one `CallN` whose EffectInfo does not write the items
/// array (`heapcache.py` then keeps `GetarrayitemGc` across `del lst[0]`).
///
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
/// [3.15-spec] `empty_clears`: `list_pop_impl` (`true`) vs `list_ass_item_lock_held` (`false`).
pub unsafe fn w_list_pop(obj: PyObjectRef, index: i64, empty_clears: bool) -> Option<PyObjectRef> {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    w_list_pop_inner(obj, index, empty_clears)
}

/// [`w_list_pop`]'s checked body, run with the list's guard already held.
///
/// `#[inline(never)]` keeps a unique Charon leaf so a DELETE_SUBSCR walk
/// that residualizes the lock can still descend the rlist-shaped mutation
/// (`ll_pop_nonneg` → `ll_delitem_nonneg`).
///
/// # Safety
/// `obj` must point to a valid `W_ListObject` and the caller must hold
/// `w_list_lock(obj)`.
#[inline(never)]
pub unsafe fn w_list_pop_inner(
    obj: PyObjectRef,
    index: i64,
    empty_clears: bool,
) -> Option<PyObjectRef> {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let list = &mut *(obj as *mut W_ListObject);
    match list.strategy {
        // listobject.py EmptyListStrategy.pop raises IndexError.
        ListStrategy::Empty | ListStrategy::Size => None,
        ListStrategy::CPy => {
            let obj = switch_to_object_strategy(list);
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                return None;
            }
            return w_list_pop_inner(obj, index, empty_clears);
        }
        ListStrategy::SimpleRange => {
            // SimpleRangeListStrategy.pop always materialises; only the
            // separate pop_end hook preserves the strategy.
            let obj = switch_range_to_integer_strategy(list);
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                return None;
            }
            return w_list_pop_inner(obj, index, empty_clears);
        }
        ListStrategy::Range => {
            let len = range_list_length(list) as i64;
            let idx = if index < 0 { index + len } else { index };
            if idx < 0 || idx >= len {
                return None;
            }
            let (start, step) = range_list_start_step(list);
            if idx == 0 {
                let result = w_int_new(start);
                let result_slot = crate::gc_roots::shadow_stack_len();
                let _ = crate::gc_roots::pin_root(result);
                let obj = crate::gc_roots::shadow_stack_get(root_base);
                if !install_range_state(obj, ListStrategy::Range, start + step, step, len - 1) {
                    return None;
                }
                Some(crate::gc_roots::shadow_stack_get(result_slot))
            } else if idx == len - 1 {
                let result = w_int_new(start + idx * step);
                let result_slot = crate::gc_roots::shadow_stack_len();
                let _ = crate::gc_roots::pin_root(result);
                let obj = crate::gc_roots::shadow_stack_get(root_base);
                if !install_range_state(obj, ListStrategy::Range, start, step, len - 1) {
                    return None;
                }
                Some(crate::gc_roots::shadow_stack_get(result_slot))
            } else {
                let obj = switch_range_to_integer_strategy(list);
                if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                    return None;
                }
                return w_list_pop_inner(obj, index, empty_clears);
            }
        }
        ListStrategy::Integer => {
            let len = list.int_items.len() as i64;
            if len == 0 {
                return None;
            }
            let idx = if index < 0 { index + len } else { index };
            if idx < 0 || idx >= len {
                return None;
            }
            let newlength = (len as usize) - 1;
            let item = list.int_items.remove(idx as usize);
            ll_list_int_resize_le(obj, newlength, empty_clears);
            Some(w_int_new(item))
        }
        ListStrategy::IntOrFloat => {
            let len = list.int_items.len() as i64;
            if len == 0 {
                return None;
            }
            let idx = if index < 0 { index + len } else { index };
            if idx < 0 || idx >= len {
                return None;
            }
            let newlength = (len as usize) - 1;
            let item = list.int_items.remove(idx as usize);
            ll_list_int_resize_le(obj, newlength, empty_clears);
            Some(if int_or_float_is_int(item) {
                w_int_new(int_or_float_decode_int(item))
            } else {
                w_float_new(f64::from_bits(item as u64))
            })
        }
        ListStrategy::Float => {
            let len = list.float_items.len() as i64;
            if len == 0 {
                return None;
            }
            let idx = if index < 0 { index + len } else { index };
            if idx < 0 || idx >= len {
                return None;
            }
            let newlength = (len as usize) - 1;
            let item = list.float_items.remove(idx as usize);
            ll_list_float_resize_le(obj, newlength, empty_clears);
            Some(w_float_new(item))
        }
        ListStrategy::Object => {
            let len = list.length_relaxed() as i64;
            if len == 0 {
                return None;
            }
            let idx = if index < 0 { index + len } else { index };
            if idx < 0 || idx >= len {
                return None;
            }
            Some(list.object_remove(idx as usize, empty_clears))
        }
        ListStrategy::Bytes => {
            let len = list.bytes_items.len() as i64;
            let idx = if index < 0 { index + len } else { index };
            if idx < 0 || idx >= len {
                return None;
            }
            let newlength = (len as usize) - 1;
            // `AbstractUnwrappedStrategy.pop`: remove first, then wrap.
            let item = list.bytes_items.remove(idx as usize);
            let roots = crate::gc_roots::push_roots();
            let obj_slot = roots.base();
            let _ = roots.pin_root(obj);
            let _ = roots.pin_root(item as PyObjectRef);
            ll_list_bytes_resize_le(roots.get(obj_slot), newlength, empty_clears);
            let wrapped = w_bytes_from_block(
                roots.get(obj_slot + 1) as *const crate::bytesobject::BytesBlock
            );
            if crate::gc_hook::gc_alloc_failed_pending() && wrapped.is_null() {
                return None;
            }
            Some(wrapped)
        }
        ListStrategy::Ascii => {
            let len = list.ascii_items.len() as i64;
            let idx = if index < 0 { index + len } else { index };
            if idx < 0 || idx >= len {
                return None;
            }
            let newlength = (len as usize) - 1;
            // `AbstractUnwrappedStrategy.pop`: remove first, then wrap.
            let item = list.ascii_items.remove(idx as usize);
            let roots = crate::gc_roots::push_roots();
            let obj_slot = roots.base();
            let _ = roots.pin_root(obj);
            let _ = roots.pin_root(item as PyObjectRef);
            ll_list_ascii_resize_le(roots.get(obj_slot), newlength, empty_clears);
            let wrapped = w_str_from_storage(
                roots.get(obj_slot + 1) as *mut crate::unicodeobject::UnicodeValueStorage
            );
            if crate::gc_hook::gc_alloc_failed_pending() && wrapped.is_null() {
                return None;
            }
            Some(wrapped)
        }
    }
}

/// Remove and return the last item. Returns `None` if empty.
///
/// Splits into a guard-taking wrapper and a lock-free
/// [`w_list_pop_end_inner`], matching [`w_list_append`] /
/// [`w_list_append_inner`], because the pop fold descends this body:
///
/// * the wrapper must stay look-inside — the codewriter only reaches graphs
///   through look-inside calls from a jitdriver portal
///   (`grab_initial_jitcodes` / `enum_pending_graphs`), so a
///   `dont_look_inside` wrapper hides the inner body from the pipeline as
///   well;
/// * the descended body must hold no guard — a `w_list_lock` acquire/release
///   pair inside it declines the fold's sub-walk.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_pop_end(obj: PyObjectRef) -> Option<PyObjectRef> {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    // Keep the empty check in the descended body as well as the mutation:
    // listobject.py W_ListObject.descr_pop checks length before pop_end.
    w_list_pop_end_inner(obj)
}

/// `SimpleRangeListStrategy.pop` (listobject.py).
unsafe fn pop_end_simple_range(obj: PyObjectRef) -> PyObjectRef {
    let list = &mut *(obj as *mut W_ListObject);
    let length = range_list_length(list);
    let roots = crate::gc_roots::push_roots();
    let obj_slot = roots.base();
    let _ = roots.pin_root(obj);
    let result = w_int_new((length - 1) as i64);
    let result_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(result);
    let obj = roots.get(obj_slot);
    if length > 1 {
        if !install_range_state(obj, ListStrategy::SimpleRange, 0, 1, (length - 1) as i64) {
            return PY_NULL;
        }
    } else {
        let list = &mut *(obj as *mut W_ListObject);
        list.items = std::ptr::null_mut();
        list.strategy = ListStrategy::Empty;
    }
    crate::gc_roots::shadow_stack_get(result_slot)
}

/// `RangeListStrategy.pop` (listobject.py).
unsafe fn pop_end_range(obj: PyObjectRef) -> PyObjectRef {
    let list = &mut *(obj as *mut W_ListObject);
    let length = range_list_length(list);
    let (start, step) = range_list_start_step(list);
    let roots = crate::gc_roots::push_roots();
    let obj_slot = roots.base();
    let _ = roots.pin_root(obj);
    let result = w_int_new(start + ((length - 1) as i64) * step);
    let result_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(result);
    let obj = roots.get(obj_slot);
    if !install_range_state(obj, ListStrategy::Range, start, step, (length - 1) as i64) {
        return PY_NULL;
    }
    crate::gc_roots::shadow_stack_get(result_slot)
}

/// [`w_list_pop_end`]'s checked body, run with the list's guard already held.
///
/// The generated pop descent must include `W_ListObject.descr_pop`'s empty
/// check, not just `AbstractUnwrappedStrategy.pop_end`'s unchecked mutation.
/// `None` is the existing low-level error result consumed by list_method_pop;
/// a guard on the non-empty branch resumes that caller before the pop.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject` and the caller must hold
/// `w_list_lock(obj)`.
pub unsafe fn w_list_pop_end_inner(obj: PyObjectRef) -> Option<PyObjectRef> {
    let list = &mut *(obj as *mut W_ListObject);
    let length = match list.strategy {
        ListStrategy::Empty | ListStrategy::Size => 0,
        ListStrategy::SimpleRange | ListStrategy::Range => range_list_length(list),
        ListStrategy::Integer => ll_list_int_length(list),
        ListStrategy::IntOrFloat => ll_list_int_length(list),
        ListStrategy::Float => ll_list_float_length(list),
        ListStrategy::Object => list.length_relaxed(),
        ListStrategy::Bytes => ll_list_bytes_length(list),
        ListStrategy::Ascii => ll_list_ascii_length(list),
        ListStrategy::CPy => cpy_list_length(list),
    };
    if length == 0 {
        return None;
    }
    Some(match list.strategy {
        // EmptyListStrategy.pop is unreachable after descr_pop's length check
        // (pypy/objspace/std/listobject.py).
        ListStrategy::Empty | ListStrategy::Size => PY_NULL,
        // `SimpleRangeListStrategy.pop` / `RangeListStrategy.pop` live in
        // their own helpers so the `[i64; 1]` / `[i64; 3]` slice buffers
        // stay off `w_list_pop_end_inner`'s Integer path.
        ListStrategy::CPy => {
            let obj = switch_to_object_strategy(list);
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                return None;
            }
            return w_list_pop_end_inner(obj);
        }
        ListStrategy::SimpleRange => {
            let wrapped = pop_end_simple_range(obj);
            if crate::gc_hook::gc_alloc_failed_pending() && wrapped.is_null() {
                return None;
            }
            wrapped
        }
        ListStrategy::Range => {
            let wrapped = pop_end_range(obj);
            if crate::gc_hook::gc_alloc_failed_pending() && wrapped.is_null() {
                return None;
            }
            wrapped
        }
        ListStrategy::Integer => {
            let length = ll_list_int_length(list);
            // rpython/rtyper/rlist.py ll_pop_default's internal precondition,
            // separate from the checked empty branch above.
            assert!(length > 0, "pop from empty list");
            let index = length - 1;
            let item = ll_list_int_getitem_fast(list, index);
            ll_list_int_resize_le(obj, index, true);
            w_int_new(item)
        }
        ListStrategy::IntOrFloat => {
            let length = ll_list_int_length(list);
            assert!(length > 0, "pop from empty list");
            let index = length - 1;
            let item = ll_list_int_getitem_fast(list, index);
            ll_list_int_resize_le(obj, index, true);
            if int_or_float_is_int(item) {
                w_int_new(int_or_float_decode_int(item))
            } else {
                w_float_new(f64::from_bits(item as u64))
            }
        }
        ListStrategy::Float => {
            let length = ll_list_float_length(list);
            assert!(length > 0, "pop from empty list");
            let index = length - 1;
            let item = ll_list_float_getitem_fast(list, index);
            ll_list_float_resize_le(obj, index, true);
            w_float_new(item)
        }
        // `AbstractUnwrappedStrategy.pop_end` (listobject.py) under an identity
        // `wrap`, rtyped as `ll_pop_default` (rlist.py): read, null the vacated
        // GC slot, shrink. Decomposed through the `ll_list_obj_*` leaves, like
        // the Integer arm, so the orthodox pop fold can descend it.
        ListStrategy::Object => {
            let length = ll_list_obj_length(list);
            // rpython/rtyper/rlist.py ll_pop_default's internal precondition.
            assert!(length > 0, "pop from empty list");
            let index = length - 1;
            let item = ll_list_obj_getitem_fast(list, index);
            ll_list_obj_setitem_fast(list, index, PY_NULL);
            let roots = crate::gc_roots::push_roots();
            let obj_slot = roots.base();
            let _ = roots.pin_root(obj);
            let _ = roots.pin_root(item);
            ll_list_obj_resize_le(roots.get(obj_slot), index, true);
            roots.get(obj_slot + 1)
        }
        // Same `ll_pop_default` decomposition as Object: the fused
        // `bytes_items.pop()` / `ascii_items.pop()` does not lower, and a
        // helper-innermost resume of this body blackhole-interprets the
        // Bytes arm (`pickle_terminal_raise_resume` `load_stop`).
        ListStrategy::Bytes => {
            // `AbstractUnwrappedStrategy.pop_end`: `self.wrap(l.pop())`.
            let length = ll_list_bytes_length(list);
            assert!(length > 0, "pop from empty list");
            let index = length - 1;
            let item = ll_list_bytes_getitem_fast(list, index);
            ll_list_bytes_setitem_fast(list, index, std::ptr::null());
            let roots = crate::gc_roots::push_roots();
            let obj_slot = roots.base();
            let _ = roots.pin_root(obj);
            let _ = roots.pin_root(item as PyObjectRef);
            ll_list_bytes_resize_le(roots.get(obj_slot), index, true);
            let wrapped = w_bytes_from_block(
                roots.get(obj_slot + 1) as *const crate::bytesobject::BytesBlock
            );
            if crate::gc_hook::gc_alloc_failed_pending() && wrapped.is_null() {
                return None;
            }
            wrapped
        }
        ListStrategy::Ascii => {
            // `AbstractUnwrappedStrategy.pop_end`: `self.wrap(l.pop())`.
            let length = ll_list_ascii_length(list);
            assert!(length > 0, "pop from empty list");
            let index = length - 1;
            let item = ll_list_ascii_getitem_fast(list, index);
            ll_list_ascii_setitem_fast(list, index, std::ptr::null());
            let roots = crate::gc_roots::push_roots();
            let obj_slot = roots.base();
            let _ = roots.pin_root(obj);
            let _ = roots.pin_root(item as PyObjectRef);
            ll_list_ascii_resize_le(roots.get(obj_slot), index, true);
            let wrapped = w_str_from_storage(
                roots.get(obj_slot + 1) as *mut crate::unicodeobject::UnicodeValueStorage
            );
            if crate::gc_hook::gc_alloc_failed_pending() && wrapped.is_null() {
                return None;
            }
            wrapped
        }
    })
}

/// The unwrapped Integer-strategy storage `IntegerListStrategy.sort`
/// (listobject.py:1963) orders in place, or `None` when the list holds a
/// different strategy.  Handed out as a raw pointer + length because the
/// caller (the `descr_sort` level) owns the sort; nothing in the sort boxes a
/// value, so no collection can move the block while it is ordered.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`, and the returned pointer is
/// only valid until the list's storage is next resized or re-strategised.
pub unsafe fn w_list_int_items_raw(obj: PyObjectRef) -> Option<(*mut i64, usize)> {
    let list = &mut *(obj as *mut W_ListObject);
    if list.strategy != ListStrategy::Integer {
        return None;
    }
    let items = list.int_items.as_mut_slice();
    Some((items.as_mut_ptr(), items.len()))
}

/// `BaseRangeListStrategy.sort`: an arithmetic progression already ordered in
/// the requested direction keeps its compact storage.  The opposite direction
/// first becomes `IntegerListStrategy`, after which the ordinary scalar sorter
/// must run (reported by returning `false`).
pub unsafe fn w_list_sort_range(obj: PyObjectRef, reverse: bool) -> bool {
    let list = &mut *(obj as *mut W_ListObject);
    if !matches!(
        list.strategy,
        ListStrategy::SimpleRange | ListStrategy::Range
    ) {
        return false;
    }
    let (_, step) = range_list_start_step(list);
    if (step > 0 && reverse) || (step < 0 && !reverse) {
        // `BaseRangeListStrategy.sort` materialises through
        // `switch_to_integer_strategy` before `IntegerListStrategy.sort`.
        let obj = switch_range_to_integer_strategy(list);
        if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
            return false;
        }
        false
    } else {
        true
    }
}

/// The Float-strategy counterpart of [`w_list_int_items_raw`]
/// (`FloatListStrategy.sort`, listobject.py).
///
/// # Safety
/// As [`w_list_int_items_raw`].
pub unsafe fn w_list_float_items_raw(obj: PyObjectRef) -> Option<(*mut f64, usize)> {
    let list = &mut *(obj as *mut W_ListObject);
    if list.strategy != ListStrategy::Float {
        return None;
    }
    let items = list.float_items.as_mut_slice();
    Some((items.as_mut_ptr(), items.len()))
}

/// listobject.py IntOrFloatListStrategy.sort and
/// listobject.py IntOrFloatSort.lt.  Unlike the homogeneous raw-array
/// accessors above, the encoded `i64` values must be ordered after decoding.
/// Reverse follows PyPy's reverse/stable-sort/reverse sequence so equal
/// int/float values retain reverse-sort stability.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_sort_int_or_float(obj: PyObjectRef, reverse: bool) -> bool {
    let list = &mut *(obj as *mut W_ListObject);
    if list.strategy != ListStrategy::IntOrFloat {
        return false;
    }
    let items = list.int_items.as_mut_slice();
    if reverse {
        items.reverse();
    }
    items.sort_by(|a, b| {
        int_or_float_as_float(*a)
            .partial_cmp(&int_or_float_as_float(*b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if reverse {
        items.reverse();
    }
    true
}

/// Whether the list still holds the EmptyListStrategy.
///
/// `descr_sort` (listobject.py) uses this to tell whether the user mucked
/// with the receiver while it was emptied for the sort: any mutation switches
/// the list off the Empty strategy and a list never switches back, so an
/// append followed by a pop is caught even though the length is 0 again.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
pub unsafe fn w_list_is_empty_strategy(obj: PyObjectRef) -> bool {
    (*(obj as *const W_ListObject)).strategy == ListStrategy::Empty
}

/// SizeListStrategy.get_sizehint; `None` for every other strategy.
pub unsafe fn w_list_sizehint(obj: PyObjectRef) -> Option<i64> {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let list = &*(obj as *const W_ListObject);
    (list.strategy == ListStrategy::Size).then(|| sizehint_state_value(list.items))
}

/// listobject.py `W_ListObject.__init__` applied to an existing list:
/// re-pick the strategy for `items` and install fresh storage, dropping
/// whatever the list held.  This is how `descr_sort` (listobject.py) puts
/// the sorted items back — one bulk install, not an append loop, so the
/// storage is sized once and the strategy is decided from the whole item set.
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`; every element of `items` live.
pub unsafe fn w_list_init_items(obj: PyObjectRef, items: Vec<PyObjectRef>) {
    // Build the replacement storage before touching the list: the allocations
    // below can collect, and `items` is only reachable through the caller's
    // roots until the install.
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    // `items` is a native Vec: pin it before `list_strategy_for` /
    // `build_list_storage`, which allocate the replacement block
    // (`descr_sort`'s `finally` install).
    let items_base = crate::gc_roots::pin_roots(&items);
    let n = items.len();
    let mut live_items = Vec::with_capacity(n);
    for i in 0..n {
        live_items.push(crate::gc_roots::shadow_stack_get(items_base + i));
    }
    let strategy = list_strategy_for(&live_items);
    for i in 0..n {
        live_items[i] = crate::gc_roots::shadow_stack_get(items_base + i);
    }
    let mut storage = build_list_storage(&live_items, strategy);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    // `w_list_clear` is the twin destructive re-installation and holds the
    // stripe lock across its `drop_object_items`; a concurrent reader must not
    // see the half-installed state this one writes either.  Take the lock after
    // the allocating `build_list_storage` so the acquire cannot deadlock behind
    // a collection, and reload `obj` behind it because a contended acquire
    // blocks through `before_external_block`.
    // The Object items block needs the same bracket as `obj`, and for the same
    // reason: `build_list_storage` hands it back young, with no shadow-stack
    // slot (`alloc_list_items_block_gc`'s `push_roots` scope ends at its
    // return) and no heap edge until the store below, so a collection that runs
    // while this thread sits in `before_external_block` sees it as garbage.
    // `reload_typed_blocks` covers only the typed blocks -- `ListStorage` keeps
    // a root slot for those two alone.  Same pin/reload
    // `w_list_new_with_strategy` puts around its header allocation.
    let block_root: Option<usize> = if storage.block.is_null() {
        None
    } else {
        let s = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(storage.block as PyObjectRef);
        Some(s)
    };
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let cpy_storage = detach_cpy_storage(obj);
    let list = &mut *(obj as *mut W_ListObject);
    // [3.15-spec] `list___init___impl`: `ob_item != NULL` is `list_clear`
    // before the new items are stored. Size's sizehint is that allocation.
    if list.strategy == ListStrategy::Size {
        set_sizehint_state_value(list.items, 0);
    }
    // The fresh blocks have no heap edge until the stores below, so their pin
    // bracket closes only once those stores are behind it (`IntArray::install`).
    if list.strategy == ListStrategy::Object {
        list.drop_object_items();
    } else {
        list.items = std::ptr::null_mut();
    }
    storage.reload_typed_blocks();
    if let Some(s) = block_root {
        storage.block = crate::gc_roots::shadow_stack_get(s) as *mut ItemsBlock;
    }
    list.set_length_relaxed(storage.length);
    list.items = storage.block;
    list.strategy = strategy;
    list.int_items = storage.int_items;
    list.float_items = storage.float_items;
    list.bytes_items = storage.bytes_items;
    list.ascii_items = storage.ascii_items;
    // Every non-empty storage strategy may publish a nursery GC block into an
    // existing (possibly promoted) list header. Scalar arrays are leaves, but
    // their owner edge still needs the remembered set.
    if matches!(
        strategy,
        ListStrategy::Object
            | ListStrategy::Integer
            | ListStrategy::IntOrFloat
            | ListStrategy::Float
            | ListStrategy::Bytes
            | ListStrategy::Ascii
    ) {
        list_write_barrier(obj);
    }
    release_cpy_storage(cpy_storage);
}

/// listobject.py `W_ListObject.clear`.
///
/// [3.15-spec] listobject.py W_ListObject.clear switches to EmptyListStrategy ↔ v3.15.0
/// list_clear leaves the list "touched" (allocated 0, not -1), which list_sort_impl detects; EmptyListStrategy's
/// docstring: lists do not switch back when becoming empty.
///
/// Already-Empty is a no-op (`list_clear_impl` early return on `ob_item == NULL`);
/// a detached list during sort stays Empty so a bare `L.clear()` callback does
/// not muck. SizeListStrategy's sizehint is the reported allocation, so clear
/// stores 0 and keeps Size (touched, allocated 0).
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_clear(obj: PyObjectRef) {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _list_guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let cpy_storage = detach_cpy_storage(obj);
    let strategy = (*(obj as *const W_ListObject)).strategy;
    if strategy == ListStrategy::Empty {
        return;
    }
    match strategy {
        ListStrategy::Empty => unreachable!(),
        ListStrategy::Size => {}
        ListStrategy::CPy => unreachable!("detached above"),
        ListStrategy::Object => {
            let list = &mut *(obj as *mut W_ListObject);
            list.set_object_items_from_vec(Vec::new());
        }
        ListStrategy::Integer | ListStrategy::IntOrFloat => {
            let list = &mut *(obj as *mut W_ListObject);
            list.int_items.set_len(0);
        }
        ListStrategy::Float => {
            let list = &mut *(obj as *mut W_ListObject);
            list.float_items.set_len(0);
        }
        ListStrategy::Bytes => {
            let list = &mut *(obj as *mut W_ListObject);
            list.bytes_items.set_len(0);
        }
        ListStrategy::Ascii => {
            let list = &mut *(obj as *mut W_ListObject);
            list.ascii_items.set_len(0);
        }
        ListStrategy::SimpleRange => {
            let _ = install_range_state(obj, ListStrategy::SimpleRange, 0, 1, 0);
        }
        ListStrategy::Range => {
            let list = &*(obj as *const W_ListObject);
            let (start, step) = range_list_start_step(list);
            let _ = install_range_state(obj, ListStrategy::Range, start, step, 0);
        }
    }
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let list = &mut *(obj as *mut W_ListObject);
    list.set_length_relaxed(0);
    let _ = publish_physical_capacity(obj, root_base, 0);
    release_cpy_storage(cpy_storage);
}

/// listobject.py EmptyListStrategy.switch_to_correct_strategy —
/// public entry for the JIT's empty-append staging. It selects the strategy and
/// applies the first `_ll_list_resize_ge` growth (0 -> 4) WITHOUT changing the
/// logical length or storing the item. The trace emitter stages the same array;
/// the caller then performs the append through the spare-capacity leg. Only
/// valid on an Empty-strategy list.
/// # Safety
/// `obj` must point to a valid Empty-strategy `W_ListObject`; `value` live.
pub unsafe fn w_list_switch_to_strategy_for(obj: PyObjectRef, value: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    crate::gc_roots::publish_roots(&[obj, value]);
    crate::gc_roots::normalize_roots(root_base, 2);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let value = crate::gc_roots::shadow_stack_get(root_base + 1);
    let list = &mut *(obj as *mut W_ListObject);
    debug_assert_eq!(list.strategy, ListStrategy::Empty);
    let _ = switch_to_correct_strategy(list, value);
    // `switch_to_correct_strategy` owns a nested root scope. Reload the outer
    // slot before the first resize, then follow rlist's `_ll_list_resize_ge`
    // allocation discipline: retain the old block only as an allocation
    // input, and reload the possibly moved list before publishing the result.
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return obj;
    }
    let list = &mut *(obj as *mut W_ListObject);
    match list.strategy {
        ListStrategy::Integer => {
            let fresh = crate::object_array::grow_int_items_block(list.int_items.block, 4, 0);
            if crate::gc_hook::gc_alloc_failed_pending() && fresh.is_null() {
                return crate::gc_roots::shadow_stack_get(root_base);
            }
            let obj = crate::gc_roots::shadow_stack_get(root_base);
            ll_list_int_set_items(&mut *(obj as *mut W_ListObject), fresh);
        }
        ListStrategy::Float => {
            let fresh = crate::object_array::grow_float_items_block(list.float_items.block, 4, 0);
            if crate::gc_hook::gc_alloc_failed_pending() && fresh.is_null() {
                return crate::gc_roots::shadow_stack_get(root_base);
            }
            let obj = crate::gc_roots::shadow_stack_get(root_base);
            ll_list_float_set_items(&mut *(obj as *mut W_ListObject), fresh);
        }
        ListStrategy::Object => {
            let _ = W_ListObject::object_resize_capacity(obj, 4);
        }
        ListStrategy::Ascii => {
            let _ = W_ListObject::ascii_resize_capacity(obj, 4);
        }
        _ => unreachable!("orthodox append fold admits int, float, ascii, or object storage"),
    }
    crate::gc_roots::shadow_stack_get(root_base)
}

/// `rlist.py ll_reverse`: `@jit.look_inside_iff(lambda l: jit.isvirtual(l) and jit.isconstant(l.ll_length()))`.
/// [`w_list_reverse`] once threads exist, as [`w_list_insert_locked`].
///
/// # Safety
/// `obj` must point to a valid `W_ListObject`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_list_reverse_locked(obj: PyObjectRef) {
    let roots = crate::gc_roots::push_roots();
    let obj_slot = roots.base();
    let obj = roots.pin_root(obj);
    let _list_guard = w_list_lock(obj);
    w_list_reverse(roots.get(obj_slot));
}

fn w_list_reverse_iff(obj: PyObjectRef) -> bool {
    unsafe {
        majit_rlib::jit::isvirtual(&*(obj as *const W_ListObject))
            && majit_rlib::jit::isconstant(&(*(obj as *const W_ListObject)).live_len())
    }
}

/// listobject.py IntegerListStrategy.reverse
/// Strategy-preserving: reverses typed storage in place.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
#[majit_macros::look_inside_iff(w_list_reverse_iff)]
pub unsafe fn w_list_reverse(obj: PyObjectRef) {
    let roots = crate::gc_roots::push_roots();
    let obj = roots.pin_root(obj);
    let list = &mut *(obj as *mut W_ListObject);
    match list.strategy {
        // Empty has nothing to reverse — falls through ListStrategy.reverse
        // (listobject.py defaults) which is a no-op for length 0.
        ListStrategy::Empty | ListStrategy::Size => {}
        ListStrategy::SimpleRange | ListStrategy::Range => {
            let obj = switch_range_to_integer_strategy(list);
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                return;
            }
            w_list_reverse(obj);
        }
        ListStrategy::CPy => {
            let obj = switch_to_object_strategy(list);
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                return;
            }
            w_list_reverse(obj);
        }
        ListStrategy::Integer => list.int_items.as_mut_slice().reverse(),
        ListStrategy::IntOrFloat => list.int_items.as_mut_slice().reverse(),
        ListStrategy::Float => list.float_items.as_mut_slice().reverse(),
        ListStrategy::Bytes => list.bytes_items.reverse(),
        ListStrategy::Ascii => list.ascii_items.reverse(),
        ListStrategy::Object => list.object_reverse(),
    }
}

/// listobject.py deleteslice (step=1 simple case)
/// Strategy-preserving: drains from typed storage.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_delslice(obj: PyObjectRef, start: usize, end: usize) {
    let roots = crate::gc_roots::push_roots();
    let obj_slot = roots.base();
    let obj = roots.pin_root(obj);
    let list = &mut *(obj as *mut W_ListObject);
    let old_size = list.live_len();
    let mut changed = false;
    match list.strategy {
        // listobject.py EmptyListStrategy.deleteslice is a no-op (pass).
        ListStrategy::Empty | ListStrategy::Size => {}
        ListStrategy::SimpleRange | ListStrategy::Range => {
            let obj = switch_range_to_integer_strategy(list);
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                return;
            }
            w_list_delslice(obj, start, end);
            return;
        }
        ListStrategy::CPy => {
            let obj = switch_to_object_strategy(list);
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                return;
            }
            w_list_delslice(obj, start, end);
            return;
        }
        ListStrategy::Integer => {
            let len = list.int_items.len();
            let s = start.min(len);
            let e = end.min(len);
            if s < e {
                list.int_items.drain(s..e);
                changed = true;
            }
        }
        ListStrategy::IntOrFloat => {
            let len = list.int_items.len();
            let s = start.min(len);
            let e = end.min(len);
            if s < e {
                list.int_items.drain(s..e);
                changed = true;
            }
        }
        ListStrategy::Float => {
            let len = list.float_items.len();
            let s = start.min(len);
            let e = end.min(len);
            if s < e {
                list.float_items.drain(s..e);
                changed = true;
            }
        }
        ListStrategy::Bytes => {
            let len = list.bytes_items.len();
            let s = start.min(len);
            let e = end.min(len);
            if s < e {
                list.bytes_items.drain(s..e);
                changed = true;
            }
        }
        ListStrategy::Ascii => {
            let len = list.ascii_items.len();
            let s = start.min(len);
            let e = end.min(len);
            if s < e {
                list.ascii_items.drain(s..e);
                changed = true;
            }
        }
        ListStrategy::Object => {
            let len = list.length_relaxed();
            let s = start.min(len);
            let e = end.min(len);
            if s < e {
                list.object_drain(s..e);
                changed = true;
            }
        }
    }
    if changed {
        // Object storage can cross the before-move safepoint.  The scope's
        // slot, not the pre-barrier `&mut`, names the live list afterwards.
        let obj = roots.get(obj_slot);
        if (*(obj as *const W_ListObject)).live_len() == 0 {
            // [3.15-spec] `list_ass_slice_lock_held`: `Py_SIZE(a) + d == 0` is `list_clear`.
            w_list_clear(obj);
        } else {
            sync_physical_after_len_change(obj, obj_slot, old_size);
        }
    }
}

/// `AbstractUnwrappedStrategy.deleteslice` compaction (`listobject.py`):
/// `items[j - discard] = items[j]`, then the tail move. The caller truncates
/// `n - slicelength` afterwards (`del items[n - slicelength:]`).
///
/// Uses the strategy `ll_getitem_fast` / `ll_setitem_fast` leaves rather than
/// a generic `*mut T` helper: Charon types that pointer as Int while
/// `typed_items_block_items_base` is a Ref.
macro_rules! deleteslice_compact_loop {
    ($list:expr, $n:expr, $start:expr, $step:expr, $slicelength:expr, $get:expr, $set:expr) => {{
        let mut i = $start;
        let mut discard: i64 = 1;
        while discard < $slicelength {
            let mut j = i.wrapping_add(1);
            i = i.wrapping_add($step);
            while j < i {
                let v = $get($list, j as usize);
                $set($list, j.wrapping_sub(discard) as usize, v);
                j = j.wrapping_add(1);
            }
            discard = discard.wrapping_add(1);
        }
        let mut j = i.wrapping_add(1);
        while j < $n as i64 {
            let v = $get($list, j as usize);
            $set($list, j.wrapping_sub($slicelength) as usize, v);
            j = j.wrapping_add(1);
        }
    }};
}

unsafe fn bytes_setitem_fast(
    l: &mut W_ListObject,
    index: usize,
    item: *const crate::bytesobject::BytesBlock,
) {
    let block = l.bytes_items.block;
    debug_assert!(!block.is_null(), "setarrayitem_gc on a null ItemsBlock");
    crate::gc_hook::try_gc_write_barrier_from_array(block as crate::gc_hook::GCREF, index);
    l.bytes_items[index] = item;
}

/// `ListStrategy.deleteslice` / `AbstractUnwrappedStrategy.deleteslice`
/// (`listobject.py`). `W_ListObject.descr_delitem` calls this for every
/// slice, including `step == 1`. Empty/Size is a no-op; Range materialises
/// then recurses.
///
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_deleteslice(obj: PyObjectRef, start: i64, step: i64, slicelength: i64) {
    let roots = crate::gc_roots::push_roots();
    let obj_slot = roots.base();
    let obj = roots.pin_root(obj);
    let list = &mut *(obj as *mut W_ListObject);
    match list.strategy {
        // EmptyListStrategy.deleteslice is a no-op (`pass`).
        ListStrategy::Empty => return,
        ListStrategy::Size => {
            // [3.15-spec] `list_ass_slice_lock_held`: `Py_SIZE(a) + d == 0` is `list_clear`.
            if step == 1 {
                w_list_clear(roots.get(obj_slot));
            }
            return;
        }
        ListStrategy::SimpleRange | ListStrategy::Range => {
            let obj = switch_range_to_integer_strategy(list);
            w_list_deleteslice(obj, start, step, slicelength);
            return;
        }
        ListStrategy::CPy => {
            let obj = switch_to_object_strategy(list);
            if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
                return;
            }
            w_list_deleteslice(obj, start, step, slicelength);
            return;
        }
        _ => {}
    }
    if slicelength == 0 {
        return;
    }
    // [3.15-spec] `list_ass_subscript_lock_held` hands only `step == 1` to
    // `list_ass_slice_lock_held` (whose empty result is `list_clear`); a
    // negative step normalised to 1 takes the extended-slice deletion, which
    // ends in `list_resize(self, Py_SIZE(self))`.
    let ass_slice = step == 1;
    let mut start = start;
    let mut step = step;
    if step < 0 {
        start = start.wrapping_add(step.wrapping_mul(slicelength.wrapping_sub(1)));
        step = step.wrapping_neg();
    }
    if ass_slice {
        debug_assert!(start >= 0);
        if slicelength > 0 {
            w_list_delslice(
                roots.get(obj_slot),
                start as usize,
                start.wrapping_add(slicelength) as usize,
            );
        }
        return;
    }
    let list = &mut *(roots.get(obj_slot) as *mut W_ListObject);
    let old_size = list.live_len();
    match list.strategy {
        ListStrategy::Empty | ListStrategy::Size => return,
        ListStrategy::SimpleRange | ListStrategy::Range => {
            unreachable!("RangeListStrategy.deleteslice already switched to Integer")
        }
        ListStrategy::CPy => unreachable!("CPyListStrategy.deleteslice already switched to Object"),
        ListStrategy::Integer | ListStrategy::IntOrFloat => {
            let n = list.int_items.len();
            deleteslice_compact_loop!(
                list,
                n,
                start,
                step,
                slicelength,
                ll_list_int_getitem_fast,
                ll_list_int_setitem_fast
            );
            list.int_items.drain((n - slicelength as usize)..n);
        }
        ListStrategy::Float => {
            let n = list.float_items.len();
            deleteslice_compact_loop!(
                list,
                n,
                start,
                step,
                slicelength,
                ll_list_float_getitem_fast,
                ll_list_float_setitem_fast
            );
            list.float_items.drain((n - slicelength as usize)..n);
        }
        ListStrategy::Bytes => {
            let n = list.bytes_items.len();
            deleteslice_compact_loop!(
                list,
                n,
                start,
                step,
                slicelength,
                ll_list_bytes_getitem_fast,
                bytes_setitem_fast
            );
            list.bytes_items.drain((n - slicelength as usize)..n);
        }
        ListStrategy::Ascii => {
            let n = list.ascii_items.len();
            deleteslice_compact_loop!(
                list,
                n,
                start,
                step,
                slicelength,
                ll_list_ascii_getitem_fast,
                ll_list_ascii_setitem_fast
            );
            list.ascii_items.drain((n - slicelength as usize)..n);
        }
        ListStrategy::Object => {
            let n = list.length_relaxed();
            deleteslice_compact_loop!(
                list,
                n,
                start,
                step,
                slicelength,
                ll_list_obj_getitem_fast,
                ll_list_obj_setitem_fast
            );
            list.object_drain((n - slicelength as usize)..n);
        }
    }
    sync_physical_after_len_change(roots.get(obj_slot), obj_slot, old_size);
}

/// Outcome of `W_ListObject.find_or_count` fast path. Mirrors the
/// short-circuit return in `IntegerListStrategy.find_or_count`
/// (listobject.py) and `FloatListStrategy.find_or_count` — when the
/// strategy + needle type match, the typed pool is scanned in place.
/// Otherwise `NeedsGeneric` signals that the caller (pyre-interpreter)
/// must run `ListStrategy.find_or_count`'s generic `space.eq_w` loop.
pub enum ListFindFast {
    /// Fast path applicable, item found at this index (find mode).
    Found(i64),
    /// Fast path applicable, count matched this many times (count mode).
    Count(i64),
    /// Fast path applicable but item not present (find mode).
    NotFound,
    /// Strategy/item type mismatch; caller must run generic eq_w loop.
    NeedsGeneric,
}

/// Typed fast-path for `W_ListObject.find_or_count`. Handles
/// `IntegerListStrategy.find_or_count` (listobject.py) and
/// `FloatListStrategy.find_or_count` (listobject.py) fast paths
/// only. Callers must handle `NeedsGeneric` via the interpreter-level
/// `ListStrategy.find_or_count` which runs the `space.eq_w` loop.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_find_or_count_fast(
    obj: PyObjectRef,
    w_item: PyObjectRef,
    start: i64,
    stop: i64,
    count: bool,
) -> ListFindFast {
    let list = &*(obj as *const W_ListObject);
    match list.strategy {
        // listobject.py EmptyListStrategy.find_or_count: returns
        // `0` in count mode and raises ValueError otherwise. Map the
        // ValueError to NotFound for the find case.
        ListStrategy::Empty | ListStrategy::Size => {
            if count {
                ListFindFast::Count(0)
            } else {
                ListFindFast::NotFound
            }
        }
        ListStrategy::SimpleRange | ListStrategy::Range if is_plain_int1(w_item) => {
            let target = if is_int(w_item) {
                w_int_get_value(w_item)
            } else {
                i64::try_from(w_long_get_value(w_item)).unwrap_or(0)
            };
            let length = range_list_length(list) as i64;
            let (range_start, step) = range_list_start_step(list);
            let delta = (target as i128) - (range_start as i128);
            let step128 = step as i128;
            let candidate = if step128 != 0 && delta % step128 == 0 {
                let index = delta / step128;
                (index >= 0 && index < length as i128).then_some(index as i64)
            } else {
                None
            };
            if let Some(index) = candidate.filter(|&index| start <= index && index < stop) {
                if count {
                    ListFindFast::Count(1)
                } else {
                    ListFindFast::Found(index)
                }
            } else if count {
                ListFindFast::Count(0)
            } else {
                ListFindFast::NotFound
            }
        }
        // listobject.py IntegerListStrategy.find_or_count: fast path
        // when `is_plain_int1(w_obj)`, else fall back to generic.
        ListStrategy::Integer if is_plain_int1(w_item) => {
            let target = if is_int(w_item) {
                w_int_get_value(w_item)
            } else {
                i64::try_from(w_long_get_value(w_item)).unwrap_or(0)
            };
            let items = list.int_items.as_slice();
            let stop = stop.min(items.len() as i64);
            let mut result: i64 = 0;
            let mut i = start.max(0);
            while i < stop {
                if items[i as usize] == target {
                    if count {
                        result += 1;
                    } else {
                        return ListFindFast::Found(i);
                    }
                }
                i += 1;
            }
            if count {
                ListFindFast::Count(result)
            } else {
                ListFindFast::NotFound
            }
        }
        // listobject.py FloatListStrategy.find_or_count → base.
        ListStrategy::Float if is_float_strategy_item(w_item) => {
            let target = w_float_get_value(w_item);
            let items = list.float_items.as_slice();
            let stop = stop.min(items.len() as i64);
            let mut result: i64 = 0;
            let mut i = start.max(0);
            while i < stop {
                let matches = items[i as usize] == target;
                if matches {
                    if count {
                        result += 1;
                    } else {
                        return ListFindFast::Found(i);
                    }
                }
                i += 1;
            }
            if count {
                ListFindFast::Count(result)
            } else {
                ListFindFast::NotFound
            }
        }
        // listobject.py IntOrFloatListStrategy._safe_find_or_count:
        // compare raw longlongs first (same NaN payload), then decoded
        // numeric values (0 == -0.0 and 42 == 42.0).
        ListStrategy::IntOrFloat => {
            let Some(target) = int_or_float_encode_item(w_item) else {
                return ListFindFast::NeedsGeneric;
            };
            let target_float = int_or_float_as_float(target);
            let items = list.int_items.as_slice();
            let stop = stop.min(items.len() as i64);
            let mut result = 0i64;
            let mut i = start.max(0);
            while i < stop {
                let value = items[i as usize];
                if value == target || int_or_float_as_float(value) == target_float {
                    if count {
                        result += 1;
                    } else {
                        return ListFindFast::Found(i);
                    }
                }
                i += 1;
            }
            if count {
                ListFindFast::Count(result)
            } else {
                ListFindFast::NotFound
            }
        }
        _ => ListFindFast::NeedsGeneric,
    }
}

/// Current list strategy.  `obj` must be a live `W_ListObject`.
pub unsafe fn w_list_strategy(obj: PyObjectRef) -> ListStrategy {
    (*(obj as *const W_ListObject)).strategy
}

/// `IntegerListStrategy.getitems_int` and
/// `BaseRangeListStrategy.getitems_int`. `ListStrategy.getitems_int` is
/// `None`. An empty typed list is `Some([])`.
///
/// # Safety
/// `obj` must be a live `W_ListObject`.
pub unsafe fn w_list_getitems_int(obj: PyObjectRef) -> Option<Vec<i64>> {
    if obj.is_null() {
        return None;
    }
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _guard = w_list_lock(obj);
    let list = &*(crate::gc_roots::shadow_stack_get(obj_slot) as *const W_ListObject);
    match list.strategy {
        // Read by index: the typed array is inline in the list, and
        // `rewrite_op_getsubstruct` refuses its address in a GC container.
        ListStrategy::Integer => {
            let length = ll_list_int_length(list);
            let mut items = Vec::with_capacity(length);
            let mut index = 0;
            while index < length {
                items.push(ll_list_int_getitem_fast(list, index));
                index += 1;
            }
            Some(items)
        }
        ListStrategy::SimpleRange | ListStrategy::Range => Some(range_list_values(list)),
        _ => None,
    }
}

/// `BytesListStrategy.getitems_bytes`. `None` for every other strategy,
/// including an empty `EmptyListStrategy`. An emptied bytes list stays
/// `BytesListStrategy` and answers `Some([])`.
///
/// # Safety
/// `obj` must be a live `W_ListObject`.
pub unsafe fn w_list_getitems_bytes(
    obj: PyObjectRef,
) -> Option<Vec<*const crate::bytesobject::BytesBlock>> {
    if obj.is_null() {
        return None;
    }
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _guard = w_list_lock(obj);
    let list = &*(crate::gc_roots::shadow_stack_get(obj_slot) as *const W_ListObject);
    if list.strategy == ListStrategy::Bytes {
        // Read by index, as in [`w_list_getitems_int`].
        let length = ll_list_bytes_length(list);
        let mut items = Vec::with_capacity(length);
        let mut index = 0;
        while index < length {
            items.push(ll_list_bytes_getitem_fast(list, index));
            index += 1;
        }
        Some(items)
    } else {
        None
    }
}

/// `AsciiListStrategy.getitems_ascii`. Same empty-list rule as
/// [`w_list_getitems_bytes`].
///
/// # Safety
/// `obj` must be a live `W_ListObject`.
pub unsafe fn w_list_getitems_ascii(
    obj: PyObjectRef,
) -> Option<Vec<*const crate::unicodeobject::UnicodeValueStorage>> {
    if obj.is_null() {
        return None;
    }
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let _guard = w_list_lock(obj);
    let list = &*(crate::gc_roots::shadow_stack_get(obj_slot) as *const W_ListObject);
    if list.strategy == ListStrategy::Ascii {
        // Read by index, as in [`w_list_getitems_int`].
        let length = ll_list_ascii_length(list);
        let mut items = Vec::with_capacity(length);
        let mut index = 0;
        while index < length {
            items.push(ll_list_ascii_getitem_fast(list, index));
            index += 1;
        }
        Some(items)
    } else {
        None
    }
}

/// True when `EmptyListStrategy._extend_from_iterable` may replace storage.
/// `SizeListStrategy` inherits that method.
unsafe fn list_strategy_is_empty_or_size(obj: PyObjectRef) -> bool {
    matches!(
        (*(obj as *const W_ListObject)).strategy,
        ListStrategy::Empty | ListStrategy::Size
    )
}

/// Drop a `SizeListStrategy` hint and publish `strategy`.
///
/// `list_object_custom_trace` forwards `items` for `Size`, `SimpleRange`,
/// and `Range`. The new strategy does not, so the hint must not stay in
/// the slot.
unsafe fn publish_empty_list_strategy(obj_slot: usize, strategy: ListStrategy) {
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    list.items = std::ptr::null_mut();
    list.strategy = strategy;
    list_write_barrier(obj);
}

/// Publish a freshly allocated scalar items array into a rooted list.
///
/// The allocation that produced `fresh` may have moved the owner, and dropping
/// the outgoing array inside `install` is another GC operation. Pin the new
/// block, reload the owner before touching its interior field, reload the block
/// afterwards, then remember an old owner that now points at a young array.
unsafe fn install_rooted_int_items(obj_slot: usize, mut fresh: IntArray) {
    let fresh_slot = fresh.pin_block();
    fresh.reload_block(fresh_slot);
    let fresh = std::mem::ManuallyDrop::new(fresh);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    let old = list.int_items.block;
    let old_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(old as crate::PyObjectRef);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    list.int_items.block = crate::gc_roots::shadow_stack_get(fresh_slot) as *mut TypedItemsBlock;
    list.int_items.set_len(fresh.len());
    crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
    let old = crate::gc_roots::shadow_stack_get(old_slot) as *mut TypedItemsBlock;
    crate::object_array::dealloc_typed_items_block(old);
}

/// [`install_rooted_int_items`] for `GcArray(Float)`.
unsafe fn install_rooted_float_items(obj_slot: usize, mut fresh: FloatArray) {
    let fresh_slot = fresh.pin_block();
    fresh.reload_block(fresh_slot);
    let fresh = std::mem::ManuallyDrop::new(fresh);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    let old = list.float_items.block;
    let old_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(old as crate::PyObjectRef);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    list.float_items.block = crate::gc_roots::shadow_stack_get(fresh_slot) as *mut TypedItemsBlock;
    list.float_items.set_len(fresh.len());
    crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
    let old = crate::gc_roots::shadow_stack_get(old_slot) as *mut TypedItemsBlock;
    crate::object_array::dealloc_typed_items_block(old);
}

/// True when `donor` is a view into `receiver`'s storage (including
/// `list[i:j] = list` where the donor is the receiver itself).
fn donor_slice_aliases_receiver<T>(receiver: &[T], donor: &[T]) -> bool {
    if donor.is_empty() || receiver.is_empty() {
        return false;
    }
    let r_start = receiver.as_ptr() as usize;
    let r_end = r_start + receiver.len() * std::mem::size_of::<T>();
    let d = donor.as_ptr() as usize;
    d >= r_start && d < r_end
}

unsafe fn splice_rooted_int_items(
    obj_slot: usize,
    start: usize,
    remove_count: usize,
    values: &[i64],
) -> bool {
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &*(obj as *const W_ListObject);
    let removed = remove_count.min(list.int_items.len().saturating_sub(start));
    let new_len = list.int_items.len() - removed + values.len();
    let must_grow = new_len > list.int_items.heap_capacity();
    // Grow is `alloc_typed_items_block` (collects); a borrowed donor slice
    // into a nursery block would go stale. Overlap with the receiver is
    // `copy_from_slice` UB even without a malloc. Copy only those paths;
    // `_ll_list_resize_ge` overallocates (`rlist.py`).
    let owned;
    let src: &[i64] =
        if must_grow || donor_slice_aliases_receiver(list.int_items.as_slice(), values) {
            owned = values.to_vec();
            &owned
        } else {
            values
        };
    if must_grow {
        ll_list_int_resize_hint_really(obj, new_len as i64, true);
        if crate::gc_hook::gc_alloc_failed_pending() {
            return false;
        }
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    list.int_items.splice(start, remove_count, src);
    !crate::gc_hook::gc_alloc_failed_pending()
}

unsafe fn splice_rooted_float_items(
    obj_slot: usize,
    start: usize,
    remove_count: usize,
    values: &[f64],
) -> bool {
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &*(obj as *const W_ListObject);
    let removed = remove_count.min(list.float_items.len().saturating_sub(start));
    let new_len = list.float_items.len() - removed + values.len();
    let must_grow = new_len > list.float_items.heap_capacity();
    let owned;
    let src: &[f64] =
        if must_grow || donor_slice_aliases_receiver(list.float_items.as_slice(), values) {
            owned = values.to_vec();
            &owned
        } else {
            values
        };
    if must_grow {
        ll_list_float_resize_hint_really(obj, new_len as i64, true);
        if crate::gc_hook::gc_alloc_failed_pending() {
            return false;
        }
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let list = &mut *(obj as *mut W_ListObject);
    list.float_items.splice(start, remove_count, src);
    !crate::gc_hook::gc_alloc_failed_pending()
}

/// Install `IntegerListStrategy` over `EmptyListStrategy` or
/// `SizeListStrategy`. Returns false when the list already has another
/// strategy. Caller holds no list lock; this acquires it.
///
/// The block is built and pinned before the stripe. `IntArray::pin_block`
/// is the bracket for a movable nursery block that is not yet stored: a
/// contended `w_list_lock` parks in `before_external_block`, where a minor
/// collection can relocate or reclaim an unrooted block. Allocation stays
/// outside the lock so a collection cannot wait on this stripe.
///
/// # Safety
/// `obj` must be a live `W_ListObject`.
pub unsafe fn w_list_install_int_items(obj: PyObjectRef, values: &[i64]) -> bool {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let fresh = if values.is_empty() {
        IntArray::empty()
    } else {
        IntArray::from_vec(values.to_vec())
    };
    if crate::gc_hook::gc_alloc_failed_pending() && fresh.block.is_null() {
        return false;
    }
    let fresh_slot = fresh.pin_block();
    let _guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    if !list_strategy_is_empty_or_size(obj) {
        return false;
    }
    let mut fresh = fresh;
    fresh.reload_block(fresh_slot);
    install_rooted_int_items(obj_slot, fresh);
    publish_empty_list_strategy(obj_slot, ListStrategy::Integer);
    // `list_extend_set`: `list_resize` from empty (2 → 8), not
    // `list_preallocate_exact`.
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let n = (*(obj as *const W_ListObject)).live_len();
    let target = crate::object_array::list_resize_new_allocated(0, n as i64) as usize;
    let _ = publish_physical_capacity(obj, obj_slot, target);
    true
}

/// Install `BytesListStrategy` over an empty or size list. `values` are
/// the shared `bytes` blocks (`byteslist[:]` copies the list of refs).
/// An empty slice still installs the strategy.
///
/// Same pin-before-lock bracket as [`w_list_install_int_items`]. The items
/// block may be young (`alloc_list_items_block_gc`), so the pin is what
/// `w_list_init_items` puts around its block before `w_list_lock`.
///
/// # Safety
/// `obj` must be a live `W_ListObject`. Each pointer in `values` must be
/// a live `BytesBlock` or the slice must be empty.
pub unsafe fn w_list_install_bytes_items(
    obj: PyObjectRef,
    values: &[*const crate::bytesobject::BytesBlock],
) -> bool {
    let _roots = crate::gc_roots::push_roots();
    let mut published = Vec::with_capacity(1 + values.len());
    published.push(obj);
    for &value in values {
        published.push(value as PyObjectRef);
    }
    let base = crate::gc_roots::publish_roots(&published);
    crate::gc_roots::normalize_roots(base, published.len());
    // Outer `publish_roots` already holds `obj` and every block. A nested
    // `with_roots!` rewinds those slots (same class as sequential
    // `fsencode` scopes), so `from_vec` would see stale block pointers.
    // Same order as `w_list_install_int_items`: `from_vec` then `pin_block`.
    let fresh = if values.is_empty() {
        BytesArray::empty()
    } else {
        let mut live = Vec::with_capacity(values.len());
        for index in 0..values.len() {
            live.push(crate::gc_roots::shadow_stack_get(base + 1 + index)
                as *const crate::bytesobject::BytesBlock);
        }
        BytesArray::from_vec(live)
    };
    if crate::gc_hook::gc_alloc_failed_pending() && fresh.block.is_null() {
        return false;
    }
    let fresh_slot = fresh.pin_block();
    let obj = crate::gc_roots::shadow_stack_get(base);
    let _guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(base);
    if !list_strategy_is_empty_or_size(obj) {
        return false;
    }
    let mut fresh = fresh;
    fresh.reload_block(fresh_slot);
    let (block, len) = fresh.into_raw_parts();
    let _ = W_ListObject::install_bytes_items(crate::gc_roots::shadow_stack_get(base), block, len);
    publish_empty_list_strategy(base, ListStrategy::Bytes);
    // Same `list_resize` as [`w_list_install_int_items`].
    let obj = crate::gc_roots::shadow_stack_get(base);
    let n = (*(obj as *const W_ListObject)).live_len();
    let target = crate::object_array::list_resize_new_allocated(0, n as i64) as usize;
    let _ = publish_physical_capacity(obj, base, target);
    true
}

/// Install `AsciiListStrategy` over an empty or size list.
///
/// The list and every rstr are one `publish_roots` before
/// `normalize_roots`. A copied `listview_ascii` slice is not a root, and
/// `alloc_utf8_payload` rstrs are nursery, so `pin_root` of the list
/// alone would move them before `UnicodeArray::from_vec`. The block is
/// pinned before `w_list_lock`, same as [`w_list_install_bytes_items`].
///
/// # Safety
/// `obj` must be a live `W_ListObject`. Each pointer in `values` must be
/// a live rstr or the slice must be empty.
pub unsafe fn w_list_install_ascii_items(
    obj: PyObjectRef,
    values: &[*const crate::unicodeobject::UnicodeValueStorage],
) -> bool {
    let _roots = crate::gc_roots::push_roots();
    let mut published = Vec::with_capacity(1 + values.len());
    published.push(obj);
    for &value in values {
        published.push(value as PyObjectRef);
    }
    let base = crate::gc_roots::publish_roots(&published);
    crate::gc_roots::normalize_roots(base, published.len());
    let fresh = if values.is_empty() {
        UnicodeArray::empty()
    } else {
        let mut live = Vec::with_capacity(values.len());
        for index in 0..values.len() {
            live.push(crate::gc_roots::shadow_stack_get(base + 1 + index)
                as *const crate::unicodeobject::UnicodeValueStorage);
        }
        UnicodeArray::from_vec(live)
    };
    if crate::gc_hook::gc_alloc_failed_pending() && fresh.block.is_null() {
        return false;
    }
    let fresh_slot = fresh.pin_block();
    let obj = crate::gc_roots::shadow_stack_get(base);
    let _guard = w_list_lock(obj);
    let obj = crate::gc_roots::shadow_stack_get(base);
    if !list_strategy_is_empty_or_size(obj) {
        return false;
    }
    let mut fresh = fresh;
    fresh.reload_block(fresh_slot);
    let (block, len) = fresh.into_raw_parts();
    let _ = W_ListObject::install_ascii_items(crate::gc_roots::shadow_stack_get(base), block, len);
    publish_empty_list_strategy(base, ListStrategy::Ascii);
    // Same `list_resize` as [`w_list_install_int_items`].
    let obj = crate::gc_roots::shadow_stack_get(base);
    let n = (*(obj as *const W_ListObject)).live_len();
    let target = crate::object_array::list_resize_new_allocated(0, n as i64) as usize;
    let _ = publish_physical_capacity(obj, base, target);
    true
}

/// `AbstractUnwrappedStrategy.setslice` where the source has `slicelength`
/// items and both lists use one storage: `delta == 0`, so the receiver keeps
/// its block and nothing here can collect. Answers `false`, with both lists
/// untouched, when the strategies differ or the storage is not one of these.
/// # Safety
/// `obj` and `w_other` are live lists, `w_other` holds `slicelength` items,
/// `step` is positive when they are the same list, and `start + i * step` is in range of `obj` for
/// every `i < slicelength`.
pub unsafe fn w_list_setslice_same_length(
    obj: PyObjectRef,
    start: i64,
    step: i64,
    slicelength: i64,
    w_other: PyObjectRef,
) -> bool {
    let list = obj as *mut W_ListObject;
    let other = w_other as *const W_ListObject;
    if (*list).strategy != (*other).strategy {
        return false;
    }
    let len2 = slicelength as usize;
    // `items[start] = other_items[i]; start += step`. `start` is not read after
    // the last item, where the addition may wrap.
    let mut start = start;
    match (*list).strategy {
        ListStrategy::Integer | ListStrategy::IntOrFloat => {
            let other_items = (*other).int_items.as_slice().as_ptr();
            let items = (*list).int_items.as_mut_slice().as_mut_ptr();
            for i in 0..len2 {
                *items.add(start as usize) = *other_items.add(i);
                start = start.wrapping_add(step);
            }
        }
        ListStrategy::Float => {
            let other_items = (*other).float_items.as_slice().as_ptr();
            let items = (*list).float_items.as_mut_slice().as_mut_ptr();
            for i in 0..len2 {
                *items.add(start as usize) = *other_items.add(i);
                start = start.wrapping_add(step);
            }
        }
        ListStrategy::Object => {
            list_write_barrier(obj);
            for i in 0..len2 {
                let item = crate::object_array::items_block_get_ref((*other).items, i);
                items_block_set_ref((*list).items, start as usize, item);
                start = start.wrapping_add(step);
            }
        }
        _ => return false,
    }
    true
}

/// listobject.py setslice — strategy-preserving.
///
/// When replacement is a list with the same strategy, operates on typed
/// storage directly. Otherwise falls back to Object strategy.
/// `start` and `end` are already normalized (non-negative, clamped).
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_setslice(
    obj: PyObjectRef,
    start: usize,
    end: usize,
    w_other: PyObjectRef,
) -> Result<(), &'static str> {
    w_list_setslice_mode(obj, start, end, w_other, false)
}

/// `w_list_setslice` with PyPy's `jit.we_are_jitted()` value threaded to the
/// donor's `AbstractUnwrappedStrategy.getitems_copy` fallback.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_list_setslice_mode(
    obj: PyObjectRef,
    start: usize,
    end: usize,
    w_other: PyObjectRef,
    we_are_jitted: bool,
) -> Result<(), &'static str> {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    crate::gc_roots::publish_roots(&[obj, w_other]);
    crate::gc_roots::normalize_roots(root_base, 2);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let w_other = crate::gc_roots::shadow_stack_get(root_base + 1);
    let old_size = (&*(obj as *const W_ListObject)).live_len();
    let result = w_list_setslice_inner(obj, start, end, w_other, we_are_jitted);
    if result.is_ok() {
        let obj = crate::gc_roots::shadow_stack_get(root_base);
        let list = &*(obj as *const W_ListObject);
        if list.live_len() == 0 {
            // [3.15-spec] `list_ass_slice_lock_held`: `Py_SIZE(a) + d == 0` is `list_clear`.
            w_list_clear(obj);
        } else if list.live_len() != old_size {
            // `list_ass_slice` / `list_resize` when the slice length changes.
            sync_physical_after_len_change(obj, root_base, old_size);
        }
    }
    result
}

/// Leave the CPy strategy for an empty Object one, when `obj` is a list under
/// it: `W_ListObject.clear` drops the storage without reading an item.
///
/// Answers with the storage, null for a list under another strategy.  The
/// caller hands it to [`release_cpy_storage`] once the list has its new items:
/// a deallocator the release runs can change the list, and that stands.
unsafe fn detach_cpy_storage(obj: PyObjectRef) -> *mut CPyListStorage {
    let list = &mut *(obj as *mut W_ListObject);
    if list.strategy != ListStrategy::CPy {
        return std::ptr::null_mut();
    }
    let storage = cpy_list_storage(list);
    list.items = crate::object_array::ll_prebuilt_empty_items_block();
    list.set_length_relaxed(0);
    list.strategy = ListStrategy::Object;
    storage
}

/// `CPyListStorage.__del__` of what [`detach_cpy_storage`] answered.
#[majit_macros::dont_look_inside]
unsafe fn release_cpy_storage(storage: *mut CPyListStorage) {
    if let Some(release) = CPY_LIST_RELEASE_HOOK.get()
        && !storage.is_null()
    {
        release(storage);
    }
}

/// Leave the CPy strategy, when `obj` is a list under it.  `false` when an
/// item cannot be made or has no room, with what that raised pending.
///
/// # Safety
/// `obj` must be a live object.
#[majit_macros::dont_look_inside]
pub unsafe fn take_back_cpy_items(obj: PyObjectRef) -> bool {
    if !is_list(obj) || (*(obj as *const W_ListObject)).strategy != ListStrategy::CPy {
        return true;
    }
    let switched = switch_to_object_strategy(&mut *(obj as *mut W_ListObject));
    !(crate::gc_hook::gc_alloc_failed_pending() && switched.is_null())
}

/// [`take_back_cpy_items`] under the list's lock.
///
/// # Safety
/// `obj` must point to a valid object.
pub unsafe fn w_list_take_back_cpy_items(obj: PyObjectRef) -> bool {
    let roots = crate::gc_roots::push_roots();
    let obj_slot = roots.base();
    let obj = roots.pin_root(obj);
    let _list_guard = w_list_lock(obj);
    take_back_cpy_items(roots.get(obj_slot))
}

unsafe fn w_list_setslice_inner(
    obj: PyObjectRef,
    start: usize,
    end: usize,
    w_other: PyObjectRef,
    we_are_jitted: bool,
) -> Result<(), &'static str> {
    let _roots = crate::gc_roots::push_roots();
    let root_base = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let _ = crate::gc_roots::pin_root(w_other);
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let w_other = crate::gc_roots::shadow_stack_get(root_base + 1);
    let list = &mut *(obj as *mut W_ListObject);
    // A backwards slice (start > stop) is an empty removal, i.e. a pure
    // insertion at `start` — never a negative-length window.
    let end = end.max(start);
    if matches!(
        list.strategy,
        ListStrategy::SimpleRange | ListStrategy::Range
    ) {
        let obj = switch_range_to_integer_strategy(list);
        if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
            return Err("MemoryError");
        }
        return w_list_setslice_inner(
            obj,
            start,
            end,
            crate::gc_roots::shadow_stack_get(root_base + 1),
            we_are_jitted,
        );
    }
    if list.strategy == ListStrategy::CPy
        || (is_list(w_other) && (*(w_other as *const W_ListObject)).strategy == ListStrategy::CPy)
    {
        // `CPyListStrategy.setslice` for the receiver, and
        // `W_ListObject._temporarily_as_objects` for the source: C can hold the
        // address of the source's array, which nothing here changes.
        if !take_back_cpy_items(crate::gc_roots::shadow_stack_get(root_base)) {
            return Err("MemoryError");
        }
        let w_other = crate::gc_roots::shadow_stack_get(root_base + 1);
        if is_list(w_other) && (*(w_other as *const W_ListObject)).strategy == ListStrategy::CPy {
            let w_objectlist = cpy_list_clone(w_other);
            if w_objectlist.is_null() {
                return Err("MemoryError");
            }
            crate::gc_roots::shadow_stack_set(root_base + 1, w_objectlist);
        }
        return w_list_setslice_inner(
            crate::gc_roots::shadow_stack_get(root_base),
            start,
            end,
            crate::gc_roots::shadow_stack_get(root_base + 1),
            we_are_jitted,
        );
    }
    if is_list(w_other) {
        let other = &*(w_other as *const W_ListObject);
        // listobject.py EmptyListStrategy.setslice: adopt donor's
        // strategy and storage wholesale. start/end are 0 because list
        // is empty, so this is just "become a copy of w_other".
        if matches!(list.strategy, ListStrategy::Empty | ListStrategy::Size) {
            // EmptyListStrategy.setslice: `getstorage_copy` then assign
            // strategy/storage. That copy is `copy_into`.
            copy_into(
                crate::gc_roots::shadow_stack_get(root_base),
                crate::gc_roots::shadow_stack_get(root_base + 1),
            );
            if crate::gc_hook::gc_alloc_failed_pending() {
                return Err("MemoryError");
            }
            return Ok(());
        }
        // listobject.py/2013 IntegerListStrategy and :2096/2110
        // FloatListStrategy first generalize themselves when the donor is a
        // compatible numeric strategy, then re-dispatch the same setslice.
        if list.strategy == ListStrategy::Integer && other.strategy == ListStrategy::Range {
            let donated = range_list_values(other);
            let s = start.min(list.int_items.len());
            let e = end.min(list.int_items.len());
            if !splice_rooted_int_items(root_base, s, e - s, &donated) {
                return Err("MemoryError");
            }
            return Ok(());
        }
        if list.strategy == ListStrategy::Integer
            && matches!(
                other.strategy,
                ListStrategy::Float | ListStrategy::IntOrFloat
            )
            && integer_to_int_or_float(list as *mut W_ListObject as PyObjectRef)
        {
            return w_list_setslice_inner(obj, start, end, w_other, we_are_jitted);
        }
        if crate::gc_hook::gc_alloc_failed_pending() {
            return Err("MemoryError");
        }
        if list.strategy == ListStrategy::Float
            && matches!(
                other.strategy,
                ListStrategy::Integer | ListStrategy::IntOrFloat
            )
            && float_to_int_or_float(list as *mut W_ListObject as PyObjectRef)
        {
            return w_list_setslice_inner(obj, start, end, w_other, we_are_jitted);
        }
        if crate::gc_hook::gc_alloc_failed_pending() {
            return Err("MemoryError");
        }
        // listobject.py IntOrFloatListStrategy.setslice converts an
        // Integer/Float donor to temporary signed-longlong storage without
        // de-specialising the receiver.
        if list.strategy == ListStrategy::IntOrFloat
            && matches!(other.strategy, ListStrategy::Integer | ListStrategy::Float)
        {
            let converted: Option<Vec<i64>> = match other.strategy {
                ListStrategy::Integer => int_or_float_encode_ints(other.int_items.as_slice()),
                ListStrategy::Float => int_or_float_encode_floats(other.float_items.as_slice()),
                _ => unreachable!(),
            };
            if let Some(converted) = converted {
                let s = start.min(list.int_items.len());
                let e = end.min(list.int_items.len());
                if !splice_rooted_int_items(root_base, s, e - s, &converted) {
                    return Err("MemoryError");
                }
                return Ok(());
            }
        }
        // listobject.py: not self.list_is_correct_type(w_other) and w_other.length() != 0
        // Only switch strategy when donor is non-empty AND has different type.
        // Empty donor → pure deletion, strategy preserved.
        let other_len = w_list_len(w_other);
        if list.strategy == other.strategy || other_len == 0 {
            match list.strategy {
                ListStrategy::Empty
                | ListStrategy::Size
                | ListStrategy::SimpleRange
                | ListStrategy::Range
                | ListStrategy::CPy => unreachable!("handled above"),
                ListStrategy::Integer => {
                    let new_items = if list.strategy == other.strategy {
                        other.int_items.as_slice()
                    } else {
                        &[]
                    };
                    let s = start.min(list.int_items.len());
                    let e = end.min(list.int_items.len());
                    // RPython AbstractUnwrappedStrategy.setslice mutates the
                    // unerased typed storage directly. It copies backwards
                    // when the donor is the receiver;
                    // `splice_rooted_int_items` snapshots the donor instead.
                    if !splice_rooted_int_items(root_base, s, e - s, new_items) {
                        return Err("MemoryError");
                    }
                    return Ok(());
                }
                ListStrategy::IntOrFloat => {
                    let new_items = if list.strategy == other.strategy {
                        other.int_items.as_slice()
                    } else {
                        &[]
                    };
                    let s = start.min(list.int_items.len());
                    let e = end.min(list.int_items.len());
                    // RPython AbstractUnwrappedStrategy.setslice mutates the
                    // unerased typed storage directly. It copies backwards
                    // when the donor is the receiver;
                    // `splice_rooted_int_items` snapshots the donor instead.
                    if !splice_rooted_int_items(root_base, s, e - s, new_items) {
                        return Err("MemoryError");
                    }
                    return Ok(());
                }
                ListStrategy::Float => {
                    let new_items = if list.strategy == other.strategy {
                        other.float_items.as_slice()
                    } else {
                        &[]
                    };
                    let s = start.min(list.float_items.len());
                    let e = end.min(list.float_items.len());
                    // RPython AbstractUnwrappedStrategy.setslice mutates the
                    // unerased typed storage directly. It copies backwards
                    // when the donor is the receiver;
                    // `splice_rooted_float_items` snapshots the donor instead.
                    if !splice_rooted_float_items(root_base, s, e - s, new_items) {
                        return Err("MemoryError");
                    }
                    return Ok(());
                }
                ListStrategy::Bytes => {
                    let obj = crate::gc_roots::shadow_stack_get(root_base);
                    let w_other = crate::gc_roots::shadow_stack_get(root_base + 1);
                    let list = &*(obj as *const W_ListObject);
                    let other = &*(w_other as *const W_ListObject);
                    let donates = list.strategy == other.strategy;
                    let s = start.min(list.bytes_items.len());
                    let e = end.min(list.bytes_items.len());
                    if obj == w_other {
                        let mut values = list.bytes_items.to_vec();
                        let donated = values.clone();
                        values.splice(s..e, donated);
                        let fresh = BytesArray::from_vec(values);
                        if crate::gc_hook::gc_alloc_failed_pending() {
                            return Err("MemoryError");
                        }
                        let (block, len) = fresh.into_raw_parts();
                        // `from_vec` can collect.
                        let obj = crate::gc_roots::shadow_stack_get(root_base);
                        W_ListObject::install_bytes_items(obj, block, len);
                        return Ok(());
                    }
                    // `splice` may not publish a fresh block itself, so the
                    // room it needs is reserved through the list first.  The
                    // grow collects, so the donor slice is taken after it.
                    let donated = if donates { other.bytes_items.len() } else { 0 };
                    let grown = list.bytes_items.len() - (e - s) + donated;
                    if grown > list.bytes_items.heap_capacity() {
                        W_ListObject::bytes_grow(obj, grown);
                        if crate::gc_hook::gc_alloc_failed_pending() {
                            return Err("MemoryError");
                        }
                    }
                    let obj = crate::gc_roots::shadow_stack_get(root_base);
                    let w_other = crate::gc_roots::shadow_stack_get(root_base + 1);
                    let list = &mut *(obj as *mut W_ListObject);
                    let other = &*(w_other as *const W_ListObject);
                    let new_items = if donates {
                        other.bytes_items.as_slice()
                    } else {
                        &[]
                    };
                    list.bytes_items.splice(s, e - s, new_items);
                    if crate::gc_hook::gc_alloc_failed_pending() {
                        return Err("MemoryError");
                    }
                    return Ok(());
                }
                ListStrategy::Ascii => {
                    let obj = crate::gc_roots::shadow_stack_get(root_base);
                    let w_other = crate::gc_roots::shadow_stack_get(root_base + 1);
                    let list = &*(obj as *const W_ListObject);
                    let other = &*(w_other as *const W_ListObject);
                    let donates = list.strategy == other.strategy;
                    let s = start.min(list.ascii_items.len());
                    let e = end.min(list.ascii_items.len());
                    if obj == w_other {
                        let mut values = list.ascii_items.to_vec();
                        let donated = values.clone();
                        values.splice(s..e, donated);
                        let fresh = UnicodeArray::from_vec(values);
                        if crate::gc_hook::gc_alloc_failed_pending() {
                            return Err("MemoryError");
                        }
                        let (block, len) = fresh.into_raw_parts();
                        // `from_vec` can collect.
                        let obj = crate::gc_roots::shadow_stack_get(root_base);
                        W_ListObject::install_ascii_items(obj, block, len);
                        return Ok(());
                    }
                    let donated = if donates { other.ascii_items.len() } else { 0 };
                    let grown = list.ascii_items.len() - (e - s) + donated;
                    if grown > list.ascii_items.heap_capacity() {
                        W_ListObject::ascii_grow(obj, grown);
                        if crate::gc_hook::gc_alloc_failed_pending() {
                            return Err("MemoryError");
                        }
                    }
                    let obj = crate::gc_roots::shadow_stack_get(root_base);
                    let w_other = crate::gc_roots::shadow_stack_get(root_base + 1);
                    let list = &mut *(obj as *mut W_ListObject);
                    let other = &*(w_other as *const W_ListObject);
                    let new_items = if donates {
                        other.ascii_items.as_slice()
                    } else {
                        &[]
                    };
                    list.ascii_items.splice(s, e - s, new_items);
                    if crate::gc_hook::gc_alloc_failed_pending() {
                        return Err("MemoryError");
                    }
                    return Ok(());
                }
                ListStrategy::Object => {
                    // AbstractUnwrappedStrategy.setslice (listobject.py):
                    // `items += [none]*delta` / `del items[start:start+delta]`
                    // then `items[start] = other_items[i]`. `object_splice`
                    // is that rlist grow + `ll_arraymove` + `ll_setitem_fast`.
                    let obj = crate::gc_roots::shadow_stack_get(root_base);
                    let w_other = crate::gc_roots::shadow_stack_get(root_base + 1);
                    let list = &*(obj as *const W_ListObject);
                    let other = &*(w_other as *const W_ListObject);
                    let s = start.min(list.length_relaxed());
                    let e = end.min(list.length_relaxed());
                    let donated = if obj == w_other {
                        list.object_to_vec()
                    } else if other.strategy == ListStrategy::Object {
                        other.object_to_vec()
                    } else {
                        Vec::new()
                    };
                    let obj = crate::gc_roots::shadow_stack_get(root_base);
                    let list = &mut *(obj as *mut W_ListObject);
                    list.object_splice(s, e - s, &donated);
                    if crate::gc_hook::gc_alloc_failed_pending() {
                        return Err("MemoryError");
                    }
                    return Ok(());
                }
            }
        }
    }
    // listobject.py:1751-1753: strategies differ and donor is non-empty →
    // switch to object strategy, then splice as objects.
    let new_items: Vec<PyObjectRef> = if is_list(w_other) {
        let other = &*(w_other as *const W_ListObject);
        temporarily_as_objects(other, we_are_jitted)
    } else {
        return Err("non-list iterable");
    };
    if crate::gc_hook::gc_alloc_failed_pending() {
        return Err("MemoryError");
    }
    let _new_item_roots = crate::gc_roots::push_roots();
    let new_item_base = crate::gc_roots::shadow_stack_len();
    crate::gc_roots::publish_roots(&new_items);
    crate::gc_roots::normalize_roots(new_item_base, new_items.len());
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let list = &mut *(obj as *mut W_ListObject);
    let obj = switch_to_object_strategy(list);
    if crate::gc_hook::gc_alloc_failed_pending() && obj.is_null() {
        return Err("MemoryError");
    }
    let mut rooted_new_items = Vec::with_capacity(new_items.len());
    for i in 0..new_items.len() {
        rooted_new_items.push(crate::gc_roots::shadow_stack_get(new_item_base + i));
    }
    let obj = crate::gc_roots::shadow_stack_get(root_base);
    let list = &mut *(obj as *mut W_ListObject);
    let s = start.min(list.length_relaxed());
    let e = end.min(list.length_relaxed());
    list.object_splice(s, e - s, &rooted_new_items);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return Err("MemoryError");
    }
    Ok(())
}

#[majit_macros::dont_look_inside]
pub extern "C" fn jit_list_append(list: PyObjectRef, item: PyObjectRef) {
    unsafe { w_list_append(list, item) };
}

#[majit_macros::dont_look_inside]
pub extern "C" fn jit_list_getitem(list: PyObjectRef, index: i64) -> PyObjectRef {
    unsafe {
        match w_list_getitem(list, index) {
            Some(value) => value,
            None => {
                if crate::gc_hook::gc_alloc_failed_pending() {
                    crate::PY_NULL
                } else {
                    panic!("list index out of range in JIT")
                }
            }
        }
    }
}

#[majit_macros::dont_look_inside]
pub extern "C" fn jit_list_setitem(list: PyObjectRef, index: i64, value: PyObjectRef) -> i64 {
    unsafe {
        if !w_list_setitem(list, index, value) {
            if crate::gc_hook::gc_alloc_failed_pending() {
                return 0;
            }
            panic!("list assignment index out of range in JIT");
        }
    }
    0
}

#[majit_macros::dont_look_inside]
pub extern "C" fn jit_list_reverse(list: PyObjectRef) -> i64 {
    unsafe { w_list_reverse(list) };
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intobject::w_int_new;
    use crate::object_array::alloc_typed_items_block_nursery;

    /// `typedef.py _getusercls(W_ListObject)`: a subclass instance is
    /// `W_ListObjectUser` carrying `LIST_USER_TYPE`.
    #[test]
    fn list_subclass_instance_carries_user_typeptr() {
        assert_eq!(
            W_LIST_OBJECT_SIZE,
            std::mem::offset_of!(W_ListObject, ascii_items) + std::mem::size_of::<UnicodeArray>()
        );
        assert_eq!(
            W_LIST_USER_OBJECT_SIZE,
            W_LIST_OBJECT_SIZE
                + std::mem::size_of::<usize>()
                + std::mem::size_of::<*mut ItemsBlock>()
        );
        let obj = w_list_allocate_instance(get_instantiate(&LIST_TYPE));
        unsafe {
            assert!(std::ptr::eq((*obj).ob_type, &LIST_TYPE));
        }
        let obj = w_list_user_new_empty(get_instantiate(&LIST_TYPE));
        unsafe {
            assert!(std::ptr::eq((*obj).ob_type, &LIST_USER_TYPE));
            assert!(crate::pyobject::is_list(obj));
            assert!(!crate::pyobject::is_exact_type(obj, &LIST_TYPE));
            assert_eq!(w_list_len(obj), 0);
        }
    }

    #[test]
    fn list_lock_handle_releases_one_recursive_level() {
        static FAMILY: crate::objlock::LockFamily = crate::objlock::LockFamily::new();
        let key = 0usize;
        let outer = unsafe {
            crate::objlock::ObjectLockGuard::from_word(FAMILY.acquire_unconditionally(key))
        };
        let inner = unsafe {
            crate::objlock::ObjectLockGuard::from_word(FAMILY.acquire_unconditionally(key))
        };
        assert_eq!(outer.word(), inner.word());
        drop(inner);
        let lock = FAMILY.stripe(key);
        assert!(lock.is_owned_by_current_thread());
        assert!(
            !std::thread::spawn(|| lock.try_lock().is_some())
                .join()
                .unwrap()
        );
        drop(outer);
        assert!(!lock.is_owned_by_current_thread());
        assert!(
            std::thread::spawn(|| lock.try_lock().is_some())
                .join()
                .unwrap()
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn residual_rgc_array_helpers_are_published() {
        let module = module_path!().trim_end_matches("::tests");
        let mut published = Vec::new();
        majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| published.push(desc.path));
        for leaf in [
            "ll_arrayclear_i1",
            "ll_arrayclear_i2",
            "ll_arrayclear_i4",
            "ll_arrayclear_i8",
            "ll_arrayclear_f",
            "ll_arrayclear_s",
            "ll_arrayclear_r",
            "ll_arrayfill_i1",
            "ll_arrayfill_i2",
            "ll_arrayfill_i4",
            "ll_arrayfill_i8",
            "ll_arrayfill_f",
            "ll_arrayfill_s",
            "ll_arrayfill_r",
        ] {
            let path = format!("{module}::{leaf}");
            assert!(
                published.contains(&path.as_str()),
                "{path} is not published"
            );
        }
    }

    #[test]
    fn ll_arrayfill_i8_then_ll_arrayclear_i8() {
        if majit_gc::gc_allocator_installed() {
            return;
        }
        unsafe {
            let block = alloc_typed_items_block_nursery(3, 0);
            ll_arrayfill_i8(block as usize as i64, 7);
            let base = typed_items_block_items_base(block) as *mut i64;
            assert_eq!(*base, 7);
            assert_eq!(*base.add(1), 7);
            assert_eq!(*base.add(2), 7);
            ll_arrayclear_i8(block as usize as i64);
            assert_eq!(*base, 0);
            assert_eq!(*base.add(1), 0);
            assert_eq!(*base.add(2), 0);
        }
    }

    #[test]
    fn ll_arrayfill_f_then_ll_arrayclear_f() {
        if majit_gc::gc_allocator_installed() {
            return;
        }
        unsafe {
            let block = alloc_typed_items_block_nursery(2, 0);
            ll_arrayfill_f(block as usize as i64, 1.5);
            let base = typed_items_block_items_base(block) as *mut f64;
            assert_eq!(*base, 1.5);
            assert_eq!(*base.add(1), 1.5);
            ll_arrayclear_f(block as usize as i64);
            assert_eq!(*base, 0.0);
            assert_eq!(*base.add(1), 0.0);
        }
    }

    #[test]
    fn ll_arrayfill_r_then_ll_arrayclear_r() {
        if majit_gc::gc_allocator_installed() {
            return;
        }
        unsafe {
            let block =
                alloc_list_items_block_gc(&[crate::PY_NULL, crate::PY_NULL, crate::PY_NULL]);
            let item = 0x1000usize as PyObjectRef;
            ll_arrayfill_r(block as usize as i64, item as usize as i64);
            let base = items_block_items_base(block);
            assert_eq!(*base, item);
            assert_eq!(*base.add(1), item);
            assert_eq!(*base.add(2), item);
            ll_arrayclear_r(block as usize as i64);
            assert_eq!(*base, crate::PY_NULL);
            assert_eq!(*base.add(1), crate::PY_NULL);
            assert_eq!(*base.add(2), crate::PY_NULL);
        }
    }

    /// `rgc.py ll_arrayclear` / `ll_arrayfill` use `sizeof(ARRAY.OF) * length`.
    /// A length-3 byte ARRAY touches three bytes; the guard after it stays.
    /// The specialization's 1-byte width is the leaf, not a collector layout.
    #[test]
    fn ll_arrayfill_and_clear_a_byte_array_touch_three_bytes() {
        if majit_gc::gc_allocator_installed() {
            return;
        }
        #[repr(C)]
        struct ByteArrayBuf {
            length: usize,
            items: [u8; 3],
            guard: [u8; 8],
        }
        let mut buf = ByteArrayBuf {
            length: 3,
            items: [0xAA, 0xAA, 0xAA],
            guard: [0xBB; 8],
        };
        ll_arrayfill_i1(&mut buf as *mut ByteArrayBuf as usize as i64, 0x5A);
        assert_eq!(buf.items, [0x5A, 0x5A, 0x5A]);
        assert_eq!(buf.guard, [0xBB; 8]);
        ll_arrayclear_i1(&mut buf as *mut ByteArrayBuf as usize as i64);
        assert_eq!(buf.items, [0, 0, 0]);
        assert_eq!(buf.guard, [0xBB; 8]);
    }

    /// A length-3 2-byte ARRAY writes three `u16` slots; the guard after
    /// it stays. No collector layout hook: the `_i2` leaf is the width.
    #[test]
    fn ll_arrayfill_and_clear_a_short_array_touch_three_items() {
        if majit_gc::gc_allocator_installed() {
            return;
        }
        #[repr(C)]
        struct ShortArrayBuf {
            length: usize,
            items: [u16; 3],
            guard: [u8; 8],
        }
        let mut buf = ShortArrayBuf {
            length: 3,
            items: [0xAAAA, 0xAAAA, 0xAAAA],
            guard: [0xBB; 8],
        };
        ll_arrayfill_i2(&mut buf as *mut ShortArrayBuf as usize as i64, 0x5A5A);
        assert_eq!(buf.items, [0x5A5A, 0x5A5A, 0x5A5A]);
        assert_eq!(buf.guard, [0xBB; 8]);
        ll_arrayclear_i2(&mut buf as *mut ShortArrayBuf as usize as i64);
        assert_eq!(buf.items, [0, 0, 0]);
        assert_eq!(buf.guard, [0xBB; 8]);
    }

    /// `rgc.py ll_arrayfill` for `GcArray(SingleFloat)` stores `f32` at a
    /// 4-byte stride.
    #[test]
    fn ll_arrayfill_s_stores_f32_at_a_four_byte_stride() {
        if majit_gc::gc_allocator_installed() {
            return;
        }
        #[repr(C)]
        struct SingleFloatBuf {
            length: usize,
            items: [f32; 2],
            guard: f32,
        }
        let mut buf = SingleFloatBuf {
            length: 2,
            items: [0.0, 0.0],
            guard: 9.0,
        };
        ll_arrayfill_s(&mut buf as *mut SingleFloatBuf as usize as i64, 1.5);
        assert_eq!(buf.items, [1.5, 1.5]);
        assert_eq!(buf.guard, 9.0);
        ll_arrayclear_s(&mut buf as *mut SingleFloatBuf as usize as i64);
        assert_eq!(buf.items, [0.0, 0.0]);
        assert_eq!(buf.guard, 9.0);
    }

    #[test]
    fn list_lock_handle_releases_on_unwind() {
        static FAMILY: crate::objlock::LockFamily = crate::objlock::LockFamily::new();
        let key = 0usize;
        let lock = FAMILY.stripe(key);
        let result = std::panic::catch_unwind(|| {
            let _guard = unsafe {
                crate::objlock::ObjectLockGuard::from_word(FAMILY.acquire_unconditionally(key))
            };
            panic!("exercise the exceptional release edge");
        });
        assert!(result.is_err());
        assert!(!lock.is_owned_by_current_thread());
        assert!(
            std::thread::spawn(|| lock.try_lock().is_some())
                .join()
                .unwrap()
        );
    }

    #[test]
    fn test_range_list_strategy_creation_and_access() {
        let simple = w_list_new_range(0, 1, 4);
        let range = w_list_new_range(10, -2, 4);
        let empty = w_list_new_range(10, -2, 0);
        unsafe {
            assert_eq!(
                (*(simple as *const W_ListObject)).strategy,
                ListStrategy::SimpleRange
            );
            assert_eq!(
                (*(range as *const W_ListObject)).strategy,
                ListStrategy::Range
            );
            assert_eq!(
                (*(empty as *const W_ListObject)).strategy,
                ListStrategy::Empty
            );
            assert_eq!(w_list_len(simple), 4);
            assert_eq!(w_int_get_value(w_list_getitem(simple, -1).unwrap()), 3);
            assert_eq!(w_int_get_value(w_list_getitem(range, 0).unwrap()), 10);
            assert_eq!(w_int_get_value(w_list_getitem(range, 3).unwrap()), 4);
            assert!(w_list_getitem(range, 4).is_none());
            assert_eq!(w_list_physical_size(simple), None);
            assert!(w_list_resize_hint(simple, 100));
            assert_eq!(w_list_len(simple), 4);

            let last = w_list_new_range(i64::MAX - 1, 2, 1);
            let items = w_list_getitems_unroll(last, 1, false);
            assert!(!items.is_null());
            assert_eq!(
                w_int_get_value(crate::object_array::items_block_get_ref(items, 0)),
                i64::MAX - 1
            );
        }
    }

    #[test]
    fn test_range_clone_shares_immutable_state_and_pop_replaces_one_side() {
        let original = w_list_new_range(5, 3, 4);
        unsafe {
            let original_state = (*(original as *const W_ListObject)).items;
            let clone = w_list_clone(original);
            assert_eq!((*(clone as *const W_ListObject)).items, original_state);
            assert_eq!(w_int_get_value(w_list_pop(clone, 0, true).unwrap()), 5);
            assert_eq!(
                (*(clone as *const W_ListObject)).strategy,
                ListStrategy::Range
            );
            assert_ne!((*(clone as *const W_ListObject)).items, original_state);
            assert_eq!(w_list_len(clone), 3);
            assert_eq!(w_int_get_value(w_list_getitem(clone, 0).unwrap()), 8);
            assert_eq!(w_list_len(original), 4);
            assert_eq!(w_int_get_value(w_list_getitem(original, 0).unwrap()), 5);
        }
    }

    #[test]
    fn test_empty_setslice_uses_range_copy_into_storage() {
        let source = w_list_new_range(2, 4, 3);
        let destination = w_list_new(Vec::new());
        unsafe {
            w_list_setslice(destination, 0, 0, source).unwrap();
            assert_eq!(
                (*(destination as *const W_ListObject)).strategy,
                ListStrategy::Range
            );
            assert_eq!(
                (*(destination as *const W_ListObject)).items,
                (*(source as *const W_ListObject)).items
            );
            assert_eq!(w_int_get_value(w_list_getitem(destination, 2).unwrap()), 10);
        }
    }

    #[test]
    fn test_range_mutations_follow_base_range_strategy() {
        let middle = w_list_new_range(10, 2, 5);
        let simple = w_list_new_range(0, 1, 2);
        unsafe {
            assert_eq!(w_int_get_value(w_list_pop(middle, 2, true).unwrap()), 14);
            assert_eq!(
                (*(middle as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            assert_eq!(w_int_get_value(w_list_pop_end(simple).unwrap()), 1);
            assert_eq!(
                (*(simple as *const W_ListObject)).strategy,
                ListStrategy::SimpleRange
            );
            assert_eq!(w_int_get_value(w_list_pop_end(simple).unwrap()), 0);
            assert_eq!(
                (*(simple as *const W_ListObject)).strategy,
                ListStrategy::Empty
            );

            let append_int = w_list_new_range(0, 1, 3);
            w_list_append(append_int, w_int_new(3));
            assert_eq!(
                (*(append_int as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            let append_object = w_list_new_range(0, 1, 3);
            w_list_append(append_object, crate::noneobject::w_none());
            assert_eq!(
                (*(append_object as *const W_ListObject)).strategy,
                ListStrategy::Object
            );
        }
    }

    #[test]
    fn test_range_sort_preserves_only_an_already_ordered_range() {
        let ascending = w_list_new_range(0, 1, 4);
        let descending = w_list_new_range(9, -2, 4);
        unsafe {
            assert!(w_list_sort_range(ascending, false));
            assert_eq!(
                (*(ascending as *const W_ListObject)).strategy,
                ListStrategy::SimpleRange
            );
            assert!(!w_list_sort_range(ascending, true));
            assert_eq!(
                (*(ascending as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );

            assert!(w_list_sort_range(descending, true));
            assert_eq!(
                (*(descending as *const W_ListObject)).strategy,
                ListStrategy::Range
            );
            assert!(!w_list_sort_range(descending, false));
            assert_eq!(
                (*(descending as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
        }
    }

    #[test]
    fn is_plain_int1_rejects_a_bigint_that_does_not_fit_i64() {
        // listobject.py is_plain_int1 / IntegerListStrategy.is_correct_type:
        // a W_LongObject is only a plain int when `_fits_int()` holds.
        // 2**70 must stay on the object-strategy / Generic sort path.
        let big = crate::longobject::w_long_new(
            majit_rlib::rbigint::RBigInt::fromint(i64::MAX)
                + majit_rlib::rbigint::RBigInt::fromint(1),
        );
        let bigger = crate::longobject::w_long_new(majit_rlib::rbigint::RBigInt::fromint(1) << 70);
        unsafe {
            assert!(crate::pyobject::is_long(big));
            assert!(!is_plain_int1(big));
            assert!(crate::pyobject::is_long(bigger));
            assert!(!is_plain_int1(bigger));
            assert!(!w_list_uses_int_storage(w_list_new(vec![
                bigger,
                w_int_new(5)
            ])));
        }
    }

    #[test]
    fn unused_typed_storage_holds_no_block() {
        // An Object-strategy list reads neither typed array, and an
        // Integer-strategy list reads only `int_items`: the other side must
        // carry the empty form, not an allocated single-slot block. This is the
        // shape `emit_typed_list_inline` already leaves for traced code.
        let object_list = w_list_new(vec![crate::w_none()]);
        let int_list = w_list_new(vec![w_int_new(1)]);
        let float_list = w_list_new(vec![crate::floatobject::w_float_new(1.5)]);
        unsafe {
            let l = &*(object_list as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Object);
            assert!(l.int_items.block.is_null());
            assert!(l.float_items.block.is_null());
            assert!(l.bytes_items.block.is_null());
            assert!(l.ascii_items.block.is_null());
            assert!(l.int_items.as_slice().is_empty());
            assert!(l.float_items.as_slice().is_empty());

            let l = &*(int_list as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Integer);
            assert!(!l.int_items.block.is_null());
            assert!(l.float_items.block.is_null());
            assert!(l.bytes_items.block.is_null());
            assert!(l.ascii_items.block.is_null());

            let l = &*(float_list as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Float);
            assert!(l.int_items.block.is_null());
            assert!(!l.float_items.block.is_null());
            assert!(l.bytes_items.block.is_null());
            assert!(l.ascii_items.block.is_null());
        }
    }

    #[test]
    fn bytes_strategy_stores_erased_blocks_and_dehomogenizes() {
        let a = crate::bytesobject::w_bytes_from_bytes(b"a");
        let b = crate::bytesobject::w_bytes_from_bytes(b"b");
        let list = w_list_new(vec![a, b]);
        unsafe {
            let l = &*(list as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Bytes);
            assert!(l.items.is_null());
            assert!(!l.bytes_items.block.is_null());
            assert_eq!(
                crate::bytesobject::w_bytes_data(w_list_getitem(list, 0).unwrap()),
                b"a"
            );

            let c = crate::bytesobject::w_bytes_from_bytes(b"c");
            w_list_append(list, c);
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Bytes
            );
            assert_eq!(w_list_len(list), 3);

            w_list_append(list, crate::w_str_new("not bytes"));
            let l = &*(list as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Object);
            assert!(l.bytes_items.block.is_null());
            assert_eq!(w_list_len(list), 4);
        }
    }

    #[test]
    fn ascii_strategy_stores_utf8_payloads_and_dehomogenizes() {
        let a = crate::w_str_new("alpha");
        let b = crate::w_str_new("beta");
        let a_storage = unsafe { w_str_storage(a) };
        let list = w_list_new(vec![a, b]);
        unsafe {
            let l = &*(list as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Ascii);
            assert!(l.items.is_null());
            assert!(!l.ascii_items.block.is_null());
            let wrapped = w_list_getitem(list, 0).unwrap();
            assert_eq!(crate::w_str_get_wtf8(wrapped), "alpha");
            assert_eq!(w_str_storage(wrapped), a_storage);

            w_list_append(list, crate::w_str_new("gamma"));
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Ascii
            );
            w_list_append(list, crate::w_str_new("é"));
            let l = &*(list as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Object);
            assert!(l.ascii_items.block.is_null());
            assert_eq!(w_list_len(list), 4);
            assert_eq!(w_str_storage(w_list_getitem(list, 0).unwrap()), a_storage);
        }
    }

    #[test]
    fn empty_list_ascii_promote_stages_capacity_four() {
        // `w_list_switch_to_strategy_for` installs Ascii storage and the
        // first `_ll_list_resize_ge` growth (0 -> 4) without storing the item.
        let list = w_list_new_with_strategy(Vec::new(), ListStrategy::Empty);
        let name = crate::w_str_new("marker");
        let storage = unsafe { w_str_storage(name) };
        unsafe {
            let promoted = w_list_switch_to_strategy_for(list, name);
            let l = &*(promoted as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Ascii);
            assert_eq!(l.ascii_items.len(), 0);
            assert_eq!(l.ascii_items.heap_capacity(), 4);
            assert!(l.items.is_null());
            w_list_append(promoted, name);
            assert_eq!(
                (*(promoted as *const W_ListObject)).strategy,
                ListStrategy::Ascii
            );
            assert_eq!(w_list_len(promoted), 1);
            assert_eq!(w_str_storage(w_list_getitem(promoted, 0).unwrap()), storage);
        }
    }

    #[test]
    fn empty_list_ascii_append_installs_a_readable_block() {
        // EmptyListStrategy.append → switch_to_correct_strategy installs
        // `get_empty_storage(0)` then `_ll_list_resize_ge(1)`. The empty
        // storage is the prebuilt GcArray so `arraylen_gc` is defined, and
        // the grow publishes the new block through `list.ascii_set_items`.
        let list = w_list_new(Vec::new());
        let name = crate::w_str_new("marker");
        let storage = unsafe { w_str_storage(name) };
        unsafe {
            w_list_append(list, name);
            let l = &*(list as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Ascii);
            assert_eq!(w_list_len(list), 1);
            assert!(!l.ascii_items.block.is_null());
            assert!(l.ascii_items.heap_capacity() >= 1);
            assert_eq!(w_str_storage(w_list_getitem(list, 0).unwrap()), storage);
        }
    }

    #[test]
    fn unboxed_getitems_copy_reuses_consecutive_equal_wrappers() {
        // listobject.py AbstractUnwrappedStrategy.getitems_copy: each typed
        // strategy applies `_quick_cmp` and retains the preceding wrapper.
        let integer = w_int_new(1_000_000);
        let float = crate::floatobject::w_float_new(1.25);
        let bytes = crate::bytesobject::w_bytes_from_bytes(b"shared");
        let ascii = crate::w_str_new("shared");
        for (name, list) in [
            ("IntegerListStrategy", w_list_new(vec![integer, integer])),
            ("FloatListStrategy", w_list_new(vec![float, float])),
            ("BytesListStrategy", w_list_new(vec![bytes, bytes])),
            ("AsciiListStrategy", w_list_new(vec![ascii, ascii])),
        ] {
            let copied = unsafe { w_list_items_copy_as_vec(list) };
            assert_eq!(copied.len(), 2);
            assert!(std::ptr::eq(copied[0], copied[1]), "{name}");

            let traced = unsafe { w_list_items_copy_as_vec_mode(list, true) };
            assert_eq!(traced.len(), 2);
            assert!(
                !std::ptr::eq(traced[0], traced[1]),
                "{name} under we_are_jitted"
            );
        }
    }

    #[test]
    fn empty_typed_storage_grows_on_first_append() {
        // The empty form has capacity 0, so the first write must reach `grow`
        // rather than the no-resize leg.
        let mut arr = IntArray::empty();
        assert_eq!(arr.len(), 0);
        assert_eq!(arr.heap_capacity(), 0);
        assert_eq!(arr.spare_capacity(), 0);
        arr.push(7);
        assert!(!arr.block.is_null());
        assert_eq!(arr.as_slice(), &[7]);

        let mut arr = FloatArray::empty();
        assert_eq!(arr.heap_capacity(), 0);
        arr.push(2.5);
        assert_eq!(arr.as_slice(), &[2.5]);
    }

    #[test]
    fn clear_drops_typed_storage_to_the_empty_form() {
        let list = w_list_new(vec![w_int_new(1), w_int_new(2)]);
        unsafe {
            w_list_clear(list);
            let l = &*(list as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Integer);
            assert!(std::ptr::eq(
                l.int_items.block,
                crate::object_array::ll_prebuilt_empty_int_items_block()
            ));
            assert!(l.float_items.block.is_null());
            assert!(l.bytes_items.block.is_null());
            assert!(l.ascii_items.block.is_null());
            assert_eq!(w_list_len(list), 0);
            assert_eq!(w_list_physical_size(list), Some(0));
            w_list_append(list, w_int_new(9));
            let l = &*(list as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Integer);
            assert_eq!(w_list_len(list), 1);
        }
    }

    #[test]
    fn typed_clear_to_capacity_zero_uses_prebuilt_empty_block() {
        let integer = w_list_new(vec![w_int_new(1), w_int_new(2)]);
        let float = w_list_new(vec![
            crate::floatobject::w_float_new(1.5),
            crate::floatobject::w_float_new(2.5),
        ]);
        let bytes = w_list_new(vec![
            crate::bytesobject::w_bytes_from_bytes(b"a"),
            crate::bytesobject::w_bytes_from_bytes(b"b"),
        ]);
        let ascii = w_list_new(vec![crate::w_str_new("a"), crate::w_str_new("b")]);
        unsafe {
            w_list_clear(integer);
            let l = &*(integer as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Integer);
            assert!(
                std::ptr::eq(
                    l.int_items.block,
                    crate::object_array::ll_prebuilt_empty_int_items_block()
                ),
                "Integer block after clear"
            );
            w_list_append(integer, w_int_new(9));
            assert_eq!(w_list_len(integer), 1);

            w_list_clear(float);
            let l = &*(float as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Float);
            assert!(
                std::ptr::eq(
                    l.float_items.block,
                    crate::object_array::ll_prebuilt_empty_float_items_block()
                ),
                "Float block after clear"
            );
            w_list_append(float, crate::floatobject::w_float_new(3.5));
            assert_eq!(w_list_len(float), 1);

            w_list_clear(bytes);
            let l = &*(bytes as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Bytes);
            assert!(
                std::ptr::eq(
                    l.bytes_items.block,
                    crate::object_array::ll_prebuilt_empty_items_block()
                ),
                "Bytes block after clear"
            );
            w_list_append(bytes, crate::bytesobject::w_bytes_from_bytes(b"c"));
            assert_eq!(w_list_len(bytes), 1);

            w_list_clear(ascii);
            let l = &*(ascii as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Ascii);
            assert!(
                std::ptr::eq(
                    l.ascii_items.block,
                    crate::object_array::ll_prebuilt_empty_items_block()
                ),
                "Ascii block after clear"
            );
            w_list_append(ascii, crate::w_str_new("c"));
            assert_eq!(w_list_len(ascii), 1);
        }
    }

    #[test]
    fn integer_strategy_oopspec_leaves_roundtrip() {
        let items = vec![w_int_new(10), w_int_new(20), w_int_new(30)];
        let list = w_list_new(items);
        unsafe {
            let l = &mut *(list as *mut W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Integer);
            assert_eq!(ll_list_int_length(l), 3);
            assert_eq!(ll_list_int_getitem_fast(l, 0), 10);
            assert_eq!(ll_list_int_getitem_fast(l, 2), 30);
            ll_list_int_setitem_fast(l, 1, 99);
            assert_eq!(ll_list_int_getitem_fast(l, 1), 99);
            // The write is observable through the public accessor.
            let item = w_list_getitem(list, 1).unwrap();
            assert_eq!(crate::intobject::w_int_get_value(item), 99);
        }
    }

    #[test]
    fn integer_resize_ge_grows_then_stores() {
        // Residual `_ll_list_resize_ge` + `ll_setitem_fast` (rlist.py ll_append).
        let list = w_list_new(vec![w_int_new(1)]);
        unsafe {
            w_list_append(list, w_int_new(2));
            w_list_append(list, w_int_new(3));
            w_list_append(list, w_int_new(4));
            w_list_append(list, w_int_new(5));
            assert_eq!(w_list_len(list), 5);
            let l = &*(list as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Integer);
            assert!(ll_list_int_capacity(l) >= 5);
            assert_eq!(ll_list_int_getitem_fast(l, 4), 5);
        }
    }

    #[test]
    fn object_resize_ge_grows_then_stores() {
        // rlist.py `ll_append` / `_ll_list_resize_ge` for Object storage:
        // a list-of-lists grow must not take a hard capacity guard.
        let inner = w_list_new(vec![w_int_new(0)]);
        let list = w_list_new(vec![inner]);
        unsafe {
            for i in 1..8 {
                w_list_append(list, w_list_new(vec![w_int_new(i)]));
            }
            assert_eq!(w_list_len(list), 8);
            let l = &*(list as *const W_ListObject);
            assert_eq!(l.strategy, ListStrategy::Object);
            assert!(ll_list_obj_capacity(l) >= 8);
        }
    }

    #[test]
    fn int_resize_hint_really_overallocates_like_rlist() {
        // v3.15.0 `list_resize`: newsize=9, old_size=1 →
        // (9 + (9>>3) + 6) & ~3 = 16, then 9-1 > 16-9 so (9+3)&~3 = 12.
        let list = w_list_new(vec![w_int_new(0)]);
        unsafe {
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            ll_list_int_resize_hint_really(list, 9, true);
            let cap = ll_list_int_capacity(&*(list as *const W_ListObject));
            assert_eq!(cap, 12, "list_resize overallocate of 9 from 1: cap={cap}");
        }
    }

    #[test]
    fn append_growth_capacities_match_list_resize() {
        let list = w_list_new(Vec::new());
        unsafe {
            let mut caps = Vec::new();
            for i in 0..52 {
                w_list_append(list, w_int_new(i));
                let cap = w_list_physical_size(list).unwrap();
                if caps.last().copied() != Some(cap) {
                    caps.push(cap);
                }
            }
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            assert_eq!(caps, vec![4, 8, 16, 24, 32, 40, 52]);
        }
    }

    unsafe fn assert_physical_eq_allocated(list: PyObjectRef, cap: usize) {
        assert_eq!(w_list_physical_size(list), Some(cap));
        assert_eq!(w_list_allocated(list), cap as isize);
    }

    /// `list(iterable)` constructor: empty dest + `list_preallocate_exact`.
    unsafe fn list_from_iterable(items: Vec<PyObjectRef>) -> PyObjectRef {
        let dest = w_list_new(Vec::new());
        w_list_reserve_for_extend(dest, items.len());
        for item in items {
            w_list_append_preallocated(dest, item);
        }
        dest
    }

    #[test]
    fn constructor_list_of_three_preallocate_exact_4() {
        // `list_preallocate_exact`: `(3+1)&~1 = 4`. `test_sys.py` SizeofTest.
        let list = unsafe { list_from_iterable(vec![w_int_new(1), w_int_new(2), w_int_new(3)]) };
        unsafe { assert_physical_eq_allocated(list, 4) };
    }

    #[test]
    fn build_list_of_three_is_exact_3() {
        // `PyList_New` / `list_new_prealloc`: exact n.
        let list = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
        unsafe { assert_physical_eq_allocated(list, 3) };
    }

    #[test]
    fn empty_extend_list_of_two_preallocate_exact_2() {
        // `list_extend_fast` empty dest: `list_preallocate_exact` `(2+1)&~1 = 2`.
        let dest = w_list_new(Vec::new());
        unsafe {
            w_list_reserve_for_extend(dest, 2);
            w_list_append_preallocated(dest, w_int_new(1));
            w_list_append_preallocated(dest, w_int_new(2));
            assert_physical_eq_allocated(dest, 2);
        }
    }

    #[test]
    fn empty_extend_set_of_two_list_resize_8() {
        // `list_extend_set`: `list_resize` from empty, 2 → 8.
        let dest = w_list_new(Vec::new());
        unsafe {
            assert!(w_list_install_int_items(dest, &[1, 2]));
            assert_physical_eq_allocated(dest, 8);
        }
    }

    #[test]
    fn slice_of_five_is_exact_5() {
        // `list_new_prealloc` / `list_slice_lock_held`: exact n.
        let src = w_list_new((0..5).map(w_int_new).collect());
        unsafe {
            let sliced = ll_listslice_int(src, 0, 5);
            assert_physical_eq_allocated(sliced, 5);
        }
    }

    #[test]
    fn concat_two_plus_three_is_exact_5() {
        // `list_new_prealloc`: exact `2+3`.
        let a = w_list_new(vec![w_int_new(1), w_int_new(2)]);
        let b = w_list_new(vec![w_int_new(3), w_int_new(4), w_int_new(5)]);
        unsafe {
            let c = w_list_add(a, b);
            assert!(!c.is_null(), "int concat");
            assert_physical_eq_allocated(c, 5);
        }
    }

    #[test]
    fn repeat_two_times_three_is_exact_6() {
        // `list_new_prealloc` for `l * 3`: exact 6.
        let list = w_list_new(vec![w_int_new(1), w_int_new(2)]);
        unsafe {
            let repeated = w_list_mul(list, 3);
            assert_physical_eq_allocated(repeated, 6);
        }
    }

    #[test]
    fn inplace_repeat_two_times_three_list_resize_12() {
        // `list_inplace_repeat_lock_held`: one `list_resize(6)` → 12.
        let list = w_list_new(vec![w_int_new(1), w_int_new(2)]);
        unsafe {
            assert!(w_list_try_resize(list, 6));
            assert_physical_eq_allocated(list, 12);
        }
    }

    #[test]
    fn insert_into_full_build_list_of_three_list_resize_8() {
        // `list_resize` after insert into a full `PyList_New(3)`: 3 → 4 → 8.
        let list = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
        unsafe {
            assert_physical_eq_allocated(list, 3);
            w_list_insert(list, 0, w_int_new(0));
            assert_physical_eq_allocated(list, 8);
        }
    }

    #[test]
    fn integer_cap_8_append_str_keeps_cap_8() {
        // [3.15-spec] `list___sizeof___impl`: one `ob_item`; Integer → Object
        // must carry the spare slots.
        let list = w_list_new(Vec::new());
        unsafe {
            for i in 0..5 {
                w_list_append(list, w_int_new(i));
            }
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            assert_physical_eq_allocated(list, 8);
            w_list_append(list, crate::w_str_new("x"));
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Object
            );
            assert_physical_eq_allocated(list, 8);
        }
    }

    #[test]
    fn clear_zeros_capacity() {
        // `list_clear_impl`: `allocated = 0`, `ob_item = NULL`.
        let list = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
        unsafe {
            w_list_clear(list);
            assert_physical_eq_allocated(list, 0);
        }
    }

    #[test]
    fn integer_pop_keep_band_then_overallocate_shrink() {
        let items: Vec<_> = (0..40).map(w_int_new).collect();
        let list = w_list_new(items);
        unsafe {
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            assert_physical_eq_allocated(list, 40);
            for _ in 0..20 {
                assert!(w_list_pop_end(list).is_some());
            }
            assert_eq!(w_list_len(list), 20);
            assert_physical_eq_allocated(list, 40);
            assert!(w_list_pop_end(list).is_some());
            assert_eq!(w_list_len(list), 19);
            assert_physical_eq_allocated(list, 24);
            while w_list_len(list) > 0 {
                assert!(w_list_pop_end(list).is_some());
            }
            assert_eq!(w_list_len(list), 0);
            // [3.15-spec] `list_pop_impl`: popping the only item is `list_clear`.
            assert_physical_eq_allocated(list, 0);
        }
    }

    #[test]
    fn integer_last_item_pop_zeros_capacity() {
        let list = w_list_new(Vec::new());
        unsafe {
            w_list_append(list, w_int_new(1));
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            assert_physical_eq_allocated(list, 4);
            assert!(w_list_pop_end(list).is_some());
            assert_eq!(w_list_len(list), 0);
            assert_physical_eq_allocated(list, 0);
        }
    }

    #[test]
    fn object_pop_keep_band_then_overallocate_shrink() {
        let items: Vec<_> = (0..40).map(|_| crate::w_none()).collect();
        let list = w_list_new(items);
        unsafe {
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Object
            );
            assert_physical_eq_allocated(list, 40);
            for _ in 0..20 {
                assert!(w_list_pop_end(list).is_some());
            }
            assert_eq!(w_list_len(list), 20);
            assert_physical_eq_allocated(list, 40);
            assert!(w_list_pop_end(list).is_some());
            assert_eq!(w_list_len(list), 19);
            assert_physical_eq_allocated(list, 24);
            while w_list_len(list) > 0 {
                assert!(w_list_pop_end(list).is_some());
            }
            assert_eq!(w_list_len(list), 0);
            // [3.15-spec] `list_pop_impl`: popping the only item is `list_clear`.
            assert_physical_eq_allocated(list, 0);
        }
    }

    #[test]
    fn object_last_item_pop_zeros_capacity() {
        let list = w_list_new(Vec::new());
        unsafe {
            w_list_append(list, crate::w_none());
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Object
            );
            assert_physical_eq_allocated(list, 4);
            assert!(w_list_pop_end(list).is_some());
            assert_eq!(w_list_len(list), 0);
            assert_physical_eq_allocated(list, 0);
        }
    }

    #[test]
    fn integer_delitem_only_item_keeps_small_capacity() {
        // [3.15-spec] `list_ass_item_lock_held`: `list_resize(a, size - 1)`, keep band.
        let list = w_list_new(Vec::new());
        unsafe {
            w_list_append(list, w_int_new(1));
            assert_physical_eq_allocated(list, 4);
            assert!(w_list_pop(list, 0, false).is_some());
            assert_eq!(w_list_len(list), 0);
            assert_physical_eq_allocated(list, 4);
        }
    }

    fn resize_le_exact_cond(allocated: usize, newsize: usize, empty_clears: bool) -> bool {
        ((newsize < (allocated >> 1)) & (allocated > LIST_SMALL_ALLOCATED))
            | (empty_clears & (newsize == 0) & (allocated != 0))
    }

    fn resize_le_expected_capacity(
        allocated: usize,
        old_len: usize,
        newsize: usize,
        empty_clears: bool,
    ) -> usize {
        if resize_le_exact_cond(allocated, newsize, empty_clears) {
            crate::object_array::list_resize_new_allocated(old_len as i64, newsize as i64) as usize
        } else {
            allocated
        }
    }

    unsafe fn assert_pop_end_capacity_matches_exact_pred(list: PyObjectRef) {
        let allocated = w_list_physical_size(list).unwrap();
        let old_len = w_list_len(list);
        assert!(old_len > 0, "pop_end on empty list");
        let newsize = old_len - 1;
        let expected = resize_le_expected_capacity(allocated, old_len, newsize, true);
        assert!(w_list_pop_end(list).is_some());
        assert_eq!(w_list_len(list), newsize);
        assert_eq!(
            w_list_physical_size(list),
            Some(expected),
            "pop_end shrink: allocated={allocated} old_len={old_len} newsize={newsize}"
        );
    }

    unsafe fn assert_del_last_capacity_matches_exact_pred(list: PyObjectRef) {
        let allocated = w_list_physical_size(list).unwrap();
        let old_len = w_list_len(list);
        assert_eq!(old_len, 1, "del last expects a one-item list");
        let expected = resize_le_expected_capacity(allocated, old_len, 0, false);
        assert!(w_list_pop(list, 0, false).is_some());
        assert_eq!(w_list_len(list), 0);
        assert_eq!(
            w_list_physical_size(list),
            Some(expected),
            "del last shrink: allocated={allocated}"
        );
    }

    unsafe fn assert_kind_pop_and_del_match_exact_pred(list: PyObjectRef, strategy: ListStrategy) {
        assert_eq!((*(list as *const W_ListObject)).strategy, strategy);
        for _ in 0..21 {
            assert_pop_end_capacity_matches_exact_pred(list);
        }
        while w_list_len(list) > 0 {
            assert_pop_end_capacity_matches_exact_pred(list);
        }
        assert_physical_eq_allocated(list, 0);
    }

    #[test]
    fn resize_le_public_pop_del_capacity_matches_exact_pred_all_kinds() {
        unsafe {
            let int_list = w_list_new((0..40).map(w_int_new).collect());
            assert_kind_pop_and_del_match_exact_pred(int_list, ListStrategy::Integer);
            let int_del = w_list_new(Vec::new());
            w_list_append(int_del, w_int_new(1));
            assert_eq!(
                (*(int_del as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            assert_del_last_capacity_matches_exact_pred(int_del);

            let float_list = w_list_new(
                (0..40)
                    .map(|n| crate::floatobject::w_float_new(n as f64))
                    .collect(),
            );
            assert_kind_pop_and_del_match_exact_pred(float_list, ListStrategy::Float);
            let float_del = w_list_new(Vec::new());
            w_list_append(float_del, crate::floatobject::w_float_new(1.0));
            assert_eq!(
                (*(float_del as *const W_ListObject)).strategy,
                ListStrategy::Float
            );
            assert_del_last_capacity_matches_exact_pred(float_del);

            let obj_list = w_list_new((0..40).map(|_| crate::w_none()).collect());
            assert_kind_pop_and_del_match_exact_pred(obj_list, ListStrategy::Object);
            let obj_del = w_list_new(Vec::new());
            w_list_append(obj_del, crate::w_none());
            assert_eq!(
                (*(obj_del as *const W_ListObject)).strategy,
                ListStrategy::Object
            );
            assert_del_last_capacity_matches_exact_pred(obj_del);

            let bytes_list = w_list_new(
                (0..40)
                    .map(|n| crate::bytesobject::w_bytes_from_bytes(&[n as u8]))
                    .collect(),
            );
            assert_kind_pop_and_del_match_exact_pred(bytes_list, ListStrategy::Bytes);
            let bytes_del = w_list_new(Vec::new());
            w_list_append(bytes_del, crate::bytesobject::w_bytes_from_bytes(b"x"));
            assert_eq!(
                (*(bytes_del as *const W_ListObject)).strategy,
                ListStrategy::Bytes
            );
            assert_del_last_capacity_matches_exact_pred(bytes_del);

            let ascii_list = w_list_new(
                (0..40)
                    .map(|n| crate::w_str_new(&format!("x{n}")))
                    .collect(),
            );
            assert_kind_pop_and_del_match_exact_pred(ascii_list, ListStrategy::Ascii);
            let ascii_del = w_list_new(Vec::new());
            w_list_append(ascii_del, crate::w_str_new("x"));
            assert_eq!(
                (*(ascii_del as *const W_ListObject)).strategy,
                ListStrategy::Ascii
            );
            assert_del_last_capacity_matches_exact_pred(ascii_del);
        }
    }

    #[test]
    fn size_clear_zeros_hint_keeps_size_strategy() {
        let list = w_list_new_with_sizehint(32);
        unsafe {
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Size
            );
            assert_eq!(w_list_allocated(list), 32);
            w_list_clear(list);
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Size
            );
            assert_eq!(w_list_allocated(list), 0);
            assert_eq!(w_list_physical_size(list), Some(0));
        }
    }

    #[test]
    fn setslice_and_deleteslice_to_empty_zeros_capacity() {
        // [3.15-spec] `list_ass_slice_lock_held`: `Py_SIZE(a) + d == 0` is `list_clear`.
        let empty = w_list_new(Vec::new());
        let list = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
        unsafe {
            w_list_setslice(list, 0, 3, empty).unwrap();
            assert_eq!(w_list_len(list), 0);
            assert_physical_eq_allocated(list, 0);
        }
        let list = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
        unsafe {
            w_list_delslice(list, 0, 3);
            assert_eq!(w_list_len(list), 0);
            assert_physical_eq_allocated(list, 0);
        }
    }

    #[test]
    fn size_reserve_extra_three_keeps_small_hint() {
        // [3.15-spec] `list_extend_*` on `ob_item != NULL` uses `list_resize(m + n)` keep band.
        let list = w_list_new_with_sizehint(32);
        unsafe {
            w_list_reserve_for_extend(list, 3);
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Size
            );
            assert_eq!(w_list_allocated(list), 32);
        }
    }

    #[test]
    fn resize_hint_really_word_abi_grows() {
        // Residual CondCall of `_ll_list_resize_hint_really` (rlist.py
        // `_ll_list_resize_ge`) uses the word-ABI adapter, not the Rust fn.
        let list = w_list_new(vec![w_int_new(0)]);
        unsafe {
            let list = switch_to_object_strategy(&mut *(list as *mut W_ListObject));
            let before = ll_list_obj_capacity(&*(list as *const W_ListObject));
            __majit_call_target_ll_list_obj_resize_hint_really(list as i64, 8, 1);
            let list = current_gc_ref(list);
            let after = ll_list_obj_capacity(&*(list as *const W_ListObject));
            assert!(after >= 8, "word-ABI grow: before={before} after={after}");
        }
    }

    #[test]
    fn ascii_resize_hint_really_word_abi_grows() {
        // Residual CondCall of `_ll_list_resize_hint_really` for Ascii
        // storage uses the word-ABI adapter, not the Rust fn. The grow
        // leaves the live length at 0; `ll_append` stores the item after.
        let list = w_list_new_with_strategy(Vec::new(), ListStrategy::Empty);
        let name = crate::w_str_new("marker");
        unsafe {
            let list = w_list_switch_to_strategy_for(list, name);
            let before = ll_list_ascii_capacity(&*(list as *const W_ListObject));
            assert_eq!(before, 4);
            assert_ne!(
                __majit_call_target_ll_list_ascii_resize_hint_really as *const (),
                ll_list_ascii_resize_hint_really as *const ()
            );
            __majit_call_target_ll_list_ascii_resize_hint_really(list as i64, 8, 1);
            let list = current_gc_ref(list);
            let after = ll_list_ascii_capacity(&*(list as *const W_ListObject));
            assert!(after >= 8, "word-ABI grow: before={before} after={after}");
            assert_eq!((*(list as *const W_ListObject)).ascii_items.len(), 0);
        }
    }

    #[test]
    fn strategy_oopspec_tags_present() {
        // The `#[oopspec(...)]` attribute emits the spec string for the
        // codewriter's `_handle_list_call` to decode (rlib/jit.py parity).
        assert_eq!(oopspec_ll_list_ascii_length, "list.ascii_len(l)");
        assert_eq!(
            oopspec_ll_list_ascii_getitem_fast,
            "list.ascii_getitem(l, index)"
        );
        assert_eq!(oopspec_ll_list_ascii_capacity, "list.ascii_capacity(l)");
        assert_eq!(oopspec_ll_list_ascii_set_len, "list.ascii_set_len(l, n)");
        assert_eq!(
            oopspec_ll_list_ascii_set_items,
            "list.ascii_set_items(l, items)"
        );
        assert_eq!(oopspec_ll_list_ascii_items, "list.ascii_items(l)");
        assert_eq!(
            oopspec_ll_list_ascii_setitem_fast,
            "list.ascii_setitem(l, index, item)"
        );
        assert_eq!(oopspec_ll_list_bytes_length, "list.bytes_len(l)");
        assert_eq!(oopspec_ll_list_bytes_capacity, "list.bytes_capacity(l)");
        assert_eq!(oopspec_ll_list_bytes_set_len, "list.bytes_set_len(l, n)");
        assert_eq!(
            oopspec_ll_list_bytes_getitem_fast,
            "list.bytes_getitem(l, index)"
        );
        assert_eq!(oopspec_ll_list_bytes_set_len, "list.bytes_set_len(l, n)");
        assert_eq!(
            oopspec_ll_list_bytes_set_items,
            "list.bytes_set_items(l, items)"
        );
        assert_eq!(oopspec_ll_list_bytes_items, "list.bytes_items(l)");
        assert_eq!(
            oopspec_ll_list_bytes_setitem_fast,
            "list.bytes_setitem(l, index, item)"
        );
        assert_eq!(oopspec_ll_list_int_length, "list.int_len(l)");
        assert_eq!(
            oopspec_ll_list_int_getitem_fast,
            "list.int_getitem(l, index)"
        );
        assert_eq!(
            oopspec_ll_list_int_setitem_fast,
            "list.int_setitem(l, index, item)"
        );
        assert_eq!(oopspec_ll_list_int_capacity, "list.int_capacity(l)");
        assert_eq!(oopspec_ll_list_int_set_len, "list.int_set_len(l, n)");
        assert_eq!(oopspec_ll_list_obj_length, "list.obj_len(l)");
        assert_eq!(oopspec_ll_list_obj_capacity, "list.obj_capacity(l)");
        assert_eq!(oopspec_ll_list_obj_set_len, "list.obj_set_len(l, n)");
        assert_eq!(
            oopspec_ll_list_obj_setitem_fast,
            "list.obj_setitem(l, index, item)"
        );
    }

    #[test]
    fn test_list_out_of_bounds_and_pop_none() {
        let list = w_list_new(vec![w_int_new(1)]);
        unsafe {
            assert!(w_list_getitem(list, 5).is_none());
            assert!(w_list_getitem(list, -5).is_none());
            assert!(!w_list_setitem(list, 5, w_int_new(0)));
        }
        let pop = w_list_new(vec![w_int_new(10), w_int_new(20), w_int_new(30)]);
        unsafe {
            let popped = w_list_pop(pop, -1, true).unwrap();
            assert_eq!(crate::intobject::w_int_get_value(popped), 30);
            assert_eq!(w_list_len(pop), 2);
            assert!(w_list_pop(pop, 5, true).is_none());
            assert!(w_list_pop(pop, -5, true).is_none());
            assert_eq!(w_list_len(pop), 2);
        }
    }

    #[test]
    fn test_jit_list_helpers_share_list_semantics() {
        let list = w_list_new(vec![w_int_new(1), w_int_new(2)]);
        unsafe {
            assert_eq!(
                crate::intobject::w_int_get_value(jit_list_getitem(list, 1)),
                2
            );
        }
        assert_eq!(jit_list_setitem(list, 0, w_int_new(9)), 0);
        jit_list_append(list, w_int_new(7));
        unsafe {
            assert_eq!(w_list_len(list), 3);
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 0).unwrap()),
                9
            );
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 2).unwrap()),
                7
            );
        }
    }

    #[test]
    fn test_w_list_pop_end_returns_none_for_empty_every_strategy() {
        let empty = w_list_new(Vec::new());
        let integer = w_list_new(vec![w_int_new(1)]);
        let float = w_list_new(vec![crate::floatobject::w_float_new(1.0)]);
        let object = w_list_new_object(vec![w_int_new(1)]);

        unsafe {
            assert!(w_list_pop_end(integer).is_some());
            assert!(w_list_pop_end(float).is_some());
            assert!(w_list_pop_end(object).is_some());

            assert!(w_list_uses_empty_storage(empty));
            assert!(w_list_uses_int_storage(integer));
            assert!(w_list_uses_float_storage(float));
            assert!(w_list_uses_object_storage(object));

            assert!(w_list_pop_end(empty).is_none());
            assert!(w_list_pop_end(integer).is_none());
            assert!(w_list_pop_end(float).is_none());
            assert!(w_list_pop_end(object).is_none());
        }
    }

    #[test]
    fn test_list_uses_integer_strategy_for_homogeneous_ints() {
        let list = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
        unsafe {
            assert!(w_list_uses_int_storage(list));
            assert!(!w_list_uses_object_storage(list));
            assert_eq!(w_list_len(list), 3);
        }
    }

    #[test]
    fn test_list_mixed_value_switches_to_int_or_float_strategy() {
        let setitem = w_list_new(vec![w_int_new(1), w_int_new(2)]);
        let append = w_list_new(vec![w_int_new(1), w_int_new(2)]);
        let float_set = crate::floatobject::w_float_new(3.5);
        let float_app = crate::floatobject::w_float_new(3.5);
        unsafe {
            assert!(w_list_uses_int_storage(setitem));
            assert!(w_list_setitem(setitem, 0, float_set));
            assert!(w_list_uses_int_or_float_storage(setitem));
            assert!(crate::pyobject::is_float(
                w_list_getitem(setitem, 0).unwrap()
            ));

            assert!(w_list_uses_int_storage(append));
            w_list_append(append, float_app);
            assert!(w_list_uses_int_or_float_storage(append));
            assert_eq!(w_list_len(append), 3);
            assert!(crate::pyobject::is_float(
                w_list_getitem(append, 2).unwrap()
            ));
        }
    }

    #[test]
    fn test_integer_getslice_keeps_unboxed_storage() {
        let list = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
        unsafe {
            let sliced = w_list_getslice_inner(list, 0, 2, 1, 2);
            assert!(w_list_uses_int_storage(sliced));
            assert_eq!(w_list_len(sliced), 2);
            assert_eq!(w_int_get_value(w_list_getitem(sliced, 0).unwrap()), 1);
            assert_eq!(w_int_get_value(w_list_getitem(sliced, 1).unwrap()), 2);
            let stepped = w_list_getslice_inner(list, 2, -1, -1, 3);
            assert!(w_list_uses_int_storage(stepped));
            assert_eq!(w_list_len(stepped), 3);
            assert_eq!(w_int_get_value(w_list_getitem(stepped, 0).unwrap()), 3);
            assert_eq!(w_int_get_value(w_list_getitem(stepped, 2).unwrap()), 1);
        }
    }

    #[test]
    fn test_object_getslice_copies_every_step() {
        let items = [
            crate::w_none(),
            w_int_new(1),
            crate::w_str_new("a"),
            crate::w_none(),
            w_int_new(2),
        ];
        let list = w_list_new_object(items.to_vec());
        unsafe {
            for (start, stop, step, expected) in [
                (1, 4, 1, &[1usize, 2, 3][..]),
                (0, 5, 2, &[0, 2, 4]),
                (4, -1, -1, &[4, 3, 2, 1, 0]),
                (4, 0, -2, &[4, 2]),
                (4, 5, i64::MAX, &[4]),
                (2, 2, 1, &[]),
                (3, 1, 1, &[]),
                (1, 4, -1, &[]),
            ] {
                let sliced = w_list_getslice_inner(list, start, stop, step, expected.len() as i64);
                assert_eq!(
                    (*(sliced as *const W_ListObject)).strategy,
                    ListStrategy::Object
                );
                assert_eq!(w_list_len(sliced), expected.len());
                for (i, &source) in expected.iter().enumerate() {
                    assert_eq!(w_list_getitem(sliced, i as i64), Some(items[source]));
                }
            }
        }
    }

    #[test]
    fn test_integer_strategy_find_or_count_fast_matches_scan() {
        let list = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
        unsafe {
            assert!(w_list_uses_int_storage(list));
            assert!(matches!(
                w_list_find_or_count_fast(list, w_int_new(2), 0, i64::MAX, false),
                ListFindFast::Found(1)
            ));
            assert!(matches!(
                w_list_find_or_count_fast(list, w_int_new(9), 0, i64::MAX, false),
                ListFindFast::NotFound
            ));
        }
    }

    #[test]
    fn test_int_or_float_strategy_preserves_types_and_numeric_equality() {
        let list = w_list_new(vec![
            w_int_new(42),
            crate::floatobject::w_float_new(42.0),
            crate::floatobject::w_float_new(-0.0),
        ]);
        unsafe {
            assert!(w_list_uses_int_or_float_storage(list));
            let integer = w_list_getitem(list, 0).unwrap();
            let float = w_list_getitem(list, 1).unwrap();
            let negative_zero = w_list_getitem(list, 2).unwrap();
            assert!(crate::pyobject::is_int(integer));
            assert!(crate::pyobject::is_float(float));
            assert_eq!(crate::intobject::w_int_get_value(integer), 42);
            assert_eq!(crate::floatobject::w_float_get_value(float), 42.0);
            assert!(crate::floatobject::w_float_get_value(negative_zero).is_sign_negative());

            assert!(matches!(
                w_list_find_or_count_fast(list, w_int_new(42), 0, 3, true),
                ListFindFast::Count(2)
            ));
            assert!(matches!(
                w_list_find_or_count_fast(list, crate::floatobject::w_float_new(0.0), 0, 3, false),
                ListFindFast::Found(2)
            ));
        }
    }

    #[test]
    fn test_int_or_float_rejects_out_of_int32_range() {
        let list = w_list_new(vec![w_int_new(i32::MAX as i64 + 1), w_int_new(1)]);
        unsafe {
            assert!(w_list_uses_int_storage(list));
            w_list_append(list, crate::floatobject::w_float_new(2.5));
            assert!(w_list_uses_object_storage(list));
        }
    }

    #[test]
    fn test_int_or_float_setslice_accepts_integer_and_float_strategies() {
        let list = w_list_new(vec![w_int_new(1), crate::floatobject::w_float_new(4.0)]);
        let integers = w_list_new(vec![w_int_new(2), w_int_new(3)]);
        let floats = w_list_new(vec![crate::floatobject::w_float_new(2.5)]);
        unsafe {
            w_list_setslice(list, 1, 1, integers).unwrap();
            assert!(w_list_uses_int_or_float_storage(list));
            w_list_setslice(list, 1, 3, floats).unwrap();
            assert!(w_list_uses_int_or_float_storage(list));
            assert_eq!(w_list_len(list), 3);
            assert_eq!(
                crate::floatobject::w_float_get_value(w_list_getitem(list, 1).unwrap()),
                2.5
            );
            assert_eq!(
                crate::floatobject::w_float_get_value(w_list_getitem(list, 2).unwrap()),
                4.0
            );
        }
    }

    #[test]
    fn test_list_uses_float_strategy_for_homogeneous_floats() {
        let list = w_list_new(vec![
            crate::floatobject::w_float_new(1.25),
            crate::floatobject::w_float_new(2.5),
            crate::floatobject::w_float_new(3.75),
        ]);
        unsafe {
            assert!(w_list_uses_float_storage(list));
            assert!(!w_list_uses_object_storage(list));
            assert_eq!(w_list_len(list), 3);
            let value = w_list_getitem(list, 1).unwrap();
            assert!(crate::pyobject::is_float(value));
            assert_eq!(crate::floatobject::w_float_get_value(value), 2.5);
        }
    }

    #[test]
    fn test_list_mixed_on_float_strategy_switches_to_int_or_float() {
        let setitem = w_list_new(vec![
            crate::floatobject::w_float_new(1.0),
            crate::floatobject::w_float_new(2.0),
        ]);
        let append = w_list_new(vec![
            crate::floatobject::w_float_new(1.0),
            crate::floatobject::w_float_new(2.0),
        ]);
        unsafe {
            assert!(w_list_uses_float_storage(setitem));
            assert!(w_list_setitem(setitem, 0, w_int_new(7)));
            assert!(w_list_uses_int_or_float_storage(setitem));
            assert!(crate::pyobject::is_int(w_list_getitem(setitem, 0).unwrap()));

            assert!(w_list_uses_float_storage(append));
            w_list_append(append, w_int_new(7));
            assert!(w_list_uses_int_or_float_storage(append));
            assert_eq!(w_list_len(append), 3);
            assert!(crate::pyobject::is_int(w_list_getitem(append, 2).unwrap()));
        }
    }

    // ── per-strategy operation tests ─────────────────────────────────────────
    // These verify that pop/pop_end/insert/reverse/clear/delslice do NOT
    // switch to ObjectStrategy when the list is homogeneous (int or float).

    #[test]
    fn test_int_list_pop_stays_integer_strategy() {
        // AbstractUnwrappedStrategy.pop (listobject.py)
        let list = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
        unsafe {
            assert!(w_list_uses_int_storage(list));
            let popped = w_list_pop(list, 1, true).unwrap();
            assert_eq!(crate::intobject::w_int_get_value(popped), 2);
            assert!(
                w_list_uses_int_storage(list),
                "pop must not switch strategy"
            );
            assert_eq!(w_list_len(list), 2);
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 0).unwrap()),
                1
            );
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 1).unwrap()),
                3
            );
        }
    }

    #[test]
    fn test_int_list_pop_end_stays_integer_strategy() {
        // AbstractUnwrappedStrategy.pop_end (listobject.py)
        let list = w_list_new(vec![w_int_new(10), w_int_new(20)]);
        unsafe {
            assert!(w_list_uses_int_storage(list));
            let popped = w_list_pop_end(list).unwrap();
            assert_eq!(crate::intobject::w_int_get_value(popped), 20);
            assert!(
                w_list_uses_int_storage(list),
                "pop_end must not switch strategy"
            );
            assert_eq!(w_list_len(list), 1);
        }
    }

    #[test]
    fn test_int_list_insert_stays_integer_strategy() {
        // AbstractUnwrappedStrategy.insert (listobject.py)
        let list = w_list_new(vec![w_int_new(1), w_int_new(3)]);
        unsafe {
            assert!(w_list_uses_int_storage(list));
            w_list_insert(list, 1, w_int_new(2));
            assert!(
                w_list_uses_int_storage(list),
                "insert int must not switch strategy"
            );
            assert_eq!(w_list_len(list), 3);
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 1).unwrap()),
                2
            );
        }
    }

    #[test]
    fn test_int_list_insert_float_switches_to_int_or_float() {
        // AbstractUnwrappedStrategy.switch_to_next_strategy (listobject.py)
        let list = w_list_new(vec![w_int_new(1), w_int_new(2)]);
        let fv = crate::floatobject::w_float_new(9.0);
        unsafe {
            assert!(w_list_uses_int_storage(list));
            w_list_insert(list, 1, fv);
            assert!(w_list_uses_int_or_float_storage(list));
            assert_eq!(w_list_len(list), 3);
        }
    }

    #[test]
    fn test_int_list_reverse_stays_integer_strategy() {
        // AbstractUnwrappedStrategy.reverse (listobject.py)
        let list = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
        unsafe {
            assert!(w_list_uses_int_storage(list));
            w_list_reverse(list);
            assert!(
                w_list_uses_int_storage(list),
                "reverse must not switch strategy"
            );
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 0).unwrap()),
                3
            );
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 2).unwrap()),
                1
            );
            // Residual `look_inside_iff` takes the orig arm (`!we_are_jitted()`).
            assert!(!w_list_reverse_iff(list));
        }
    }

    #[test]
    fn test_object_list_reverse_uses_setitem_fast() {
        // `rlist.py ll_reverse` stores through `ll_setitem_fast`.
        let a = w_int_new(1);
        let b = w_int_new(2);
        let c = w_int_new(3);
        let list = w_list_new_object(vec![a, b, c]);
        unsafe {
            assert!(w_list_uses_object_storage(list));
            w_list_reverse(list);
            assert!(w_list_uses_object_storage(list));
            assert!(std::ptr::eq(w_list_getitem(list, 0).unwrap(), c));
            assert!(std::ptr::eq(w_list_getitem(list, 1).unwrap(), b));
            assert!(std::ptr::eq(w_list_getitem(list, 2).unwrap(), a));
        }
    }

    #[test]
    fn list_strategy_for_iff_uses_loop_unrolling_heuristic() {
        // `rlib/jit.py loop_unrolling_heuristic`: empty unrolls; residual
        // `isconstant` is false so a non-empty list does not.
        assert!(list_strategy_for_iff(&[]));
        let items = [w_int_new(1), w_int_new(2)];
        assert!(!list_strategy_for_iff(&items));
        assert_eq!(list_strategy_for(&items), ListStrategy::Integer);
    }

    #[test]
    fn test_new_empty_uses_empty_strategy() {
        // listobject.py fresh empty list uses EmptyListStrategy.
        let list = w_list_new(Vec::new());
        unsafe {
            assert!(w_list_uses_empty_storage(list));
            assert_eq!(w_list_len(list), 0);
        }
    }

    #[test]
    fn size_strategy_finish_extend_keeps_small_sizehint() {
        // ListStrategy._extend_from_iterable cuts a too-large length hint
        // with `_resize_hint(w_list.length())`; SizeListStrategy._resize_hint
        // stores that live length.
        // [3.15-spec] extra 32 is `LIST_SMALL_ALLOCATED` and `list_resize` keeps it.
        unsafe {
            let extra = 32usize;
            let list = w_list_new(Vec::new());
            w_list_reserve_for_extend(list, extra);
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Size
            );
            let reserved_target = (extra + 1) & !1;
            assert_eq!(w_list_allocated(list), reserved_target as isize);
            assert_eq!(w_list_physical_size(list), Some(0));

            w_list_finish_extend(list);
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Size
            );
            assert_eq!(w_list_sizehint(list), Some(32));
            assert_eq!(w_list_allocated(list), 32);

            w_list_append(list, w_int_new(1));
            assert_eq!(w_list_allocated(list), 32);
        }
    }

    #[test]
    fn size_strategy_finish_extend_cuts_pending_sizehint() {
        // ListStrategy._extend_from_iterable cuts a too-large length hint
        // with `_resize_hint(w_list.length())`; SizeListStrategy._resize_hint
        // stores that live length.
        // [3.15-spec] extra 100 is above `LIST_SMALL_ALLOCATED` and is trimmed to 0.
        unsafe {
            let extra = 100usize;
            let list = w_list_new(Vec::new());
            w_list_reserve_for_extend(list, extra);
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Size
            );
            let reserved_target = (extra + 1) & !1;
            assert_eq!(w_list_allocated(list), reserved_target as isize);
            assert_eq!(w_list_physical_size(list), Some(0));

            w_list_finish_extend(list);
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Size
            );
            assert_eq!(w_list_sizehint(list), Some(0));
            assert_eq!(w_list_allocated(list), 0);

            w_list_append(list, w_int_new(1));
            let fresh = w_list_new(Vec::new());
            w_list_append(fresh, w_int_new(1));
            assert_eq!(w_list_physical_size(list), w_list_physical_size(fresh));
            assert_eq!(w_list_allocated(list), w_list_allocated(fresh));
        }
    }

    #[test]
    fn test_size_list_strategy_consumes_hint_on_first_append() {
        // listobject.py SizeListStrategy inherits EmptyListStrategy and only
        // overrides get_sizehint/_resize_hint.
        let list = w_list_new_with_sizehint(13);
        unsafe {
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Size
            );
            assert_eq!(w_list_len(list), 0);
            assert_eq!(w_list_physical_size(list), Some(0));
            w_list_append(list, w_int_new(7));
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            assert_eq!(w_list_physical_size(list), Some(13));
            assert_eq!(w_list_len(list), 1);
            assert_eq!(w_int_get_value(w_list_getitem(list, 0).unwrap()), 7);
        }
    }

    #[test]
    fn test_size_list_strategy_clone_shares_strategy_state() {
        // SizeListStrategy inherits EmptyListStrategy.clone, which retains
        // `self` rather than constructing a new strategy object.
        unsafe {
            let list = w_list_new_with_sizehint(5);
            let clone = w_list_clone(list);
            assert!(w_list_resize_hint(list, 9));
            w_list_append(clone, w_int_new(7));
            assert_eq!(w_list_physical_size(clone), Some(9));
        }
    }

    #[test]
    fn test_object_list_sizehint_preallocates_without_changing_length() {
        // BaseObjSpace._unpackiterable_unknown_length uses RPython
        // newlist_hint for a raw list[W_Root], not SizeListStrategy.
        unsafe {
            let list = w_list_new_object_with_sizehint(11);
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Object
            );
            assert_eq!(w_list_len(list), 0);
            assert_eq!(w_list_physical_size(list), Some(11));
            w_list_append(list, w_int_new(7));
            assert_eq!(w_list_physical_size(list), Some(11));

            let empty = w_list_new_object_with_sizehint(0);
            assert_eq!(w_list_physical_size(empty), Some(0));
        }
    }

    #[test]
    fn test_size_list_strategy_preallocates_each_unwrapped_storage() {
        unsafe {
            let float = w_list_new_with_sizehint(5);
            w_list_append(float, w_float_new(1.5));
            assert_eq!(
                (*(float as *const W_ListObject)).strategy,
                ListStrategy::Float
            );
            assert_eq!(w_list_physical_size(float), Some(5));

            let bytes = w_list_new_with_sizehint(6);
            w_list_append(bytes, crate::bytesobject::w_bytes_from_bytes(b"x"));
            assert_eq!(
                (*(bytes as *const W_ListObject)).strategy,
                ListStrategy::Bytes
            );
            assert_eq!(w_list_physical_size(bytes), Some(6));

            let ascii = w_list_new_with_sizehint(7);
            w_list_append(ascii, crate::unicodeobject::w_str_new("x"));
            assert_eq!(
                (*(ascii as *const W_ListObject)).strategy,
                ListStrategy::Ascii
            );
            assert_eq!(w_list_physical_size(ascii), Some(7));

            let object = w_list_new_with_sizehint(8);
            w_list_append(object, crate::w_none());
            assert_eq!(
                (*(object as *const W_ListObject)).strategy,
                ListStrategy::Object
            );
            assert_eq!(w_list_physical_size(object), Some(8));
        }
    }

    #[test]
    fn test_resize_hint_uses_rpython_capacity_policy() {
        unsafe {
            let empty = w_list_new(Vec::new());
            assert!(w_list_resize_hint(empty, 13));
            assert_eq!(
                (*(empty as *const W_ListObject)).strategy,
                ListStrategy::Size
            );
            assert_eq!(w_list_sizehint(empty), Some(13));

            let ints = w_list_new(vec![w_int_new(1), w_int_new(2)]);
            assert_eq!(w_list_physical_size(ints), Some(2));
            assert!(w_list_resize_hint(ints, 10));
            // rlist.py: newsize + 6 + (newsize >> 3)
            assert_eq!(w_list_physical_size(ints), Some(17));
            assert_eq!(w_int_get_value(w_list_getitem(ints, 1).unwrap()), 2);
        }
    }

    #[test]
    fn test_clear_keeps_typed_strategy_empty_backing() {
        // [3.15-spec] list_clear leaves the list touched; strategy stays Integer.
        let list = w_list_new(vec![w_int_new(1), w_int_new(2)]);
        unsafe {
            assert!(w_list_uses_int_storage(list));
            w_list_clear(list);
            assert!(
                w_list_uses_int_storage(list),
                "clear must keep IntegerListStrategy"
            );
            assert!(!w_list_uses_empty_storage(list));
            assert_eq!(w_list_len(list), 0);
            assert_eq!(w_list_physical_size(list), Some(0));
            w_list_append(list, crate::unicodeobject::w_str_new("x"));
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Object
            );
            assert_eq!(w_list_len(list), 1);
        }
    }

    #[test]
    fn test_clear_on_empty_strategy_is_noop() {
        let list = w_list_new(Vec::new());
        unsafe {
            assert!(w_list_uses_empty_storage(list));
            w_list_clear(list);
            assert!(w_list_uses_empty_storage(list));
            assert_eq!(w_list_len(list), 0);
        }
    }

    #[test]
    fn test_delslice_and_setslice_empty_keep_integer_strategy() {
        let list = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
        let empty = w_list_new(Vec::new());
        unsafe {
            w_list_delslice(list, 0, 3);
            assert!(w_list_uses_int_storage(list));
            assert_eq!(w_list_len(list), 0);

            let list = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
            w_list_setslice(list, 0, 3, empty).unwrap();
            assert!(w_list_uses_int_storage(list));
            assert_eq!(w_list_len(list), 0);
        }
    }

    /// `list[1:2] = list` on each unwrapped strategy: the donor is read before
    /// the receiver's storage changes.
    #[test]
    fn test_setslice_of_itself_keeps_typed_strategy() {
        let ints = || vec![w_int_new(1), w_int_new(2), w_int_new(3)];
        let floats = || vec![w_float_new(1.0), w_float_new(2.0), w_float_new(3.0)];
        let mixed = || vec![w_int_new(1), w_float_new(2.0), w_int_new(3)];
        for (items, strategy) in [
            (ints(), ListStrategy::Integer),
            (floats(), ListStrategy::Float),
            (mixed(), ListStrategy::IntOrFloat),
        ] {
            let list = w_list_new(items);
            unsafe {
                assert_eq!((*(list as *const W_ListObject)).strategy, strategy);
                w_list_setslice(list, 1, 2, list).unwrap();
                assert_eq!((*(list as *const W_ListObject)).strategy, strategy);
                let values: Vec<f64> = (0..w_list_len(list))
                    .map(|i| {
                        let item = w_list_getitem(list, i as i64).unwrap();
                        if crate::is_float(item) {
                            w_float_get_value(item)
                        } else {
                            crate::w_int_get_value(item) as f64
                        }
                    })
                    .collect();
                assert_eq!(values, [1.0, 1.0, 2.0, 3.0, 3.0]);
            }
        }
    }

    #[test]
    fn test_publish_physical_capacity_restores_exact_slots() {
        let list = w_list_new(Vec::new());
        unsafe {
            for i in 0..19 {
                w_list_append(list, w_int_new(i));
            }
            assert_eq!(w_list_physical_size(list), Some(24));
            assert_eq!(w_list_len(list), 19);
            let items = w_list_items_copy_as_vec(list);
            w_list_init_items(list, items);
            assert_eq!(w_list_physical_size(list), Some(19));
            w_list_publish_physical_capacity(list, 24);
            assert_eq!(w_list_physical_size(list), Some(24));
            assert_eq!(w_list_len(list), 19);
        }
    }

    #[test]
    fn test_empty_first_append_picks_typed_strategy() {
        // listobject.py EmptyListStrategy.append picks the typed strategy
        // matching the first item.
        let ints = w_list_new(Vec::new());
        let floats = w_list_new(Vec::new());
        unsafe {
            assert!(w_list_uses_empty_storage(ints));
            w_list_append(ints, w_int_new(7));
            assert!(w_list_uses_int_storage(ints));
            assert_eq!(w_list_len(ints), 1);
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(ints, 0).unwrap()),
                7
            );
            assert!(w_list_uses_empty_storage(floats));
            w_list_append(floats, crate::floatobject::w_float_new(2.5));
            assert!(w_list_uses_float_storage(floats));
            assert_eq!(w_list_len(floats), 1);
        }
    }

    #[test]
    fn test_int_list_delslice_stays_integer_strategy() {
        // AbstractUnwrappedStrategy.deleteslice (listobject.py)
        let list = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3), w_int_new(4)]);
        unsafe {
            assert!(w_list_uses_int_storage(list));
            w_list_delslice(list, 1, 3);
            assert!(
                w_list_uses_int_storage(list),
                "delslice must not switch strategy"
            );
            assert_eq!(w_list_len(list), 2);
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 0).unwrap()),
                1
            );
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 1).unwrap()),
                4
            );
        }
    }

    #[test]
    fn test_list_deleteslice_extended_step() {
        // AbstractUnwrappedStrategy.deleteslice (listobject.py): positive
        // step, negative step, empty slice, wrapping `i64::MIN` step.
        let list = w_list_new((0..6).map(w_int_new).collect());
        unsafe {
            w_list_deleteslice(list, 0, 2, 3);
            assert!(w_list_uses_int_storage(list));
            assert_eq!(w_list_len(list), 3);
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 0).unwrap()),
                1
            );
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 1).unwrap()),
                3
            );
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 2).unwrap()),
                5
            );
        }
        let list = w_list_new((0..6).map(w_int_new).collect());
        unsafe {
            w_list_deleteslice(list, 5, -2, 3);
            assert_eq!(w_list_len(list), 3);
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 0).unwrap()),
                0
            );
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 1).unwrap()),
                2
            );
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 2).unwrap()),
                4
            );
        }
        let list = w_list_new((0..6).map(w_int_new).collect());
        unsafe {
            w_list_deleteslice(list, 2, 1, 0);
            assert_eq!(w_list_len(list), 6);
        }
        let list = w_list_new((0..8).map(w_int_new).collect());
        unsafe {
            w_list_deleteslice(list, 7, i64::MIN, 1);
            assert_eq!(w_list_len(list), 7);
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 6).unwrap()),
                6
            );
        }
        let objects = w_list_new_object((0..6).map(w_int_new).collect());
        unsafe {
            assert!(w_list_uses_object_storage(objects));
            w_list_deleteslice(objects, 0, 2, 3);
            assert!(w_list_uses_object_storage(objects));
            assert_eq!(w_list_len(objects), 3);
        }
        let floats = w_list_new(
            (0..6)
                .map(|n| crate::floatobject::w_float_new(n as f64))
                .collect(),
        );
        unsafe {
            assert!(w_list_uses_float_storage(floats));
            w_list_deleteslice(floats, 0, 2, 3);
            assert!(w_list_uses_float_storage(floats));
            assert_eq!(w_list_len(floats), 3);
        }
    }

    #[test]
    fn test_deleteslice_negative_step_one_resize() {
        // AbstractUnwrappedStrategy.deleteslice: `del l[99:17:-1]` on an
        // Integer list of 100, then one `_ll_list_resize_le`.
        let list = w_list_new((0..100).map(w_int_new).collect());
        unsafe {
            assert!(w_list_uses_int_storage(list));
            assert_eq!(w_list_len(list), 100);
            let cap_before = w_list_physical_size(list).unwrap();
            assert_eq!(cap_before, 100);
            w_list_deleteslice(list, 99, -1, 82);
            assert_eq!(w_list_len(list), 18);
            for i in 0..18 {
                assert_eq!(
                    crate::intobject::w_int_get_value(w_list_getitem(list, i).unwrap()),
                    i
                );
            }
            let expected = list_resize_target(cap_before, cap_before, 18);
            assert_eq!(w_list_physical_size(list), Some(expected));
        }
    }

    #[test]
    fn test_deleteslice_object_strategy_step_3() {
        // AbstractUnwrappedStrategy.deleteslice compact loop on Object storage.
        let items: Vec<PyObjectRef> = (0..10).map(|i| crate::w_str_new(&i.to_string())).collect();
        let list = w_list_new_object(items);
        unsafe {
            assert_eq!(
                (*(list as *const W_ListObject)).strategy,
                ListStrategy::Object
            );
            w_list_deleteslice(list, 0, 3, 4);
            assert_eq!(w_list_len(list), 6);
            let expect = ["1", "2", "4", "5", "7", "8"];
            for (i, s) in expect.iter().enumerate() {
                assert_eq!(
                    crate::w_str_get_wtf8(w_list_getitem(list, i as i64).unwrap()),
                    *s
                );
            }
        }
    }

    #[test]
    fn test_float_list_pop_stays_float_strategy() {
        // AbstractUnwrappedStrategy.pop (listobject.py)
        let list = w_list_new(vec![
            crate::floatobject::w_float_new(1.0),
            crate::floatobject::w_float_new(2.0),
            crate::floatobject::w_float_new(3.0),
        ]);
        unsafe {
            assert!(w_list_uses_float_storage(list));
            let popped = w_list_pop(list, 0, true).unwrap();
            assert_eq!(crate::floatobject::w_float_get_value(popped), 1.0);
            assert!(
                w_list_uses_float_storage(list),
                "pop must not switch strategy"
            );
            assert_eq!(w_list_len(list), 2);
        }
    }

    #[test]
    fn test_float_list_reverse_stays_float_strategy() {
        // AbstractUnwrappedStrategy.reverse (listobject.py)
        let list = w_list_new(vec![
            crate::floatobject::w_float_new(1.0),
            crate::floatobject::w_float_new(2.0),
        ]);
        unsafe {
            assert!(w_list_uses_float_storage(list));
            w_list_reverse(list);
            assert!(
                w_list_uses_float_storage(list),
                "reverse must not switch strategy"
            );
            assert_eq!(
                crate::floatobject::w_float_get_value(w_list_getitem(list, 0).unwrap()),
                2.0
            );
        }
    }

    #[test]
    fn object_strategy_new_reloads_items_from_the_pin_set() {
        let items = vec![w_int_new(1), w_int_new(2), w_int_new(3)];
        let list = w_list_new_with_strategy(items, ListStrategy::Object);
        unsafe {
            assert_eq!(w_list_len(list), 3);
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 0).unwrap()),
                1
            );
            assert_eq!(
                crate::intobject::w_int_get_value(w_list_getitem(list, 2).unwrap()),
                3
            );
        }
    }

    #[test]
    fn object_remove_moves_the_tail() {
        let items: Vec<PyObjectRef> = (0..5).map(w_int_new).collect();
        let list = w_list_new_object(items);
        unsafe {
            assert!(w_list_uses_object_storage(list));
            let removed = w_list_pop(list, 2, true).unwrap();
            assert_eq!(crate::intobject::w_int_get_value(removed), 2);
            assert_eq!(w_list_len(list), 4);
            let expect = [0, 1, 3, 4];
            for (i, v) in expect.iter().enumerate() {
                assert_eq!(
                    crate::intobject::w_int_get_value(w_list_getitem(list, i as i64).unwrap()),
                    *v
                );
            }
        }
    }

    unsafe fn list_storage_ptr(obj: PyObjectRef) -> *mut u8 {
        let list = &*(obj as *const W_ListObject);
        match list.strategy {
            ListStrategy::Integer | ListStrategy::IntOrFloat => list.int_items.block as *mut u8,
            ListStrategy::Float => list.float_items.block as *mut u8,
            ListStrategy::Bytes => list.bytes_items.block as *mut u8,
            ListStrategy::Ascii => list.ascii_items.block as *mut u8,
            _ => list.items as *mut u8,
        }
    }

    unsafe fn assert_item_eq(left: PyObjectRef, right: PyObjectRef, i: i64) {
        let a = w_list_getitem(left, i).unwrap();
        let b = w_list_getitem(right, i).unwrap();
        if crate::pyobject::is_int(a) {
            assert!(crate::pyobject::is_int(b));
            assert_eq!(w_int_get_value(a), w_int_get_value(b));
        } else if crate::pyobject::is_float(a) {
            assert!(crate::pyobject::is_float(b));
            assert_eq!(
                crate::floatobject::w_float_get_value(a).to_bits(),
                crate::floatobject::w_float_get_value(b).to_bits()
            );
        } else if crate::bytesobject::is_bytes(a) {
            assert_eq!(
                crate::bytesobject::w_bytes_data(a),
                crate::bytesobject::w_bytes_data(b)
            );
        } else if crate::unicodeobject::is_str(a) {
            assert_eq!(crate::w_str_get_wtf8(a), crate::w_str_get_wtf8(b));
        } else {
            assert!(std::ptr::eq(a, b));
        }
    }

    unsafe fn assert_repeated_items(src: PyObjectRef, dst: PyObjectRef, factor: i64) {
        let src_len = w_list_len(src) as i64;
        assert_eq!(w_list_len(dst) as i64, src_len * factor);
        let mut i = 0i64;
        while i < src_len * factor {
            let src_item = w_list_getitem(src, i % src_len).unwrap();
            let dst_item = w_list_getitem(dst, i).unwrap();
            if crate::pyobject::is_int(src_item) {
                assert_eq!(w_int_get_value(src_item), w_int_get_value(dst_item));
            } else if crate::pyobject::is_float(src_item) {
                assert_eq!(
                    crate::floatobject::w_float_get_value(src_item).to_bits(),
                    crate::floatobject::w_float_get_value(dst_item).to_bits()
                );
            } else if crate::bytesobject::is_bytes(src_item) {
                assert_eq!(
                    crate::bytesobject::w_bytes_data(src_item),
                    crate::bytesobject::w_bytes_data(dst_item)
                );
            } else if crate::unicodeobject::is_str(src_item) {
                assert_eq!(
                    crate::w_str_get_wtf8(src_item),
                    crate::w_str_get_wtf8(dst_item)
                );
            } else {
                assert!(std::ptr::eq(src_item, dst_item));
            }
            i += 1;
        }
    }

    unsafe fn assert_clone_and_mul_keep(src: PyObjectRef, strategy: ListStrategy) {
        assert_eq!((*(src as *const W_ListObject)).strategy, strategy);
        let src_len = w_list_len(src);
        let clone = w_list_clone(src);
        assert!(!clone.is_null());
        assert_eq!((*(clone as *const W_ListObject)).strategy, strategy);
        assert_eq!(w_list_len(clone), src_len);
        for i in 0..src_len as i64 {
            assert_item_eq(src, clone, i);
        }
        if src_len > 0 {
            assert_ne!(list_storage_ptr(src), list_storage_ptr(clone));
        }
        for factor in [0i64, 1, 3] {
            let product = w_list_mul(src, factor);
            assert!(!product.is_null());
            assert_eq!((*(product as *const W_ListObject)).strategy, strategy);
            assert_eq!(w_list_len(product), src_len * factor as usize);
            if factor == 0 {
                continue;
            }
            assert_repeated_items(src, product, factor);
        }
    }

    #[test]
    fn clone_and_mul_keep_strategy_and_items_for_each_storage() {
        unsafe {
            assert_clone_and_mul_keep(
                w_list_new(vec![w_int_new(1), w_int_new(2)]),
                ListStrategy::Integer,
            );
            assert_clone_and_mul_keep(
                w_list_new(vec![
                    w_int_new(42),
                    crate::floatobject::w_float_new(42.0),
                    crate::floatobject::w_float_new(-0.0),
                ]),
                ListStrategy::IntOrFloat,
            );
            assert_clone_and_mul_keep(
                w_list_new(vec![
                    crate::floatobject::w_float_new(1.25),
                    crate::floatobject::w_float_new(2.5),
                ]),
                ListStrategy::Float,
            );
            assert_clone_and_mul_keep(
                w_list_new(vec![crate::w_none(), crate::w_str_new("obj")]),
                ListStrategy::Object,
            );
            assert_clone_and_mul_keep(
                w_list_new(vec![
                    crate::bytesobject::w_bytes_from_bytes(b"a"),
                    crate::bytesobject::w_bytes_from_bytes(b"b"),
                ]),
                ListStrategy::Bytes,
            );
            assert_clone_and_mul_keep(
                w_list_new(vec![crate::w_str_new("alpha"), crate::w_str_new("beta")]),
                ListStrategy::Ascii,
            );
        }
    }

    unsafe fn assert_length_one_mul(src: PyObjectRef, factor: i64) {
        let product = w_list_mul(src, factor);
        assert!(!product.is_null());
        assert_eq!(
            (*(product as *const W_ListObject)).strategy,
            (*(src as *const W_ListObject)).strategy
        );
        assert_eq!(w_list_len(product), factor as usize);
        assert_repeated_items(src, product, factor);
    }

    #[test]
    fn length_one_mul_zero_and_nonzero_items() {
        unsafe {
            assert_length_one_mul(w_list_new(vec![w_int_new(0)]), 3);
            assert_length_one_mul(w_list_new(vec![w_int_new(7)]), 3);
            assert_length_one_mul(w_list_new(vec![crate::floatobject::w_float_new(0.0)]), 3);
            assert_length_one_mul(w_list_new(vec![crate::floatobject::w_float_new(1.5)]), 3);
            assert_length_one_mul(w_list_new(vec![crate::w_none()]), 3);
            assert_length_one_mul(w_list_new(vec![w_list_new(vec![w_int_new(1)])]), 3);
            assert_length_one_mul(
                w_list_new(vec![crate::bytesobject::w_bytes_from_bytes(b"")]),
                3,
            );
            assert_length_one_mul(
                w_list_new(vec![crate::bytesobject::w_bytes_from_bytes(b"x")]),
                3,
            );
            assert_length_one_mul(w_list_new(vec![crate::w_str_new("")]), 3);
            assert_length_one_mul(w_list_new(vec![crate::w_str_new("x")]), 3);
        }
    }

    #[test]
    fn float_mul_and_clone_keep_negative_zero_sign() {
        let src = w_list_new(vec![crate::floatobject::w_float_new(-0.0)]);
        unsafe {
            assert_eq!(
                (*(src as *const W_ListObject)).strategy,
                ListStrategy::Float
            );
            let clone = w_list_clone(src);
            let cloned = crate::floatobject::w_float_get_value(w_list_getitem(clone, 0).unwrap());
            assert!(cloned.is_sign_negative());
            assert_eq!(cloned.to_bits(), (-0.0f64).to_bits());
            let product = w_list_mul(src, 3);
            assert_eq!(w_list_len(product), 3);
            for i in 0..3 {
                let value =
                    crate::floatobject::w_float_get_value(w_list_getitem(product, i).unwrap());
                assert!(value.is_sign_negative());
                assert_eq!(value.to_bits(), (-0.0f64).to_bits());
            }
            let mixed = w_list_new(vec![w_int_new(1), crate::floatobject::w_float_new(-0.0)]);
            assert_eq!(
                (*(mixed as *const W_ListObject)).strategy,
                ListStrategy::IntOrFloat
            );
            let mixed_clone = w_list_clone(mixed);
            let mixed_zero =
                crate::floatobject::w_float_get_value(w_list_getitem(mixed_clone, 1).unwrap());
            assert!(mixed_zero.is_sign_negative());
        }
    }

    #[test]
    fn mul_overflow_leaves_pending_memory_error() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let _hook_lock = crate::gc_hook::hook_test_guard();
        static PENDING: AtomicBool = AtomicBool::new(false);
        fn raise() {
            if crate::gc_hook::hook_test_effects_visible() {
                PENDING.store(true, Ordering::SeqCst);
            }
        }
        fn occurred() -> bool {
            crate::gc_hook::hook_test_effects_visible() && PENDING.load(Ordering::SeqCst)
        }
        PENDING.store(false, Ordering::SeqCst);
        majit_gc::set_active_raise_memory_error(Some(raise));
        majit_gc::set_active_exception_occurred(Some(occurred));
        let floats = |v: f64| crate::floatobject::w_float_new(v);
        // `i64::MAX` overflows `length * factor` for two items; `1 << 61`
        // fits it, and overflows the byte size of the array instead.
        for (list, factor) in [
            (w_list_new(vec![w_int_new(1), w_int_new(2)]), i64::MAX),
            (w_list_new(vec![w_int_new(1), w_int_new(2)]), 1 << 61),
            (w_list_new(vec![w_int_new(1)]), 1 << 61),
            (w_list_new(vec![floats(1.5), floats(2.5)]), 1 << 61),
            (w_list_new(vec![floats(1.5)]), 1 << 61),
            (w_list_new_object(vec![w_int_new(1), w_int_new(2)]), 1 << 61),
            (w_list_new_object(vec![w_int_new(1)]), 1 << 61),
        ] {
            PENDING.store(false, Ordering::SeqCst);
            unsafe {
                assert!(w_list_mul(list, factor).is_null());
            }
            assert!(crate::gc_hook::gc_alloc_failed_pending());
        }
        PENDING.store(false, Ordering::SeqCst);
        majit_gc::set_active_raise_memory_error(None);
        majit_gc::set_active_exception_occurred(None);
    }

    #[test]
    fn range_receiver_keeps_strategy_after_mul() {
        let simple = w_list_new_range(0, 1, 4);
        let range = w_list_new_range(10, -2, 4);
        unsafe {
            let simple_product = w_list_mul(simple, 3);
            assert_eq!(
                (*(simple as *const W_ListObject)).strategy,
                ListStrategy::SimpleRange
            );
            assert_eq!(w_list_len(simple), 4);
            assert_eq!(w_int_get_value(w_list_getitem(simple, 0).unwrap()), 0);
            assert_eq!(
                (*(simple_product as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            assert_eq!(w_list_len(simple_product), 12);
            assert_eq!(
                w_int_get_value(w_list_getitem(simple_product, 4).unwrap()),
                0
            );
            let range_product = w_list_mul(range, 2);
            assert_eq!(
                (*(range as *const W_ListObject)).strategy,
                ListStrategy::Range
            );
            assert_eq!(w_list_len(range), 4);
            assert_eq!(w_int_get_value(w_list_getitem(range, 0).unwrap()), 10);
            assert_eq!(
                (*(range_product as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            assert_eq!(w_list_len(range_product), 8);
        }
    }

    const ADD_EXTEND_STRATEGIES: [ListStrategy; 10] = [
        ListStrategy::Empty,
        ListStrategy::Size,
        ListStrategy::SimpleRange,
        ListStrategy::Range,
        ListStrategy::Integer,
        ListStrategy::IntOrFloat,
        ListStrategy::Float,
        ListStrategy::Object,
        ListStrategy::Bytes,
        ListStrategy::Ascii,
    ];

    unsafe fn list_of_strategy(strategy: ListStrategy) -> PyObjectRef {
        match strategy {
            ListStrategy::Empty => w_list_new(Vec::new()),
            ListStrategy::Size => w_list_new_with_sizehint(4),
            ListStrategy::SimpleRange => w_list_new_range(0, 1, 3),
            ListStrategy::Range => w_list_new_range(5, 2, 3),
            ListStrategy::Integer => w_list_new(vec![w_int_new(1), w_int_new(2)]),
            ListStrategy::IntOrFloat => {
                w_list_new(vec![w_int_new(1), crate::floatobject::w_float_new(2.0)])
            }
            ListStrategy::Float => w_list_new(vec![
                crate::floatobject::w_float_new(1.5),
                crate::floatobject::w_float_new(2.5),
            ]),
            ListStrategy::Object => w_list_new(vec![crate::w_none(), w_int_new(1)]),
            ListStrategy::Bytes => w_list_new(vec![
                crate::bytesobject::w_bytes_from_bytes(b"a"),
                crate::bytesobject::w_bytes_from_bytes(b"b"),
            ]),
            ListStrategy::Ascii => w_list_new(vec![crate::w_str_new("a"), crate::w_str_new("b")]),
            ListStrategy::CPy => unreachable!("the items are the C API layer's"),
        }
    }

    fn expected_extend_strategy(
        recv: ListStrategy,
        donor: ListStrategy,
        donor_len: usize,
    ) -> ListStrategy {
        let recv = match recv {
            ListStrategy::SimpleRange | ListStrategy::Range => ListStrategy::Integer,
            other => other,
        };
        if donor_len == 0 {
            return recv;
        }
        if matches!(recv, ListStrategy::Empty | ListStrategy::Size) {
            return donor;
        }
        if recv == donor
            && matches!(
                recv,
                ListStrategy::Integer
                    | ListStrategy::IntOrFloat
                    | ListStrategy::Float
                    | ListStrategy::Object
                    | ListStrategy::Bytes
                    | ListStrategy::Ascii
            )
        {
            return recv;
        }
        if recv == ListStrategy::Integer
            && matches!(donor, ListStrategy::SimpleRange | ListStrategy::Range)
        {
            return ListStrategy::Integer;
        }
        if recv == ListStrategy::Integer
            && matches!(donor, ListStrategy::Float | ListStrategy::IntOrFloat)
        {
            return ListStrategy::IntOrFloat;
        }
        if recv == ListStrategy::Float
            && matches!(donor, ListStrategy::Integer | ListStrategy::IntOrFloat)
        {
            return ListStrategy::IntOrFloat;
        }
        if recv == ListStrategy::IntOrFloat
            && matches!(donor, ListStrategy::Integer | ListStrategy::Float)
        {
            return ListStrategy::IntOrFloat;
        }
        ListStrategy::Object
    }

    fn expected_add_strategy(
        left: ListStrategy,
        left_len: usize,
        right: ListStrategy,
        right_len: usize,
    ) -> ListStrategy {
        if left_len == 0 {
            return right;
        }
        expected_extend_strategy(left, right, right_len)
    }

    unsafe fn assert_object_item_eq(left: PyObjectRef, right: PyObjectRef) {
        if crate::pyobject::is_int(left) {
            assert!(crate::pyobject::is_int(right));
            assert_eq!(w_int_get_value(left), w_int_get_value(right));
        } else if crate::pyobject::is_float(left) {
            assert!(crate::pyobject::is_float(right));
            assert_eq!(
                crate::floatobject::w_float_get_value(left).to_bits(),
                crate::floatobject::w_float_get_value(right).to_bits()
            );
        } else if crate::bytesobject::is_bytes(left) {
            assert_eq!(
                crate::bytesobject::w_bytes_data(left),
                crate::bytesobject::w_bytes_data(right)
            );
        } else if crate::unicodeobject::is_str(left) {
            assert_eq!(crate::w_str_get_wtf8(left), crate::w_str_get_wtf8(right));
        } else {
            assert!(std::ptr::eq(left, right));
        }
    }

    unsafe fn assert_concat_items(dst: PyObjectRef, left: PyObjectRef, right: PyObjectRef) {
        let n1 = w_list_len(left) as i64;
        let n2 = w_list_len(right) as i64;
        assert_eq!(w_list_len(dst) as i64, n1 + n2);
        let mut i = 0i64;
        while i < n1 {
            assert_object_item_eq(
                w_list_getitem(dst, i).unwrap(),
                w_list_getitem(left, i).unwrap(),
            );
            i += 1;
        }
        let mut j = 0i64;
        while j < n2 {
            assert_object_item_eq(
                w_list_getitem(dst, n1 + j).unwrap(),
                w_list_getitem(right, j).unwrap(),
            );
            j += 1;
        }
    }

    unsafe fn assert_list_unchanged(now: PyObjectRef, snapshot: PyObjectRef) {
        assert_eq!(
            (*(now as *const W_ListObject)).strategy,
            (*(snapshot as *const W_ListObject)).strategy
        );
        assert_eq!(w_list_len(now), w_list_len(snapshot));
        let n = w_list_len(now) as i64;
        let mut i = 0i64;
        while i < n {
            assert_item_eq(now, snapshot, i);
            i += 1;
        }
    }

    #[test]
    fn add_and_extend_every_strategy_pair() {
        unsafe {
            for &left_s in &ADD_EXTEND_STRATEGIES {
                for &right_s in &ADD_EXTEND_STRATEGIES {
                    let a = list_of_strategy(left_s);
                    let b = list_of_strategy(right_s);
                    assert_eq!((*(a as *const W_ListObject)).strategy, left_s);
                    assert_eq!((*(b as *const W_ListObject)).strategy, right_s);
                    let a_snap = w_list_clone(a);
                    let b_snap = w_list_clone(b);
                    let sum = w_list_add(a, b);
                    assert!(!sum.is_null(), "add {left_s:?} + {right_s:?}");
                    assert_eq!(
                        (*(sum as *const W_ListObject)).strategy,
                        expected_add_strategy(
                            left_s,
                            w_list_len(a_snap),
                            right_s,
                            w_list_len(b_snap)
                        ),
                        "add strategy {left_s:?} + {right_s:?}"
                    );
                    assert_concat_items(sum, a_snap, b_snap);
                    assert_list_unchanged(a, a_snap);
                    assert_list_unchanged(b, b_snap);

                    let dest = list_of_strategy(left_s);
                    let donor = list_of_strategy(right_s);
                    let dest_snap = w_list_clone(dest);
                    let donor_snap = w_list_clone(donor);
                    w_list_extend_from_list(dest, donor);
                    assert!(
                        !crate::gc_hook::gc_alloc_failed_pending(),
                        "extend {left_s:?} += {right_s:?}"
                    );
                    assert_eq!(
                        (*(dest as *const W_ListObject)).strategy,
                        expected_extend_strategy(left_s, right_s, w_list_len(donor_snap)),
                        "extend strategy {left_s:?} += {right_s:?}"
                    );
                    assert_concat_items(dest, dest_snap, donor_snap);
                    assert_list_unchanged(donor, donor_snap);
                }
            }
        }
    }

    /// `list_concat_lock_held` allocates `Py_SIZE(a) + Py_SIZE(b)` slots.
    #[test]
    fn add_allocates_the_exact_length() {
        unsafe {
            for &left_s in &ADD_EXTEND_STRATEGIES {
                for &right_s in &ADD_EXTEND_STRATEGIES {
                    let sum = w_list_add(list_of_strategy(left_s), list_of_strategy(right_s));
                    let list = &*(sum as *const W_ListObject);
                    if let Some(capacity) = strategy_capacity(list) {
                        assert_eq!(capacity, w_list_len(sum), "{left_s:?} + {right_s:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn extend_self_for_each_storage() {
        unsafe {
            for &strategy in &ADD_EXTEND_STRATEGIES {
                let list = list_of_strategy(strategy);
                let snap = w_list_clone(list);
                let n = w_list_len(list);
                w_list_extend_from_list(list, list);
                assert!(
                    !crate::gc_hook::gc_alloc_failed_pending(),
                    "self-extend {strategy:?}"
                );
                assert_eq!(
                    (*(list as *const W_ListObject)).strategy,
                    expected_extend_strategy(strategy, strategy, n),
                    "self-extend strategy {strategy:?}"
                );
                assert_concat_items(list, snap, snap);
            }
        }
    }

    unsafe fn append_compatible(list: PyObjectRef) {
        match (*(list as *const W_ListObject)).strategy {
            ListStrategy::Empty
            | ListStrategy::Size
            | ListStrategy::Integer
            | ListStrategy::IntOrFloat
            | ListStrategy::SimpleRange
            | ListStrategy::Range => {
                w_list_append(list, w_int_new(99));
            }
            ListStrategy::Float => {
                w_list_append(list, crate::floatobject::w_float_new(99.0));
            }
            ListStrategy::Object | ListStrategy::CPy => {
                w_list_append(list, crate::w_none());
            }
            ListStrategy::Bytes => {
                w_list_append(list, crate::bytesobject::w_bytes_from_bytes(b"z"));
            }
            ListStrategy::Ascii => {
                w_list_append(list, crate::w_str_new("z"));
            }
        }
    }

    unsafe fn assert_copy_into_pair(dest: PyObjectRef, donor: PyObjectRef, label: &str) {
        let dest_strategy = (*(dest as *const W_ListObject)).strategy;
        let donor_strategy = (*(donor as *const W_ListObject)).strategy;
        let allocated_before = w_list_allocated(dest);
        let sizehint_before = if dest_strategy == ListStrategy::Size {
            sizehint_state_value((*(dest as *const W_ListObject)).items)
        } else {
            0
        };
        let n = w_list_len(donor);
        let donor_snap = w_list_clone(donor);
        let expected_strategy =
            if matches!(donor_strategy, ListStrategy::Empty | ListStrategy::Size) {
                dest_strategy
            } else {
                donor_strategy
            };
        let expected_allocated =
            if matches!(donor_strategy, ListStrategy::Empty | ListStrategy::Size) {
                allocated_before
            } else if matches!(
                donor_strategy,
                ListStrategy::SimpleRange | ListStrategy::Range
            ) {
                0
            } else if dest_strategy == ListStrategy::Empty {
                n as isize
            } else {
                let sizehint = if sizehint_before < 0 {
                    0
                } else {
                    sizehint_before as usize
                };
                list_resize_target(sizehint, 0, n) as isize
            };

        copy_into(dest, donor);
        assert!(
            !crate::gc_hook::gc_alloc_failed_pending(),
            "copy_into {label} {donor_strategy:?}"
        );
        assert_eq!(
            (*(dest as *const W_ListObject)).strategy,
            expected_strategy,
            "copy_into strategy {label} {donor_strategy:?}"
        );
        assert_eq!(
            w_list_len(dest),
            n,
            "copy_into len {label} {donor_strategy:?}"
        );
        let mut i = 0i64;
        while i < n as i64 {
            assert_item_eq(dest, donor_snap, i);
            i += 1;
        }
        assert_eq!(
            w_list_allocated(dest),
            expected_allocated,
            "copy_into allocated {label} {donor_strategy:?}"
        );
        assert_list_unchanged(donor, donor_snap);
        if n > 0
            && matches!(
                donor_strategy,
                ListStrategy::Integer
                    | ListStrategy::IntOrFloat
                    | ListStrategy::Float
                    | ListStrategy::Object
                    | ListStrategy::Bytes
                    | ListStrategy::Ascii
            )
        {
            assert_ne!(
                list_storage_ptr(dest),
                list_storage_ptr(donor),
                "copy_into storage {label} {donor_strategy:?}"
            );
        }
        if n > 0
            && matches!(
                donor_strategy,
                ListStrategy::SimpleRange | ListStrategy::Range
            )
        {
            assert_eq!(
                list_storage_ptr(dest),
                list_storage_ptr(donor),
                "copy_into range share {label} {donor_strategy:?}"
            );
        }
        if expected_strategy == ListStrategy::Object {
            let list = &*(dest as *const W_ListObject);
            let cap = ll_list_obj_capacity(list);
            let len = ll_list_obj_length(list);
            let base = items_block_items_base(list.items);
            let mut slot = len;
            while slot < cap {
                assert!(
                    (*base.add(slot)).is_null(),
                    "copy_into object slot {slot} {label}"
                );
                slot += 1;
            }
        }

        let dest_len = w_list_len(dest);
        append_compatible(dest);
        assert_list_unchanged(donor, donor_snap);
        assert_eq!(w_list_len(dest), dest_len + 1);
        let dest_after_append = w_list_clone(dest);
        let donor_len = w_list_len(donor);
        append_compatible(donor);
        assert_eq!(w_list_len(dest), dest_len + 1);
        assert_list_unchanged(dest, dest_after_append);
        assert_eq!(w_list_len(donor), donor_len + 1);
    }

    #[test]
    fn copy_into_every_donor_into_empty_and_size() {
        unsafe {
            for &donor_s in &ADD_EXTEND_STRATEGIES {
                let dest = w_list_new(Vec::new());
                let donor = list_of_strategy(donor_s);
                assert_eq!(
                    (*(dest as *const W_ListObject)).strategy,
                    ListStrategy::Empty
                );
                assert_copy_into_pair(dest, donor, "empty");

                let dest = w_list_new_with_sizehint(4);
                let donor = list_of_strategy(donor_s);
                assert_eq!(
                    (*(dest as *const W_ListObject)).strategy,
                    ListStrategy::Size
                );
                assert_copy_into_pair(dest, donor, "size");
            }
        }
    }

    #[test]
    fn setslice_empty_and_size_keep_copy_into_capacity() {
        unsafe {
            let donor = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
            let empty = w_list_new(Vec::new());
            let empty_allocated = w_list_allocated(empty);
            assert_eq!(empty_allocated, 0);
            w_list_setslice(empty, 0, 0, donor).unwrap();
            assert_eq!(
                (*(empty as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            assert_eq!(w_list_len(empty), 3);
            assert_eq!(w_list_allocated(empty), 3);

            let size = w_list_new_with_sizehint(4);
            let sizehint = sizehint_state_value((*(size as *const W_ListObject)).items);
            w_list_setslice(size, 0, 0, donor).unwrap();
            assert_eq!(
                (*(size as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            assert_eq!(w_list_len(size), 3);
            let sizehint = if sizehint < 0 { 0 } else { sizehint as usize };
            assert_eq!(
                w_list_allocated(size),
                list_resize_target(sizehint, 0, 3) as isize
            );
        }
    }

    fn expected_getslice_strategy(strategy: ListStrategy) -> ListStrategy {
        match strategy {
            ListStrategy::Empty | ListStrategy::Size => ListStrategy::Empty,
            ListStrategy::SimpleRange | ListStrategy::Range => ListStrategy::Integer,
            other => other,
        }
    }

    unsafe fn assert_sliced_items(
        dest: PyObjectRef,
        src: PyObjectRef,
        start: i64,
        step: i64,
        length: i64,
    ) {
        assert_eq!(w_list_len(dest) as i64, length);
        let mut i = 0i64;
        while i < length {
            assert_object_item_eq(
                w_list_getitem(dest, i).unwrap(),
                w_list_getitem(src, start + i * step).unwrap(),
            );
            i += 1;
        }
    }

    unsafe fn assert_getslice_independence(src: PyObjectRef, sliced: PyObjectRef) {
        let src_snap = w_list_clone(src);
        let sliced_snap = w_list_clone(sliced);
        append_compatible(src);
        assert_list_unchanged(sliced, sliced_snap);
        let src_after = w_list_clone(src);
        append_compatible(sliced);
        assert_list_unchanged(src, src_after);
        assert_eq!(w_list_len(sliced), w_list_len(sliced_snap) + 1);
        assert_eq!(w_list_len(src), w_list_len(src_snap) + 1);
    }

    #[test]
    fn getslice_every_strategy_step_full_and_empty() {
        unsafe {
            for &strategy in &ADD_EXTEND_STRATEGIES {
                let n = w_list_len(list_of_strategy(strategy)) as i64;
                let cases: &[(i64, i64, i64, i64, &str)] = if n == 0 {
                    &[
                        (0, 0, 1, 0, "empty"),
                        (0, 0, 2, 0, "step2"),
                        (0, -1, -1, 0, "step-1"),
                        (0, 0, 1, 0, "full"),
                    ]
                } else {
                    &[
                        (0, n.min(2), 1, n.min(2), "step1"),
                        (0, n, 2, (n + 1) / 2, "step2"),
                        (n - 1, -1, -1, n, "step-1"),
                        (0, n, 1, n, "full"),
                        (n.min(2), n.min(2), 1, 0, "empty"),
                    ]
                };
                for &(start, stop, step, length, label) in cases {
                    let src = list_of_strategy(strategy);
                    let src_snap = w_list_clone(src);
                    let sliced = w_list_getslice_inner(src, start, stop, step, length);
                    assert!(!sliced.is_null(), "getslice {strategy:?} {label}");
                    assert_eq!(
                        (*(sliced as *const W_ListObject)).strategy,
                        expected_getslice_strategy(strategy),
                        "getslice strategy {strategy:?} {label}"
                    );
                    assert_sliced_items(sliced, src_snap, start, step, length);
                    let expected_phys = match expected_getslice_strategy(strategy) {
                        ListStrategy::Empty | ListStrategy::Size => Some(0),
                        _ => Some(length as usize),
                    };
                    assert_eq!(
                        w_list_physical_size(sliced),
                        expected_phys,
                        "getslice phys {strategy:?} {label}"
                    );
                    if matches!(strategy, ListStrategy::SimpleRange | ListStrategy::Range) {
                        assert_eq!(
                            (*(src as *const W_ListObject)).strategy,
                            ListStrategy::Integer,
                            "getslice materialise {strategy:?} {label}"
                        );
                        assert_eq!(w_list_len(src), w_list_len(src_snap));
                        let mut i = 0i64;
                        while i < w_list_len(src_snap) as i64 {
                            assert_item_eq(src, src_snap, i);
                            i += 1;
                        }
                    } else {
                        assert_list_unchanged(src, src_snap);
                    }
                    assert_getslice_independence(src, sliced);
                }
                if n > 0 {
                    let src = list_of_strategy(strategy);
                    let src_snap = w_list_clone(src);
                    let take = 2.min(n as usize);
                    let bin = ll_listslice(src, 0, take);
                    assert!(!bin.is_null(), "binary slice {strategy:?}");
                    assert_eq!(
                        (*(bin as *const W_ListObject)).strategy,
                        expected_getslice_strategy(strategy),
                        "binary slice strategy {strategy:?}"
                    );
                    assert_sliced_items(bin, src_snap, 0, 1, take as i64);
                    assert_eq!(
                        w_list_physical_size(bin),
                        Some(take),
                        "binary slice phys {strategy:?}"
                    );
                    let bin_empty = ll_listslice(src, 1, 1);
                    assert_eq!(
                        (*(bin_empty as *const W_ListObject)).strategy,
                        ListStrategy::Empty,
                        "binary slice empty {strategy:?}"
                    );
                    assert_eq!(w_list_len(bin_empty), 0);
                    assert_eq!(w_list_physical_size(bin_empty), Some(0));
                }
            }
        }
    }

    #[test]
    fn binary_slice_int_or_float_keeps_source_strategy() {
        unsafe {
            let src = list_of_strategy(ListStrategy::IntOrFloat);
            assert_eq!(
                (*(src as *const W_ListObject)).strategy,
                ListStrategy::IntOrFloat
            );
            let only_int = ll_listslice(src, 0, 1);
            assert_eq!(
                (*(only_int as *const W_ListObject)).strategy,
                ListStrategy::IntOrFloat
            );
            assert_eq!(w_list_len(only_int), 1);
            assert_eq!(w_list_physical_size(only_int), Some(1));
            assert_eq!(
                (*(src as *const W_ListObject)).strategy,
                ListStrategy::IntOrFloat
            );
        }
    }

    #[test]
    fn extend_empty_from_three_ints_keeps_preallocate_capacity() {
        unsafe {
            let dest = w_list_new(Vec::new());
            let donor = w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
            w_list_extend_from_list(dest, donor);
            assert!(
                !crate::gc_hook::gc_alloc_failed_pending(),
                "extend empty from three ints"
            );
            assert_eq!(
                (*(dest as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            assert_eq!(w_list_len(dest), 3);
            assert_eq!(w_list_allocated(dest), 4);
        }
    }

    const PAIR_STRATEGIES: [ListStrategy; 8] = [
        ListStrategy::Integer,
        ListStrategy::IntOrFloat,
        ListStrategy::Float,
        ListStrategy::Object,
        ListStrategy::Bytes,
        ListStrategy::Ascii,
        ListStrategy::SimpleRange,
        ListStrategy::Range,
    ];

    fn is_range_pair_strategy(strategy: ListStrategy) -> bool {
        matches!(strategy, ListStrategy::SimpleRange | ListStrategy::Range)
    }

    /// [3.15-spec] `list_resize` (Objects/listobject.c, v3.15.0):
    /// `(newsize + (newsize >> 3) + 6) & ~3`, which `sys.getsizeof` reports.
    fn expected_pair_extend_physical(left: ListStrategy, right: ListStrategy) -> usize {
        if is_range_pair_strategy(left) && is_range_pair_strategy(right) {
            12
        } else {
            8
        }
    }

    #[test]
    fn add_and_extend_pair_items_strategy_and_physical_size() {
        unsafe {
            for &left_s in &PAIR_STRATEGIES {
                for &right_s in &PAIR_STRATEGIES {
                    let a = list_of_strategy(left_s);
                    let b = list_of_strategy(right_s);
                    let a_snap = w_list_clone(a);
                    let b_snap = w_list_clone(b);
                    let sum = w_list_add(a, b);
                    assert!(!sum.is_null(), "add {left_s:?} + {right_s:?}");
                    assert_eq!(
                        (*(sum as *const W_ListObject)).strategy,
                        expected_add_strategy(
                            left_s,
                            w_list_len(a_snap),
                            right_s,
                            w_list_len(b_snap)
                        ),
                        "add strategy {left_s:?} + {right_s:?}"
                    );
                    assert_concat_items(sum, a_snap, b_snap);
                    assert_eq!(
                        w_list_physical_size(sum),
                        Some(w_list_len(a_snap) + w_list_len(b_snap)),
                        "add physical {left_s:?} + {right_s:?}"
                    );
                    assert_list_unchanged(a, a_snap);
                    assert_list_unchanged(b, b_snap);
                    assert_eq!(
                        (*(b as *const W_ListObject)).strategy,
                        right_s,
                        "add donor strategy {left_s:?} + {right_s:?}"
                    );

                    let dest = list_of_strategy(left_s);
                    let donor = list_of_strategy(right_s);
                    let dest_snap = w_list_clone(dest);
                    let donor_snap = w_list_clone(donor);
                    w_list_extend_from_list(dest, donor);
                    assert!(
                        !crate::gc_hook::gc_alloc_failed_pending(),
                        "extend {left_s:?} += {right_s:?}"
                    );
                    assert_eq!(
                        (*(dest as *const W_ListObject)).strategy,
                        expected_extend_strategy(left_s, right_s, w_list_len(donor_snap)),
                        "extend strategy {left_s:?} += {right_s:?}"
                    );
                    assert_concat_items(dest, dest_snap, donor_snap);
                    assert_eq!(
                        w_list_physical_size(dest),
                        Some(expected_pair_extend_physical(left_s, right_s)),
                        "extend physical {left_s:?} += {right_s:?}"
                    );
                    assert_list_unchanged(donor, donor_snap);
                    assert_eq!(
                        (*(donor as *const W_ListObject)).strategy,
                        right_s,
                        "extend donor strategy {left_s:?} += {right_s:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn add_and_extend_self_for_each_pair_strategy() {
        unsafe {
            for &strategy in &PAIR_STRATEGIES {
                let list = list_of_strategy(strategy);
                let snap = w_list_clone(list);
                let n = w_list_len(list);
                w_list_extend_from_list(list, list);
                assert!(
                    !crate::gc_hook::gc_alloc_failed_pending(),
                    "self-extend {strategy:?}"
                );
                assert_eq!(
                    (*(list as *const W_ListObject)).strategy,
                    expected_extend_strategy(strategy, strategy, n),
                    "self-extend strategy {strategy:?}"
                );
                assert_concat_items(list, snap, snap);
                assert_eq!(
                    w_list_physical_size(list),
                    Some(expected_pair_extend_physical(strategy, strategy)),
                    "self-extend physical {strategy:?}"
                );

                let a = list_of_strategy(strategy);
                let sum = w_list_add(a, a);
                assert!(!sum.is_null(), "self-add {strategy:?}");
                assert_eq!(
                    (*(sum as *const W_ListObject)).strategy,
                    expected_add_strategy(strategy, n, strategy, n),
                    "self-add strategy {strategy:?}"
                );
                assert_concat_items(sum, a, a);
                assert_eq!(
                    w_list_physical_size(sum),
                    Some(n * 2),
                    "self-add physical {strategy:?}"
                );
                assert_eq!(
                    (*(a as *const W_ListObject)).strategy,
                    strategy,
                    "self-add donor {strategy:?}"
                );
            }
        }
    }

    #[test]
    fn range_mul_factors_keep_receiver_and_physical_size() {
        unsafe {
            for factor in [-1i64, 0, 1, 2, 5] {
                let times = if factor < 0 { 0 } else { factor as usize };
                let simple = w_list_new_range(0, 1, 4);
                let product = w_list_mul(simple, factor);
                assert_eq!(
                    (*(simple as *const W_ListObject)).strategy,
                    ListStrategy::SimpleRange
                );
                assert_eq!(w_list_len(simple), 4);
                assert_eq!(
                    (*(product as *const W_ListObject)).strategy,
                    ListStrategy::Integer
                );
                assert_eq!(w_list_len(product), 4 * times);
                assert_eq!(w_list_physical_size(product), Some(4 * times));
                if times > 0 {
                    assert_repeated_items(simple, product, times as i64);
                }

                let range = w_list_new_range(10, -2, 4);
                let product = w_list_mul(range, factor);
                assert_eq!(
                    (*(range as *const W_ListObject)).strategy,
                    ListStrategy::Range
                );
                assert_eq!(w_list_len(range), 4);
                assert_eq!(w_int_get_value(w_list_getitem(range, 0).unwrap()), 10);
                assert_eq!(
                    (*(product as *const W_ListObject)).strategy,
                    ListStrategy::Integer
                );
                assert_eq!(w_list_len(product), 4 * times);
                assert_eq!(w_list_physical_size(product), Some(4 * times));
                if times > 0 {
                    assert_repeated_items(range, product, times as i64);
                }
            }
        }
    }

    #[test]
    fn int_or_float_rejects_unencodable_integer_and_float_donors() {
        unsafe {
            let recv = w_list_new(vec![w_int_new(1), crate::floatobject::w_float_new(2.0)]);
            let donor = w_list_new(vec![w_int_new(i32::MAX as i64 + 1)]);
            assert_eq!(
                (*(recv as *const W_ListObject)).strategy,
                ListStrategy::IntOrFloat
            );
            assert_eq!(
                (*(donor as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            w_list_extend_from_list(recv, donor);
            assert!(!crate::gc_hook::gc_alloc_failed_pending());
            assert_eq!(
                (*(recv as *const W_ListObject)).strategy,
                ListStrategy::Object
            );
            assert_eq!(
                (*(donor as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );
            assert_eq!(w_list_len(recv), 3);
            assert_eq!(
                w_int_get_value(w_list_getitem(recv, 2).unwrap()),
                i32::MAX as i64 + 1
            );

            let recv = w_list_new(vec![w_int_new(1), crate::floatobject::w_float_new(2.0)]);
            let donor = w_list_new(vec![w_int_new(i32::MAX as i64 + 1)]);
            let sum = w_list_add(recv, donor);
            assert_eq!(
                (*(sum as *const W_ListObject)).strategy,
                ListStrategy::Object
            );
            assert_eq!(
                (*(donor as *const W_ListObject)).strategy,
                ListStrategy::Integer
            );

            let recv = w_list_new(vec![w_int_new(1), crate::floatobject::w_float_new(2.0)]);
            let donor = w_list_new(vec![crate::floatobject::w_float_new(1.5)]);
            assert_eq!(
                (*(donor as *const W_ListObject)).strategy,
                ListStrategy::Float
            );
            let marked = f64::from_bits(((INT_OR_FLOAT_INT_HIGH_WORD as u64) << 32) | 1);
            ll_list_float_setitem_fast(&mut *(donor as *mut W_ListObject), 0, marked);
            w_list_extend_from_list(recv, donor);
            assert!(!crate::gc_hook::gc_alloc_failed_pending());
            assert_eq!(
                (*(recv as *const W_ListObject)).strategy,
                ListStrategy::Object
            );
            assert_eq!(
                (*(donor as *const W_ListObject)).strategy,
                ListStrategy::Float
            );
            assert_eq!(
                crate::floatobject::w_float_get_value(w_list_getitem(recv, 2).unwrap()).to_bits(),
                marked.to_bits()
            );
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__listobject.rs"
    ));
}
