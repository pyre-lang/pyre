//! `tuple` -- PyPy `cpyext/tupleobject.py`.
//!
//! A block [`PyTuple_New`] hands out has no interpreter object behind it.  Its
//! slots are written until [`realize_pending`] builds the tuple out of them,
//! the first time the block is read as a value.

use super::object::argument;
use super::pyobject::{self, CPyObject};
use super::typeobject::{CPyTypeObject, CPyVarObject, PyTuple_Type, TpFlags};
use pyre_object::PyObjectRef;
use std::ffi::c_int;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

/// `PyTupleObject` -- the header, the hash, and the items that follow them.
///
/// `tupleobject.py PyTupleObjectFields` gives the mirror an array of
/// `ob_size` `PyObject *`, filled when the mirror is built, so that
/// `PyTuple_GET_ITEM` reads a slot the way CPython's macro does.  The array is
/// the mirror's own rather than a view on the tuple, and has to be: the
/// arity-2 specialisations of `specialisedtupleobject.py` build a fresh item
/// on every read, so a borrowed reference into one would name something
/// nothing keeps alive.
///
/// `ob_item` is declared at one slot, which is what `tupleobject.h` spells;
/// [`mirror_size`] is what decides how many the block really has.
///
/// [3.15-spec] `ob_hash` ↔ `PyTupleObjectFields` has no such field;
/// `Include/cpython/tupleobject.h` declares it, and `tuple.__basicsize__` is
/// the offset of `ob_item` behind it.
#[repr(C)]
pub struct CPyTupleObject {
    pub ob_base: CPyVarObject,
    /// -1: the hash is cached in the interpreter object alone.
    pub ob_hash: isize,
    pub ob_item: [*mut CPyObject; 1],
}

/// Where a block's items start, which is `tuple`'s `tp_basicsize`.
const ITEMS_OFFSET: usize = std::mem::offset_of!(CPyTupleObject, ob_item);

const _: () = assert!(
    ITEMS_OFFSET == size_of::<CPyVarObject>() + size_of::<isize>(),
    "a tuple mirror's items start where its hash ends"
);

/// Whether a mirror of `ob_type` carries its items in its own block.
///
/// The array starts at [`ITEMS_OFFSET`], so only a tuple whose type declared
/// nothing past it has the room; one that added fields of its own keeps the
/// array beside the block instead, which is what
/// [`pyobject::items_or_build`] answers with.  The flag is what makes the
/// layout a tuple's rather than that of any other type sized like one.
pub(super) fn carries_items(ob_type: *mut CPyTypeObject) -> bool {
    is_tuple_type(ob_type) && unsafe { (*ob_type).tp_basicsize } == ITEMS_OFFSET as isize
}

/// `PyType_FastSubclass(ob_type, Py_TPFLAGS_TUPLE_SUBCLASS)`.
fn is_tuple_type(ob_type: *mut CPyTypeObject) -> bool {
    !ob_type.is_null()
        && unsafe { (*ob_type).tp_flags }.contains(TpFlags::PY_TPFLAGS_TUPLE_SUBCLASS)
}

/// `tupleobject.py tuple_check_ref`, off the block's own type: the question
/// does not make a value of a block still being filled.
pub(super) fn is_tuple_mirror(raw: *mut CPyObject) -> bool {
    !raw.is_null() && is_tuple_type(unsafe { (*raw).ob_type })
}

/// Which of [`pyobject::UNREALIZED`], [`pyobject::REALIZING`] and
/// [`pyobject::REALIZED`] a tuple block is in, kept in the header word nothing
/// else uses.
fn state(raw: *mut CPyObject) -> &'static AtomicUsize {
    unsafe { AtomicUsize::from_ptr(&raw mut (*raw).ob_pyre_pad) }
}

/// Whether C may still write the slots -- `not pyobj_has_w_obj(ref)`.
fn is_unrealized(raw: *mut CPyObject) -> bool {
    state(raw).load(Ordering::Acquire) == pyobject::UNREALIZED as usize
}

/// Mark a tuple block that is given an interpreter object from outside.
pub(super) fn mark_realized(raw: *mut CPyObject) {
    if is_tuple_mirror(raw) {
        state(raw).store(pyobject::REALIZED as usize, Ordering::Release);
    }
}

/// Fill in what a new mirror of the tuple `w_obj` starts with, before it is
/// linked.  The items are [`fill_missing`]'s.
pub(super) fn attach(raw: *mut CPyObject, w_obj: PyObjectRef) {
    if unsafe { !pyre_object::is_tuple(w_obj) } {
        return;
    }
    unsafe { (*(raw as *mut CPyTupleObject)).ob_hash = -1 };
    state(raw).store(pyobject::REALIZED as usize, Ordering::Release);
}

/// How large the mirror of `w_obj` has to be, or `None` when it is no tuple --
/// `pyobject.py allocate`'s `size += itemcount * itemsize`.
///
/// The object decides it rather than the type mirror's flags: the first tuples
/// are mirrored while `tuple`'s own mirror is still being filled, and a block
/// has to have the room by the time [`carries_items`] says it does.
pub(super) fn mirror_size(w_obj: PyObjectRef, ob_type: *mut CPyTypeObject) -> Option<usize> {
    if unsafe { !pyre_object::is_tuple(w_obj) } {
        return None;
    }
    block_size(ob_type, unsafe {
        pyre_object::tupleobject::w_tuple_len(w_obj)
    })
}

/// `object.c _generic_alloc`'s `_PyObject_VAR_SIZE(type, nitems + 1)`, the one
/// more being a sentinel.  A type that is still being filled counts as `tuple`.
fn block_size(ob_type: *mut CPyTypeObject, length: usize) -> Option<usize> {
    let (basicsize, itemsize) = match ob_type.is_null() {
        true => (0, 0),
        false => unsafe { ((*ob_type).tp_basicsize, (*ob_type).tp_itemsize) },
    };
    length
        .checked_add(1)?
        .checked_mul((itemsize.max(0) as usize).max(size_of::<*mut CPyObject>()))?
        .checked_add((basicsize.max(0) as usize).max(ITEMS_OFFSET))
}

/// One slot of an in-block item array, as the atomic every writer goes through.
///
/// The array's address is handed to C, which reads a slot as a plain word --
/// `PyTuple_GET_ITEM` is that read, and upstream's is no different.  What has
/// to agree is this layer's own writes: a first reader filling a slot, a
/// `PyTuple_SET_ITEM` replacing one and a teardown clearing one are three
/// threads with no lock between them, the side table this replaced having been
/// the thing that used to serialise them.
unsafe fn slot<'a>(items: *mut *mut CPyObject, index: usize) -> &'a AtomicPtr<CPyObject> {
    unsafe { AtomicPtr::from_ptr(items.add(index)) }
}

/// Where `raw`'s items sit, for a block that carries them.
///
/// The count is `ob_size`, which [`super::typeobject::stamp_ob_size`] filled
/// from the same length [`mirror_size`] sized the block by.
fn items_in_block(raw: *mut CPyObject) -> Option<(*mut *mut CPyObject, usize)> {
    if raw.is_null() || !carries_items(unsafe { (*raw).ob_type }) {
        return None;
    }
    let length = unsafe { (*(raw as *mut CPyVarObject)).ob_size }.max(0) as usize;
    // Reached from the block's base rather than through the declared slot: an
    // empty tuple's block ends where its array starts, and that address is
    // still the one a reader is handed.
    let items = unsafe { raw.byte_add(ITEMS_OFFSET) } as *mut *mut CPyObject;
    Some((items, length))
}

/// Give the block the items it does not yet hold --
/// `tupleobject.py tuple_attach`, run on the first read rather than when
/// the mirror is built.
///
/// Upstream fills the array before `track_reference` publishes the mirror, so
/// nothing can reach a half-filled one.  Here the link is created first, and
/// `make_ref` below reaches `ensure_mirror` again -- for a type, all the way
/// into `finish_interpreter_type`, which walks the very MRO tuple being filled.
/// Filling on demand keeps that recursion out of mirror creation, and a NUL
/// slot is what marks one still owed: a slot holding a genuine NUL resolves to
/// NUL again, so a repeated pass is the same answer rather than a second
/// reference.
fn fill_missing(raw: *mut CPyObject, items: *mut *mut CPyObject, length: usize) {
    for index in 0..length {
        if !unsafe { slot(items, index) }
            .load(Ordering::Acquire)
            .is_null()
        {
            continue;
        }
        // Read the tuple back through the mirror before each `make_ref`: that
        // call allocates, and the tuple moves under a collection where the
        // block does not.
        let w_tuple = unsafe { pyobject::from_ref(raw) };
        if w_tuple.is_null() || unsafe { !pyre_object::is_tuple(w_tuple) } {
            return;
        }
        let item = unsafe { pyre_object::tupleobject::w_tuple_getitem(w_tuple, index as i64) };
        let Some(item) = item else { continue };
        let entry = pyobject::make_ref(item);
        // Published only if the slot is still owed, and the test and the write
        // are one step: the `make_ref` above can reach a reader that filled it,
        // and two references would be one more than the block gives back.
        if unsafe { slot(items, index) }
            .compare_exchange(
                std::ptr::null_mut(),
                entry,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            unsafe { pyobject::decref(entry) };
        }
    }
}

/// Give back the references a dying tuple mirror's items owned --
/// `tupleobject.py tuple_dealloc`.
///
/// A `tp_dealloc` that resurrects the block leaves these slots cleared, and
/// they are owed again rather than lost: `PyTuple_GET_ITEM(ob, i)` is
/// `_PyTuple_ITEMS(ob)[i]`, so the next read fills them from the tuple the
/// restored link answers with.  An unrealized block has no tuple to answer, and
/// is left with empty slots.
pub(super) fn forget_block(raw: *mut CPyObject) {
    let Some((items, length)) = items_in_block(raw) else {
        return;
    };
    for index in 0..length {
        // Cleared before the release: a deallocator this runs can reach the
        // same block, and has to find a slot it will not release twice.
        let entry = unsafe { slot(items, index) }.swap(std::ptr::null_mut(), Ordering::AcqRel);
        unsafe { pyobject::decref(entry) };
    }
}

/// `tupleobject.c tuple_traverse`, read as [`super::gc::c_edges`] reads a
/// `tp_traverse`.
///
/// Without it an item that leads back to its tuple is never collected: the
/// slot's count roots the item, the item roots the tuple, and the tuple's
/// death is what would give the count back.
///
/// [3.15-spec] such a cycle is collected, as CPython `v3.15.2`,
/// `Objects/tupleobject.c tuple_traverse` has it (the tuple cycles of
/// `test_cycles_collected.py` are, on 3.15.2) ↔ `incminimark.py
/// _rrc_major_trace` roots whatever a mirror holds a count of, and
/// `cpyext/src/tupleobject.c` has no traverse.
///
/// A block with no interpreter object is held by C alone, and so is what its
/// slots name.  A type with a `tp_traverse` of its own reports for itself, and
/// a slot counted twice would hide a reference from outside.
pub(super) fn mirror_edges(blocks: &[usize], edges: &mut Vec<(usize, Vec<usize>)>) {
    for &address in blocks {
        let raw = address as *mut CPyObject;
        let Some((items, length)) = items_in_block(raw) else {
            continue;
        };
        if state(raw).load(Ordering::Acquire) != pyobject::REALIZED as usize
            || super::gc::tp_traverse_of(raw).is_some()
        {
            continue;
        }
        let referents: Vec<usize> = (0..length)
            .map(|index| unsafe { slot(items, index) }.load(Ordering::Acquire) as usize)
            .filter(|&entry| entry != 0)
            .collect();
        if !referents.is_empty() {
            edges.push((address, referents));
        }
    }
}

/// `tupleobject.py tuple_alloc` -- a block of `length` NULL slots with one
/// reference and no interpreter object, for `tuple` or a type [`carries_items`]
/// answers for.  NULL, with `MemoryError` recorded, when there is no memory.
pub(super) fn allocate(ob_type: *mut CPyTypeObject, length: usize) -> *mut CPyObject {
    let raw = block_size(ob_type, length).map_or(std::ptr::null_mut(), |size| {
        pyobject::allocate_raw(size, true) as *mut CPyObject
    });
    if raw.is_null() {
        return unsafe { super::pyerrors::PyErr_NoMemory() };
    }
    pyobject::own_heap_type(ob_type);
    unsafe {
        (*raw).ob_refcnt = 1;
        (*raw).ob_type = ob_type;
        (*(raw as *mut CPyVarObject)).ob_size = length as isize;
        (*(raw as *mut CPyTupleObject)).ob_hash = -1;
    }
    debug_assert!(is_unrealized(raw));
    raw
}

/// `tupleobject.py tuple_from_args_w` -- the arguments of a call as a new
/// tuple, without an interpreter object for as long as C reads the slots alone.
///
/// `item` answers with the argument at an index, read anew each time: the
/// `make_ref` of the one before can have moved it.  NULL, with `MemoryError`
/// recorded, when there is no memory.
pub(super) fn from_args(length: usize, item: impl Fn(usize) -> PyObjectRef) -> *mut CPyObject {
    let raw = allocate(&raw mut PyTuple_Type, length);
    let Some((items, length)) = items_in_block(raw) else {
        return raw;
    };
    for index in 0..length {
        let entry = pyobject::make_ref(item(index));
        unsafe { slot(items, index) }.store(entry, Ordering::Release);
    }
    raw
}

/// Build the tuple of a block [`allocate`] handed out and link the two --
/// `tupleobject.py tuple_realize`.
///
/// Reached from [`super::pyobject::realize`].  The slots must not be modified
/// after this.  An item that cannot be realized leaves the block as it was,
/// with the reason recorded.
///
/// [3.15-spec] a slot still NULL stays an empty slot of the tuple ↔
/// `tuple_realize` ends the process ("found NULLs as items");
/// `lib-python/3/test/test_capi/test_tuple.py test_tuple_new` is handed such a
/// tuple and reads the slot back as NULL.
pub(super) fn realize_pending(raw: *mut CPyObject) {
    let Some((items, length)) = items_in_block(raw) else {
        return;
    };
    if state(raw).load(Ordering::Acquire) == pyobject::REALIZED as usize {
        return;
    }
    // Every item has its object before the block is claimed: building one can
    // run into this block again, or into one another thread has claimed.
    for index in 0..length {
        let entry = unsafe { slot(items, index) }.load(Ordering::Acquire);
        if !entry.is_null() && unsafe { pyobject::from_ref(entry) }.is_null() {
            return;
        }
    }
    let mut items_w = Vec::new();
    if items_w.try_reserve_exact(length).is_err() {
        unsafe { super::pyerrors::PyErr_NoMemory() };
        return;
    }
    let claimed = pyobject::claim_realize(|| {
        let found = state(raw).compare_exchange(
            pyobject::UNREALIZED as usize,
            pyobject::REALIZING as usize,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        found.unwrap_or_else(|found| found) as u8
    });
    if !claimed {
        return;
    }
    // Nothing here allocates: the loop above realized every item.
    items_w
        .extend((0..length).map(|index| unsafe {
            pyobject::from_ref(slot(items, index).load(Ordering::Acquire))
        }));
    let ob_type = unsafe { (*raw).ob_type };
    let w_obj = match std::ptr::eq(ob_type, &raw mut PyTuple_Type) {
        true => pyre_object::tupleobject::w_tuple_new_array_backed(items_w),
        false => pyre_object::tupleobject::w_tuple_subclass_new_array_backed(
            items_w,
            super::typeobject::interpreter_type(ob_type),
        ),
    };
    if w_obj.is_null() {
        // No memory for the object: the block is as it was.
        state(raw).store(pyobject::UNREALIZED as usize, Ordering::Release);
        unsafe { super::pyerrors::PyErr_NoMemory() };
        return;
    }
    let refcnt = unsafe { (*raw).ob_refcnt };
    pyobject::link_allocated(w_obj, raw, pyobject::REFCNT_FROM_PYPY + refcnt);
    state(raw).store(pyobject::REALIZED as usize, Ordering::Release);
    // `tp_alloc` tracks a block it hands out linked; this one is linked now.
    if !std::ptr::eq(ob_type, &raw mut PyTuple_Type) {
        super::gc::track(raw);
    }
}

/// A tuple of NULL slots for the caller to fill through [`PyTuple_SetItem`] or
/// [`_PyTuple_SET_ITEM`].
///
/// There is no interpreter object yet: what the tuple will hold is not decided
/// until C stops writing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyTuple_New(size: isize) -> *mut CPyObject {
    if size < 0 {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    allocate(&raw mut PyTuple_Type, size as usize)
}

/// `_PyObject_IsUniquelyReferenced`, of the references C holds.
fn is_uniquely_referenced(raw: *mut CPyObject) -> bool {
    let linked = unsafe { (*raw).ob_pyre_link } != 0;
    let share = if linked {
        pyobject::REFCNT_FROM_PYPY
    } else {
        0
    };
    unsafe { (*raw).ob_refcnt - share == 1 }
}

/// `_PyTuple_Resize(&v, newsize)` -- a new block holding what still fits, with
/// the reference to the old one released.  The slots past the old length are
/// NULL.
///
/// Every failure leaves `*pv` NULL, so a caller owes nothing further.
///
/// [3.15-spec] only for a `tuple` itself, and unless it is empty only for one
/// nothing else in C refers to; a refusal and a failed allocation both give
/// the old tuple back and clear `*pv` ↔ `tupleobject.py _PyTuple_Resize` takes
/// a subclass and a shared tuple, and leaves both alone when it raises.
/// CPython `v3.15.2`, `Objects/tupleobject.c _PyTuple_Resize`:
/// `!Py_IS_TYPE(v, &PyTuple_Type)` and, for a nonzero size,
/// `!_PyObject_IsUniquelyReferenced(*pv)` lead to `*pv = 0; Py_XDECREF(v)`;
/// `lib-python/3/test/test_capi/test_tuple.py test__tuple_resize`.  3.15.2
/// raises SystemError for an empty instance of a subclass as well.
///
/// A reference only the interpreter holds is not seen.  It keeps the old
/// tuple, which this never writes to.
///
/// # Safety
/// `pv` must be a writable `PyObject *` holding a reference this call takes
/// over.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _PyTuple_Resize(pv: *mut *mut CPyObject, newsize: isize) -> c_int {
    if pv.is_null() {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return -1;
    }
    let old = unsafe { *pv };
    let valid = newsize >= 0
        && unsafe { PyTuple_CheckExact(old) } != 0
        && (unsafe { PyTuple_Size(old) } == 0 || is_uniquely_referenced(old));
    if valid && unsafe { PyTuple_Size(old) } == newsize {
        return 0;
    }
    unsafe { *pv = std::ptr::null_mut() };
    let resized = match valid {
        true => allocate(&raw mut PyTuple_Type, newsize as usize),
        false => {
            unsafe { super::pyerrors::PyErr_BadInternalCall() };
            std::ptr::null_mut()
        }
    };
    if let Some((items, length)) = items_in_block(resized) {
        let kept = length.min(unsafe { PyTuple_Size(old) }.max(0) as usize);
        let from = unsafe { _PyTuple_ITEMS(old) };
        for index in 0..kept {
            let entry = unsafe { slot(from, index) }.load(Ordering::Acquire);
            unsafe {
                pyobject::incref(entry);
                slot(items, index).store(entry, Ordering::Release);
            }
        }
    }
    unsafe {
        pyobject::decref(old);
        *pv = resized;
    }
    match resized.is_null() {
        true => -1,
        false => 0,
    }
}

/// The tuple `object` stands for, or nothing -- with nothing said about why.
///
/// For what stands in for a macro, which reports no error and is not written
/// to be checked for one: setting one would leave it pending for whatever
/// entry point the extension reaches next.
fn tuple_value(object: *mut CPyObject) -> Option<PyObjectRef> {
    let value = unsafe { pyobject::from_ref(object) };
    (!value.is_null() && unsafe { pyre_object::is_tuple(value) }).then_some(value)
}

/// Whether a write can reach `value`'s items.
///
/// The arity-2 specialisations of `specialisedtupleobject.py` keep their two
/// in fields of their own rather than in a block; a general tuple carries the
/// block at the one offset, a subclass included.
fn is_array_backed(value: PyObjectRef) -> bool {
    use pyre_object::specialisedtupleobject::{
        is_specialised_tuple_ff, is_specialised_tuple_ii, is_specialised_tuple_oo,
    };
    unsafe {
        !is_specialised_tuple_ii(value)
            && !is_specialised_tuple_ff(value)
            && !is_specialised_tuple_oo(value)
    }
}

/// `PyTuple_FromArray(array, size)` — the tuple a C array of references
/// makes, as a new reference.  The array's own references are left alone.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyTuple_FromArray(
    array: *const *mut CPyObject,
    size: isize,
) -> *mut CPyObject {
    if size < 0 || (array.is_null() && size != 0) {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    unsafe { super::object::tuple_from_vector(array, size as usize) }
}

/// Whether `object` is a tuple, or the `SystemError` `PyErr_BadInternalCall`
/// records.
fn check_ref(object: *mut CPyObject) -> bool {
    let is_tuple = is_tuple_mirror(object);
    if !is_tuple {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
    }
    is_tuple
}

fn index_error(message: &'static str) {
    super::pyerrors::set_pending_error(crate::PyError::new(
        crate::PyErrorKind::IndexError,
        message,
    ));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyTuple_Size(object: *mut CPyObject) -> isize {
    if !check_ref(object) {
        return -1;
    }
    unsafe { (*(object as *mut CPyVarObject)).ob_size }
}

/// Borrowed, owned by the tuple's block for as long as it lives.  NULL without
/// an exception for a slot not written yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyTuple_GetItem(object: *mut CPyObject, index: isize) -> *mut CPyObject {
    if !check_ref(object) {
        return std::ptr::null_mut();
    }
    // A negative index does not count from the end.
    if index < 0 || index >= unsafe { PyTuple_Size(object) } {
        index_error("tuple index out of range");
        return std::ptr::null_mut();
    }
    let items = unsafe { _PyTuple_ITEMS(object) };
    if items.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { slot(items, index as usize) }.load(Ordering::Acquire)
}

/// The item array a tuple mirror hands out — `tupleobject.py` gives its mirror
/// an `ob_item` of `ob_size` `PyObject *`, and `PyTuple_GET_ITEM` reads it.
///
/// Built on first ask and kept: what a tuple holds does not change, save
/// through [`_PyTuple_SET_ITEM`], which writes the slot it changed.  The
/// entries are references the array owns, so a slot read through it is good for
/// as long as the mirror is, and they go back when the mirror dies.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _PyTuple_ITEMS(object: *mut CPyObject) -> *mut *mut CPyObject {
    if let Some((items, length)) = items_in_block(object) {
        // The slots of an unrealized block are the tuple's only contents.
        if !is_unrealized(object) {
            fill_missing(object, items, length);
        }
        return items;
    }
    let Some(value) = tuple_value(object) else {
        return std::ptr::null_mut();
    };
    pyobject::items_or_build(object, || {
        let length = unsafe { pyre_object::tupleobject::w_tuple_len(value) };
        (0..length)
            .map(|index| {
                // Read immediately before `make_ref`, which allocates: the
                // tuple is reached through the mirror's link, which the
                // collector keeps current.
                let w_tuple = unsafe { pyobject::from_ref(object) };
                let item =
                    unsafe { pyre_object::tupleobject::w_tuple_getitem(w_tuple, index as i64) };
                match item {
                    Some(item) => pyobject::make_ref(item) as usize,
                    None => 0,
                }
            })
            .collect()
    })
}

/// Put `item` in slot `index` of whichever array `object` hands out, answering
/// with what it displaced.
///
/// A caller holding the address `PyTuple_GET_ITEM` gave it reads the new value
/// through it, so the slot is written wherever the array lives.
fn replace_item(
    object: *mut CPyObject,
    index: usize,
    item: *mut CPyObject,
) -> Option<*mut CPyObject> {
    let Some((items, length)) = items_in_block(object) else {
        return pyobject::replace_cached_item(object, index, item);
    };
    if index >= length {
        return None;
    }
    Some(unsafe { slot(items, index) }.swap(item, Ordering::AcqRel))
}

/// `PyTuple_SET_ITEM(op, i, v)` -- slot `i` is given `v`, whatever it held
/// before, and `v`'s reference goes with it.
///
/// The macro's assignment, which is not [`PyTuple_SetItem`]: it does not give
/// back what the slot held, and an extension counts on that.  cffi's
/// `ffi_obj.c _ffi_callback_decorator` reads a slot, puts a borrowed function
/// in its place for the length of one call, and puts the old value back --
/// neither write owns what it stores, and the ledger balances only because
/// neither release happens.
///
/// Silent about a receiver it cannot serve, as the macro is.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _PyTuple_SET_ITEM(
    object: *mut CPyObject,
    index: isize,
    item: *mut CPyObject,
) {
    if unsafe { _PyTuple_ITEMS(object) }.is_null() || index < 0 {
        return;
    }
    if is_unrealized(object) {
        replace_item(object, index as usize, item);
        return;
    }
    super::object::realize_all([item]);
    let Some(value) = tuple_value(object) else {
        return;
    };
    if !is_array_backed(value) {
        return;
    }
    let roots = pyre_object::gc_roots::push_roots();
    let value_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(value);
    let w_item = unsafe { pyobject::from_ref(item) };
    let written = unsafe {
        pyre_object::tupleobject::w_tuple_setitem_unchecked(
            pyre_object::gc_roots::shadow_stack_get(value_slot),
            index as usize,
            w_item,
        )
    };
    if written.is_some() {
        // What comes back is dropped rather than released: see above.
        replace_item(object, index as usize, item);
    }
}

/// Steals a reference to `item` and gives back the one the slot held.  Only for
/// a tuple with no interpreter object: one that has been read as a value may
/// not change any more.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyTuple_SetItem(
    object: *mut CPyObject,
    index: isize,
    item: *mut CPyObject,
) -> c_int {
    let size = match check_ref(object) {
        true => unsafe { PyTuple_Size(object) },
        false => {
            unsafe { pyobject::decref(item) };
            return -1;
        }
    };
    if index < 0 || index >= size {
        unsafe { pyobject::decref(item) };
        index_error("tuple assignment index out of range");
        return -1;
    }
    let previous = match is_unrealized(object) {
        true => replace_item(object, index as usize, item),
        false => None,
    };
    let Some(previous) = previous else {
        unsafe { pyobject::decref(item) };
        super::pyerrors::set_pending_error(crate::PyError::new(
            crate::PyErrorKind::SystemError,
            "PyTuple_SetItem called on tuple after use of tuple",
        ));
        return -1;
    };
    unsafe { pyobject::decref(previous) };
    0
}

/// `PyTuple_GetSlice(tuple, low, high)` — `tuple[low:high]`
/// (`tupleobject.py:216-221`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyTuple_GetSlice(
    object: *mut CPyObject,
    low: isize,
    high: isize,
) -> *mut CPyObject {
    if !check_ref(object) {
        return std::ptr::null_mut();
    }
    super::object::realize_all([object]);
    let slice = super::sliceobject::range_slice(low, high);
    let Some(value) = argument(object) else {
        return std::ptr::null_mut();
    };
    super::object::result(crate::baseobjspace::getitem(value, slice))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyTuple_Check(object: *mut CPyObject) -> c_int {
    is_tuple_mirror(object) as c_int
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyTuple_CheckExact(object: *mut CPyObject) -> c_int {
    (!object.is_null() && std::ptr::eq(unsafe { (*object).ob_type }, &raw mut PyTuple_Type))
        as c_int
}

pub(super) fn ensure_linked() {
    std::hint::black_box(PyTuple_New as *const ());
    std::hint::black_box(_PyTuple_Resize as *const ());
    std::hint::black_box(PyTuple_Size as *const ());
    std::hint::black_box(PyTuple_GetItem as *const ());
    std::hint::black_box(_PyTuple_ITEMS as *const ());
    std::hint::black_box(PyTuple_SetItem as *const ());
    std::hint::black_box(PyTuple_GetSlice as *const ());
    std::hint::black_box(PyTuple_Check as *const ());
    std::hint::black_box(PyTuple_CheckExact as *const ());
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__cpyext__tupleobject.rs"
    ));
}
