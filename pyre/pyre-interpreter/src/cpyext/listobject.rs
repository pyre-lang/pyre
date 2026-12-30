//! `list` -- PyPy `cpyext/listobject.py`, and the C side of
//! `cpyext/sequence.py`'s `CPyListStrategy`.
//!
//! The first call that reads or writes a slot puts the list under that
//! strategy: its items are then the references in the mirror's own array, so a
//! slot answers with the same object every time and a borrowed reference is
//! owned by the array it was read from.  Any other operation on the list takes
//! the items back ([`release_storage`]).

use super::object::{argument, arguments, result};
use super::pyobject::{self, CPyObject};
use super::typeobject::{CPyTypeObject, CPyVarObject, PyList_Type, TpFlags};
use pyre_object::PyObjectRef;
use pyre_object::listobject::{self, CPyListStorage, ListStrategy};
use std::ffi::c_int;

/// `PyListObject` -- the header, and the array of `allocated` slots `ob_item`
/// points at.
///
/// `ob_item` is NULL while the interpreter object keeps the items, which is
/// what every list is until C asks for a slot.
#[repr(C)]
pub struct CPyListObject {
    pub ob_base: CPyVarObject,
    pub storage: CPyListStorage,
}

const _: () = assert!(
    size_of::<CPyListObject>() == 7 * size_of::<usize>(),
    "a list mirror is as large as `list.__basicsize__` says"
);

/// `PyType_FastSubclass(ob_type, Py_TPFLAGS_LIST_SUBCLASS)`.
fn is_list_mirror(raw: *mut CPyObject) -> bool {
    let ob_type = unsafe { raw.as_ref() }.map_or(std::ptr::null_mut(), |raw| raw.ob_type);
    !ob_type.is_null() && unsafe { (*ob_type).tp_flags }.contains(TpFlags::PY_TPFLAGS_LIST_SUBCLASS)
}

/// The fields of a list whose block has room for them.
fn storage_of(raw: *mut CPyObject) -> Option<*mut CPyListStorage> {
    let has_fields = is_list_mirror(raw)
        && unsafe { (*(*raw).ob_type).tp_basicsize } >= size_of::<CPyListObject>() as isize;
    has_fields.then(|| unsafe { &raw mut (*(raw as *mut CPyListObject)).storage })
}

/// The slots of a list C has read or written one of.
fn held_items<'a>(raw: *mut CPyObject) -> Option<&'a mut [usize]> {
    let storage = unsafe { &*storage_of(raw)? };
    (!storage.elems.is_null())
        .then(|| unsafe { std::slice::from_raw_parts_mut(storage.elems, storage.length) })
}

/// How large the mirror of `w_obj` has to be, or `None` when it is no list.
///
/// The object decides it, for the reason [`super::tupleobject::mirror_size`]
/// gives.
pub(super) fn mirror_size(w_obj: PyObjectRef, ob_type: *mut CPyTypeObject) -> Option<usize> {
    if unsafe { !pyre_object::is_list(w_obj) } {
        return None;
    }
    let basicsize = match ob_type.is_null() {
        true => 0,
        false => unsafe { (*ob_type).tp_basicsize }.max(0) as usize,
    };
    Some(basicsize.max(size_of::<CPyListObject>()))
}

/// Start a block an extension allocated itself without an array.
pub(super) fn init_block(raw: *mut CPyObject) {
    if let Some(storage) = storage_of(raw) {
        unsafe {
            (*storage).elems = std::ptr::null_mut();
            (*storage).length = 0;
        }
    }
}

/// `lltype.malloc(PyObjectList.TO, length, flavor='raw')`, with NULL in every
/// slot.  `None`, with `MemoryError` recorded, when there is no memory.
fn malloc_elems(length: usize) -> Option<*mut usize> {
    let mut elems: Vec<usize> = Vec::new();
    if elems.try_reserve_exact(length).is_err() {
        unsafe { super::pyerrors::PyErr_NoMemory() };
        return None;
    }
    elems.resize(length, 0);
    Some(Box::into_raw(elems.into_boxed_slice()) as *mut usize)
}

/// `CPyListStorage.__del__`.
fn release_storage(storage: *mut CPyListStorage) {
    // Taken out before the releases: a deallocator one of them runs can reach
    // this list, and has to find no array rather than one half given back.
    let (elems, length) = unsafe {
        (
            std::mem::replace(&mut (*storage).elems, std::ptr::null_mut()),
            std::mem::replace(&mut (*storage).length, 0),
        )
    };
    if elems.is_null() {
        return;
    }
    let elems = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(elems, length)) };
    for &entry in &elems {
        unsafe { pyobject::decref(entry as *mut CPyObject) };
    }
}

/// Give back what a dying list mirror's array holds.
pub(super) fn forget_block(raw: *mut CPyObject) {
    if let Some(storage) = storage_of(raw) {
        release_storage(storage);
    }
}

/// `listobject.c list_traverse`, read as [`super::gc::c_edges`] reads a
/// `tp_traverse`; [`super::tupleobject::mirror_edges`] says why.
pub(super) fn mirror_edges(blocks: &[usize], edges: &mut Vec<(usize, Vec<usize>)>) {
    for &address in blocks {
        let raw = address as *mut CPyObject;
        let Some(items) = held_items(raw) else {
            continue;
        };
        if super::gc::tp_traverse_of(raw).is_some() {
            continue;
        }
        let referents: Vec<usize> = items.iter().copied().filter(|&entry| entry != 0).collect();
        if !referents.is_empty() {
            edges.push((address, referents));
        }
    }
}

/// `from_ref` for the interpreter's side of the strategy: what realizing the
/// item raises goes where the reader of a list looks for it, rather than to C.
fn item_from_ref(entry: usize) -> PyObjectRef {
    let w_item = unsafe { pyobject::from_ref(entry as *mut CPyObject) };
    if w_item.is_null()
        && let Some(error) = super::pyerrors::take_pending_error()
    {
        crate::runtime_ops::jit_publish_residual_error(error);
    }
    w_item
}

/// Hand C what an operation on a list has left raised, `true` when it has.
fn operation_raised() -> bool {
    let raised = pyre_object::gc_hook::gc_alloc_failed_pending();
    if raised {
        super::pyerrors::set_pending_error(crate::runtime_ops::fetch_memory_error());
    }
    raised
}

/// Hand `pyre_object` what its half of `CPyListStrategy` calls.
pub(super) fn init_strategy() {
    listobject::register_cpy_list_hooks(
        item_from_ref,
        |w_item| pyobject::make_ref(w_item) as usize,
        |entry| unsafe { pyobject::decref(entry as *mut CPyObject) },
        release_storage,
    );
}

/// `listobject.py get_list_storage` -- the array of `raw`, whose items the list
/// `w_list` answers out of from here on.
///
/// `None`, with the reason recorded, when there is no memory for it.
fn get_list_storage<'a>(raw: *mut CPyObject, w_list: PyObjectRef) -> Option<&'a mut [usize]> {
    if let Some(items) = held_items(raw) {
        return Some(items);
    }
    let Some(storage) = storage_of(raw) else {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return None;
    };
    let roots = pyre_object::gc_roots::push_roots();
    let list_slot = roots.base();
    let _ = roots.pin_root(w_list);
    let _guard = unsafe { listobject::w_list_lock(roots.get(list_slot)) };
    let items_w = unsafe { listobject::w_list_items_copy_as_vec(roots.get(list_slot)) };
    // No items is also what a failure to box them looks like.
    if operation_raised() {
        return None;
    }
    let length = items_w.len();
    let items_base = roots.pin_roots(&items_w);
    let elems = malloc_elems(length)?;
    for index in 0..length {
        let entry = pyobject::make_ref(roots.get(items_base + index));
        unsafe { *elems.add(index) = entry as usize };
    }
    unsafe {
        (*storage).elems = elems;
        (*storage).length = length;
        if !listobject::w_list_install_cpy_storage(roots.get(list_slot), storage) {
            release_storage(storage);
            operation_raised();
            return None;
        }
    }
    held_items(raw)
}

/// A list of NULL slots for the caller to fill through [`PyList_SetItem`] or
/// [`PyList_SET_ITEM`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_New(size: isize) -> *mut CPyObject {
    if size < 0 {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let raw = pyobject::make_ref(listobject::w_list_make_empty());
    if size == 0 || raw.is_null() {
        return raw;
    }
    let (Some(storage), Some(elems)) = (storage_of(raw), malloc_elems(size as usize)) else {
        unsafe { pyobject::decref(raw) };
        return std::ptr::null_mut();
    };
    unsafe {
        (*(raw as *mut CPyVarObject)).ob_size = size;
        (*storage).elems = elems;
        (*storage).length = size as usize;
        if !listobject::w_list_install_cpy_storage(pyobject::from_ref(raw), storage) {
            release_storage(storage);
            operation_raised();
            pyobject::decref(raw);
            return std::ptr::null_mut();
        }
    }
    raw
}

/// A list, or the `SystemError` `PyErr_BadInternalCall` records.
///
/// The gate is `isinstance` of `W_ListObject`, so a `list` subclass is
/// accepted.  A subclass instance is still a `W_ListObject`, unlike a `dict`
/// subclass, so the object itself is the operand.
fn internal_list(object: *mut CPyObject) -> Option<PyObjectRef> {
    let value = argument(object)?;
    if !unsafe { pyre_object::is_list(value) } {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return None;
    }
    Some(value)
}

/// The item at `index`, which does not count from the end when it is negative,
/// or `None` with the `IndexError` recorded.
fn item_at(value: PyObjectRef, index: isize) -> Option<PyObjectRef> {
    let item = match index < 0 {
        true => None,
        false => unsafe { pyre_object::listobject::w_list_getitem(value, index as i64) },
    };
    if operation_raised() {
        return None;
    }
    if item.is_none() {
        super::pyerrors::set_pending_error(crate::PyError::new(
            crate::PyErrorKind::IndexError,
            "list index out of range",
        ));
    }
    item
}

/// [3.15-spec] `SystemError` for anything but a list ↔ `listobject.py
/// PyList_Size` raises `TypeError("expected list object")`;
/// `Objects/listobject.c PyList_Size` calls `PyErr_BadInternalCall`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_Size(object: *mut CPyObject) -> isize {
    // `PyList_Check(ref)` comes before the object of `ref` is asked for.
    if !is_list_mirror(object) {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return -1;
    }
    let Some(value) = internal_list(object) else {
        return -1;
    };
    // The list's own length and not the array's: this takes no lock, and an
    // operation of another thread can be giving the array back.
    unsafe { listobject::w_list_len(value) as isize }
}

fn index_error(message: &'static str) {
    super::pyerrors::set_pending_error(crate::PyError::new(
        crate::PyErrorKind::IndexError,
        message,
    ));
}

/// The array of `object` and `index` in it, for a caller that names a slot.
///
/// The index is judged against the length before the list is converted, so a
/// call that fails leaves the list as it was.
fn slot_of<'a>(
    object: *mut CPyObject,
    index: isize,
    message: &'static str,
) -> Option<&'a mut usize> {
    let length = match held_items(object) {
        Some(items) => items.len(),
        None => unsafe { listobject::w_list_len(internal_list(object)?) },
    } as isize;
    if index < 0 || index >= length {
        index_error(message);
        return None;
    }
    let items = match held_items(object) {
        Some(items) => items,
        None => get_list_storage(object, internal_list(object)?)?,
    };
    let slot = items.get_mut(index as usize);
    // Another thread can have shrunk the list since its length was read.
    if slot.is_none() {
        index_error(message);
    }
    slot
}

/// Run `access` on slot `index` of `object`, under the list's lock: an
/// operation of another thread on the list gives the array back.
fn with_slot<R>(
    object: *mut CPyObject,
    index: isize,
    message: &'static str,
    access: impl FnOnce(&mut usize) -> R,
) -> Option<R> {
    let _guard = unsafe { listobject::w_list_lock(internal_list(object)?) };
    slot_of(object, index, message).map(access)
}

/// Borrowed, owned by the list's array.  NULL without an exception for a slot
/// nothing was stored in.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_GetItem(object: *mut CPyObject, index: isize) -> *mut CPyObject {
    with_slot(object, index, "list index out of range", |slot| *slot)
        .map_or(std::ptr::null_mut(), |entry| entry as *mut CPyObject)
}

/// Steals a reference to `item` and gives back the one the slot held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_SetItem(
    object: *mut CPyObject,
    index: isize,
    item: *mut CPyObject,
) -> c_int {
    let message = "list assignment index out of range";
    let old = with_slot(object, index, message, |slot| {
        std::mem::replace(slot, item as usize)
    });
    // Released outside the lock: a deallocator can run anything.
    unsafe { pyobject::decref(old.map_or(item, |old| old as *mut CPyObject)) };
    match old {
        Some(_) => 0,
        None => -1,
    }
}

/// `PyList_GET_SIZE(list)` — the unchecked spelling of [`PyList_Size`].
///
/// Exported as well as spelled as a macro, for the reason [`Py_TYPE`] is: a
/// caller that declares the prototype itself rather than including the header
/// still has to find a symbol.  It reads the list rather than a field of the
/// mirror, which is the only place the length is.
///
/// [`Py_TYPE`]: super::object::Py_TYPE
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_GET_SIZE(object: *mut CPyObject) -> isize {
    unsafe { PyList_Size(object) }
}

/// `PyList_GET_ITEM(list, index)` — the unchecked spelling of
/// [`PyList_GetItem`], exported for the reason [`PyList_GET_SIZE`] is.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_GET_ITEM(object: *mut CPyObject, index: isize) -> *mut CPyObject {
    unsafe { PyList_GetItem(object, index) }
}

/// `PyList_SET_ITEM(list, index, item)` -- [`PyList_SetItem`] for a new list:
/// what the slot held is not given back, and nothing is said about a slot that
/// is not there.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_SET_ITEM(
    object: *mut CPyObject,
    index: isize,
    item: *mut CPyObject,
) {
    let Some(value) = internal_list(object) else {
        return;
    };
    let _guard = unsafe { listobject::w_list_lock(value) };
    let items = match held_items(object) {
        Some(items) => Some(items),
        None => internal_list(object).and_then(|value| get_list_storage(object, value)),
    };
    if let Some(slot) = items.and_then(|items| items.get_mut(usize::try_from(index).ok()?)) {
        *slot = item as usize;
    }
}

/// The array of a list, for `PySequence_Fast_ITEMS`.
pub(super) fn items(object: *mut CPyObject) -> *mut *mut CPyObject {
    let Some(value) = internal_list(object) else {
        return std::ptr::null_mut();
    };
    let _guard = unsafe { listobject::w_list_lock(value) };
    let items = match held_items(object) {
        Some(items) => Some(items),
        None => internal_list(object).and_then(|value| get_list_storage(object, value)),
    };
    items.map_or(std::ptr::null_mut(), |items| {
        items.as_mut_ptr() as *mut *mut CPyObject
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_Append(object: *mut CPyObject, item: *mut CPyObject) -> c_int {
    let Some([value, item]) = arguments([object, item]) else {
        return -1;
    };
    if !unsafe { pyre_object::is_list(value) } {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return -1;
    }
    unsafe { listobject::w_list_append(value, item) };
    match operation_raised() {
        true => -1,
        false => 0,
    }
}

/// `PyList_GetItemRef(list, index)` — `PyList_GetItem`'s strong-reference
/// spelling, the one that stays defined while another thread shrinks the list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_GetItemRef(object: *mut CPyObject, index: isize) -> *mut CPyObject {
    let Some(value) = argument(object) else {
        return std::ptr::null_mut();
    };
    if !unsafe { pyre_object::is_list(value) } {
        super::pyerrors::set_pending_error(crate::PyError::type_error("expected a list"));
        return std::ptr::null_mut();
    }
    let Some(item) = item_at(value, index) else {
        return std::ptr::null_mut();
    };
    pyobject::make_ref(item)
}

/// The `list` type's own method, which is what `space.call_method(space.w_list,
/// name, ...)` reaches: an override on a subclass is deliberately not consulted
/// (`listobject.py:96-142`).
fn list_method(
    method: fn(&[PyObjectRef]) -> Result<PyObjectRef, crate::PyError>,
    arguments: &[PyObjectRef],
) -> c_int {
    match super::pyerrors::trap(method(arguments)) {
        Some(_) => 0,
        None => -1,
    }
}

/// `PyList_Insert(list, index, item)` (`listobject.py`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_Insert(
    object: *mut CPyObject,
    index: isize,
    item: *mut CPyObject,
) -> c_int {
    super::object::realize_all([object, item]);
    let index = pyre_object::w_int_new(index as i64);
    let Some([value, item]) = arguments([object, item]) else {
        return -1;
    };
    list_method(crate::type_methods::descr_insert, &[value, index, item])
}

/// `PyList_Sort(list)` (`listobject.py`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_Sort(object: *mut CPyObject) -> c_int {
    let Some(value) = internal_list(object) else {
        return -1;
    };
    list_method(crate::type_methods::list_method_sort, &[value])
}

/// `PyList_Reverse(list)` (`listobject.py`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_Reverse(object: *mut CPyObject) -> c_int {
    let Some(value) = internal_list(object) else {
        return -1;
    };
    list_method(crate::type_methods::descr_reverse, &[value])
}

/// `PyList_Clear(list)` — drop every item.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_Clear(object: *mut CPyObject) -> c_int {
    let Some(value) = internal_list(object) else {
        return -1;
    };
    list_method(crate::type_methods::descr_clear, &[value])
}

/// `PyList_Extend(list, iterable)` — append everything `iterable` yields.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_Extend(object: *mut CPyObject, iterable: *mut CPyObject) -> c_int {
    let Some([value, iterable]) = arguments([object, iterable]) else {
        return -1;
    };
    if !unsafe { pyre_object::is_list(value) } {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return -1;
    }
    list_method(crate::type_methods::list_method_extend, &[value, iterable])
}

/// `PyList_AsTuple(list)` — `tuple(list)` (`listobject.py`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_AsTuple(object: *mut CPyObject) -> *mut CPyObject {
    let Some(value) = argument(object) else {
        return std::ptr::null_mut();
    };
    result(
        crate::baseobjspace::unpackiterable(value, -1).map(pyre_object::tupleobject::w_tuple_new),
    )
}

/// `PyList_GetSlice(list, low, high)` — `list[low:high]`, with no negative
/// index handling (`listobject.py:144-152`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_GetSlice(
    object: *mut CPyObject,
    low: isize,
    high: isize,
) -> *mut CPyObject {
    super::object::realize_all([object]);
    let slice = super::sliceobject::range_slice(low, high);
    let Some(value) = argument(object) else {
        return std::ptr::null_mut();
    };
    result(crate::baseobjspace::getitem(value, slice))
}

/// `PyList_SetSlice(list, low, high, sequence)` — a NULL `sequence` deletes the
/// slice (`listobject.py:154-166`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_SetSlice(
    object: *mut CPyObject,
    low: isize,
    high: isize,
    sequence: *mut CPyObject,
) -> c_int {
    super::object::realize_all([object, sequence]);
    let slice = super::sliceobject::range_slice(low, high);
    let assigned = if sequence.is_null() {
        let Some(value) = argument(object) else {
            return -1;
        };
        crate::baseobjspace::delitem(value, slice)
    } else {
        let Some([value, items]) = arguments([object, sequence]) else {
            return -1;
        };
        crate::baseobjspace::setitem(value, slice, items).map(drop)
    };
    if super::pyerrors::trap(assigned).is_none() {
        -1
    } else {
        0
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_Check(object: *mut CPyObject) -> c_int {
    is_list_mirror(object) as c_int
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_CheckExact(object: *mut CPyObject) -> c_int {
    (!object.is_null() && std::ptr::eq(unsafe { (*object).ob_type }, &raw mut PyList_Type)) as c_int
}

pub(super) fn ensure_linked() {
    std::hint::black_box(PyList_New as *const ());
    std::hint::black_box(PyList_Size as *const ());
    std::hint::black_box(PyList_GetItem as *const ());
    std::hint::black_box(PyList_SetItem as *const ());
    std::hint::black_box(PyList_GET_SIZE as *const ());
    std::hint::black_box(PyList_GET_ITEM as *const ());
    std::hint::black_box(PyList_SET_ITEM as *const ());
    std::hint::black_box(PyList_Append as *const ());
    std::hint::black_box(PyList_GetItemRef as *const ());
    std::hint::black_box(PyList_Insert as *const ());
    std::hint::black_box(PyList_Clear as *const ());
    std::hint::black_box(PyList_Extend as *const ());
    std::hint::black_box(PyList_Sort as *const ());
    std::hint::black_box(PyList_Reverse as *const ());
    std::hint::black_box(PyList_AsTuple as *const ());
    std::hint::black_box(PyList_GetSlice as *const ());
    std::hint::black_box(PyList_SetSlice as *const ());
    std::hint::black_box(PyList_Check as *const ());
    std::hint::black_box(PyList_CheckExact as *const ());
}
