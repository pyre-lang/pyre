//! `list` -- PyPy `cpyext/listobject.py`.

use super::object::{argument, arguments, result};
use super::pyobject::{self, CPyObject};
use pyre_object::PyObjectRef;
use std::ffi::c_int;

/// The slots start as `None`, for the reason `PyTuple_New` documents.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_New(size: isize) -> *mut CPyObject {
    if size < 0 {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let Some(items) = super::object::item_slots(size, pyre_object::w_none()) else {
        return std::ptr::null_mut();
    };
    pyobject::make_ref(pyre_object::listobject::w_list_new_object(items))
}

/// A list, or the `SystemError` `PyErr_BadInternalCall` records.
///
/// The gate is `isinstance` of `W_ListObject`, so a `list` subclass is
/// accepted.  A subclass instance is still a `W_ListObject`, unlike a `dict`
/// subclass, so the object itself is the operand.
fn internal_list(object: *mut CPyObject) -> Option<PyObjectRef> {
    let value = argument(object)?;
    if !unsafe { crate::baseobjspace::isinstance_list_w(value) } {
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
    let Some(value) = internal_list(object) else {
        return -1;
    };
    unsafe { pyre_object::listobject::w_list_len(value) as isize }
}

/// Borrowed, owned by the list's mirror.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_GetItem(object: *mut CPyObject, index: isize) -> *mut CPyObject {
    let Some(item) = internal_list(object).and_then(|value| item_at(value, index)) else {
        return std::ptr::null_mut();
    };
    pyobject::borrow_from(object, item)
}

/// Steals a reference to `item`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_SetItem(
    object: *mut CPyObject,
    index: isize,
    item: *mut CPyObject,
) -> c_int {
    super::object::realize_all([object, item]);
    let Some(value) = internal_list(object) else {
        unsafe { pyobject::decref(item) };
        return -1;
    };
    let out_of_range = || {
        super::pyerrors::set_pending_error(crate::PyError::new(
            crate::PyErrorKind::IndexError,
            "list assignment index out of range",
        ));
        -1
    };
    let length = unsafe { pyre_object::listobject::w_list_len(value) } as isize;
    if index < 0 || index >= length {
        unsafe { pyobject::decref(item) };
        return out_of_range();
    }
    let roots = pyre_object::gc_roots::push_roots();
    let value_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(value);
    let w_item = unsafe { pyobject::from_ref(item) };
    // Realizing the item failed, and recorded why.
    if w_item.is_null() && !item.is_null() {
        unsafe { pyobject::decref(item) };
        return -1;
    }
    let stored = unsafe {
        pyre_object::listobject::w_list_setitem(
            pyre_object::gc_roots::shadow_stack_get(value_slot),
            index as i64,
            w_item,
        )
    };
    unsafe { pyobject::decref(item) };
    // Another thread can have shrunk the list since its length was read.
    if !stored { out_of_range() } else { 0 }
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

/// `PyList_SET_ITEM(list, index, item)` — the unchecked spelling of
/// [`PyList_SetItem`], exported for the reason [`PyList_GET_SIZE`] is.  It
/// steals the reference its checked twin steals.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_SET_ITEM(
    object: *mut CPyObject,
    index: isize,
    item: *mut CPyObject,
) {
    unsafe { PyList_SetItem(object, index, item) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_Append(object: *mut CPyObject, item: *mut CPyObject) -> c_int {
    super::object::realize_all([object, item]);
    let Some(value) = internal_list(object) else {
        return -1;
    };
    let roots = pyre_object::gc_roots::push_roots();
    let value_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(value);
    let Some(item) = argument(item) else {
        return -1;
    };
    let item_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(item);
    unsafe {
        pyre_object::listobject::w_list_append(
            pyre_object::gc_roots::shadow_stack_get(value_slot),
            pyre_object::gc_roots::shadow_stack_get(item_slot),
        )
    };
    0
}

/// `PyList_GetItemRef(list, index)` — `PyList_GetItem`'s strong-reference
/// spelling, the one that stays defined while another thread shrinks the list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_GetItemRef(object: *mut CPyObject, index: isize) -> *mut CPyObject {
    let Some(value) = argument(object) else {
        return std::ptr::null_mut();
    };
    if !unsafe { crate::baseobjspace::isinstance_list_w(value) } {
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
    super::object::realize_all([object, iterable]);
    let (Some(value), Some(iterable)) = (internal_list(object), argument(iterable)) else {
        return -1;
    };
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
    let Some(value) = argument(object) else {
        return -1;
    };
    let items = unsafe { pyobject::from_ref(sequence) };
    let assigned = if items.is_null() {
        crate::baseobjspace::delitem(value, slice)
    } else {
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
    let object = unsafe { pyobject::from_ref(object) };
    (!object.is_null() && unsafe { crate::baseobjspace::isinstance_list_w(object) }) as c_int
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyList_CheckExact(object: *mut CPyObject) -> c_int {
    let object = unsafe { pyobject::from_ref(object) };
    (!object.is_null() && super::object::is_exactly(object, &pyre_object::LIST_TYPE)) as c_int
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
