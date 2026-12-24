//! `bytes` -- PyPy `cpyext/bytesobject.py`.
//!
//! `PyBytesObject` has its own `ob_sval` buffer, so there are two copies of a
//! `bytes`: one in the mirror and one in the interpreter object.
//!
//! [`PyBytes_FromStringAndSize`] with a NULL text and `tp_alloc` create a
//! mirror with no interpreter object behind it. Its `ob_sval` may be written
//! until [`realize_pending`] builds one, so the accessors below answer from the
//! type and the block, and none of them forces the object into being.

use super::object::argument;
use super::pyobject::{self, CPyObject};
use super::typeobject::{CPyTypeObject, CPyVarObject, TpFlags};
use pyre_object::PyObjectRef;
use std::ffi::{CStr, c_char, c_int};
use std::sync::atomic::{AtomicI32, Ordering};

/// `PyBytesObject` -- the header, the hash, and the payload with the NUL that
/// ends it.
///
/// `ob_sval` is declared at one element and has room for `ob_size + 1`.
#[repr(C)]
pub struct CPyBytesObject {
    pub ob_base: CPyVarObject,
    /// The hash of the payload, or -1 while there is no interpreter object.
    pub ob_shash: isize,
    pub ob_sstate: c_int,
    pub ob_sval: [c_char; 1],
}

const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(CPyBytesObject, ob_shash) == size_of::<CPyVarObject>());
    assert!(
        offset_of!(CPyBytesObject, ob_sstate)
            == offset_of!(CPyBytesObject, ob_shash) + size_of::<isize>()
    );
    assert!(
        offset_of!(CPyBytesObject, ob_sval)
            == offset_of!(CPyBytesObject, ob_sstate) + size_of::<c_int>()
    );
};

/// The payload may still be written: nothing has read the block as a value.
const SSTATE_NOT_INTERNED: c_int = pyobject::UNREALIZED as c_int;
/// The payload is what the interpreter object holds.
const SSTATE_INTERNED_MORTAL: c_int = pyobject::REALIZED as c_int;

/// What `tp_basicsize` a synthesized mirror of `w_type` carries --
/// `bytesobject.py init_bytesobject`'s `basestruct=PyBytesObject.TO` for
/// `bytes` and the classes derived from it, and 0 for every other type.
pub(super) fn basicsize(w_type: PyObjectRef) -> isize {
    let class = crate::typedef::gettypefor(&pyre_object::bytesobject::BYTES_TYPE);
    let derived = !w_type.is_null()
        && class.is_some_and(|class| unsafe {
            crate::baseobjspace::issubtype_w(w_type, class.as_ptr())
        });
    match derived {
        true => size_of::<CPyBytesObject>() as isize,
        false => 0,
    }
}

/// `pyobject.py allocate`'s size for a block of `ob_type` holding `length`
/// payload bytes, or `None` for one that does not fit an address.
///
/// The declared element of `ob_sval` is the room the NUL takes. A type an
/// extension declared smaller than `PyBytesObject` is given the whole struct
/// all the same, `ob_sval` being written on every block of the family.
fn block_size(ob_type: *mut CPyTypeObject, length: usize) -> Option<usize> {
    let (basicsize, itemsize) = match ob_type.is_null() {
        true => (0, 0),
        false => unsafe { ((*ob_type).tp_basicsize, (*ob_type).tp_itemsize) },
    };
    let basicsize = (basicsize.max(0) as usize).max(size_of::<CPyBytesObject>());
    length
        .checked_mul(itemsize.max(1) as usize)?
        .checked_add(basicsize)
}

/// How large the mirror of `w_obj` has to be, or `None` when it is no `bytes`.
///
/// The object decides it rather than the type mirror's flags: another thread
/// may still be filling that mirror, and the block has to have the room by the
/// time the flag says it does.
pub(super) fn mirror_size(w_obj: PyObjectRef, ob_type: *mut CPyTypeObject) -> Option<usize> {
    if !unsafe { pyre_object::bytesobject::is_bytes(w_obj) } {
        return None;
    }
    block_size(ob_type, unsafe {
        pyre_object::bytesobject::w_bytes_len(w_obj)
    })
}

/// Whether instances of `ob_type` are laid out as a [`CPyBytesObject`] --
/// `PyType_FastSubclass(ob_type, Py_TPFLAGS_BYTES_SUBCLASS)`.
pub(super) fn is_bytes_type(ob_type: *mut CPyTypeObject) -> bool {
    !ob_type.is_null()
        && unsafe { (*ob_type).tp_flags }.contains(TpFlags::PY_TPFLAGS_BYTES_SUBCLASS)
}

/// `PyBytes_Check`, off the block's own type.
fn is_bytes_mirror(raw: *mut CPyObject) -> bool {
    !raw.is_null() && is_bytes_type(unsafe { (*raw).ob_type })
}

/// Where a block's payload starts. The address is a field's, so it holds for as
/// long as the block does.
fn ob_sval(raw: *mut CPyObject) -> *mut c_char {
    unsafe { &raw mut (*(raw as *mut CPyBytesObject)).ob_sval as *mut c_char }
}

/// The payload of a `bytes` mirror and its length, whether or not there is an
/// interpreter object behind it; `None` for a mirror of anything else.
pub(super) fn payload(raw: *mut CPyObject) -> Option<(*mut c_char, usize)> {
    if !is_bytes_mirror(raw) {
        return None;
    }
    let length = unsafe { (*(raw as *mut CPyVarObject)).ob_size }.max(0) as usize;
    Some((ob_sval(raw), length))
}

/// `typedescr.allocate` for `bytes` and the types derived from it: a zeroed
/// block with one reference and no interpreter object, whose `ob_sval` the
/// caller may write. NULL, with nothing recorded, when there is no memory.
pub(super) fn allocate(ob_type: *mut CPyTypeObject, length: usize) -> *mut CPyObject {
    let Some(size) = block_size(ob_type, length) else {
        return std::ptr::null_mut();
    };
    let raw = pyobject::allocate_raw(size, true) as *mut CPyObject;
    if raw.is_null() {
        return raw;
    }
    pyobject::own_heap_type(ob_type);
    unsafe {
        (*raw).ob_type = ob_type;
        (*(raw as *mut CPyVarObject)).ob_size = length as isize;
        (*(raw as *mut CPyBytesObject)).ob_shash = -1;
        init_unlinked(raw);
    }
    raw
}

/// `_PyObject_Init` for a `bytes` block: one reference and no interpreter
/// object.  `ob_sval` is the caller's, written already or not.
///
/// # Safety
/// `raw` must be an unlinked block of at least `size_of::<CPyBytesObject>()`
/// bytes.
pub(super) unsafe fn init_unlinked(raw: *mut CPyObject) {
    let py_str = raw as *mut CPyBytesObject;
    unsafe {
        (*raw).ob_refcnt = 1;
        (*raw).ob_pyre_link = 0;
        (*py_str).ob_sstate = SSTATE_NOT_INTERNED;
    }
}

/// `bytesobject.py new_empty_str`. NULL, with nothing recorded, when there is
/// no memory.
fn new_empty_str(length: usize) -> *mut CPyObject {
    let w_bytes = crate::typedef::gettypeobject(&pyre_object::bytesobject::BYTES_TYPE);
    if w_bytes.is_null() {
        return std::ptr::null_mut();
    }
    allocate(
        pyobject::borrow_mirror(w_bytes) as *mut CPyTypeObject,
        length,
    )
}

/// Copy the payload of `w_obj` into its mirror -- `bytesobject.py
/// bytes_attach`.
///
/// Runs before the mirror is linked: from then on another thread can find it,
/// and has to find it whole. Nothing here collects, so the payload is read in
/// place.
pub(super) fn attach(raw: *mut CPyObject, w_obj: PyObjectRef) {
    if !unsafe { pyre_object::bytesobject::is_bytes(w_obj) } {
        return;
    }
    let data = unsafe { pyre_object::bytesobject::w_bytes_data(w_obj) };
    let py_str = raw as *mut CPyBytesObject;
    unsafe {
        // `bytes_attach`'s "bytes_attach called on object with ob_size %d but
        // trying to store %d": what follows writes that much of the block.
        assert!((*py_str).ob_base.ob_size >= data.len() as isize);
        let sval = ob_sval(raw);
        std::ptr::copy_nonoverlapping(data.as_ptr() as *const c_char, sval, data.len());
        *sval.add(data.len()) = 0;
        (*py_str).ob_shash = crate::builtins::hash_buffer(data) as isize;
        (*py_str).ob_sstate = SSTATE_INTERNED_MORTAL;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyBytes_FromString(text: *const c_char) -> *mut CPyObject {
    if text.is_null() {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let bytes = unsafe { CStr::from_ptr(text) }.to_bytes();
    pyobject::make_ref(pyre_object::bytesobject::w_bytes_from_bytes(bytes))
}

/// A NULL `text` asks for a buffer of `size` bytes the caller then fills
/// through `PyBytes_AS_STRING` -- [`new_empty_str`].
///
/// There is no interpreter object yet: what the `bytes` will hold is not
/// decided until C stops writing. The mirror is handed out unlinked, and
/// [`realize_pending`] builds the `bytes` at the one point where it crosses
/// back into the interpreter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyBytes_FromStringAndSize(
    text: *const c_char,
    size: isize,
) -> *mut CPyObject {
    if size < 0 {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    if !text.is_null() {
        let bytes = unsafe { std::slice::from_raw_parts(text as *const u8, size as usize) };
        return pyobject::make_ref(pyre_object::bytesobject::w_bytes_from_bytes(bytes));
    }
    let raw = new_empty_str(size as usize);
    if raw.is_null() {
        return unsafe { super::pyerrors::PyErr_NoMemory() };
    }
    raw
}

/// Build the interpreter object of a block [`allocate`] handed out, of the type
/// the block names, and link the two -- `bytesobject.py bytes_realize`.
///
/// Reached from [`super::pyobject::realize`], so the object is built the first
/// time the mirror is read as a value. What C wrote up to that point is what it
/// holds; `ob_sval` must not be modified after this.
pub(super) fn realize_pending(raw: *mut CPyObject) {
    let Some((sval, length)) = payload(raw) else {
        return;
    };
    let py_str = raw as *mut CPyBytesObject;
    let sstate = unsafe { AtomicI32::from_ptr(&raw mut (*py_str).ob_sstate) };
    let claimed = pyobject::claim_realize(|| {
        let found = sstate.compare_exchange(
            pyobject::UNREALIZED as c_int,
            pyobject::REALIZING as c_int,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        found.unwrap_or_else(|found| found) as u8
    });
    if !claimed {
        return;
    }
    // The block does not move, so the payload is read where it lies across the
    // allocation.
    let data = unsafe { std::slice::from_raw_parts(sval as *const u8, length) };
    let w_type = super::typeobject::interpreter_type(unsafe { (*raw).ob_type });
    let w_bytes = crate::typedef::gettypeobject(&pyre_object::bytesobject::BYTES_TYPE);
    let w_obj = match w_type.is_null() || std::ptr::eq(w_type, w_bytes) {
        true => pyre_object::bytesobject::w_bytes_from_bytes(data),
        false => pyre_object::bytesobject::w_bytes_subclass_from_bytes(data, w_type),
    };
    if w_obj.is_null() {
        // No memory for the object: the block is as it was.
        sstate.store(SSTATE_NOT_INTERNED, Ordering::Release);
        unsafe { super::pyerrors::PyErr_NoMemory() };
        return;
    }
    unsafe { (*py_str).ob_shash = crate::builtins::hash_buffer(data) as isize };
    let refcnt = unsafe { (*raw).ob_refcnt };
    pyobject::link_allocated(w_obj, raw, pyobject::REFCNT_FROM_PYPY + refcnt);
    sstate.store(SSTATE_INTERNED_MORTAL, Ordering::Release);
    // `tp_alloc` tracks a block it hands out linked; this one is linked now.
    super::gc::track(raw);
}

/// Give up the reference `pv` holds and leave it naming nothing, which every
/// failure below does: it is what lets a caller write
/// `if (_PyBytes_Resize(&v, n) < 0) return NULL;` and owe nothing further.
///
/// # Safety
/// `pv` must be a writable `PyObject *` holding a reference this takes over.
unsafe fn release_resized(pv: *mut *mut CPyObject) {
    unsafe {
        let raw = std::mem::replace(&mut *pv, std::ptr::null_mut());
        if !raw.is_null() {
            pyobject::decref(raw);
        }
    }
}

/// `_PyBytes_Resize(&v, newsize)` -- give what `*pv` names the new length,
/// writing back the block that answers it now.
///
/// Always a new block from [`new_empty_str`], holding what still fits, with the
/// reference to the old one released. Bytes past the old length are zero.
///
/// # Safety
/// `pv` must be a writable `PyObject *` holding a reference this call takes
/// over.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _PyBytes_Resize(pv: *mut *mut CPyObject, newsize: isize) -> c_int {
    if pv.is_null() {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return -1;
    }
    let raw = unsafe { *pv };
    let current = match pyobject::is_deallocating(raw) {
        true => None,
        false => payload(raw),
    };
    let (Some((sval, oldsize)), true) = (current, newsize >= 0) else {
        unsafe {
            release_resized(pv);
            super::pyerrors::PyErr_BadInternalCall();
        }
        return -1;
    };
    let newsize = newsize as usize;
    if oldsize == newsize {
        return 0;
    }
    // `bytesobject.py _PyBytes_Resize` raises `SystemError` for a mirror that
    // already has its object; `test_capi/test_bytes.py test_resize` asks for a
    // resized copy (`new=False`), which is what the new block is.
    let resized = new_empty_str(newsize);
    if resized.is_null() {
        unsafe {
            release_resized(pv);
            super::pyerrors::PyErr_NoMemory();
        }
        return -1;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(sval, ob_sval(resized), oldsize.min(newsize));
        *pv = resized;
        pyobject::decref(raw);
    }
    0
}

/// `bytesobject.py _PyBytes_AsString` -- `ob_sval`, for a mirror whose type says
/// it is a `bytes`.
fn as_string(object: *mut CPyObject) -> Option<(*mut c_char, usize)> {
    let answer = payload(object);
    if answer.is_none()
        && let Some(value) = argument(object)
    {
        super::pyerrors::set_pending_error(crate::PyError::type_error(format!(
            "expected bytes, {} found",
            crate::type_methods::arg_type_name(value)
        )));
    }
    answer
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyBytes_AsString(object: *mut CPyObject) -> *mut c_char {
    match as_string(object) {
        Some((sval, _)) => sval,
        None => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyBytes_AsStringAndSize(
    object: *mut CPyObject,
    buffer: *mut *mut c_char,
    size: *mut isize,
) -> c_int {
    let Some((sval, length)) = as_string(object) else {
        return -1;
    };
    if buffer.is_null() {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return -1;
    }
    unsafe {
        *buffer = sval;
        if !size.is_null() {
            *size = length as isize;
        } else if std::slice::from_raw_parts(sval as *const u8, length).contains(&0) {
            super::pyerrors::set_pending_error(crate::PyError::value_error("embedded null byte"));
            return -1;
        }
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyBytes_Size(object: *mut CPyObject) -> isize {
    match as_string(object) {
        Some((_, length)) => length as isize,
        None => -1,
    }
}

/// `bytesobject.py PyBytes_FromObject` — the `bytes` an object's buffer
/// or its elements make, without the `bytes(n)` count spelling and without a
/// codec.
///
/// A `__bytes__` override is *not* consulted here.  That is
/// `invoke_bytes_method`, and the only entry point that runs it is
/// [`super::object::PyObject_Bytes`] (`object.py`).
pub(super) fn bytes_of(object: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    if unsafe { pyre_object::bytesobject::is_bytes(object) } {
        // An exact `bytes` is its own answer; a subclass instance is copied
        // down to one.
        if unsafe {
            pyre_object::pyobject::is_exact_type(object, &pyre_object::bytesobject::BYTES_TYPE)
        } {
            return Ok(object);
        }
        let data = unsafe { pyre_object::bytesobject::w_bytes_data(object) }.to_vec();
        return Ok(pyre_object::bytesobject::w_bytes_from_bytes(&data));
    }
    if unsafe { pyre_object::is_str(object) } {
        return Err(crate::PyError::type_error(
            "cannot convert 'str' object to bytes",
        ));
    }
    // `_convert_from_buffer_or_iterable`: a read-only buffer if the object
    // exports one, otherwise its elements as bytes.
    if let Some(buffer) = crate::baseobjspace::full_ro_buffer_bytes(object)? {
        let data = buffer.as_bytes().to_vec();
        buffer.release();
        return Ok(pyre_object::bytesobject::w_bytes_from_bytes(&data));
    }
    let roots = pyre_object::gc_roots::push_roots();
    let iterator = match crate::baseobjspace::iter(object) {
        Ok(iterator) => iterator,
        Err(error) => {
            if unsafe { crate::baseobjspace::lookup(object, "__iter__") }.is_none() {
                return Err(crate::PyError::type_error(format!(
                    "cannot convert '{}' object to bytes",
                    crate::type_methods::arg_type_name(object)
                )));
            }
            return Err(error);
        }
    };
    let iterator_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(iterator);
    let mut data = Vec::new();
    loop {
        let item =
            crate::baseobjspace::next(pyre_object::gc_roots::shadow_stack_get(iterator_slot));
        match item {
            Ok(item) => data.push(unsafe { crate::baseobjspace::byte_w(item, "bytes") }?),
            Err(error) => {
                let (stop, error) = error.matches_stop_iteration_keep();
                if stop {
                    break;
                }
                return Err(error);
            }
        }
    }
    Ok(pyre_object::bytesobject::w_bytes_from_bytes(&data))
}

/// `PyBytes_Join(sep, iterable)` — `sep.join(iterable)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyBytes_Join(
    separator: *mut CPyObject,
    iterable: *mut CPyObject,
) -> *mut CPyObject {
    super::object::realize_all([separator, iterable]);
    if separator.is_null() {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let (Some(separator), Some(iterable)) = (argument(separator), argument(iterable)) else {
        return std::ptr::null_mut();
    };
    if !unsafe { crate::baseobjspace::isinstance_bytes_w(separator) } {
        super::pyerrors::set_pending_error(crate::PyError::type_error(format!(
            "sep: expected bytes, got {}",
            crate::type_methods::arg_type_name(separator)
        )));
        return std::ptr::null_mut();
    }
    // The concrete `join`, so a subclass override is not consulted.
    let separator = match super::pyerrors::trap(bytes_of(separator)) {
        Some(separator) => separator,
        None => return std::ptr::null_mut(),
    };
    super::object::result(super::object::call_method(separator, "join", &[iterable]))
}

/// The bytes a side of a concatenation contributes, or `None` when the object
/// exports none -- which is what the concatenation refuses over.
fn concat_bytes(value: PyObjectRef) -> Result<Option<Vec<u8>>, crate::PyError> {
    if unsafe { pyre_object::bytesobject::is_bytes(value) } {
        return Ok(Some(
            unsafe { pyre_object::bytesobject::w_bytes_data(value) }.to_vec(),
        ));
    }
    let Some(buffer) = crate::baseobjspace::full_ro_buffer_bytes(value)? else {
        return Ok(None);
    };
    let data = buffer.as_bytes().to_vec();
    buffer.release();
    Ok(Some(data))
}

/// `PyBytes_Concat(&bytes, other)` — replace `*pv` with `*pv + other`.
///
/// Nothing is answered: a failure is a NULL left behind in `*pv` with the
/// error recorded, and the reference `*pv` held is given up either way.  A
/// NULL `other` is the caller asking for the left side to be dropped.
///
/// Both sides are read as buffers rather than added, so `__radd__` is never
/// consulted and a right side that exports no buffer is the refusal rather
/// than an unsupported operand.
///
/// # Safety
/// `pv` must be a writable `PyObject *` holding a reference this call takes
/// over.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyBytes_Concat(pv: *mut *mut CPyObject, w: *mut CPyObject) {
    if pv.is_null() {
        return;
    }
    let left = unsafe { *pv };
    if left.is_null() {
        return;
    }
    if w.is_null() {
        unsafe {
            *pv = std::ptr::null_mut();
            pyobject::decref(left);
        }
        return;
    }
    super::object::realize_all([left, w]);
    let joined = match (argument(left), argument(w)) {
        (Some(left), Some(right)) => super::pyerrors::trap(concatenated(left, right)),
        _ => None,
    };
    unsafe {
        *pv = match joined {
            Some(joined) => pyobject::make_ref(joined),
            None => std::ptr::null_mut(),
        };
        pyobject::decref(left);
    }
}

/// The `bytes` holding `left` followed by `right`, or the one refusal both
/// sides share when either exports no buffer.
fn concatenated(left: PyObjectRef, right: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    // Reading a buffer runs the exporter's own code, so both names are taken
    // before that and both objects are pinned across it.
    let left_name = crate::type_methods::arg_type_name(left);
    let right_name = crate::type_methods::arg_type_name(right);
    let refusal =
        || crate::PyError::type_error(format!("can't concat {right_name} to {left_name}"));
    let roots = pyre_object::gc_roots::push_roots();
    let left_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(left);
    let right_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(right);
    let Some(tail) = concat_bytes(pyre_object::gc_roots::shadow_stack_get(right_slot))? else {
        return Err(refusal());
    };
    let Some(mut data) = concat_bytes(pyre_object::gc_roots::shadow_stack_get(left_slot))? else {
        return Err(refusal());
    };
    data.extend_from_slice(&tail);
    Ok(pyre_object::bytesobject::w_bytes_from_bytes(&data))
}

/// `PyBytes_ConcatAndDel(&bytes, other)` — [`PyBytes_Concat`] that also gives
/// up the reference to `other`.
///
/// # Safety
/// `pv` must be a writable `PyObject *`, and both references are taken over.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyBytes_ConcatAndDel(pv: *mut *mut CPyObject, w: *mut CPyObject) {
    unsafe {
        PyBytes_Concat(pv, w);
        if !w.is_null() {
            pyobject::decref(w);
        }
    }
}

/// `PyBytes_FromObject(object)` — [`bytes_of`] as an entry point.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyBytes_FromObject(object: *mut CPyObject) -> *mut CPyObject {
    let Some(object) = argument(object) else {
        return std::ptr::null_mut();
    };
    super::object::result(bytes_of(object))
}

/// `PyBytes_AS_STRING(object)` — the unchecked spelling of
/// [`PyBytes_AsString`], which takes `void *` so a caller may hand it a
/// `PyBytesObject *` without a cast.
///
/// A mirror with no object behind it answers with its `ob_sval`, one whose
/// deallocator is running included.
///
/// # Safety
/// `object` must be null or a live `bytes` mirror.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyBytes_AS_STRING(object: *mut std::ffi::c_void) -> *mut c_char {
    let raw = object as *mut CPyObject;
    if raw.is_null() {
        return std::ptr::null_mut();
    }
    if !pyobject::pyobj_has_w_obj(raw) {
        return ob_sval(raw);
    }
    unsafe { PyBytes_AsString(raw) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyBytes_Check(object: *mut CPyObject) -> c_int {
    is_bytes_mirror(object) as c_int
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyBytes_CheckExact(object: *mut CPyObject) -> c_int {
    let exact = &raw mut super::typeobject::PyBytes_Type;
    (!object.is_null() && std::ptr::eq(unsafe { (*object).ob_type }, exact)) as c_int
}

pub(super) fn ensure_linked() {
    std::hint::black_box(PyBytes_FromString as *const ());
    std::hint::black_box(PyBytes_FromStringAndSize as *const ());
    std::hint::black_box(_PyBytes_Resize as *const ());
    std::hint::black_box(PyBytes_AsString as *const ());
    std::hint::black_box(PyBytes_AsStringAndSize as *const ());
    std::hint::black_box(PyBytes_Size as *const ());
    std::hint::black_box(PyBytes_Join as *const ());
    std::hint::black_box(PyBytes_Concat as *const ());
    std::hint::black_box(PyBytes_ConcatAndDel as *const ());
    std::hint::black_box(PyBytes_FromObject as *const ());
    std::hint::black_box(PyBytes_AS_STRING as *const ());
    std::hint::black_box(PyBytes_Check as *const ());
    std::hint::black_box(PyBytes_CheckExact as *const ());
}
