//! `str` -- PyPy `cpyext/unicodeobject.py`.
//!
//! A mirror is a `PyUnicodeObject`: the code points in the narrowest of the
//! three fixed widths, in the block itself or in a buffer it points at, and the
//! UTF-8 form `PyUnicode_AsUTF8` hands out.  The interpreter's own storage is
//! WTF-8, unterminated and movable, so C is never given its address.
//!
//! [`PyUnicode_New`] and `tp_alloc` create a mirror with no interpreter object
//! behind it.  Its code points may be written until [`realize_pending`] builds
//! one, so the accessors below answer from the type and the block, and none of
//! them forces the object into being.

use super::object::argument;
use super::pyobject::{self, CPyObject};
use super::typeobject::{CPyTypeObject, TpFlags};
use pyre_object::PyObjectRef;
use rustpython_wtf8::{CodePoint, Wtf8, Wtf8Buf};
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicPtr, AtomicU8, Ordering};

/// One code point, as `Include/unicodeobject.h:94` declares it.
#[allow(non_camel_case_types)]
pub type Py_UCS4 = u32;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_FromString(text: *const c_char) -> *mut CPyObject {
    if text.is_null() {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let bytes = unsafe { CStr::from_ptr(text) }.to_bytes();
    from_utf8_bytes(bytes)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_FromStringAndSize(
    text: *const c_char,
    size: isize,
) -> *mut CPyObject {
    if text.is_null() || size < 0 {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let bytes = unsafe { std::slice::from_raw_parts(text as *const u8, size as usize) };
    from_utf8_bytes(bytes)
}

/// `bytes.decode("utf-8")`, strict as the codec is -- what every entry point
/// that takes a C string in that encoding owes its caller.
pub(super) fn utf8_text(bytes: &[u8]) -> Result<&str, crate::PyError> {
    std::str::from_utf8(bytes).map_err(|error| {
        let start = error.valid_up_to();
        // The five arguments a decode error carries, so the instance reads
        // back the way the `utf-8` decoder's own does rather than as a
        // message with an empty `str()`.
        let (end, reason) = match error.error_len() {
            None => (bytes.len(), "unexpected end of data"),
            Some(length) => (
                start + length,
                match matches!(bytes[start], 0x00..=0x7f | 0xc2..=0xf4) {
                    true => "invalid continuation byte",
                    false => "invalid start byte",
                },
            ),
        };
        crate::typedef::unicode_decode_error("utf-8", bytes, start, end, reason)
    })
}

fn from_utf8_bytes(bytes: &[u8]) -> *mut CPyObject {
    match utf8_text(bytes) {
        Ok(text) => pyobject::make_ref(pyre_object::w_str_new_managed(text)),
        Err(error) => {
            super::pyerrors::set_pending_error(error);
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_AsUTF8(object: *mut CPyObject) -> *const c_char {
    unsafe { PyUnicode_AsUTF8AndSize(object, std::ptr::null_mut()) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_AsUTF8AndSize(
    object: *mut CPyObject,
    size: *mut isize,
) -> *const c_char {
    let answer = |pointer: *const c_char, length: isize| {
        if !size.is_null() {
            unsafe { *size = length };
        }
        pointer
    };
    let Some(text) = canonical(object) else {
        unsafe { super::pyerrors::PyErr_BadArgument() };
        return answer(std::ptr::null(), -1);
    };
    if text.ascii {
        return answer(text.data as *const c_char, text.length as isize);
    }
    let utf8 = unsafe { utf8_slot(object) }.load(Ordering::Acquire);
    if !utf8.is_null() {
        return answer(utf8, unsafe { utf8_length(object) });
    }
    let Some(value) = argument(object) else {
        return answer(std::ptr::null(), -1);
    };
    // The interpreter buffer is WTF-8, so a lone surrogate has to be refused
    // here rather than handed to C as invalid UTF-8.
    let Some(encoded) = super::pyerrors::trap(crate::baseobjspace::str_utf8_w(value)) else {
        return answer(std::ptr::null(), -1);
    };
    let length = encoded.len() as isize;
    let copy = new_buffer(encoded.as_bytes(), 1);
    if copy.is_null() {
        unsafe { super::pyerrors::PyErr_NoMemory() };
        return answer(std::ptr::null(), -1);
    }
    answer(unsafe { set_utf8(object, copy.cast(), length) }, length)
}

/// The number of code points, which is what `len()` reports.
///
/// Answered from the block, so a string still being filled through
/// [`PyUnicode_New`] reports the length it was created with.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_GetLength(object: *mut CPyObject) -> isize {
    match canonical(object) {
        Some(text) => text.length as isize,
        None => {
            unsafe { super::pyerrors::PyErr_BadArgument() };
            -1
        }
    }
}

/// Both spellings of the type test read the block's type, so a string still
/// being filled is not built out of what C has written so far.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_Check(object: *mut CPyObject) -> c_int {
    is_str_mirror(object) as c_int
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_CheckExact(object: *mut CPyObject) -> c_int {
    (!object.is_null() && is_exact_str_type(unsafe { (*object).ob_type })) as c_int
}

// ── the canonical representation (PEP 393) ──────────────────────────────

/// `PyASCIIObject`'s `state`, a byte each as in `cpyext_unicodeobject.h`.
///
/// That header's `ready`, `wstr` and `wstr_length` are left out here and below:
/// 3.12 removed them, and `Include/cpython/unicodeobject.h` at v3.15.1 has
/// none.
#[repr(C)]
pub struct CPyUnicodeState {
    pub interned: u8,
    /// 1, 2 or 4 bytes per code point.
    pub kind: u8,
    /// The code points follow the structure in the same block.
    pub compact: u8,
    /// Every code point is below 128.
    pub ascii: u8,
    /// Not part of the representation: [`pyobject::REALIZED`] once an
    /// interpreter object holds the value.  The code points may be written only
    /// before that.
    pub realized: u8,
}

/// `PyASCIIObject` -- the whole structure of a compact ASCII string.
#[repr(C)]
pub struct CPyASCIIObject {
    pub ob_base: CPyObject,
    /// The number of code points.
    pub length: isize,
    /// -1: the hash is not kept here.
    pub hash: isize,
    pub state: CPyUnicodeState,
}

/// `PyCompactUnicodeObject` -- the whole structure of any other compact string.
#[repr(C)]
pub struct CPyCompactUnicodeObject {
    pub base: CPyASCIIObject,
    pub utf8_length: isize,
    /// The UTF-8 form, NUL-terminated, once something has asked for it.  An
    /// ASCII string has it from the start: it is the buffer `data` names.
    pub utf8: *mut c_char,
}

/// `PyUnicodeObject` -- a string whose code points are in a buffer of their
/// own.
#[repr(C)]
pub struct CPyUnicodeObject {
    pub base: CPyCompactUnicodeObject,
    pub data: *mut c_void,
}

/// What `tp_basicsize` a synthesized mirror of `w_type` carries --
/// `unicodeobject.py init_unicodeobject`'s `basestruct=PyUnicodeObject.TO` for
/// `str` and the classes derived from it, and 0 for every other type.
pub(super) fn basicsize(w_type: PyObjectRef) -> isize {
    let class = crate::typedef::gettypefor(&pyre_object::STR_TYPE);
    let derived = !w_type.is_null()
        && class.is_some_and(|class| unsafe {
            crate::baseobjspace::issubtype_w(w_type, class.as_ptr())
        });
    match derived {
        true => size_of::<CPyUnicodeObject>() as isize,
        false => 0,
    }
}

/// The size of a [`CPyUnicodeObject`] of `ob_type`.  A type an extension
/// declared smaller is given the whole structure all the same.
fn struct_size(ob_type: *mut CPyTypeObject) -> usize {
    let basicsize = match ob_type.is_null() {
        true => 0,
        false => unsafe { (*ob_type).tp_basicsize },
    };
    (basicsize.max(0) as usize).max(size_of::<CPyUnicodeObject>())
}

/// How large the mirror of `w_obj` has to be, or `None` when it is no `str` --
/// `unicodeobject.py unicode_alloc`.
///
/// An exact `str` has room for its code points at one byte each, which is the
/// form [`attach`] stores in the block.  A subclass never uses it, and has room
/// for one item of the width it declares.
pub(super) fn mirror_size(w_obj: PyObjectRef, ob_type: *mut CPyTypeObject) -> Option<usize> {
    if !unsafe { pyre_object::unicodeobject::is_str(w_obj) } {
        return None;
    }
    let size = struct_size(ob_type);
    match is_exact_str_type(ob_type) {
        true => size.checked_add(unsafe { pyre_object::w_str_len(w_obj) } + 1),
        // `BaseCpyTypedescr.allocate(typedescr, space, w_type, 1)`.
        false => size.checked_add(unsafe { (*ob_type).tp_itemsize }.max(0) as usize),
    }
}

/// Whether instances of `ob_type` are laid out as a [`CPyUnicodeObject`] --
/// `unicodeobject.py pyunicode_check`.
pub(super) fn is_str_type(ob_type: *mut CPyTypeObject) -> bool {
    !ob_type.is_null()
        && unsafe { (*ob_type).tp_flags }.contains(TpFlags::PY_TPFLAGS_UNICODE_SUBCLASS)
}

fn is_exact_str_type(ob_type: *mut CPyTypeObject) -> bool {
    std::ptr::eq(ob_type, &raw mut super::typeobject::PyUnicode_Type)
}

fn is_str_mirror(raw: *mut CPyObject) -> bool {
    !raw.is_null() && is_str_type(unsafe { (*raw).ob_type })
}

/// What a `str` mirror's fields say about its code points.  `data` holds
/// `kind * (length + 1)` bytes, the last code point being NUL.
struct Canonical {
    kind: c_int,
    length: usize,
    ascii: bool,
    data: *mut u8,
}

/// The code points of a string that has none: one NUL of any width.
static NO_POINTS: u32 = 0;

/// The code points of a `str` mirror, whether or not there is an interpreter
/// object behind it; `None` for a mirror of anything else.
fn canonical(raw: *mut CPyObject) -> Option<Canonical> {
    if !is_str_mirror(raw) {
        return None;
    }
    let object = raw as *mut CPyASCIIObject;
    let (length, kind, ascii) = unsafe {
        (
            (*object).length,
            (*object).state.kind,
            (*object).state.ascii != 0,
        )
    };
    let data = get_data(raw);
    // `tp_alloc` hands out a block with no buffer; it is empty until the
    // caller gives it one.
    let (length, data) = match data.is_null() {
        true => (0, (&raw const NO_POINTS) as *mut u8),
        false => (length.max(0) as usize, data),
    };
    Some(Canonical {
        kind: kind as c_int,
        length,
        ascii,
        data,
    })
}

/// `unicodeobject.py get_data`.
fn get_data(raw: *mut CPyObject) -> *mut u8 {
    unsafe {
        let state = &raw const (*(raw as *mut CPyASCIIObject)).state;
        match ((*state).compact != 0, (*state).ascii != 0) {
            (true, true) => raw.byte_add(size_of::<CPyASCIIObject>()) as *mut u8,
            (true, false) => raw.byte_add(size_of::<CPyCompactUnicodeObject>()) as *mut u8,
            (false, _) => (*(raw as *mut CPyUnicodeObject)).data as *mut u8,
        }
    }
}

/// A copy of `bytes` followed by `terminator` NUL bytes, from the allocator an
/// extension fills these fields from.  NULL, with nothing recorded, when there
/// is no memory.
fn new_buffer(bytes: &[u8], terminator: usize) -> *mut u8 {
    let copy = super::pymem::PyMem_Malloc(bytes.len() + terminator) as *mut u8;
    if !copy.is_null() {
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), copy, bytes.len());
            std::ptr::write_bytes(copy.add(bytes.len()), 0, terminator);
        }
    }
    copy
}

/// # Safety
/// `raw` must be a `str` mirror that is not compact ASCII, whose block ends
/// before this field.
unsafe fn utf8_slot<'a>(raw: *mut CPyObject) -> &'a AtomicPtr<c_char> {
    unsafe { AtomicPtr::from_ptr(&raw mut (*(raw as *mut CPyCompactUnicodeObject)).utf8) }
}

/// # Safety
/// As [`utf8_slot`], which must have answered with a form.
unsafe fn utf8_length(raw: *mut CPyObject) -> isize {
    unsafe {
        std::sync::atomic::AtomicIsize::from_ptr(
            &raw mut (*(raw as *mut CPyCompactUnicodeObject)).utf8_length,
        )
    }
    .load(Ordering::Relaxed)
}

/// Give a mirror its UTF-8 form and answer the one it has from now on.
///
/// Two threads can arrive with a copy each, and an address handed out has to
/// stay good, so the first one in stands and the other is released.  Both hold
/// the same text, so the length either writes is the length.
///
/// # Safety
/// As [`utf8_slot`]; `copy` must be a buffer from [`new_buffer`].
unsafe fn set_utf8(raw: *mut CPyObject, copy: *mut c_char, length: isize) -> *const c_char {
    unsafe {
        std::sync::atomic::AtomicIsize::from_ptr(
            &raw mut (*(raw as *mut CPyCompactUnicodeObject)).utf8_length,
        )
    }
    .store(length, Ordering::Relaxed);
    match unsafe { utf8_slot(raw) }.compare_exchange(
        std::ptr::null_mut(),
        copy,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => copy,
        Err(standing) => {
            unsafe { super::pymem::PyMem_Free(copy.cast()) };
            standing
        }
    }
}

/// `unicodeobject.py unicode_dealloc` -- the `tp_dealloc` of `str`, which the
/// types derived from it inherit or end their own in.
///
/// The buffers go here and not around the call of whatever `tp_dealloc` the
/// type has: one written in C may have released what it put in these fields and
/// end in `tp_free`.
pub(super) unsafe extern "C" fn unicode_dealloc(object: *mut CPyObject) {
    if is_str_mirror(object) {
        unsafe {
            let state = &raw const (*(object as *mut CPyASCIIObject)).state;
            let compact = (*state).compact != 0;
            // The block of a compact ASCII string ends before the fields below.
            if !(compact && (*state).ascii != 0) {
                let data = get_data(object) as *mut c_void;
                let utf8 = utf8_slot(object).load(Ordering::Acquire) as *mut c_void;
                // `has_utf8_memory`: the two name one buffer when it is ASCII.
                if !std::ptr::eq(utf8, data) {
                    super::pymem::PyMem_Free(utf8);
                }
                if !compact {
                    super::pymem::PyMem_Free(data);
                }
            }
        }
    }
    unsafe { super::typeobject::object_dealloc(object) };
}

/// The widest code point `kind` can hold, and the kind a code point needs.
fn kind_for(maxchar: u32) -> c_int {
    match maxchar {
        0..=0xff => 1,
        0x100..=0xffff => 2,
        _ => 4,
    }
}

fn write_unit(data: &mut [u8], kind: c_int, index: usize, value: u32) {
    let at = index * unit_size(kind);
    match kind {
        1 => data[at] = value as u8,
        2 => data[at..at + 2].copy_from_slice(&(value as u16).to_ne_bytes()),
        _ => data[at..at + 4].copy_from_slice(&value.to_ne_bytes()),
    }
}

fn read_unit(data: &[u8], kind: c_int, index: usize) -> u32 {
    let at = index * unit_size(kind);
    match kind {
        1 => data[at] as u32,
        2 => u16::from_ne_bytes([data[at], data[at + 1]]) as u32,
        _ => u32::from_ne_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]),
    }
}

/// Fill the mirror of a `str` -- `unicodeobject.py unicode_attach` and
/// `_readify`.
///
/// Runs before the mirror is linked: from then on another thread can find it,
/// and has to find it whole.  Nothing here collects, so the text is read in
/// place.
pub(super) fn attach(raw: *mut CPyObject, w_obj: PyObjectRef) {
    if !unsafe { pyre_object::unicodeobject::is_str(w_obj) } {
        return;
    }
    let value: &Wtf8 = unsafe { pyre_object::w_str_get_wtf8(w_obj) };
    let length = unsafe { pyre_object::w_str_len(w_obj) };
    let ascii = unsafe { pyre_object::unicodeobject::w_str_is_ascii(w_obj) };
    let maxchar = match ascii {
        true => 0,
        false => value
            .code_points()
            .map(|point| point.to_u32())
            .max()
            .unwrap_or(0),
    };
    let kind = kind_for(maxchar);
    let bytes = kind as usize * (length + 1);
    // `use_compact`: the block of an exact `str` has room for the one-byte
    // form, and [`mirror_size`] did not know a wider one was needed.
    let compact = kind == 1 && is_exact_str_type(unsafe { (*raw).ob_type });
    let object = raw as *mut CPyUnicodeObject;
    unsafe {
        let base = &raw mut (*object).base.base;
        (*base).length = length as isize;
        (*base).hash = -1;
        (*base).state.kind = kind as u8;
        (*base).state.compact = compact as u8;
        (*base).state.ascii = ascii as u8;
        (*base).state.realized = pyobject::REALIZED;
        if !compact {
            let buffer = super::pymem::PyMem_Malloc(bytes);
            if buffer.is_null() {
                std::alloc::handle_alloc_error(
                    std::alloc::Layout::from_size_align(bytes, 1).expect("a string's own size"),
                );
            }
            (*object).data = buffer;
            if ascii {
                (*object).base.utf8 = buffer.cast();
                (*object).base.utf8_length = length as isize;
            }
        }
    }
    let data = unsafe { std::slice::from_raw_parts_mut(get_data(raw), bytes) };
    match ascii {
        true => data[..length].copy_from_slice(value.as_bytes()),
        false => {
            for (index, point) in value.code_points().enumerate() {
                write_unit(data, kind, index, point.to_u32());
            }
        }
    }
    write_unit(data, kind, length, 0);
}

/// The flag [`realize_pending`] claims a `str` block by.
fn realized(raw: *mut CPyObject) -> &'static AtomicU8 {
    unsafe { AtomicU8::from_ptr(&raw mut (*(raw as *mut CPyASCIIObject)).state.realized) }
}

/// `_PyObject_Init` for a `str` block: one reference and no interpreter object.
/// What the representation holds is the caller's, written already or not.
///
/// # Safety
/// `raw` must be an unlinked block of at least `size_of::<CPyUnicodeObject>()`
/// bytes.
pub(super) unsafe fn init_unlinked(raw: *mut CPyObject) {
    unsafe {
        (*raw).ob_refcnt = 1;
        (*raw).ob_pyre_link = 0;
        (*(raw as *mut CPyASCIIObject)).state.realized = pyobject::UNREALIZED;
    }
}

/// The representation of a string with no code points and no buffer.
///
/// # Safety
/// As for [`init_unlinked`].
unsafe fn init_empty(raw: *mut CPyObject) {
    let object = raw as *mut CPyUnicodeObject;
    unsafe {
        let base = &raw mut (*object).base.base;
        (*base).length = 0;
        (*base).hash = -1;
        (*base).state = CPyUnicodeState {
            interned: 0,
            kind: 1,
            compact: 0,
            ascii: 1,
            realized: pyobject::UNREALIZED,
        };
        (*object).base.utf8_length = 0;
        (*object).base.utf8 = std::ptr::null_mut();
        (*object).data = std::ptr::null_mut();
    }
}

/// `typedescr.allocate` for `str` and the types derived from it, `points`
/// bytes of code points included: a zeroed block with one reference and no
/// interpreter object.  NULL, with nothing recorded, when there is no memory.
pub(super) fn allocate(ob_type: *mut CPyTypeObject, points: usize) -> *mut CPyObject {
    let Some(size) = struct_size(ob_type).checked_add(points) else {
        return std::ptr::null_mut();
    };
    let raw = pyobject::allocate_raw(size, true) as *mut CPyObject;
    if raw.is_null() {
        return raw;
    }
    pyobject::own_heap_type(ob_type);
    unsafe {
        (*raw).ob_type = ob_type;
        init_empty(raw);
        init_unlinked(raw);
    }
    raw
}

/// `PyUnicode_New(size, maxchar)` — an uninitialized string of `size` code
/// points wide enough for `maxchar`, for the caller to fill through
/// [`PyUnicode_DATA`].
///
/// There is no interpreter object yet: what its contents will be is not decided
/// until C stops writing.  The mirror is handed out unlinked, and
/// [`realize_pending`] builds the `str` at the one point where the result
/// crosses back into the interpreter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_New(size: isize, maxchar: Py_UCS4) -> *mut CPyObject {
    if size == 0 {
        return from_utf8_bytes(b"");
    }
    let refused = match (maxchar > 0x10ffff, size < 0) {
        (true, _) => Some("invalid maximum character passed to PyUnicode_New"),
        (_, true) => Some("Negative size passed to PyUnicode_New"),
        _ => None,
    };
    if let Some(message) = refused {
        super::pyerrors::set_pending_error(crate::PyError::new(
            crate::PyErrorKind::SystemError,
            message,
        ));
        return std::ptr::null_mut();
    }
    let kind = kind_for(maxchar);
    let w_str_type = crate::typedef::gettypeobject(&pyre_object::STR_TYPE);
    let raw = match (size as usize + 1).checked_mul(kind as usize) {
        Some(bytes) if !w_str_type.is_null() => allocate(
            pyobject::borrow_mirror(w_str_type) as *mut CPyTypeObject,
            bytes,
        ),
        _ => std::ptr::null_mut(),
    };
    if raw.is_null() {
        return unsafe { super::pyerrors::PyErr_NoMemory() };
    }
    unsafe {
        let object = raw as *mut CPyASCIIObject;
        (*object).length = size;
        (*object).state.kind = kind as u8;
        // `unicodeobject.py PyUnicode_New` makes the two wider kinds
        // non-compact and points `data` past the structure;
        // `Objects/unicodeobject.c PyUnicode_New` makes every kind compact, and
        // `PyUnicode_IS_COMPACT` is what tells the two apart.
        (*object).state.compact = 1;
        (*object).state.ascii = (maxchar < 0x80) as u8;
    }
    raw
}

/// Give a block [`allocate`] handed out the `str` its contents now describe, of
/// the type the block names, and link the two — `unicodeobject.py
/// unicode_realize`.
///
/// Reached from [`super::pyobject::realize`], so the string is built the first
/// time the mirror is read as a value.  What C wrote up to that point is what
/// the string holds; the buffer must not be modified after this.
///
/// A unit that is no code point leaves the block without a `str` and the error
/// recorded.
pub(super) fn realize_pending(raw: *mut CPyObject) {
    let Some(text) = canonical(raw) else {
        return;
    };
    let state = realized(raw);
    let claimed = pyobject::claim_realize(|| {
        state
            .compare_exchange(
                pyobject::UNREALIZED,
                pyobject::REALIZING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .unwrap_or_else(|found| found)
    });
    if !claimed {
        return;
    }
    // `tp_alloc` hands out a block with no buffer.  One nobody gave a buffer to
    // is empty, and a value has an address to read its terminator from.
    if get_data(raw).is_null() {
        let empty = new_buffer(&[], unit_size(text.kind));
        if empty.is_null() {
            state.store(pyobject::UNREALIZED, Ordering::Release);
            unsafe { super::pyerrors::PyErr_NoMemory() };
            return;
        }
        let object = raw as *mut CPyUnicodeObject;
        unsafe {
            (*object).base.base.length = 0;
            (*object).data = empty as *mut c_void;
            if text.ascii {
                (*object).base.utf8 = empty as *mut c_char;
                (*object).base.utf8_length = 0;
            }
        }
    }
    let data =
        unsafe { std::slice::from_raw_parts(text.data, unit_size(text.kind) * (text.length + 1)) };
    let mut value = Wtf8Buf::with_capacity(text.length);
    for index in 0..text.length {
        let unit = read_unit(data, text.kind, index);
        let Some(point) = CodePoint::from_u32(unit) else {
            // Only a 4-byte unit can be out of range.  `PyUnicode_New` shares
            // such a buffer with the `wchar_t` one where the two are the same
            // width, and `unicode_realize` reads that through
            // `wcharpsize2utf8`; any other buffer goes through
            // `str_decode_utf_32_helper`.
            let shared = size_of::<wchar_t>() == 4
                && unsafe { (*(raw as *mut CPyASCIIObject)).state.compact != 0 };
            let error = match shared {
                true => out_of_range_error(unit),
                false => {
                    let contents = &data[..unit_size(text.kind) * text.length];
                    crate::typedef::unicode_decode_error(
                        "utf32",
                        contents,
                        unit_size(text.kind) * index,
                        contents.len(),
                        "codepoint not in range(0x110000)",
                    )
                }
            };
            // The block is as it was.
            state.store(pyobject::UNREALIZED, Ordering::Release);
            super::pyerrors::set_pending_error(error);
            return;
        };
        value.push(point);
    }
    let w_type = super::typeobject::interpreter_type(unsafe { (*raw).ob_type });
    let w_obj = match w_type.is_null() || is_exact_str_type(unsafe { (*raw).ob_type }) {
        true => pyre_object::w_str_from_wtf8_managed(value),
        false => pyre_object::unicodeobject::w_str_subclass_from_wtf8(value, w_type),
    };
    if w_obj.is_null() {
        // No memory for the object: the block is as it was.
        state.store(pyobject::UNREALIZED, Ordering::Release);
        unsafe { super::pyerrors::PyErr_NoMemory() };
        return;
    }
    let refcnt = unsafe { (*raw).ob_refcnt };
    pyobject::link_allocated(w_obj, raw, pyobject::REFCNT_FROM_PYPY + refcnt);
    state.store(pyobject::REALIZED, Ordering::Release);
    // `tp_alloc` tracks a block it hands out linked; this one is linked now.
    super::gc::track(raw);
}

/// The bytes one unit of `kind` takes, as [`read_unit`] and [`write_unit`]
/// step.
fn unit_size(kind: c_int) -> usize {
    match kind {
        1 | 2 => kind as usize,
        _ => 4,
    }
}

/// `PyUnicode_KIND` — 1, 2 or 4 bytes per code point.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_KIND(object: *mut CPyObject) -> c_int {
    match canonical(object) {
        Some(text) => text.kind,
        None => {
            unsafe { super::pyerrors::PyErr_BadInternalCall() };
            0
        }
    }
}

/// `PyUnicode_DATA` — the code points, `PyUnicode_KIND` bytes each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_DATA(object: *mut CPyObject) -> *mut c_void {
    match canonical(object) {
        Some(text) => text.data as *mut c_void,
        None => {
            unsafe { super::pyerrors::PyErr_BadInternalCall() };
            std::ptr::null_mut()
        }
    }
}

/// `PyUnicode_IS_ASCII` — whether every code point is below 128, which is what
/// decides the narrower of the two one-byte forms.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_IS_ASCII(object: *mut CPyObject) -> c_uint {
    match canonical(object) {
        Some(text) => text.ascii as c_uint,
        None => 0,
    }
}

/// The widest code point a representation of this width can hold, which is
/// what a write to it is measured against.
fn max_char_value(kind: c_int, ascii: bool) -> c_uint {
    match (kind, ascii) {
        (_, true) => 0x7f,
        (1, _) => 0xff,
        (2, _) => 0xffff,
        _ => 0x10ffff,
    }
}

/// `PyUnicode_MAX_CHAR_VALUE` — the widest code point the representation can
/// hold, not the widest it does hold.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_MAX_CHAR_VALUE(object: *mut CPyObject) -> c_uint {
    match canonical(object) {
        Some(text) => max_char_value(text.kind, text.ascii),
        None => 0,
    }
}

/// `PyUnicode_ReadChar(object, index)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_ReadChar(object: *mut CPyObject, index: isize) -> Py_UCS4 {
    let Some(text) = canonical(object) else {
        unsafe { super::pyerrors::PyErr_BadArgument() };
        return Py_UCS4::MAX;
    };
    if index < 0 || index as usize >= text.length {
        super::pyerrors::set_pending_error(crate::PyError::new(
            crate::PyErrorKind::IndexError,
            "string index out of range",
        ));
        return Py_UCS4::MAX;
    }
    let data =
        unsafe { std::slice::from_raw_parts(text.data, unit_size(text.kind) * (text.length + 1)) };
    read_unit(data, text.kind, index as usize)
}

/// `PyUnicode_WriteChar(object, index, value)` — only meaningful while the
/// string is still being filled, which is the state `PyUnicode_New` leaves it
/// in.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_WriteChar(
    object: *mut CPyObject,
    index: isize,
    value: Py_UCS4,
) -> c_int {
    let text = match canonical(object) {
        Some(text) if is_exact_str_type(unsafe { (*object).ob_type }) => text,
        _ => {
            unsafe { super::pyerrors::PyErr_BadArgument() };
            return -1;
        }
    };
    if index < 0 || index as usize >= text.length {
        super::pyerrors::set_pending_error(crate::PyError::new(
            crate::PyErrorKind::IndexError,
            "string index out of range",
        ));
        return -1;
    }
    // An interpreter object has its own copy, which a write here would not
    // reach; and a second reference is somebody else's string.
    if realized(object).load(Ordering::Acquire) != pyobject::UNREALIZED
        || unsafe { (*object).ob_refcnt } != 1
    {
        super::pyerrors::set_pending_error(crate::PyError::new(
            crate::PyErrorKind::SystemError,
            "Cannot modify a string currently used",
        ));
        return -1;
    }
    // The width was fixed when the string was made, so a code point wider than
    // it holds has nowhere to go and the write is refused rather than cut down.
    if value > max_char_value(text.kind, text.ascii) {
        super::pyerrors::set_pending_error(crate::PyError::value_error(
            "character out of range".to_owned(),
        ));
        return -1;
    }
    let data = unsafe {
        std::slice::from_raw_parts_mut(text.data, unit_size(text.kind) * (text.length + 1))
    };
    write_unit(data, text.kind, index as usize, value);
    0
}

// ── the operations an extension reaches str through ─────────────────────

/// A `str` argument, or `None` with `message` recorded as a `TypeError`.
/// Accepts a subclass, which is what `PyUnicode_Check` answers for.
fn str_argument(
    object: *mut CPyObject,
    message: impl FnOnce(&str) -> String,
) -> Option<PyObjectRef> {
    let value = argument(object)?;
    if !unsafe { crate::baseobjspace::isinstance_str_w(value) } {
        let name = crate::type_methods::arg_type_name(value);
        super::pyerrors::set_pending_error(crate::PyError::type_error(message(&name)));
        return None;
    }
    Some(value)
}

/// `unicodeobject.c:1040 ensure_unicode` — the message an operand that is not
/// a `str` is refused with where the entry point has none of its own.
fn must_be_str(name: &str) -> String {
    format!("must be str, not {name}")
}

/// `unicodeobject.py PyUnicode_Format(format, args)` — `format % args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_Format(
    format: *mut CPyObject,
    args: *mut CPyObject,
) -> *mut CPyObject {
    if format.is_null() || args.is_null() {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    // Both operands are realized before either is read: realizing one
    // allocates, and the interpreter object the other names would move.
    super::object::realize_all([format, args]);
    let Some(format) = str_argument(format, must_be_str) else {
        return std::ptr::null_mut();
    };
    let Some([args]) = super::object::arguments([args]) else {
        return std::ptr::null_mut();
    };
    super::object::result(crate::mod_(format, args))
}

/// `unicodeobject.py PyUnicode_FromOrdinal` — `chr(ordinal)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_FromOrdinal(ordinal: c_int) -> *mut CPyObject {
    if !(0..=0x10ffff).contains(&(ordinal as i64)) {
        super::pyerrors::set_pending_error(crate::PyError::value_error(
            "chr() arg not in range(0x110000)".to_string(),
        ));
        return std::ptr::null_mut();
    }
    pyobject::make_ref(pyre_object::w_str_from_codepoint(ordinal as u32))
}

/// The handler a codec entry point was given, `None` for a NULL one.
fn given_errors(errors: *const c_char) -> Option<String> {
    if errors.is_null() {
        None
    } else {
        Some(
            unsafe { CStr::from_ptr(errors) }
                .to_string_lossy()
                .into_owned(),
        )
    }
}

/// The handler a codec entry point was given, `strict` for a NULL one.
fn error_handler(errors: *const c_char) -> String {
    given_errors(errors).unwrap_or_else(|| "strict".to_owned())
}

/// The body every `PyUnicode_Decode*` shares.
///
/// The codec set and the error handlers are the interpreter's own: this is the
/// body `bytes.decode` runs, reached without going through the method, so that
/// nothing an extension decodes depends on an attribute lookup.
fn decode_through(
    string: *const c_char,
    length: isize,
    encoding: &str,
    errors: *const c_char,
) -> *mut CPyObject {
    if length == 0 {
        // Nothing to read, so the caller need not have named a buffer at all.
        return pyobject::make_ref(pyre_object::w_str_new(""));
    }
    if string.is_null() || length < 0 {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let bytes = unsafe { std::slice::from_raw_parts(string as *const u8, length as usize) };
    let errors = given_errors(errors);
    super::object::result(
        crate::typedef::decode_bytes_to_wtf8(bytes, encoding, errors.as_deref())
            .map(pyre_object::w_str_from_wtf8_managed),
    )
}

/// The body every `PyUnicode_As*String` shares, refusing anything that is not a
/// `str` the way `PyErr_BadArgument` does.
///
/// This is the body `str.encode` runs, reached without going through the
/// method: a subclass that defines `encode` gets the codec its string names
/// here, not the one its own method would have chosen.
fn encode_through(object: *mut CPyObject, encoding: &str, errors: *const c_char) -> *mut CPyObject {
    let Some(value) = argument(object) else {
        return std::ptr::null_mut();
    };
    if !unsafe { pyre_object::unicodeobject::is_str(value) } {
        unsafe { super::pyerrors::PyErr_BadArgument() };
        return std::ptr::null_mut();
    }
    let errors = given_errors(errors);
    super::object::result(crate::type_methods::encode_object_with_errors(
        value,
        encoding,
        errors.as_deref(),
    ))
}

/// The encoding an entry point was given, `utf-8` for a NULL one.
fn encoding_name(encoding: *const c_char) -> String {
    if encoding.is_null() {
        return "utf-8".to_owned();
    }
    unsafe { CStr::from_ptr(encoding) }
        .to_string_lossy()
        .into_owned()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_DecodeUTF8(
    string: *const c_char,
    length: isize,
    errors: *const c_char,
) -> *mut CPyObject {
    decode_through(string, length, "utf-8", errors)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_DecodeASCII(
    string: *const c_char,
    length: isize,
    errors: *const c_char,
) -> *mut CPyObject {
    decode_through(string, length, "ascii", errors)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_DecodeLatin1(
    string: *const c_char,
    length: isize,
    errors: *const c_char,
) -> *mut CPyObject {
    decode_through(string, length, "latin-1", errors)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_Decode(
    string: *const c_char,
    length: isize,
    encoding: *const c_char,
    errors: *const c_char,
) -> *mut CPyObject {
    decode_through(string, length, &encoding_name(encoding), errors)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_AsUTF8String(object: *mut CPyObject) -> *mut CPyObject {
    encode_through(object, "utf-8", c"strict".as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_AsASCIIString(object: *mut CPyObject) -> *mut CPyObject {
    encode_through(object, "ascii", c"strict".as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_AsLatin1String(object: *mut CPyObject) -> *mut CPyObject {
    encode_through(object, "latin-1", c"strict".as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_AsEncodedString(
    object: *mut CPyObject,
    encoding: *const c_char,
    errors: *const c_char,
) -> *mut CPyObject {
    encode_through(object, &encoding_name(encoding), errors)
}

// ── the `wchar_t` forms ─────────────────────────────────────────────────

/// `wchar_t`, whose width is the host's: four bytes holding one code point
/// where the C library says so, two holding one UTF-16 unit on Windows.
#[allow(non_camel_case_types)]
#[cfg(windows)]
pub type wchar_t = u16;

#[allow(non_camel_case_types)]
#[cfg(not(windows))]
pub type wchar_t = i32;

/// The string as the host's wide units.
///
/// The two arms are the two things a `wchar_t` holds. Where it is four bytes
/// the interpreter's own code points go across one for one, an unpaired
/// surrogate included; where it is two the string has to be spelled as UTF-16
/// first, which is what makes the count differ from `len()` for anything
/// outside the basic plane.
fn wide_units(value: PyObjectRef) -> Vec<wchar_t> {
    let wtf8 = unsafe { pyre_object::w_str_get_wtf8(value) };
    #[cfg(windows)]
    {
        wtf8.encode_wide().collect()
    }
    #[cfg(not(windows))]
    {
        wtf8.code_points()
            .map(|cp| cp.to_u32() as wchar_t)
            .collect()
    }
}

/// `unicodehelper.py wrap_unicode_out_of_range_error`.
fn out_of_range_error(code: u32) -> crate::PyError {
    crate::PyError::value_error(format!(
        "character U+{code:x} is not in range [U+0000; U+10ffff]"
    ))
}

/// [`wide_units`]' inverse.
fn wide_text(units: &[wchar_t]) -> Result<rustpython_wtf8::Wtf8Buf, crate::PyError> {
    #[cfg(windows)]
    {
        Ok(rustpython_wtf8::Wtf8Buf::from_wide(units))
    }
    #[cfg(not(windows))]
    {
        let mut text = rustpython_wtf8::Wtf8Buf::new();
        for &unit in units {
            let unit = unit as u32;
            text.push(CodePoint::from_u32(unit).ok_or_else(|| out_of_range_error(unit))?);
        }
        Ok(text)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_FromWideChar(
    wide: *const wchar_t,
    size: isize,
) -> *mut CPyObject {
    if size == 0 {
        // Nothing to read, so the caller need not have named a buffer at all.
        return pyobject::make_ref(pyre_object::w_str_new(""));
    }
    if wide.is_null() {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let size = match size < 0 {
        true => {
            let mut length = 0isize;
            while unsafe { *wide.offset(length) } != 0 {
                length += 1;
            }
            length
        }
        false => size,
    };
    let units = unsafe { std::slice::from_raw_parts(wide, size as usize) };
    let Some(text) = super::pyerrors::trap(wide_text(units)) else {
        return std::ptr::null_mut();
    };
    pyobject::make_ref(pyre_object::w_str_from_wtf8_managed(text))
}

/// The count [`PyUnicode_AsWideChar`] and [`PyUnicode_AsWideCharString`] both
/// answer with, or `None` with the failure already recorded.
fn wide_argument(object: *mut CPyObject) -> Option<PyObjectRef> {
    let value = argument(object)?;
    if !unsafe { pyre_object::unicodeobject::is_str(value) } {
        unsafe { super::pyerrors::PyErr_BadArgument() };
        return None;
    }
    Some(value)
}

/// `Py_FileSystemDefaultEncoding` — the name `PyArg_ParseTuple`'s `"es"` and
/// `"et"` codes take when an extension passes it, and what
/// `PyUnicode_DecodeFSDefault` decodes with.
///
/// `unicodeobject.py` phrases the same answer as `space.fsdecode`; the string
/// is here because C names it by address, and it is `static mut` because
/// upstream lets an embedder replace it.
static FILE_SYSTEM_ENCODING: [u8; 6] = *b"utf-8\0";

#[unsafe(no_mangle)]
pub static mut Py_FileSystemDefaultEncoding: *const c_char =
    FILE_SYSTEM_ENCODING.as_ptr() as *const c_char;

/// The code points of `value`, one `Py_UCS4` each.
///
/// `unicodeobject.py PyUnicode_AsUCS4` walks the interpreter's own UTF-8 with
/// a code point iterator, so an unpaired surrogate goes across as itself
/// rather than as a pair.
fn code_points(value: PyObjectRef) -> Vec<u32> {
    unsafe { pyre_object::w_str_get_wtf8(value) }
        .code_points()
        .map(|point| point.to_u32())
        .collect()
}

/// `unicodeobject.py PyUnicode_AsUCS4` — the code points into a caller's
/// buffer, answering with it, or NULL when the buffer is too short.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_AsUCS4(
    object: *mut CPyObject,
    buffer: *mut u32,
    buflen: isize,
    copy_null: c_int,
) -> *mut u32 {
    let Some(value) = wide_argument(object) else {
        return std::ptr::null_mut();
    };
    if buffer.is_null() {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let points = code_points(value);
    let needed = points.len() + (copy_null != 0) as usize;
    if buflen < needed as isize {
        super::pyerrors::set_pending_error(crate::PyError::new(
            crate::PyErrorKind::SystemError,
            "PyUnicode_AsUCS4: buflen too short".to_string(),
        ));
        return std::ptr::null_mut();
    }
    for (index, &point) in points.iter().enumerate() {
        unsafe { *buffer.add(index) = point };
    }
    if copy_null != 0 {
        unsafe { *buffer.add(points.len()) = 0 };
    }
    buffer
}

/// `unicodeobject.py PyUnicode_AsUCS4Copy` — the same, into a block the
/// caller frees with `PyMem_Free`, always NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_AsUCS4Copy(object: *mut CPyObject) -> *mut u32 {
    let Some(value) = wide_argument(object) else {
        return std::ptr::null_mut();
    };
    let points = code_points(value);
    let block =
        unsafe { super::pymem::PyMem_Malloc(size_of::<u32>() * (points.len() + 1)) } as *mut u32;
    if block.is_null() {
        unsafe { super::pyerrors::PyErr_NoMemory() };
        return std::ptr::null_mut();
    }
    for (index, &point) in points.iter().chain(&[0]).enumerate() {
        unsafe { *block.add(index) = point };
    }
    block
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_AsWideChar(
    object: *mut CPyObject,
    wide: *mut wchar_t,
    size: isize,
) -> isize {
    let Some(value) = wide_argument(object) else {
        return -1;
    };
    let units = wide_units(value);
    // With nowhere to write, the answer is what a buffer would have to hold,
    // the trailing NUL included.
    if wide.is_null() {
        return units.len() as isize + 1;
    }
    // A buffer with room to spare takes the NUL as well, and answers the
    // length without it; one without room is filled and answers what it took.
    let (copied, answer) = match size > units.len() as isize {
        true => (units.len() + 1, units.len() as isize),
        false => (size.max(0) as usize, size),
    };
    for (index, &unit) in units.iter().chain(&[0]).take(copied).enumerate() {
        unsafe { *wide.add(index) = unit };
    }
    answer
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_AsWideCharString(
    object: *mut CPyObject,
    size: *mut isize,
) -> *mut wchar_t {
    let Some(value) = wide_argument(object) else {
        return std::ptr::null_mut();
    };
    let units = wide_units(value);
    // Freed by the caller with `PyMem_Free`, so it has to come from the
    // allocator that answers to it.
    let bytes = std::mem::size_of::<wchar_t>() * (units.len() + 1);
    let block = unsafe { super::pymem::PyMem_Malloc(bytes) } as *mut wchar_t;
    if block.is_null() {
        unsafe { super::pyerrors::PyErr_NoMemory() };
        return std::ptr::null_mut();
    }
    for (index, &unit) in units.iter().chain(&[0]).enumerate() {
        unsafe { *block.add(index) = unit };
    }
    if !size.is_null() {
        unsafe { *size = units.len() as isize };
        return block;
    }
    // Without a length beside it the block is read to its first NUL, so one
    // inside the string would hand out a shorter string than there is.
    if units.contains(&0) {
        unsafe { super::pymem::PyMem_Free(block as *mut c_void) };
        super::pyerrors::set_pending_error(crate::PyError::value_error(
            "embedded null character".to_owned(),
        ));
        return std::ptr::null_mut();
    }
    block
}

// ── the filesystem encoding ─────────────────────────────────────────────

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_DecodeFSDefault(string: *const c_char) -> *mut CPyObject {
    if string.is_null() {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let bytes = unsafe { CStr::from_ptr(string) }.to_bytes();
    pyobject::make_ref(crate::gateway::fsdecode_filename_bytes(bytes))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_DecodeFSDefaultAndSize(
    string: *const c_char,
    size: isize,
) -> *mut CPyObject {
    if string.is_null() || size < 0 {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let bytes = unsafe { std::slice::from_raw_parts(string as *const u8, size as usize) };
    pyobject::make_ref(crate::gateway::fsdecode_filename_bytes(bytes))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_EncodeFSDefault(object: *mut CPyObject) -> *mut CPyObject {
    let Some(value) = wide_argument(object) else {
        return std::ptr::null_mut();
    };
    let Some(bytes) = super::pyerrors::trap(crate::gateway::fsencode(value)) else {
        return std::ptr::null_mut();
    };
    pyobject::make_ref(pyre_object::bytesobject::w_bytes_from_bytes(&bytes))
}

/// The name every failure the locale codec reports is spelled with.
const LOCALE_CODEC: &str = "locale";

/// The locale codec's two handlers, `true` for surrogateescape.
///
/// The conversion refuses anything else before it runs rather than reaching
/// the codec registry, so the check is here rather than in a codec lookup.
fn locale_handler(errors: *const c_char) -> Option<bool> {
    match error_handler(errors).as_str() {
        "strict" => Some(false),
        "surrogateescape" => Some(true),
        _ => {
            super::pyerrors::set_pending_error(crate::PyError::value_error(
                "unsupported error handler".to_owned(),
            ));
            None
        }
    }
}

/// `PyUnicode_DecodeLocaleAndSize` — the bytes as the current locale spells
/// them, which is UTF-8 on the platforms this builds for.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_DecodeLocaleAndSize(
    string: *const c_char,
    length: isize,
    errors: *const c_char,
) -> *mut CPyObject {
    if string.is_null() || length < 0 {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let count = length as usize;
    let bytes = unsafe { std::slice::from_raw_parts(string as *const u8, count) };
    // The block is read as a NUL-terminated string, so the terminator has to
    // sit exactly where the length says and nowhere before it.
    if unsafe { *string.add(count) } != 0 || bytes.contains(&0) {
        super::pyerrors::set_pending_error(crate::PyError::value_error(
            "embedded null byte".to_owned(),
        ));
        return std::ptr::null_mut();
    }
    let Some(escaping) = locale_handler(errors) else {
        return std::ptr::null_mut();
    };
    let error = match std::str::from_utf8(bytes) {
        Ok(text) => return pyobject::make_ref(pyre_object::w_str_new_managed(text)),
        Err(error) => error,
    };
    if escaping {
        return pyobject::make_ref(crate::gateway::fsdecode_filename_bytes(bytes));
    }
    // The position is counted in the units the conversion answers with, which
    // are code points rather than bytes.
    let position = unsafe { std::str::from_utf8_unchecked(&bytes[..error.valid_up_to()]) }
        .chars()
        .count();
    super::pyerrors::set_pending_error(crate::typedef::unicode_decode_error(
        LOCALE_CODEC,
        bytes,
        position,
        position + 1,
        "decoding error",
    ));
    std::ptr::null_mut()
}

/// The NUL-terminated spelling of the same decode.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_DecodeLocale(
    string: *const c_char,
    errors: *const c_char,
) -> *mut CPyObject {
    if string.is_null() {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let length = unsafe { CStr::from_ptr(string) }.to_bytes().len() as isize;
    unsafe { PyUnicode_DecodeLocaleAndSize(string, length, errors) }
}

/// `PyUnicode_EncodeLocale` — the string as the current locale spells it.
///
/// A surrogate in the escape range is the byte it stands for, and every other
/// one has no spelling at all, escaping or not.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_EncodeLocale(
    object: *mut CPyObject,
    errors: *const c_char,
) -> *mut CPyObject {
    let Some(value) = wide_argument(object) else {
        return std::ptr::null_mut();
    };
    let points: Vec<u32> = unsafe { pyre_object::w_str_get_wtf8(value) }
        .code_points()
        .map(|point| point.to_u32())
        .collect();
    // The block the conversion hands back is read to its first NUL, so a
    // string holding one has nowhere to be put.
    if points.contains(&0) {
        super::pyerrors::set_pending_error(crate::PyError::value_error(
            "embedded null character".to_owned(),
        ));
        return std::ptr::null_mut();
    }
    let Some(escaping) = locale_handler(errors) else {
        return std::ptr::null_mut();
    };
    let mut bytes: Vec<u8> = Vec::with_capacity(points.len());
    for (position, point) in points.into_iter().enumerate() {
        if let Some(character) = char::from_u32(point) {
            let mut buffer = [0u8; 4];
            bytes.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
            continue;
        }
        if escaping && (0xdc80..=0xdcff).contains(&point) {
            bytes.push((point - 0xdc00) as u8);
            continue;
        }
        super::pyerrors::set_pending_error(crate::typedef::unicode_encode_error(
            LOCALE_CODEC,
            value,
            position as i64,
            (position + 1) as i64,
            "encoding error",
        ));
        return std::ptr::null_mut();
    }
    pyobject::make_ref(pyre_object::bytesobject::w_bytes_from_bytes(&bytes))
}

/// The `count` units of `T` that `buffer` addresses, empty for a zero count so
/// that a caller with nothing to hand over need not name a buffer at all.
///
/// # Safety
/// `buffer` must address `count` readable, aligned units of `T` unless `count`
/// is zero.
unsafe fn units<'a, T>(buffer: *const std::ffi::c_void, count: usize) -> &'a [T] {
    match count {
        0 => &[],
        count => unsafe { std::slice::from_raw_parts(buffer as *const T, count) },
    }
}

/// `PyUnicode_FromKindAndData(kind, buffer, size)` — a string from an array of
/// code points of one of the three widths.
///
/// The units are code points rather than an encoding, so a 2-byte unit in the
/// surrogate range is one, which is what makes the result a lone surrogate
/// rather than a decode error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_FromKindAndData(
    kind: c_int,
    buffer: *const std::ffi::c_void,
    size: isize,
) -> *mut CPyObject {
    if size < 0 {
        super::pyerrors::set_pending_error(crate::PyError::new(
            crate::PyErrorKind::ValueError,
            "size must be positive".to_owned(),
        ));
        return std::ptr::null_mut();
    }
    let count = size as usize;
    let points: Vec<u32> = match kind {
        1 => unsafe { units::<u8>(buffer, count) }
            .iter()
            .map(|&unit| unit as u32)
            .collect(),
        2 => unsafe { units::<u16>(buffer, count) }
            .iter()
            .map(|&unit| unit as u32)
            .collect(),
        4 => unsafe { units::<u32>(buffer, count) }.to_vec(),
        _ => {
            super::pyerrors::set_pending_error(crate::PyError::new(
                crate::PyErrorKind::SystemError,
                "invalid kind".to_owned(),
            ));
            return std::ptr::null_mut();
        }
    };
    let mut text = Wtf8Buf::with_capacity(count);
    for point in points {
        // A surrogate is a code point a `str` holds, so the unit is read as
        // one rather than as half of an encoding.
        let Some(point) = CodePoint::from_u32(point) else {
            super::pyerrors::set_pending_error(out_of_range_error(point));
            return std::ptr::null_mut();
        };
        text.push(point);
    }
    pyobject::make_ref(pyre_object::w_str_from_wtf8_managed(text))
}

/// `Py_CLEANUP_SUPPORTED`, which both converters answer with so that a parse
/// that goes on to fail can hand the reference back.
const CLEANUP_SUPPORTED: c_int = 2;

/// The release call both converters take: `arg` NULL means the parse is
/// undoing what an earlier conversion wrote.
fn release_converted(target: *mut c_void) -> c_int {
    let slot = target as *mut *mut CPyObject;
    let held = unsafe { *slot };
    if !held.is_null() {
        unsafe { pyobject::decref(held) };
    }
    unsafe { *slot = std::ptr::null_mut() };
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_FSConverter(
    argument: *mut CPyObject,
    target: *mut c_void,
) -> c_int {
    if argument.is_null() {
        return release_converted(target);
    }
    let Some(value) = super::object::argument(argument) else {
        return 0;
    };
    let Some(path) = super::pyerrors::trap(crate::module::posix::fspath(value)) else {
        return 0;
    };
    let bytes = if unsafe { pyre_object::bytesobject::is_bytes(path) } {
        unsafe { pyre_object::bytesobject::w_bytes_data(path) }.to_vec()
    } else {
        match super::pyerrors::trap(crate::gateway::fsencode(path)) {
            Some(bytes) => bytes,
            None => return 0,
        }
    };
    // A name the syscall would read to its first NUL is not the name that was
    // passed, so it is refused rather than silently shortened.
    if bytes.contains(&0) {
        super::pyerrors::set_pending_error(crate::PyError::value_error(
            "embedded null byte".to_owned(),
        ));
        return 0;
    }
    let encoded = pyre_object::bytesobject::w_bytes_from_bytes(&bytes);
    unsafe { *(target as *mut *mut CPyObject) = pyobject::make_ref(encoded) };
    CLEANUP_SUPPORTED
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_FSDecoder(
    argument: *mut CPyObject,
    target: *mut c_void,
) -> c_int {
    if argument.is_null() {
        return release_converted(target);
    }
    let Some(value) = super::object::argument(argument) else {
        return 0;
    };
    let Some(path) = super::pyerrors::trap(crate::module::posix::fspath(value)) else {
        return 0;
    };
    let text = if unsafe { pyre_object::unicodeobject::is_str(path) } {
        path
    } else {
        let bytes = unsafe { pyre_object::bytesobject::w_bytes_data(path) }.to_vec();
        crate::gateway::fsdecode_filename_bytes(&bytes)
    };
    if unsafe { pyre_object::w_str_get_wtf8(text) }
        .as_bytes()
        .contains(&0)
    {
        super::pyerrors::set_pending_error(crate::PyError::value_error(
            "embedded null character".to_owned(),
        ));
        return 0;
    }
    unsafe { *(target as *mut *mut CPyObject) = pyobject::make_ref(text) };
    CLEANUP_SUPPORTED
}

/// `unicodeobject.py PyUnicode_FromObject` — an exact `str`, so a subclass
/// instance is copied and anything else is refused.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_FromObject(object: *mut CPyObject) -> *mut CPyObject {
    let Some(value) = str_argument(object, |name| {
        format!("Can't convert '{name}' object to str implicitly")
    }) else {
        return std::ptr::null_mut();
    };
    if super::object::is_exactly(value, &pyre_object::STR_TYPE) {
        return pyobject::make_ref(value);
    }
    let copy = pyre_object::w_str_from_wtf8_managed(
        unsafe { pyre_object::w_str_get_wtf8(value) }.to_owned(),
    );
    pyobject::make_ref(copy)
}

/// `unicodeobject.py PyUnicode_InternFromString`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_InternFromString(text: *const c_char) -> *mut CPyObject {
    let created = unsafe { PyUnicode_FromString(text) };
    if created.is_null() {
        return created;
    }
    let mut pointer = created;
    unsafe { PyUnicode_InternInPlace(&raw mut pointer) };
    pointer
}

/// `unicodeobject.py:921 PyUnicode_InternInPlace` — reference-count-neutral:
/// the caller owns what `*pointer` names after the call exactly as it did
/// before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_InternInPlace(pointer: *mut *mut CPyObject) {
    if pointer.is_null() {
        return;
    }
    let held = unsafe { *pointer };
    let Some(value) = argument(held) else {
        unsafe { super::pyerrors::PyErr_Clear() };
        return;
    };
    if !super::object::is_exactly(value, &pyre_object::STR_TYPE) {
        return;
    }
    let interned = unsafe { pyre_object::intern_exact_str(value) };
    if interned == value {
        return;
    }
    unsafe {
        *pointer = pyobject::make_ref(interned);
        pyobject::decref(held);
    }
}

/// `unicodeobject.py PyUnicode_Concat` — `left + right`.
///
/// Both operands are checked here rather than left to `+`, whose own message
/// names the operator instead of the two types.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_Concat(
    left: *mut CPyObject,
    right: *mut CPyObject,
) -> *mut CPyObject {
    let Some(left) = str_argument(left, must_be_str) else {
        return std::ptr::null_mut();
    };
    let Some(right) = str_argument(right, |name| {
        format!("can only concatenate str (not \"{name}\") to str")
    }) else {
        return std::ptr::null_mut();
    };
    super::object::result(crate::baseobjspace::add(left, right))
}

/// `PyUnicode_Append(&left, right)` — `*left` becomes the concatenation, and
/// NULL if it cannot be built.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_Append(left: *mut *mut CPyObject, right: *mut CPyObject) {
    if left.is_null() {
        return;
    }
    let held = unsafe { *left };
    if held.is_null() {
        return;
    }
    let joined = unsafe { PyUnicode_Concat(held, right) };
    unsafe {
        pyobject::decref(held);
        *left = joined;
    }
}

/// `PyUnicode_AppendAndDel(&left, right)` — [`PyUnicode_Append`] and the
/// caller's reference to `right` given up.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_AppendAndDel(left: *mut *mut CPyObject, right: *mut CPyObject) {
    unsafe {
        PyUnicode_Append(left, right);
        if !right.is_null() {
            pyobject::decref(right);
        }
    }
}

/// `unicodeobject.py PyUnicode_Substring` — `str[start:end]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_Substring(
    object: *mut CPyObject,
    start: isize,
    end: isize,
) -> *mut CPyObject {
    let Some(value) = str_argument(object, must_be_str) else {
        return std::ptr::null_mut();
    };
    if start < 0 || end < 0 {
        super::pyerrors::set_pending_error(crate::PyError::new(
            crate::PyErrorKind::IndexError,
            "string index out of range",
        ));
        return std::ptr::null_mut();
    }
    let length = unsafe { pyre_object::w_str_len(value) } as isize;
    let start = start.min(length);
    let end = end.clamp(start, length);
    let cut = unsafe {
        pyre_object::w_str_slice_codepoints(value, start as i64, 1, (end - start) as i64)
    };
    pyobject::make_ref(cut)
}

/// `unicodeobject.py:1312 PyUnicode_Join` — `separator.join(sequence)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_Join(
    separator: *mut CPyObject,
    sequence: *mut CPyObject,
) -> *mut CPyObject {
    let Some([separator, sequence]) = super::object::arguments([separator, sequence]) else {
        return std::ptr::null_mut();
    };
    super::object::result(super::object::call_method(separator, "join", &[sequence]))
}

/// `unicodeobject.py PyUnicode_Split` — `string.split(separator, maxsplit)`.
///
/// A null separator is the `None` that splits on runs of whitespace; any other
/// one must be a string, which is what `ensure_unicode` asks of both operands.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_Split(
    string: *mut CPyObject,
    separator: *mut CPyObject,
    maxsplit: isize,
) -> *mut CPyObject {
    let Some(string) = str_argument(string, must_be_str) else {
        return std::ptr::null_mut();
    };
    let roots = pyre_object::gc_roots::push_roots();
    let string_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(string);
    let separator = match separator.is_null() {
        true => pyre_object::PY_NULL,
        false => match str_argument(separator, must_be_str) {
            Some(separator) => separator,
            None => return std::ptr::null_mut(),
        },
    };
    let separator_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(separator);
    // Minting the count may collect, so both arguments are read back after.
    let count_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(pyre_object::w_int_new(maxsplit as i64));
    let reload = |slot| pyre_object::gc_roots::shadow_stack_get(slot);
    let separator = match reload(separator_slot) {
        separator if separator.is_null() => pyre_object::w_none(),
        separator => separator,
    };
    super::object::result(super::object::call_method(
        reload(string_slot),
        "split",
        &[separator, reload(count_slot)],
    ))
}

/// `unicodeobject.py:1515 PyUnicode_FindChar` — the index of `ch`, -1 when it
/// is not there and -2 on a bad argument.
///
/// `direction` is +1 to search forward and -1 to search back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_FindChar(
    object: *mut CPyObject,
    ch: Py_UCS4,
    start: isize,
    end: isize,
    direction: c_int,
) -> isize {
    let Some(value) = str_argument(object, must_be_str) else {
        return -2;
    };
    let length = unsafe { pyre_object::w_str_len(value) } as isize;
    let start = start.clamp(0, length);
    let end = end.clamp(start, length);
    let matches = |index: isize| {
        unsafe { pyre_object::w_str_codepoint_at(value, index as usize) }
            .is_some_and(|point| point.to_u32() == ch)
    };
    let found = if direction >= 0 {
        (start..end).find(|&index| matches(index))
    } else {
        (start..end).rev().find(|&index| matches(index))
    };
    found.unwrap_or(-1)
}

/// `unicodeobject.py PyUnicode_Contains` — `element in container`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_Contains(
    container: *mut CPyObject,
    element: *mut CPyObject,
) -> c_int {
    let Some(element) = str_argument(element, |name| {
        format!("'in <string>' requires string as left operand, not {name}")
    }) else {
        return -1;
    };
    let Some(container) = str_argument(container, must_be_str) else {
        return -1;
    };
    match super::pyerrors::trap(crate::baseobjspace::contains(container, element)) {
        Some(found) => found as c_int,
        None => -1,
    }
}

/// `unicodeobject.py PyUnicode_Compare` — -1, 0 or 1, and -1 with an error
/// recorded for an argument that is not a `str`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_Compare(left: *mut CPyObject, right: *mut CPyObject) -> c_int {
    let Some([left, right]) = super::object::arguments([left, right]) else {
        return -1;
    };
    if !unsafe {
        crate::baseobjspace::isinstance_str_w(left) && crate::baseobjspace::isinstance_str_w(right)
    } {
        super::pyerrors::set_pending_error(crate::PyError::type_error(format!(
            "Can't compare {} and {}",
            crate::type_methods::arg_type_name(left),
            crate::type_methods::arg_type_name(right)
        )));
        return -1;
    }
    let a = unsafe { pyre_object::w_str_get_wtf8(left) };
    let b = unsafe { pyre_object::w_str_get_wtf8(right) };
    match a.cmp(b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

/// The code points of `text` against the bytes of `right`, which is read as
/// ISO-8859-1 so a byte above 127 still names a code point.
fn compare_with_bytes(text: PyObjectRef, right: &[u8]) -> std::cmp::Ordering {
    let mut bytes = right.iter();
    for point in unsafe { pyre_object::w_str_get_wtf8(text) }.code_points() {
        match bytes.next() {
            None => return std::cmp::Ordering::Greater,
            Some(&byte) => match point.to_u32().cmp(&(byte as u32)) {
                std::cmp::Ordering::Equal => {}
                other => return other,
            },
        }
    }
    match bytes.next() {
        None => std::cmp::Ordering::Equal,
        Some(_) => std::cmp::Ordering::Less,
    }
}

/// `unicodeobject.py PyUnicode_CompareWithASCIIString`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_CompareWithASCIIString(
    left: *mut CPyObject,
    right: *const c_char,
) -> c_int {
    let left = unsafe { pyobject::from_ref(left) };
    if left.is_null() || right.is_null() {
        return -1;
    }
    let bytes = unsafe { CStr::from_ptr(right) }.to_bytes();
    match compare_with_bytes(left, bytes) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

/// `PyUnicode_RichCompare(left, right, op)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_RichCompare(
    left: *mut CPyObject,
    right: *mut CPyObject,
    op: c_int,
) -> *mut CPyObject {
    unsafe { super::object::PyObject_RichCompare(left, right, op) }
}

/// The bytes `text` encodes to, compared against `right`.
fn equal_to_bytes(text: *mut CPyObject, right: *const c_char, length: Option<isize>) -> c_int {
    let text = unsafe { pyobject::from_ref(text) };
    if text.is_null() || right.is_null() || !unsafe { crate::baseobjspace::isinstance_str_w(text) }
    {
        return 0;
    }
    let bytes = match length {
        Some(length) if length >= 0 => unsafe {
            std::slice::from_raw_parts(right as *const u8, length as usize)
        },
        _ => unsafe { CStr::from_ptr(right) }.to_bytes(),
    };
    // A lone surrogate has no UTF-8 spelling, so it equals no byte string.
    match crate::baseobjspace::str_utf8_w(text) {
        Ok(encoded) => (encoded.as_bytes() == bytes) as c_int,
        Err(_) => {
            unsafe { super::pyerrors::PyErr_Clear() };
            0
        }
    }
}

/// `PyUnicode_EqualToUTF8(str, text)` — no exception is ever recorded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_EqualToUTF8(
    object: *mut CPyObject,
    text: *const c_char,
) -> c_int {
    equal_to_bytes(object, text, None)
}

/// `PyUnicode_EqualToUTF8AndSize(str, text, size)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_EqualToUTF8AndSize(
    object: *mut CPyObject,
    text: *const c_char,
    size: isize,
) -> c_int {
    equal_to_bytes(object, text, Some(size))
}

/// `PyUnicode_Equal(left, right)` — 1, 0, or -1 with a `TypeError` recorded for
/// an argument that is not a `str`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyUnicode_Equal(left: *mut CPyObject, right: *mut CPyObject) -> c_int {
    let Some(left) = str_argument(left, |name| {
        format!("first argument must be str, not {name}")
    }) else {
        return -1;
    };
    let Some(right) = str_argument(right, |name| {
        format!("second argument must be str, not {name}")
    }) else {
        return -1;
    };
    let a = unsafe { pyre_object::w_str_get_wtf8(left) };
    let b = unsafe { pyre_object::w_str_get_wtf8(right) };
    (a == b) as c_int
}

pub(super) fn ensure_linked() {
    std::hint::black_box(PyUnicode_FromString as *const ());
    std::hint::black_box(PyUnicode_AsUCS4 as *const ());
    std::hint::black_box(PyUnicode_AsUCS4Copy as *const ());
    std::hint::black_box(PyUnicode_FromStringAndSize as *const ());
    std::hint::black_box(PyUnicode_AsUTF8 as *const ());
    std::hint::black_box(PyUnicode_AsUTF8AndSize as *const ());
    std::hint::black_box(PyUnicode_GetLength as *const ());
    std::hint::black_box(PyUnicode_Check as *const ());
    std::hint::black_box(PyUnicode_CheckExact as *const ());
    std::hint::black_box(PyUnicode_New as *const ());
    std::hint::black_box(PyUnicode_KIND as *const ());
    std::hint::black_box(PyUnicode_DATA as *const ());
    std::hint::black_box(PyUnicode_IS_ASCII as *const ());
    std::hint::black_box(PyUnicode_MAX_CHAR_VALUE as *const ());
    std::hint::black_box(PyUnicode_ReadChar as *const ());
    std::hint::black_box(PyUnicode_WriteChar as *const ());
    std::hint::black_box(PyUnicode_FromOrdinal as *const ());
    std::hint::black_box(PyUnicode_Format as *const ());
    std::hint::black_box(PyUnicode_DecodeUTF8 as *const ());
    std::hint::black_box(PyUnicode_FromObject as *const ());
    std::hint::black_box(PyUnicode_InternFromString as *const ());
    std::hint::black_box(PyUnicode_InternInPlace as *const ());
    std::hint::black_box(PyUnicode_Concat as *const ());
    std::hint::black_box(PyUnicode_Append as *const ());
    std::hint::black_box(PyUnicode_AppendAndDel as *const ());
    std::hint::black_box(PyUnicode_Substring as *const ());
    std::hint::black_box(PyUnicode_Join as *const ());
    std::hint::black_box(PyUnicode_Split as *const ());
    std::hint::black_box(PyUnicode_FindChar as *const ());
    std::hint::black_box(PyUnicode_Contains as *const ());
    std::hint::black_box(PyUnicode_Compare as *const ());
    std::hint::black_box(PyUnicode_CompareWithASCIIString as *const ());
    std::hint::black_box(PyUnicode_RichCompare as *const ());
    std::hint::black_box(PyUnicode_EqualToUTF8 as *const ());
    std::hint::black_box(PyUnicode_EqualToUTF8AndSize as *const ());
    std::hint::black_box(PyUnicode_Equal as *const ());
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__cpyext__unicodeobject.rs"
    ));
}
