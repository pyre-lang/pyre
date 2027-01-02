//! W_BaseException — Python exception instance.
//!
//! Each exception carries a `kind` tag (mapping to PyErrorKind) and a
//! message string. `ob_type` is the instance layout vtable, not the Python
//! class: `allocate_instance` (`objspace.py`) stamps the realbase interp
//! class when `w_class` is that realbase's own type, and the realbase's
//! `_getusercls` layout (`typedef.py`) otherwise. `_new_exception` classes
//! (`W_ValueError`, `W_KeyError`, `W_Exception`, ...) are never the
//! allocated layout. The Python class of a USER layout is
//! `map.terminator.w_cls`; the header `w_class` is `gettypefor(typeptr)`.
//! `EXCEPTION_TYPE` is the
//! BaseException root; `is_exception` is an `ll_isinstance` against it via
//! the assigned `subclassrange_{min,max}`.

use crate::pyobject::*;
use rustpython_wtf8::{Wtf8, Wtf8Buf};

/// Per-kind class vtable. Instance allocation does not use this pointer
/// unless `w_class` is exactly that kind's realbase (`exc_instance_pytype`).
/// `W_BaseException.typedef` is hasdict and not weakrefable, so the vtable
/// publishes neither a mapdict offset nor a `_lifeline_` field.
const fn exc_pytype(name: &'static str) -> PyType {
    crate::pyobject::new_pytype(name)
}

pub static EXCEPTION_TYPE: PyType = exc_pytype("BaseException");
/// PyPy `interp_group.W_BaseExceptionGroup` is a concrete interpreter class
/// over `W_BaseException`, so its TypeDef owns a child instance Layout.
///
/// Pyre flattens the group's fields into [`W_BaseException`], and group
/// instances therefore keep the BaseException/Exception `ob_type` selected by
/// their leaf policy.  This static is consequently a TypeDef/Layout identity,
/// not a separately allocated object vtable, and is deliberately absent from
/// `pyobject::all_foreign_pytypes`.
pub static EXC_BASE_EXCEPTION_GROUP_LAYOUT_TYPE: PyType =
    crate::pyobject::new_pytype("BaseExceptionGroup");
pub static EXC_EXCEPTION_TYPE: PyType = exc_pytype("Exception");
pub static EXC_ARITHMETIC_ERROR_TYPE: PyType = exc_pytype("ArithmeticError");
pub static EXC_OVERFLOW_ERROR_TYPE: PyType = exc_pytype("OverflowError");
pub static EXC_ZERO_DIVISION_ERROR_TYPE: PyType = exc_pytype("ZeroDivisionError");
pub static EXC_TYPE_ERROR_TYPE: PyType = exc_pytype("TypeError");
pub static EXC_VALUE_ERROR_TYPE: PyType = exc_pytype("ValueError");
pub static EXC_NAME_ERROR_TYPE: PyType = exc_pytype("NameError");
pub static EXC_UNBOUND_LOCAL_ERROR_TYPE: PyType = exc_pytype("UnboundLocalError");
pub static EXC_INDEX_ERROR_TYPE: PyType = exc_pytype("IndexError");
pub static EXC_KEY_ERROR_TYPE: PyType = exc_pytype("KeyError");
pub static EXC_ATTRIBUTE_ERROR_TYPE: PyType = exc_pytype("AttributeError");
pub static EXC_RUNTIME_ERROR_TYPE: PyType = exc_pytype("RuntimeError");
pub static EXC_STOP_ITERATION_TYPE: PyType = exc_pytype("StopIteration");
pub static EXC_STOP_ASYNC_ITERATION_TYPE: PyType = exc_pytype("StopAsyncIteration");
pub static EXC_IMPORT_ERROR_TYPE: PyType = exc_pytype("ImportError");
pub static EXC_MODULE_NOT_FOUND_ERROR_TYPE: PyType = exc_pytype("ModuleNotFoundError");
pub static EXC_NOT_IMPLEMENTED_ERROR_TYPE: PyType = exc_pytype("NotImplementedError");
pub static EXC_ASSERTION_ERROR_TYPE: PyType = exc_pytype("AssertionError");
pub static EXC_REFERENCE_ERROR_TYPE: PyType = exc_pytype("ReferenceError");
pub static EXC_GENERATOR_EXIT_TYPE: PyType = exc_pytype("GeneratorExit");
pub static EXC_RECURSION_ERROR_TYPE: PyType = exc_pytype("RecursionError");
pub static EXC_OS_ERROR_TYPE: PyType = exc_pytype("OSError");
pub static EXC_FILE_NOT_FOUND_ERROR_TYPE: PyType = exc_pytype("FileNotFoundError");
pub static EXC_UNICODE_DECODE_ERROR_TYPE: PyType = exc_pytype("UnicodeDecodeError");
pub static EXC_UNICODE_ENCODE_ERROR_TYPE: PyType = exc_pytype("UnicodeEncodeError");
/// PyPy `pypy/module/exceptions/interp_exceptions.py W_UnicodeTranslateError
/// W_UnicodeTranslateError = _new_exception('UnicodeTranslateError',
/// W_UnicodeError, ...)` — subclass of UnicodeError.  A dedicated PyType
/// + ExcKind for isinstance / `ob_type` discrimination, with the 4-arg
/// `(object, start, end, reason)` init signature and the class's own
/// `__str__` formatting.  See the `ExcKind::UnicodeTranslateError` doc
/// for the field flattening its payload slots follow.
pub static EXC_UNICODE_TRANSLATE_ERROR_TYPE: PyType = exc_pytype("UnicodeTranslateError");
pub static EXC_SYSTEM_EXIT_TYPE: PyType = exc_pytype("SystemExit");
pub static EXC_MEMORY_ERROR_TYPE: PyType = exc_pytype("MemoryError");
pub static EXC_SYSTEM_ERROR_TYPE: PyType = exc_pytype("SystemError");
/// PyPy `W_EOFError`, a direct `Exception` subclass used by stream readers
/// such as pickle and marshal.
pub static EXC_EOF_ERROR_TYPE: PyType = exc_pytype("EOFError");
/// `BufferError` — raised when an operation cannot proceed because a
/// buffer is exported (e.g. resizing a bytearray that backs a live
/// memoryview).  Direct subclass of Exception.
pub static EXC_BUFFER_ERROR_TYPE: PyType = exc_pytype("BufferError");
/// PyPy `pypy/module/exceptions/interp_exceptions.py:474
/// W_LookupError = _new_exception('LookupError', W_Exception, ...)`
/// — intermediate parent for IndexError and KeyError.
pub static EXC_LOOKUP_ERROR_TYPE: PyType = exc_pytype("LookupError");
/// PyPy `pypy/module/exceptions/interp_exceptions.py:418
/// W_UnicodeError = _new_exception('UnicodeError', W_ValueError, ...)`
/// — intermediate parent for UnicodeDecodeError and UnicodeEncodeError.
pub static EXC_UNICODE_ERROR_TYPE: PyType = exc_pytype("UnicodeError");
/// `pypy/module/exceptions/interp_exceptions.py W_SyntaxError` — subclass
/// of Exception raised by `compile`/`exec`/`eval`/`ast.parse`.
pub static EXC_SYNTAX_ERROR_TYPE: PyType = exc_pytype("SyntaxError");

/// Per-`ExcKind` class-identity vtable. Instance allocation uses
/// [`exc_instance_pytype`]. `allocate_exception`'s exact-group arm is the
/// one caller that still stamps this pointer onto a slim kind.
#[inline]
pub fn exc_kind_to_pytype(kind: ExcKind) -> &'static PyType {
    match kind {
        ExcKind::BaseException => &EXCEPTION_TYPE,
        ExcKind::Exception => &EXC_EXCEPTION_TYPE,
        ExcKind::ArithmeticError => &EXC_ARITHMETIC_ERROR_TYPE,
        ExcKind::OverflowError => &EXC_OVERFLOW_ERROR_TYPE,
        ExcKind::ZeroDivisionError => &EXC_ZERO_DIVISION_ERROR_TYPE,
        ExcKind::TypeError => &EXC_TYPE_ERROR_TYPE,
        ExcKind::ValueError => &EXC_VALUE_ERROR_TYPE,
        ExcKind::NameError => &EXC_NAME_ERROR_TYPE,
        ExcKind::UnboundLocalError => &EXC_UNBOUND_LOCAL_ERROR_TYPE,
        ExcKind::IndexError => &EXC_INDEX_ERROR_TYPE,
        ExcKind::KeyError => &EXC_KEY_ERROR_TYPE,
        ExcKind::AttributeError => &EXC_ATTRIBUTE_ERROR_TYPE,
        ExcKind::RuntimeError => &EXC_RUNTIME_ERROR_TYPE,
        ExcKind::StopIteration => &EXC_STOP_ITERATION_TYPE,
        ExcKind::StopAsyncIteration => &EXC_STOP_ASYNC_ITERATION_TYPE,
        ExcKind::ImportError => &EXC_IMPORT_ERROR_TYPE,
        ExcKind::ModuleNotFoundError => &EXC_MODULE_NOT_FOUND_ERROR_TYPE,
        ExcKind::NotImplementedError => &EXC_NOT_IMPLEMENTED_ERROR_TYPE,
        ExcKind::AssertionError => &EXC_ASSERTION_ERROR_TYPE,
        ExcKind::ReferenceError => &EXC_REFERENCE_ERROR_TYPE,
        ExcKind::GeneratorExit => &EXC_GENERATOR_EXIT_TYPE,
        ExcKind::RecursionError => &EXC_RECURSION_ERROR_TYPE,
        ExcKind::OSError => &EXC_OS_ERROR_TYPE,
        ExcKind::FileNotFoundError => &EXC_FILE_NOT_FOUND_ERROR_TYPE,
        ExcKind::UnicodeDecodeError => &EXC_UNICODE_DECODE_ERROR_TYPE,
        ExcKind::UnicodeEncodeError => &EXC_UNICODE_ENCODE_ERROR_TYPE,
        ExcKind::SystemExit => &EXC_SYSTEM_EXIT_TYPE,
        ExcKind::MemoryError => &EXC_MEMORY_ERROR_TYPE,
        ExcKind::SystemError => &EXC_SYSTEM_ERROR_TYPE,
        ExcKind::EOFError => &EXC_EOF_ERROR_TYPE,
        ExcKind::BufferError => &EXC_BUFFER_ERROR_TYPE,
        ExcKind::LookupError => &EXC_LOOKUP_ERROR_TYPE,
        ExcKind::UnicodeError => &EXC_UNICODE_ERROR_TYPE,
        ExcKind::UnicodeTranslateError => &EXC_UNICODE_TRANSLATE_ERROR_TYPE,
        ExcKind::SyntaxError => &EXC_SYNTAX_ERROR_TYPE,
    }
}

/// Numeric tags for exception kinds — must stay in sync with PyErrorKind.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, majit_macros::FieldlessEnumArg)]
pub enum ExcKind {
    BaseException = 0,
    Exception = 1,
    TypeError = 2,
    ValueError = 3,
    ZeroDivisionError = 4,
    NameError = 5,
    IndexError = 6,
    KeyError = 7,
    AttributeError = 8,
    RuntimeError = 9,
    // The jd1 drain-match fusion bakes this discriminant as a literal
    // `ConstInt(10)` kind test (majit-translate front/result_exc.rs); keep the
    // two in sync — renumbering silently miscompiles the fused break test.
    StopIteration = 10,
    OverflowError = 11,
    ArithmeticError = 12,
    ImportError = 13,
    NotImplementedError = 14,
    AssertionError = 15,
    /// Raised by `_weakref` when a proxy is dereferenced after the
    /// referent has been collected — pypy/module/_weakref/interp__weakref.py
    /// `oefmt(space.w_ReferenceError, "weakly referenced object no longer exists")`.
    /// `interp__weakref::force` raises the hyphenated `proxy_check_ref`
    /// wording instead.
    ReferenceError = 16,
    GeneratorExit = 17,
    RecursionError = 18,
    /// Base class for all operating-system errors
    /// (formerly IOError / WindowsError / EnvironmentError in Python 2).
    /// pypy/module/exceptions/interp_exceptions.py W_OSError.
    OSError = 19,
    /// Subclass of OSError raised when a file or directory is not found.
    FileNotFoundError = 20,
    /// Subclass of ValueError raised by codecs on invalid input.
    UnicodeDecodeError = 21,
    /// Subclass of ValueError raised by codecs on invalid input.
    UnicodeEncodeError = 22,
    /// Raised by sys.exit(). Subclass of BaseException, not Exception.
    SystemExit = 23,
    /// rpython/jit/metainterp/compile.py `memory_error = MemoryError()`
    /// — module-level singleton instance the JIT raises through
    /// `PropagateExceptionDescr.handle_fail` when a malloc helper
    /// returns NULL.  Subclass of Exception per
    /// pypy/module/exceptions/interp_exceptions.py.
    MemoryError = 24,
    /// `pypy/module/exceptions/interp_exceptions.py W_SystemError` —
    /// raised by interpreter-internal invariants (e.g.
    /// `chain_exceptions` rejecting non-BaseException context).
    SystemError = 25,
    /// `pypy/module/exceptions/interp_exceptions.py:474
    /// W_LookupError = _new_exception('LookupError', W_Exception, ...)`
    /// — intermediate parent for IndexError and KeyError.
    LookupError = 26,
    /// `pypy/module/exceptions/interp_exceptions.py:418
    /// W_UnicodeError = _new_exception('UnicodeError', W_ValueError, ...)`
    /// — intermediate parent for UnicodeDecodeError and
    /// UnicodeEncodeError.
    UnicodeError = 27,
    /// `pypy/module/exceptions/interp_exceptions.py W_UnicodeTranslateError
    /// W_UnicodeTranslateError = _new_exception('UnicodeTranslateError',
    /// W_UnicodeError, ...)`.  A dedicated kind so `ob_type` and
    /// `isinstance` discriminate it correctly, with the 4-arg
    /// `(object, start, end, reason)` `__init__` and the class's own
    /// `__str__`.
    ///
    /// Pyre takes the "union of all per-class fields" route: a single
    /// GC type id for `W_BaseException`, with every per-subclass slot
    /// flattened onto it.  W_UnicodeDecodeError / W_UnicodeEncodeError /
    /// W_UnicodeTranslateError carry `w_object`/`w_start`/`w_end`/
    /// `w_reason`/`w_encoding`; W_OSError carries `w_errno`/`w_strerror`/
    /// `w_filename`/`w_filename2`; W_StopIteration carries `w_value`;
    /// W_ImportError carries `w_exc_name`/`w_import_path`/`w_import_msg`;
    /// W_AttributeError carries `w_exc_name`/`w_attr_obj`.  The
    /// alternative — per-subclass `W_<Kind>Object` structs, one GC type
    /// id per kind with isolated layouts — would be more PyPy-orthodox
    /// but is not implemented.
    UnicodeTranslateError = 28,
    /// Subclass of ImportError raised when a module cannot be found.
    /// Reads ImportError's flattened `w_exc_name` / `w_import_path` /
    /// `w_import_msg` slots.
    ModuleNotFoundError = 29,
    /// `pypy/module/exceptions/interp_exceptions.py W_SyntaxError` —
    /// raised by `compile` / `exec` / `eval` / `ast.parse` on malformed
    /// source.  A dedicated kind so `ob_type` and
    /// `isinstance(e, SyntaxError)` discriminate it, with the
    /// `(msg, (filename, lineno, offset, text))` `__init__` writing the
    /// flattened `w_syntax_msg` / `w_syntax_filename` /
    /// `w_syntax_lineno` / `w_syntax_offset` / `w_syntax_text` slots.
    SyntaxError = 30,
    /// Raised when a buffer-related operation cannot proceed — e.g.
    /// resizing a `bytearray` whose storage backs a live `memoryview`
    /// (`PyByteArray_Resize`: "Existing exports of data: object cannot
    /// be re-sized").  Direct subclass of Exception.
    BufferError = 31,
    /// Subclass of NameError raised when a fast local is read while unbound.
    UnboundLocalError = 32,
    /// Signals exhaustion of an asynchronous iterator.  Appended so the
    /// existing discriminants embedded by the JIT remain stable.
    StopAsyncIteration = 33,
    /// Direct Exception subclass raised when a stream ends before an object.
    /// Appended so existing JIT-baked discriminants remain stable.
    EOFError = 34,
}

impl ExcKind {
    /// The largest valid discriminant.  `PyError::kind_from_exc` matches
    /// every variant with no wildcard arm, so the compiler is free to lower
    /// it to a bounds-check-free jump table over exactly `0..=` this value;
    /// a byte outside the range reaching that match is an indirect branch to
    /// an address computed from garbage.  Anything reading the tag out of a
    /// value whose provenance is not proven must go through
    /// `w_exception_kind_checked`, which range-checks against this.
    pub const MAX_DISCRIMINANT: u8 = ExcKind::EOFError as u8;
}

/// Layout: `[ob_header | kind: ExcKind | args_w | w_cause | w_context |
/// w_traceback | suppress_context | w_dict]`.
///
/// Matches `interp_exceptions.py W_BaseException`. `_new_exception` classes
/// that add no instance fields allocate [`W_BaseExceptionUser`] instead.
/// Subclasses that declare extra slots live in [`W_ExceptionExtended`] or
/// [`W_ExceptionExtendedUser`].
///
/// `args_w` mirrors `W_BaseException.descr_init`:
///
/// ```python
/// def descr_init(self, space, args_w):
///     self.args_w = args_w
/// ```
///
/// The stored list is fixed-size. `Arguments.__init__` calls
/// `make_sure_not_resized` on `arguments_w`, `descr_new` assigns that
/// list, and `descr_setargs` assigns `space.fixedview`. `FixedSizeListRepr`
/// lowers to the item `GcArray` (`ll_fixed_newlist`), so the slot is the
/// same pointer type as `Arguments.arguments_w`
/// (`*mut crate::object_array::FixedObjectArray`). The array shares
/// layout with [`crate::object_array::ItemsBlock`] (`FIXED_OBJECT_ARRAY_TOKEN`
/// / `ITEMS_BLOCK_TOKEN`). `w_exception_get_args` is `descr_getargs`
/// (`return space.newtuple(self.args_w)`): a new tuple header each read.
/// Length 2 uses `makespecialisedtuple`. Every other length stores this
/// array as `W_TupleObject.wrappeditems`.
///
/// Null means "not yet set" — the `args` getattr arm surfaces an
/// empty tuple in that case, matching the path where the constructor
/// is bypassed (e.g. internal `w_exception_new` callers in
/// `gateway.rs`).
#[repr(C)]
pub struct W_BaseException {
    pub ob_header: PyObject,
    pub kind: ExcKind,
    pub args_w: *mut crate::object_array::FixedObjectArray,
    /// `interp_exceptions.py W_BaseException.w_cause = None` —
    /// `raise X from Y` cause set by `descr_setcause`.
    /// `PY_NULL` mirrors PyPy's "internal None" (raises AttributeError
    /// on read in CPython; PyPy returns `space.w_None`).
    pub w_cause: PyObjectRef,
    /// `interp_exceptions.py W_BaseException.w_context = None` —
    /// chained exception context set by `descr_setcontext`.
    pub w_context: PyObjectRef,
    /// `interp_exceptions.py W_BaseException.w_traceback = None` —
    /// traceback object stamped by `descr_settraceback`
    /// and the `raise` machinery via `OperationError.normalize_exception`.
    pub w_traceback: PyObjectRef,
    /// `interp_exceptions.py W_BaseException.suppress_context =
    /// False` — `raise X from Y` flips this to True via
    /// `descr_setcause`.
    pub suppress_context: bool,
    /// `interp_exceptions.py W_BaseException.w_dict = None` — the
    /// per-instance attribute dict, lazily allocated by `getdict`
    /// and replaced wholesale by `setdict`.
    /// Extra attributes (`e.note = ...`, PEP 678 `__notes__`) live
    /// here. `W_BaseException.typedef` is hasdict, so `_getusercls` does
    /// not mix `MapdictDictSupport`: ordinary attributes stay in this slot.
    pub w_dict: PyObjectRef,
}

/// Extra-field subclasses of `W_BaseException`.
///
/// PyPy gives each of `W_OSError`, `W_ImportError`, `W_SyntaxError`,
/// `W_Unicode*Error`, `W_StopIteration`, `W_NameError`,
/// `W_AttributeError`, `W_SystemExit`, and `W_BaseExceptionGroup` its
/// own interp-level class and SizeDescr.  Until those are split, they
/// share this prefix-compatible extended layout so a fieldless class
/// stays on the slim layout ([`W_BaseException`] or
/// [`W_BaseExceptionUser`]) instead of carrying every unused subclass slot.
#[repr(C)]
pub struct W_ExceptionExtended {
    pub base: W_BaseException,
    /// `interp_exceptions.py W_UnicodeTranslateError.w_object` /
    /// `W_UnicodeDecodeError.w_object` /
    /// `W_UnicodeEncodeError.w_object`.  The offending string /
    /// bytes object passed to `__init__`.  Populated by
    /// `descr_init`; `PY_NULL` for non-Unicode-error kinds and for
    /// Unicode errors constructed without going through the public
    /// `descr_init` path (matches PyPy's class-default `w_object = None`
    /// — `descr_str` checks `if self.object is None: return ""`).
    pub w_object: PyObjectRef,
    /// `interp_exceptions.py W_UnicodeTranslateError.w_start`, and
    /// `W_UnicodeDecodeError.w_start` / `W_UnicodeEncodeError.w_start`.
    pub w_start: PyObjectRef,
    /// `interp_exceptions.py W_UnicodeTranslateError.w_end`, and
    /// `W_UnicodeDecodeError.w_end` / `W_UnicodeEncodeError.w_end`.
    pub w_end: PyObjectRef,
    /// `interp_exceptions.py W_UnicodeTranslateError.w_reason`, and
    /// `W_UnicodeDecodeError.w_reason` / `W_UnicodeEncodeError.w_reason`.
    pub w_reason: PyObjectRef,
    /// `interp_exceptions.py W_UnicodeDecodeError.w_encoding` /
    /// `W_UnicodeEncodeError.w_encoding`.  `W_UnicodeTranslateError`
    /// has no `w_encoding` field per PyPy — left `PY_NULL` for Translate.
    pub w_encoding: PyObjectRef,
    /// `interp_exceptions.py W_OSError.w_errno` — writable
    /// `readwrite_attrproperty_w('w_errno', W_OSError)` slot.
    /// The slot is the value. `PY_NULL` is the class default `None`.
    /// `W_OSError.descr_new` / `_init_error` fills it.
    pub w_errno: PyObjectRef,
    /// `interp_exceptions.py W_OSError.w_winerror` — the Windows error
    /// code, exposed as the writable `winerror` attribute only on the platform
    /// that has one — `W_OSError.descr_new` gates it on `rwin32.WIN32`.
    /// PyPy declares the slot everywhere and reads it only under that gate;
    /// keeping it unconditional here leaves one exception layout for every
    /// target instead of a Windows-only field ordering.
    pub w_winerror: PyObjectRef,
    /// `interp_exceptions.py W_OSError.w_strerror` /
    /// `readwrite_attrproperty_w('w_strerror', W_OSError)`.
    /// The slot is the value. `PY_NULL` is the class default `None`.
    /// `W_OSError.descr_new` / `_init_error` fills it.
    pub w_strerror: PyObjectRef,
    /// `interp_exceptions.py W_OSError.w_filename` /
    /// `readwrite_attrproperty_w('w_filename', W_OSError)`.
    /// The slot is the value. `PY_NULL` is the class default `None`.
    /// `W_OSError.descr_new` / `_init_error` fills it.
    pub w_filename: PyObjectRef,
    /// `interp_exceptions.py W_OSError.w_filename2` /
    /// `readwrite_attrproperty_w('w_filename2', W_OSError)`.
    /// The slot is the value. `PY_NULL` is the class default `None`.
    /// `W_OSError.descr_new` / `_init_error` fills it.
    pub w_filename2: PyObjectRef,
    /// `interp_exceptions.py W_OSError.written = -1` — the independent
    /// integer slot exposed by the `characters_written` GetSetProperty.
    /// A numeric third argument on an exact BlockingIOError stamps it; later
    /// descriptor writes and deletes mutate this slot without changing args.
    pub written: i64,
    /// `interp_exceptions.py W_SystemExit.w_code` /
    /// `readwrite_attrproperty_w('w_code', W_SystemExit)`.
    /// The slot is the value. `PY_NULL` is the class default `None`.
    /// `W_SystemExit.descr_init` fills it.
    pub w_code: PyObjectRef,
    /// `interp_exceptions.py W_StopIteration.w_value` — initialized to
    /// None, replaced with the first argument by `descr_init`, and exposed as
    /// the writable `value` attribute.
    pub w_value: PyObjectRef,
    /// Shared `w_name` slot for the exception kinds that expose a
    /// `name` attribute: `W_ImportError.w_name`
    /// (`interp_exceptions.py`
    /// `readwrite_attrproperty_w('w_name', W_ImportError)`),
    /// `W_NameError.w_name` and `W_AttributeError.w_name` (Python
    /// 3.10+).  An exception is exactly one kind, so a single slot
    /// serves all three.  `PY_NULL` is the class default `None`; set
    /// from the `name=` keyword by `descr_init` and writable via
    /// `e.name = ...`.
    pub w_exc_name: PyObjectRef,
    /// `W_AttributeError.w_obj` — the object whose attribute lookup
    /// failed, set from the `obj=` keyword (Python 3.10+), default
    /// `None`.
    pub w_attr_obj: PyObjectRef,
    /// `interp_exceptions.py W_ImportError.w_path` /
    /// `readwrite_attrproperty_w('w_path', W_ImportError)`, set
    /// from the `path=` keyword.
    pub w_import_path: PyObjectRef,
    /// `W_ImportError.w_name_from` — set from the `name_from=` keyword,
    /// exposed as the `name_from` attribute (default `None`).
    pub w_import_name_from: PyObjectRef,
    /// `interp_exceptions.py W_ImportError.w_msg` /
    /// `readwrite_attrproperty_w('w_msg', W_ImportError)`.  Set to the
    /// single positional argument by `descr_init`; read back by the `msg`
    /// attrproperty; class default `None`.
    pub w_import_msg: PyObjectRef,
    /// `interp_exceptions.py W_SyntaxError` per-instance fields.
    /// PyPy keeps these on `W_SyntaxError`; pyre's shared exception GC layout
    /// flattens subclass payloads onto `W_BaseException`, as it does for the
    /// Unicode and OSError families above.
    pub w_syntax_msg: PyObjectRef,
    pub w_syntax_filename: PyObjectRef,
    pub w_syntax_lineno: PyObjectRef,
    pub w_syntax_offset: PyObjectRef,
    pub w_syntax_text: PyObjectRef,
    pub w_syntax_end_lineno: PyObjectRef,
    pub w_syntax_end_offset: PyObjectRef,
    pub w_syntax_print_file_and_line: PyObjectRef,
    /// CPython 3.14's private `SyntaxError._metadata` member, a
    /// `(line, offset, source)` triple.  This is the 3.14-specific extension
    /// to PyPy's `W_SyntaxError` field set: the pinned stdlib reads it in
    /// `traceback.py` `StackSummary._extract_from_extended_frame_gen`
    /// (`self._exc_metadata = getattr(exc_value, "_metadata", None)`) and
    /// unpacks it in `TracebackException.format_exception_only`.
    pub w_syntax_metadata: PyObjectRef,
    /// `interp_group.py W_BaseExceptionGroup.descr_new` `exc.w_message`,
    /// exposed as the read-only `message` attrproperty
    /// (`interp_attrproperty_w('w_message', W_BaseExceptionGroup)`).
    pub w_group_message: PyObjectRef,
    /// `interp_group.py` `exc.w_exceptions`, exposed as the read-only
    /// `exceptions` attrproperty
    /// (`interp_attrproperty_w('w_exceptions', W_BaseExceptionGroup)`).
    /// An exact tuple is stored as itself (`W_TupleObject.descr_new`).
    /// Every other sequence is copied into a new tuple. Replacing `args`
    /// later does not rewrite this slot.
    pub w_group_exceptions: PyObjectRef,
    /// The `repr` of the sequence `descr_new` received, rendered before it was
    /// flattened into `w_group_exceptions`.  `BaseExceptionGroup.__repr__`
    /// reproduces the constructor-time spelling, which a later mutation of
    /// `args` must not change; `PY_NULL` selects the derive-from-args path.
    pub w_group_exceptions_repr: PyObjectRef,
}

/// `typedef.py` `_getusercls(W_BaseException)`: the base payload plus
/// `MapdictStorageMixin`. The typedef is hasdict, so the map is not the
/// instance dict; it carries `__slots__` and, because the typedef is not
/// weakrefable, the `MapdictWeakrefSupport` `"weakref"` SPECIAL slot.
#[repr(C)]
pub struct W_BaseExceptionUser {
    pub base: W_BaseException,
    pub map: crate::mapdict::MapRef,
    pub storage: *mut crate::object_array::ItemsBlock,
}

const _: () = {
    assert!(
        std::mem::offset_of!(W_BaseExceptionUser, storage)
            == std::mem::offset_of!(W_BaseExceptionUser, map)
                + std::mem::size_of::<crate::mapdict::MapRef>()
    );
};

crate::mapdict_mixin_access! {
    /// Typed mixin accessors (`typedef.py` `_getusercls` `import_from_mixin`).
    pub static W_BASE_EXCEPTION_USER_MAPDICT_ACCESS for W_BaseExceptionUser;
}

/// `typedef.py` `_getusercls` of an extra-field realbase (`W_OSError`,
/// `W_ImportError`, `W_StopIteration`, ...). Same mapdict tail as
/// [`W_BaseExceptionUser`], prefixed by [`W_ExceptionExtended`].
#[repr(C)]
pub struct W_ExceptionExtendedUser {
    pub base: W_ExceptionExtended,
    pub map: crate::mapdict::MapRef,
    pub storage: *mut crate::object_array::ItemsBlock,
}

const _: () = {
    assert!(
        std::mem::offset_of!(W_ExceptionExtendedUser, storage)
            == std::mem::offset_of!(W_ExceptionExtendedUser, map)
                + std::mem::size_of::<crate::mapdict::MapRef>()
    );
};

crate::mapdict_mixin_access! {
    /// Typed mixin accessors (`typedef.py` `_getusercls` `import_from_mixin`).
    pub static W_EXCEPTION_EXTENDED_USER_MAPDICT_ACCESS for W_ExceptionExtendedUser;
}

/// Slim `_getusercls` typeptr (`typedef.py` `_getusercls(W_BaseException)`).
pub static BASE_EXCEPTION_USER_TYPE: PyType = new_user_pytype_with_access(
    "BaseException",
    &EXCEPTION_TYPE,
    std::mem::offset_of!(W_BaseExceptionUser, map),
    &W_BASE_EXCEPTION_USER_MAPDICT_ACCESS,
);

/// Extra-field `_getusercls` typeptr. One vtable covers every extended
/// realbase's user layout; `w_class` names the Python class.
pub static EXCEPTION_EXTENDED_USER_TYPE: PyType = new_user_pytype_with_access(
    "BaseException",
    &EXCEPTION_TYPE,
    std::mem::offset_of!(W_ExceptionExtendedUser, map),
    &W_EXCEPTION_EXTENDED_USER_MAPDICT_ACCESS,
);

pub const EXC_KIND_OFFSET: usize = std::mem::offset_of!(W_BaseException, kind);
pub const EXC_ARGS_W_OFFSET: usize = std::mem::offset_of!(W_BaseException, args_w);
pub const EXC_W_CAUSE_OFFSET: usize = std::mem::offset_of!(W_BaseException, w_cause);
pub const EXC_W_CONTEXT_OFFSET: usize = std::mem::offset_of!(W_BaseException, w_context);
pub const EXC_W_TRACEBACK_OFFSET: usize = std::mem::offset_of!(W_BaseException, w_traceback);
pub const EXC_SUPPRESS_CONTEXT_OFFSET: usize =
    std::mem::offset_of!(W_BaseException, suppress_context);
pub const EXC_W_DICT_OFFSET: usize = std::mem::offset_of!(W_BaseException, w_dict);
pub const EXC_W_OBJECT_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_object);
pub const EXC_W_START_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_start);
pub const EXC_W_END_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_end);
pub const EXC_W_REASON_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_reason);
pub const EXC_W_ENCODING_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_encoding);
pub const EXC_W_ERRNO_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_errno);
pub const EXC_W_WINERROR_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_winerror);
pub const EXC_W_STRERROR_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_strerror);
pub const EXC_W_FILENAME_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_filename);
pub const EXC_W_FILENAME2_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_filename2);
pub const EXC_WRITTEN_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, written);
pub const EXC_W_CODE_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_code);
pub const EXC_W_VALUE_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_value);
pub const EXC_W_NAME_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_exc_name);
pub const EXC_W_ATTR_OBJ_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_attr_obj);
pub const EXC_W_IMPORT_PATH_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtended, w_import_path);
pub const EXC_W_IMPORT_NAME_FROM_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtended, w_import_name_from);
pub const EXC_W_IMPORT_MSG_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_import_msg);
pub const EXC_W_SYNTAX_MSG_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtended, w_syntax_msg);
pub const EXC_W_SYNTAX_FILENAME_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtended, w_syntax_filename);
pub const EXC_W_SYNTAX_LINENO_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtended, w_syntax_lineno);
pub const EXC_W_SYNTAX_OFFSET_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtended, w_syntax_offset);
pub const EXC_W_SYNTAX_TEXT_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtended, w_syntax_text);
pub const EXC_W_SYNTAX_END_LINENO_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtended, w_syntax_end_lineno);
pub const EXC_W_SYNTAX_END_OFFSET_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtended, w_syntax_end_offset);
pub const EXC_W_SYNTAX_PRINT_FILE_AND_LINE_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtended, w_syntax_print_file_and_line);
pub const EXC_W_SYNTAX_METADATA_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtended, w_syntax_metadata);
pub const EXC_W_GROUP_MESSAGE_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtended, w_group_message);
pub const EXC_W_GROUP_EXCEPTIONS_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtended, w_group_exceptions);
pub const EXC_W_GROUP_EXCEPTIONS_REPR_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtended, w_group_exceptions_repr);
pub const EXC_USER_MAP_OFFSET: usize = std::mem::offset_of!(W_BaseExceptionUser, map);
pub const EXC_USER_STORAGE_OFFSET: usize = std::mem::offset_of!(W_BaseExceptionUser, storage);
pub const EXC_EXTENDED_USER_MAP_OFFSET: usize = std::mem::offset_of!(W_ExceptionExtendedUser, map);
pub const EXC_EXTENDED_USER_STORAGE_OFFSET: usize =
    std::mem::offset_of!(W_ExceptionExtendedUser, storage);

/// The pointer slots a traced construction emit must reproduce itself.
///
/// Values are read through their exported byte offsets so this census cannot
/// drift from the instance layout.  Slim [`W_BaseException`] kinds only
/// expose the base slots; extra-field kinds also census the extended
/// payload.
pub unsafe fn w_exception_traced_construction_slots(obj: PyObjectRef) -> Vec<(usize, PyObjectRef)> {
    const BASE_OFFSETS: [usize; 3] = [
        EXC_W_CAUSE_OFFSET,
        EXC_W_TRACEBACK_OFFSET,
        EXC_W_DICT_OFFSET,
    ];
    const EXTENDED_OFFSETS: [usize; 32] = [
        EXC_W_CAUSE_OFFSET,
        EXC_W_TRACEBACK_OFFSET,
        EXC_W_OBJECT_OFFSET,
        EXC_W_START_OFFSET,
        EXC_W_END_OFFSET,
        EXC_W_REASON_OFFSET,
        EXC_W_ENCODING_OFFSET,
        EXC_W_ERRNO_OFFSET,
        EXC_W_WINERROR_OFFSET,
        EXC_W_STRERROR_OFFSET,
        EXC_W_FILENAME_OFFSET,
        EXC_W_FILENAME2_OFFSET,
        EXC_W_CODE_OFFSET,
        EXC_W_VALUE_OFFSET,
        EXC_W_NAME_OFFSET,
        EXC_W_ATTR_OBJ_OFFSET,
        EXC_W_IMPORT_PATH_OFFSET,
        EXC_W_IMPORT_NAME_FROM_OFFSET,
        EXC_W_IMPORT_MSG_OFFSET,
        EXC_W_SYNTAX_MSG_OFFSET,
        EXC_W_SYNTAX_FILENAME_OFFSET,
        EXC_W_SYNTAX_LINENO_OFFSET,
        EXC_W_SYNTAX_OFFSET_OFFSET,
        EXC_W_SYNTAX_TEXT_OFFSET,
        EXC_W_SYNTAX_END_LINENO_OFFSET,
        EXC_W_SYNTAX_END_OFFSET_OFFSET,
        EXC_W_SYNTAX_PRINT_FILE_AND_LINE_OFFSET,
        EXC_W_SYNTAX_METADATA_OFFSET,
        EXC_W_GROUP_MESSAGE_OFFSET,
        EXC_W_GROUP_EXCEPTIONS_OFFSET,
        EXC_W_GROUP_EXCEPTIONS_REPR_OFFSET,
        EXC_W_DICT_OFFSET,
    ];
    let kind = unsafe { (*(obj as *const W_BaseException)).kind };
    let offsets: &[usize] = if exc_kind_uses_extended_layout(kind) {
        &EXTENDED_OFFSETS
    } else {
        &BASE_OFFSETS
    };
    let base = obj.cast::<u8>();
    offsets
        .iter()
        .map(|&offset| {
            let value = unsafe { base.add(offset).cast::<PyObjectRef>().read() };
            (offset, value)
        })
        .collect()
}

/// GC pointer slots on the slim [`W_BaseException`] layout
/// (`interp_exceptions.py W_BaseException` class defaults).
pub const W_BASE_EXCEPTION_GC_PTR_OFFSETS: [usize; 5] = [
    EXC_ARGS_W_OFFSET,
    EXC_W_CAUSE_OFFSET,
    EXC_W_CONTEXT_OFFSET,
    EXC_W_TRACEBACK_OFFSET,
    EXC_W_DICT_OFFSET,
];

/// Slim user layout: the base pointers plus mapdict `map` / `storage`.
///
/// A managed instance is traced by `base_exception_user_custom_trace` →
/// `instance_walk_boxed_storage`. The prebuilt MemoryError singleton is
/// `malloc_typed`, so that hook never runs: the immortal-exception root
/// walker (`eval.rs` `walk_raw_exception_roots`) uses this table. `map`
/// is the class terminator (`_mapdict_init_empty(w_subtype.terminator)`);
/// after #2567 the node is a GC object and this slot is what keeps it
/// alive and forwarded.
pub const W_BASE_EXCEPTION_USER_GC_PTR_OFFSETS: [usize; 7] = [
    EXC_ARGS_W_OFFSET,
    EXC_W_CAUSE_OFFSET,
    EXC_W_CONTEXT_OFFSET,
    EXC_W_TRACEBACK_OFFSET,
    EXC_W_DICT_OFFSET,
    EXC_USER_MAP_OFFSET,
    EXC_USER_STORAGE_OFFSET,
];

/// GC pointer slots on [`W_ExceptionExtended`] — the slim base plus every
/// extra-field subclass slot PyPy keeps on a dedicated interp class.
pub const W_EXCEPTION_EXTENDED_GC_PTR_OFFSETS: [usize; 34] = [
    EXC_ARGS_W_OFFSET,
    EXC_W_CAUSE_OFFSET,
    EXC_W_CONTEXT_OFFSET,
    EXC_W_TRACEBACK_OFFSET,
    EXC_W_OBJECT_OFFSET,
    EXC_W_START_OFFSET,
    EXC_W_END_OFFSET,
    EXC_W_REASON_OFFSET,
    EXC_W_ENCODING_OFFSET,
    EXC_W_ERRNO_OFFSET,
    EXC_W_WINERROR_OFFSET,
    EXC_W_STRERROR_OFFSET,
    EXC_W_FILENAME_OFFSET,
    EXC_W_FILENAME2_OFFSET,
    EXC_W_CODE_OFFSET,
    EXC_W_VALUE_OFFSET,
    EXC_W_NAME_OFFSET,
    EXC_W_ATTR_OBJ_OFFSET,
    EXC_W_IMPORT_PATH_OFFSET,
    EXC_W_IMPORT_NAME_FROM_OFFSET,
    EXC_W_IMPORT_MSG_OFFSET,
    EXC_W_SYNTAX_MSG_OFFSET,
    EXC_W_SYNTAX_FILENAME_OFFSET,
    EXC_W_SYNTAX_LINENO_OFFSET,
    EXC_W_SYNTAX_OFFSET_OFFSET,
    EXC_W_SYNTAX_TEXT_OFFSET,
    EXC_W_SYNTAX_END_LINENO_OFFSET,
    EXC_W_SYNTAX_END_OFFSET_OFFSET,
    EXC_W_SYNTAX_PRINT_FILE_AND_LINE_OFFSET,
    EXC_W_SYNTAX_METADATA_OFFSET,
    EXC_W_GROUP_MESSAGE_OFFSET,
    EXC_W_GROUP_EXCEPTIONS_OFFSET,
    EXC_W_GROUP_EXCEPTIONS_REPR_OFFSET,
    EXC_W_DICT_OFFSET,
];

/// Extended user layout: the extended pointers plus mapdict `map` /
/// `storage`. `map` is the class terminator (`user_setup` /
/// `_mapdict_init_empty(w_subtype.terminator)`), a traced reference.
pub const W_EXCEPTION_EXTENDED_USER_GC_PTR_OFFSETS: [usize; 36] = [
    EXC_ARGS_W_OFFSET,
    EXC_W_CAUSE_OFFSET,
    EXC_W_CONTEXT_OFFSET,
    EXC_W_TRACEBACK_OFFSET,
    EXC_W_OBJECT_OFFSET,
    EXC_W_START_OFFSET,
    EXC_W_END_OFFSET,
    EXC_W_REASON_OFFSET,
    EXC_W_ENCODING_OFFSET,
    EXC_W_ERRNO_OFFSET,
    EXC_W_WINERROR_OFFSET,
    EXC_W_STRERROR_OFFSET,
    EXC_W_FILENAME_OFFSET,
    EXC_W_FILENAME2_OFFSET,
    EXC_W_CODE_OFFSET,
    EXC_W_VALUE_OFFSET,
    EXC_W_NAME_OFFSET,
    EXC_W_ATTR_OBJ_OFFSET,
    EXC_W_IMPORT_PATH_OFFSET,
    EXC_W_IMPORT_NAME_FROM_OFFSET,
    EXC_W_IMPORT_MSG_OFFSET,
    EXC_W_SYNTAX_MSG_OFFSET,
    EXC_W_SYNTAX_FILENAME_OFFSET,
    EXC_W_SYNTAX_LINENO_OFFSET,
    EXC_W_SYNTAX_OFFSET_OFFSET,
    EXC_W_SYNTAX_TEXT_OFFSET,
    EXC_W_SYNTAX_END_LINENO_OFFSET,
    EXC_W_SYNTAX_END_OFFSET_OFFSET,
    EXC_W_SYNTAX_PRINT_FILE_AND_LINE_OFFSET,
    EXC_W_SYNTAX_METADATA_OFFSET,
    EXC_W_GROUP_MESSAGE_OFFSET,
    EXC_W_GROUP_EXCEPTIONS_OFFSET,
    EXC_W_GROUP_EXCEPTIONS_REPR_OFFSET,
    EXC_W_DICT_OFFSET,
    EXC_EXTENDED_USER_MAP_OFFSET,
    EXC_EXTENDED_USER_STORAGE_OFFSET,
];

/// GC type id assigned to slim `W_BaseException` at JitDriver init time.
pub const W_BASE_EXCEPTION_GC_TYPE_ID: u32 = 31;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for slim `W_BaseException`.
pub static W_BASE_EXCEPTION_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_BASE_EXCEPTION_GC_TYPE_ID);

/// Closed tid of [`W_ExceptionExtended`]. Registered in `build_gc` immediately
/// after the `_io.FileIO` user layout and before [`W_BaseExceptionUser`], so
/// the extended user layout can parent on it. Constant before GC init:
/// `try_gc_alloc_collecting` with no hook is `NoRoute` and the
/// allocator falls through to `malloc_typed`.
pub const W_EXCEPTION_EXTENDED_GC_TYPE_ID: u32 = 214;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_ExceptionExtended`.
pub static W_EXCEPTION_EXTENDED_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_EXCEPTION_EXTENDED_GC_TYPE_ID);

/// `W_BaseExceptionUser` (`typedef.py` `_getusercls`). Parents on
/// [`W_BASE_EXCEPTION_GC_TYPE_ID`].
pub const W_BASE_EXCEPTION_USER_GC_TYPE_ID: u32 = 215;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_BaseExceptionUser`.
pub static W_BASE_EXCEPTION_USER_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_BASE_EXCEPTION_USER_GC_TYPE_ID);

/// `W_ExceptionExtendedUser`. Parents on [`W_EXCEPTION_EXTENDED_GC_TYPE_ID`].
pub const W_EXCEPTION_EXTENDED_USER_GC_TYPE_ID: u32 = 216;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_ExceptionExtendedUser`.
pub static W_EXCEPTION_EXTENDED_USER_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_EXCEPTION_EXTENDED_USER_GC_TYPE_ID);

/// Publish the GC tid for the extra-field exception layout. `build_gc`
/// calls this with the constant tid as a registration-order check.
pub fn set_exception_extended_gc_type_id(tid: u32) {
    assert_eq!(
        tid, W_EXCEPTION_EXTENDED_GC_TYPE_ID,
        "W_ExceptionExtended must register at its closed tid"
    );
}

/// Tid of [`W_ExceptionExtended`].
pub fn exception_extended_gc_type_id() -> u32 {
    W_EXCEPTION_EXTENDED_GC_TYPE_ID
}

/// Record an old→young edge when a `W_BaseException` slot
/// (`W_BASE_EXCEPTION_GC_PTR_OFFSETS`) is overwritten after allocation.
/// No-op while the exception still lives in the nursery; once it is
/// promoted, the minor collector relies on the remembered set to find
/// the young pointers reachable only through it. The slot writers below
/// call this for the same reason `function.rs` barriers its setters.
/// Spelled as [`crate::gc_hook::gc_store_write_barrier`] so a traced
/// field store in the same function is rewritten rather than residualised.
#[inline]
fn exception_write_barrier(obj: PyObjectRef) {
    crate::gc_hook::gc_store_write_barrier(obj as crate::gc_hook::GCREF);
}

/// Fixed payload size (`framework.py` `malloc` / `init_gc_object`) of the slim base layout.
pub const W_BASE_EXCEPTION_SIZE: usize = std::mem::size_of::<W_BaseException>();

/// Payload size of extra-field exception subclasses.
pub const W_EXCEPTION_EXTENDED_SIZE: usize = std::mem::size_of::<W_ExceptionExtended>();

impl crate::lltype::GcType for W_BaseException {
    fn type_id() -> u32 {
        W_BASE_EXCEPTION_GC_TYPE_ID
    }
    const SIZE: usize = W_BASE_EXCEPTION_SIZE;
}

impl crate::lltype::GcType for W_ExceptionExtended {
    fn type_id() -> u32 {
        W_EXCEPTION_EXTENDED_GC_TYPE_ID
    }
    const SIZE: usize = W_EXCEPTION_EXTENDED_SIZE;
}

/// One STRUCT per realbase of `interp_exceptions.py`, over the shared
/// [`W_ExceptionExtended`] payload.
///
/// `descr.py get_size_descr` keys a `SizeDescr` on the STRUCT and
/// `heaptracker.get_vtable_for_gcstruct` answers one vtable for it, so two
/// realbases that allocate the same STRUCT would both be stamped with one
/// class's type word. `W_OSError` allocates [`W_ExceptionExtended`] itself.
macro_rules! exception_realbase_struct {
    ($($name:ident),* $(,)?) => {
        $(
            #[repr(C)]
            pub struct $name {
                pub base: W_ExceptionExtended,
            }

            const _: () = assert!(std::mem::size_of::<$name>() == W_EXCEPTION_EXTENDED_SIZE);

            impl crate::lltype::GcType for $name {
                fn type_id() -> u32 {
                    W_EXCEPTION_EXTENDED_GC_TYPE_ID
                }
                const SIZE: usize = W_EXCEPTION_EXTENDED_SIZE;
            }
        )*
    };
}

exception_realbase_struct!(
    W_StopIteration,
    W_AttributeError,
    W_SyntaxError,
    W_SystemExit,
    W_UnicodeEncodeError,
    W_UnicodeDecodeError,
    W_UnicodeTranslateError,
    W_ImportError,
    W_NameError,
);

/// Payload size of [`W_BaseExceptionUser`].
pub const W_BASE_EXCEPTION_USER_SIZE: usize = std::mem::size_of::<W_BaseExceptionUser>();

/// Payload size of [`W_ExceptionExtendedUser`].
pub const W_EXCEPTION_EXTENDED_USER_SIZE: usize = std::mem::size_of::<W_ExceptionExtendedUser>();

impl crate::lltype::GcType for W_BaseExceptionUser {
    fn type_id() -> u32 {
        W_BASE_EXCEPTION_USER_GC_TYPE_ID
    }
    const SIZE: usize = W_BASE_EXCEPTION_USER_SIZE;
}

impl crate::lltype::GcType for W_ExceptionExtendedUser {
    fn type_id() -> u32 {
        W_EXCEPTION_EXTENDED_USER_GC_TYPE_ID
    }
    const SIZE: usize = W_EXCEPTION_EXTENDED_USER_SIZE;
}

/// True when `kind` is a PyPy class that declares extra instance fields
/// (or inherits such a class): `W_OSError`, `W_ImportError`,
/// `W_SyntaxError`, `W_Unicode*Error`, `W_StopIteration`, `W_NameError`,
/// `W_AttributeError`, `W_SystemExit`, and their `_new_exception`
/// children.  `_new_exception` classes that add no fields stay on the
/// slim [`W_BaseException`] layout.
#[inline]
pub fn exc_kind_uses_extended_layout(kind: ExcKind) -> bool {
    matches!(
        kind,
        ExcKind::ImportError
            | ExcKind::ModuleNotFoundError
            | ExcKind::OSError
            | ExcKind::FileNotFoundError
            | ExcKind::StopIteration
            | ExcKind::NameError
            | ExcKind::UnboundLocalError
            | ExcKind::AttributeError
            | ExcKind::SyntaxError
            | ExcKind::SystemExit
            | ExcKind::UnicodeDecodeError
            | ExcKind::UnicodeEncodeError
            | ExcKind::UnicodeTranslateError
    )
}

/// The realbase whose interp class owns `kind`'s payload.
///
/// `_new_exception` children share that realbase: `ModuleNotFoundError` is
/// `W_ImportError`, `FileNotFoundError` is `W_OSError`, `UnboundLocalError`
/// is `W_NameError`. Fieldless classes share `W_BaseException`.
#[inline]
pub fn exc_realbase_pytype(kind: ExcKind) -> &'static PyType {
    match kind {
        ExcKind::ImportError | ExcKind::ModuleNotFoundError => &EXC_IMPORT_ERROR_TYPE,
        ExcKind::StopIteration => &EXC_STOP_ITERATION_TYPE,
        ExcKind::OSError | ExcKind::FileNotFoundError => &EXC_OS_ERROR_TYPE,
        ExcKind::NameError | ExcKind::UnboundLocalError => &EXC_NAME_ERROR_TYPE,
        ExcKind::SyntaxError => &EXC_SYNTAX_ERROR_TYPE,
        ExcKind::SystemExit => &EXC_SYSTEM_EXIT_TYPE,
        ExcKind::UnicodeDecodeError => &EXC_UNICODE_DECODE_ERROR_TYPE,
        ExcKind::UnicodeEncodeError => &EXC_UNICODE_ENCODE_ERROR_TYPE,
        ExcKind::UnicodeTranslateError => &EXC_UNICODE_TRANSLATE_ERROR_TYPE,
        ExcKind::AttributeError => &EXC_ATTRIBUTE_ERROR_TYPE,
        _ => &EXCEPTION_TYPE,
    }
}

/// Whether the canonical class of `kind` allocates the `_getusercls` layout.
///
/// Realbases (`W_BaseException`, `W_OSError`, `W_StopIteration`, ...) allocate
/// their own interp class. Every other `ExcKind` is a `_new_exception` class
/// and allocates the realbase's user layout. App-level subclasses are not
/// canonical; [`exc_instance_pytype`] decides those from `w_class`.
#[inline]
pub fn exc_kind_canonical_is_user_layout(kind: ExcKind) -> bool {
    !matches!(
        kind,
        ExcKind::BaseException
            | ExcKind::ImportError
            | ExcKind::StopIteration
            | ExcKind::OSError
            | ExcKind::NameError
            | ExcKind::SyntaxError
            | ExcKind::SystemExit
            | ExcKind::UnicodeDecodeError
            | ExcKind::UnicodeEncodeError
            | ExcKind::UnicodeTranslateError
            | ExcKind::AttributeError
    )
}

/// `ExcKind` of the realbase class `allocate_instance` compares against.
///
/// `_new_exception` children share that class: `FileNotFoundError` and
/// `ModuleNotFoundError` are not their own realbase, and every fieldless
/// class shares `W_BaseException`.
#[inline]
pub fn exc_realbase_kind(kind: ExcKind) -> ExcKind {
    match kind {
        ExcKind::ImportError | ExcKind::ModuleNotFoundError => ExcKind::ImportError,
        ExcKind::StopIteration => ExcKind::StopIteration,
        ExcKind::OSError | ExcKind::FileNotFoundError => ExcKind::OSError,
        ExcKind::NameError | ExcKind::UnboundLocalError => ExcKind::NameError,
        ExcKind::SyntaxError => ExcKind::SyntaxError,
        ExcKind::SystemExit => ExcKind::SystemExit,
        ExcKind::UnicodeDecodeError => ExcKind::UnicodeDecodeError,
        ExcKind::UnicodeEncodeError => ExcKind::UnicodeEncodeError,
        ExcKind::UnicodeTranslateError => ExcKind::UnicodeTranslateError,
        ExcKind::AttributeError => ExcKind::AttributeError,
        _ => ExcKind::BaseException,
    }
}

/// `allocate_instance`: exact realbase class → base layout, anything else →
/// `_getusercls`.
///
/// The realbase is the class `register_exc_class_for_kind` stored for
/// [`exc_realbase_kind`]. Extended realbase vtables never receive
/// `set_instantiate` (only `EXCEPTION_TYPE` does, and that slot is the
/// pre-init `"exception"` stub), so the instantiate word is not the Python
/// class. Before registration, the comparison falls back to
/// `get_instantiate` of the realbase vtable. A null fallback is the
/// exact-base case: an allocation before either slot is filled does not
/// stamp a mapdict typeptr.
#[inline]
pub fn exc_instance_is_user_layout(kind: ExcKind, w_class: PyObjectRef) -> bool {
    let registered = lookup_exc_class_for_kind(exc_realbase_kind(kind));
    let realbase = if !registered.is_null() {
        registered
    } else {
        get_instantiate(exc_realbase_pytype(kind))
    };
    !realbase.is_null() && !std::ptr::eq(w_class, realbase)
}

/// Instance `ob_type` for `(kind, w_class)`.
///
/// Exact realbase → the vtable that realbase uses (`EXCEPTION_TYPE` for the
/// slim base, `exc_realbase_pytype` for an extended realbase). Otherwise the
/// matching user PyType.
#[inline]
pub fn exc_instance_pytype(kind: ExcKind, w_class: PyObjectRef) -> &'static PyType {
    if exc_instance_is_user_layout(kind, w_class) {
        if exc_kind_uses_extended_layout(kind) {
            &EXCEPTION_EXTENDED_USER_TYPE
        } else {
            &BASE_EXCEPTION_USER_TYPE
        }
    } else if exc_kind_uses_extended_layout(kind) {
        exc_realbase_pytype(kind)
    } else {
        &EXCEPTION_TYPE
    }
}

/// Whether `ob_type` is a `_getusercls` exception vtable.
#[inline]
pub fn exc_typeptr_is_user_layout(ob_type: *const PyType) -> bool {
    std::ptr::eq(ob_type, &BASE_EXCEPTION_USER_TYPE)
        || std::ptr::eq(ob_type, &EXCEPTION_EXTENDED_USER_TYPE)
}

/// Whether `obj` was allocated by `_getusercls` (`exc_instance_pytype`).
///
/// # Safety
/// `obj` must be a live object. A null object answers false.
#[inline]
pub unsafe fn exc_obj_is_user_layout(obj: PyObjectRef) -> bool {
    !obj.is_null() && exc_typeptr_is_user_layout(unsafe { (*obj).ob_type })
}

/// GC pointer slots of an unmanaged exception, selected by `ob_type`.
///
/// User layouts include mapdict `map` and `storage`. Exact group instances
/// keep a slim `kind` on the extended struct and stay on the kind table.
///
/// # Safety
/// `obj` must be a live exception (`is_exception`).
pub unsafe fn exception_unmanaged_gc_ptr_offsets(obj: PyObjectRef) -> &'static [usize] {
    let tp = unsafe { (*obj).ob_type };
    if std::ptr::eq(tp, &BASE_EXCEPTION_USER_TYPE) {
        &W_BASE_EXCEPTION_USER_GC_PTR_OFFSETS
    } else if std::ptr::eq(tp, &EXCEPTION_EXTENDED_USER_TYPE) {
        &W_EXCEPTION_EXTENDED_USER_GC_PTR_OFFSETS
    } else {
        let kind = unsafe { w_exception_get_kind(obj) };
        if exc_kind_uses_extended_layout(kind) {
            &W_EXCEPTION_EXTENDED_GC_PTR_OFFSETS
        } else {
            &W_BASE_EXCEPTION_GC_PTR_OFFSETS
        }
    }
}

/// Allocate a new exception object on the heap.
///
/// `ob_header.w_class` is populated from the per-`ExcKind` class
/// registry (`register_exc_class_for_kind`) when the interpreter has
/// finished installing builtin exception types; otherwise it falls
/// back to the generic `EXCEPTION_TYPE` instantiate slot. Callers
/// that rely on `space.type(w_exc)` returning the specific class
/// (e.g. `cmp_exc_match` at `pyopcode.py`) get the registered
/// class once init has run; pre-init callers see the generic
/// placeholder, matching the legacy "internal `w_exception_new`"
/// path.
pub fn w_exception_new(kind: ExcKind, message: &str) -> PyObjectRef {
    let exc = w_exception_new_empty(kind);
    // `oefmt(space.w_ValueError, "...")` parity — an internal raise with
    // a message stores it as the single constructor arg
    // (`args_w = [space.newtext(msg)]`); `descr_str` then derives the
    // string lazily.  Empty message → no args (the `args_w` stays
    // `PY_NULL` so `args` reads as `()`), matching the prebuilt
    // singletons (`MemoryError`, `StopIteration`).
    if message.is_empty() {
        return exc;
    }
    // Root the fresh exception across the args array. `w_exception_args_new`
    // can collect, so read `exc` back out of the slot afterwards.
    let _roots = crate::gc_roots::push_roots();
    let exc_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(exc);
    let arg_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(crate::unicodeobject::w_str_new_managed(message));
    unsafe {
        let arg = crate::gc_roots::shadow_stack_get(arg_slot);
        let args_list = w_exception_args_new1(arg);
        w_exception_set_args(crate::gc_roots::shadow_stack_get(exc_slot), args_list);
        // `W_SystemExit.descr_init`: one argument is `w_code`.
        if kind == ExcKind::SystemExit {
            w_exception_set_code(
                crate::gc_roots::shadow_stack_get(exc_slot),
                crate::gc_roots::shadow_stack_get(arg_slot),
            );
        }
    }
    crate::gc_roots::shadow_stack_get(exc_slot)
}

/// Like `w_exception_new` but stores an arbitrary WTF-8 message,
/// preserving lone surrogates that a `&str` message cannot carry.
pub fn w_exception_new_wtf8(kind: ExcKind, message: &Wtf8) -> PyObjectRef {
    w_exception_new_wtf8_for_class(kind, message, PY_NULL)
}

/// [`w_exception_new_wtf8`] for a caller that already resolved `cls`.
///
/// `W_OSError.descr_new` retargets `w_subtype` through `ERRNO_MAP` before
/// `allocate_instance`, so the user-vs-base choice sees that class.
pub fn w_exception_new_wtf8_for_class(
    kind: ExcKind,
    message: &Wtf8,
    cls: PyObjectRef,
) -> PyObjectRef {
    let exc = w_exception_new_empty_for_class(kind, cls);
    if message.is_empty() {
        return exc;
    }
    // See `w_exception_new`: pin `exc` across the allocating arg build and read
    // it back out of the slot rather than carrying the raw local forward.
    let _roots = crate::gc_roots::push_roots();
    let exc_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(exc);
    let arg_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(crate::unicodeobject::w_str_from_wtf8_managed(
        message.to_wtf8_buf(),
    ));
    unsafe {
        let arg = crate::gc_roots::shadow_stack_get(arg_slot);
        let args_list = w_exception_args_new1(arg);
        w_exception_set_args(crate::gc_roots::shadow_stack_get(exc_slot), args_list);
        // `W_SystemExit.descr_init`: one argument is `w_code`.
        if kind == ExcKind::SystemExit {
            w_exception_set_code(
                crate::gc_roots::shadow_stack_get(exc_slot),
                crate::gc_roots::shadow_stack_get(arg_slot),
            );
        }
    }
    crate::gc_roots::shadow_stack_get(exc_slot)
}

/// Allocate a `W_BaseException` of `kind` with no constructor args
/// (`args_w = PY_NULL`).  The public Python `__new__` path
/// (`descr_new_base_exception` via [`w_exception_setup_empty`]) and the
/// message helpers above attach `args_w` afterwards via `w_exception_set_args`.
pub fn w_exception_new_empty(kind: ExcKind) -> PyObjectRef {
    w_exception_new_empty_impl(kind, false)
}

/// Allocate the extra-field layout even when `kind` is a slim class.
///
/// Prefer [`w_exception_new_empty_extended_for_class`] when the Python class
/// is already known: a group instance is [`W_ExceptionExtended`] or
/// [`W_ExceptionExtendedUser`] while its `kind` stays `Exception` /
/// `BaseException`. This entry uses the canonical class of `kind`.
pub fn w_exception_new_empty_extended(kind: ExcKind) -> PyObjectRef {
    w_exception_new_empty_extended_for_class(kind, PY_NULL, false)
}

/// `exceptiondata.py get_standard_ll_exc_instance`: an immortal instance of the
/// exact class, so its typeptr is `exc_kind_to_pytype(kind)` (`rclass.py`
/// `OBJECT.typeptr`) and a typed `catch_exception` matches it.
fn w_exception_new_prebuilt_immortal(kind: ExcKind) -> PyObjectRef {
    allocate_exception(kind, canonical_exc_class(kind), true, false, Some(false))
}

/// `#[dont_look_inside]` (`@jit.dont_look_inside`, `rlib/jit.py`), the
/// `w_dict_new` / `w_dict_view_iterator_new_direction` twin: the body picks
/// the exception's type word at runtime (`exc_instance_pytype`), and a
/// cluster whose type word is not a constant address does not lower — the word
/// rides on the allocation or not at all, since a `setfield_gc` whose descr
/// `is_typeptr()` is removed downstream. The primary allocation is hand-rolled
/// through `try_gc_alloc_collecting` besides, which is not one of the
/// `lltype::malloc*` spellings `fuse_boxing_alloc` recognises. Residualise the
/// whole constructor — the JIT models it by signature as a plain
/// `PyObjectRef` GCREF and emits a residual call.
/// `framework.py malloc_fixedsize` for a non-immortal exception. Nursery,
/// same as `ll_fixed_newlist`: a full nursery takes `collect_and_reserve`
/// (a minor collection) instead of spilling the instance straight into the
/// old generation. A born-old instance plus a nursery `args_w` array is a
/// permanent old→young edge: if the setter misses the remembered set, the
/// next minor recycles the array and a later read walks a dead block.
///
/// `value` is built first, including the typeptr
/// `get_unique_interplevel_subclass` selected (`*_USER_TYPE` for a user
/// layout). At birth the only live GC child is `w_class`
/// (`w_exception_base_defaults` / the extended-layout builder leave every
/// other pointer `PY_NULL`; a USER `map` is also NULL until
/// `_mapdict_init_empty`). Publish that word on the shadow stack before the
/// collecting malloc and store its reloaded value into `value` before
/// `ptr::write`.
/// A USER terminator stays on the shadow stack across this malloc; after
/// the write, `_mapdict_init_empty` stores the reloaded map before `pin_root`.
///
/// The nursery shell is uninitialized until that write. `pin_root` publishes
/// it, and a foreign collector can trace it
/// from then on, so the header is written before the pin. The barrier is a
/// `gc_op` and can move the shell; the returned word is the one the slot
/// carries afterwards.
fn alloc_exception_nursery<T: crate::lltype::GcType>(
    mut value: T,
    map_slot: Option<usize>,
) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let class_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(exception_header_w_class(&value));
    let tid = T::type_id();
    let raw = if tid != 0 {
        crate::gc_hook::GcAllocOutcome::from_hook(crate::gc_hook::try_gc_alloc_collecting(
            tid,
            T::SIZE,
        ))
        .allocated_or_raise()
        .unwrap_or(std::ptr::null_mut())
    } else {
        std::ptr::null_mut()
    };
    set_exception_header_w_class(&mut value, crate::gc_roots::shadow_stack_get(class_slot));
    if !raw.is_null() {
        unsafe {
            std::ptr::write(raw as *mut T, value);
        }
        if let Some(map_slot) = map_slot {
            // Reload the terminator after the collecting malloc (`_mapdict_init_empty`).
            exception_mapdict_init_empty(raw as PyObjectRef, map_slot);
        }
        let slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(raw as PyObjectRef);
        let raw = crate::gc_roots::shadow_stack_get(slot) as crate::gc_hook::GCREF;
        crate::gc_hook::try_gc_write_barrier(raw);
        return crate::gc_roots::shadow_stack_get(slot);
    }
    if crate::gc_hook::gc_alloc_failed_pending() {
        return crate::PY_NULL;
    }
    let obj = crate::lltype::malloc_typed(value) as PyObjectRef;
    if let Some(map_slot) = map_slot {
        exception_mapdict_init_empty(obj, map_slot);
        // The map/storage stores live in `exception_mapdict_init_empty`, not
        // this function, so the barrier stays the residual form.
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
    }
    obj
}

/// `mapdict.py _mapdict_init_empty`: `self._set_mapdict_map(map); self.storage = None`.
/// Writes the USER mixin's `map` word at `ob_type.mapdict_offset` and the
/// following `storage` word (`MapdictStorageMixin`).
fn exception_mapdict_init_empty(obj: PyObjectRef, map_slot: usize) {
    let map = crate::gc_roots::shadow_stack_get(map_slot) as crate::mapdict::MapRef;
    unsafe {
        let off = (*(*obj).ob_type).mapdict_offset;
        let map_ptr = (obj as *mut u8).add(off) as *mut crate::mapdict::MapRef;
        let storage_ptr = map_ptr.add(1) as *mut *mut crate::object_array::ItemsBlock;
        *map_ptr = map;
        *storage_ptr = std::ptr::null_mut();
    }
}

/// `ob_header.w_class` of a `W_BaseException` or a `W_ExceptionExtended`.
/// Both layouts start with that header (`base` is the extended struct's
/// first field), so the offset is the `PyObject.w_class` offset.
fn exception_header_w_class<T>(value: &T) -> PyObjectRef {
    let base = std::ptr::from_ref(value).cast::<u8>();
    unsafe {
        *base
            .add(std::mem::offset_of!(PyObject, w_class))
            .cast::<PyObjectRef>()
    }
}

fn set_exception_header_w_class<T>(value: &mut T, w_class: PyObjectRef) {
    let base = std::ptr::from_mut(value).cast::<u8>();
    unsafe {
        *base
            .add(std::mem::offset_of!(PyObject, w_class))
            .cast::<PyObjectRef>() = w_class;
    }
}

fn canonical_exc_class(kind: ExcKind) -> PyObjectRef {
    let w_class = lookup_exc_class_for_kind(kind);
    if w_class != PY_NULL {
        w_class
    } else {
        get_instantiate(&EXCEPTION_TYPE)
    }
}

fn w_exception_base_defaults(
    kind: ExcKind,
    ob_type: *const PyType,
    w_class: PyObjectRef,
) -> W_BaseException {
    W_BaseException {
        ob_header: PyObject { ob_type, w_class },
        kind,
        args_w: std::ptr::null_mut(),
        w_cause: PY_NULL,
        w_context: PY_NULL,
        w_traceback: PY_NULL,
        suppress_context: false,
        w_dict: PY_NULL,
    }
}

fn extended_payload(base: W_BaseException) -> W_ExceptionExtended {
    W_ExceptionExtended {
        base,
        w_object: PY_NULL,
        w_start: PY_NULL,
        w_end: PY_NULL,
        w_reason: PY_NULL,
        w_encoding: PY_NULL,
        w_errno: PY_NULL,
        w_winerror: PY_NULL,
        w_strerror: PY_NULL,
        w_filename: PY_NULL,
        w_filename2: PY_NULL,
        written: -1,
        w_code: PY_NULL,
        w_value: PY_NULL,
        w_exc_name: PY_NULL,
        w_attr_obj: PY_NULL,
        w_import_path: PY_NULL,
        w_import_name_from: PY_NULL,
        w_import_msg: PY_NULL,
        w_syntax_msg: PY_NULL,
        w_syntax_filename: PY_NULL,
        w_syntax_lineno: PY_NULL,
        w_syntax_offset: PY_NULL,
        w_syntax_text: PY_NULL,
        w_syntax_end_lineno: PY_NULL,
        w_syntax_end_offset: PY_NULL,
        w_syntax_print_file_and_line: PY_NULL,
        w_syntax_metadata: PY_NULL,
        w_group_message: PY_NULL,
        w_group_exceptions: PY_NULL,
        w_group_exceptions_repr: PY_NULL,
    }
}

fn alloc_typed<T: crate::lltype::GcType>(
    value: T,
    immortal: bool,
    map_slot: Option<usize>,
) -> PyObjectRef {
    if immortal {
        let obj = crate::lltype::malloc_typed(value) as PyObjectRef;
        if let Some(map_slot) = map_slot {
            exception_mapdict_init_empty(obj, map_slot);
            // The map/storage stores live in `exception_mapdict_init_empty`, not
            // this function, so the barrier stays the residual form.
            crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        }
        obj
    } else {
        alloc_exception_nursery(value, map_slot)
    }
}

/// `allocate_instance` enqueues a user finalizer after `user_setup`.
/// Pin first: the hook can collect.
fn register_user_finalizer(obj: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    crate::gc_hook::maybe_register_finalizer(crate::gc_roots::shadow_stack_get(slot));
    crate::gc_roots::shadow_stack_get(slot)
}

/// `objspace.py allocate_instance` for an exception class.
///
/// `force_extended` selects [`W_ExceptionExtended`] even for a slim `kind`
/// (exception groups). `force_user` overrides [`exc_instance_is_user_layout`]:
/// `Some(false)` on a slim kind stamps `exc_kind_to_pytype` (the vtable
/// `W_BaseExceptionGroup.descr_new` uses for an exact group class);
/// `Some(true)` stamps the extended user PyType. `None` is
/// [`exc_instance_pytype`].
#[majit_macros::dont_look_inside]
fn allocate_exception(
    kind: ExcKind,
    w_class: PyObjectRef,
    immortal: bool,
    force_extended: bool,
    force_user: Option<bool>,
) -> PyObjectRef {
    let extended = force_extended || exc_kind_uses_extended_layout(kind);
    let user = force_user.unwrap_or_else(|| exc_instance_is_user_layout(kind, w_class));
    let ob_type: *const PyType = match force_user {
        Some(false) if !exc_kind_uses_extended_layout(kind) => exc_kind_to_pytype(kind),
        _ if extended && user => &EXCEPTION_EXTENDED_USER_TYPE,
        _ if user => &BASE_EXCEPTION_USER_TYPE,
        _ if extended && exc_kind_uses_extended_layout(kind) => exc_realbase_pytype(kind),
        _ if extended => exc_kind_to_pytype(kind),
        _ => &EXCEPTION_TYPE,
    };
    // `user_setup` → `_mapdict_init_empty(w_subtype.terminator)` (`mapdict.py`)
    // only applies to a USER layout. Builtin KeyError/IndexError/ValueError
    // have `user == false`, so the map is null and `layout_header_class` returns
    // `python_class` unchanged — the shadow-stack pins around that identity
    // load are a no-op vs `objspace.py allocate_instance` for an interp-level
    // class, and they sat on every residual raise.
    let _user_roots = if user {
        Some(crate::gc_roots::push_roots())
    } else {
        None
    };
    let map_slot;
    let header_class = if user {
        let class_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(w_class);
        let w_class = crate::gc_roots::shadow_stack_get(class_slot);
        let map = if unsafe { crate::typeobject::is_type(w_class) } {
            unsafe { crate::typeobject::w_type_get_terminator(w_class) }
        } else {
            std::ptr::null()
        };
        let slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(map as crate::pyobject::PyObjectRef);
        map_slot = Some(slot);
        let w_class = crate::gc_roots::shadow_stack_get(class_slot);
        let map = crate::gc_roots::shadow_stack_get(slot) as crate::mapdict::MapRef;
        // A live USER map already holds the Python class on
        // `terminator.w_cls`. The header is `gettypefor(typeptr)`.
        let header_class = unsafe { layout_header_class(ob_type, w_class, map) };
        let header_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(header_class);
        crate::gc_roots::shadow_stack_get(header_slot)
    } else {
        map_slot = None;
        w_class
    };
    let base = w_exception_base_defaults(kind, ob_type, header_class);
    // USER `map` is NULL until `_mapdict_init_empty` after malloc (`mapdict.py`).
    let obj = if !extended && !user {
        alloc_typed(base, immortal, None)
    } else if !extended {
        alloc_typed(
            W_BaseExceptionUser {
                base,
                map: std::ptr::null(),
                storage: std::ptr::null_mut(),
            },
            immortal,
            map_slot,
        )
    } else if !user {
        alloc_typed(extended_payload(base), immortal, None)
    } else {
        alloc_typed(
            W_ExceptionExtendedUser {
                base: extended_payload(base),
                map: std::ptr::null(),
                storage: std::ptr::null_mut(),
            },
            immortal,
            map_slot,
        )
    };
    if user && !immortal {
        register_user_finalizer(obj)
    } else {
        obj
    }
}

/// Residual `ExcKind` is the tag word (`tyref_to_value_type`).
/// `FieldlessEnumArg` rebuilds it in the trampoline.
#[majit_macros::dont_look_inside(word_enums(ExcKind))]
fn w_exception_new_empty_impl(kind: ExcKind, immortal: bool) -> PyObjectRef {
    allocate_exception(kind, canonical_exc_class(kind), immortal, false, None)
}

/// `objspace.py allocate_instance` for a registered fieldless builtin class
/// that uses `typedef.py _getusercls(W_BaseException)`.
/// The caller has checked that `w_class` is the canonical class for `kind`
/// and that its instance uses the slim USER layout.
#[inline(never)]
pub fn w_exception_new_empty_builtin_user(kind: ExcKind, w_class: PyObjectRef) -> PyObjectRef {
    let roots = crate::gc_roots::push_roots();
    let class_slot = roots.pin_roots(&[w_class]);
    let map = unsafe { crate::typeobject::w_type_get_terminator(roots.get(class_slot)) };
    let map_slot = roots.pin_roots(&[map as PyObjectRef]);
    let header_class = unsafe {
        layout_header_class(
            &BASE_EXCEPTION_USER_TYPE,
            roots.get(class_slot),
            roots.get(map_slot) as crate::mapdict::MapRef,
        )
    };
    let header_slot = roots.pin_roots(&[header_class]);
    let obj = crate::lltype::malloc_typed_managed(W_BaseExceptionUser {
        base: W_BaseException {
            ob_header: PyObject {
                ob_type: &BASE_EXCEPTION_USER_TYPE,
                w_class: roots.get(header_slot),
            },
            kind,
            args_w: std::ptr::null_mut(),
            w_cause: PY_NULL,
            w_context: PY_NULL,
            w_traceback: PY_NULL,
            suppress_context: false,
            w_dict: PY_NULL,
        },
        map: std::ptr::null(),
        storage: std::ptr::null_mut(),
    });
    if obj.is_null() {
        return PY_NULL;
    }
    let obj_slot = roots.pin_roots(&[obj as PyObjectRef]);
    // `mapdict.py MapdictStorageMixin._mapdict_init_empty`: restore the
    // rooted terminator after malloc, then store the map and null storage.
    // The barrier covers a managed malloc that spilled into old generation.
    let obj = roots.get(obj_slot) as *mut W_BaseExceptionUser;
    crate::gc_hook::gc_store_write_barrier(obj as crate::gc_hook::GCREF);
    unsafe {
        (*obj).map = roots.get(map_slot) as crate::mapdict::MapRef;
        (*obj).storage = std::ptr::null_mut();
    }
    // `objspace.py allocate_instance` registers only `hasuserdel` classes.
    // `interp_exceptions.py W_BaseException` and its builtin fieldless
    // subclasses have no `__del__`, so their instances stay virtual here.
    if unsafe { crate::typeobject::w_type_get_hasuserdel(roots.get(class_slot)) } {
        register_user_finalizer(roots.get(obj_slot))
    } else {
        roots.get(obj_slot)
    }
}

/// `objspace.py allocate_instance` for a class that uses `typedef.py
/// _getusercls` of a realbase with instance fields (`W_StopIteration`,
/// `W_OSError`, ...). Every such class shares one USER type word, so the malloc
/// is a constant cluster as in [`w_exception_new_empty_builtin_user`].
#[inline(never)]
pub fn w_exception_new_empty_extended_user(kind: ExcKind, w_class: PyObjectRef) -> PyObjectRef {
    let roots = crate::gc_roots::push_roots();
    let class_slot = roots.pin_roots(&[w_class]);
    let map = unsafe { crate::typeobject::w_type_get_terminator(roots.get(class_slot)) };
    let map_slot = roots.pin_roots(&[map as PyObjectRef]);
    let header_class = unsafe {
        layout_header_class(
            &EXCEPTION_EXTENDED_USER_TYPE,
            roots.get(class_slot),
            roots.get(map_slot) as crate::mapdict::MapRef,
        )
    };
    let header_slot = roots.pin_roots(&[header_class]);
    let obj = crate::lltype::malloc_typed_managed(W_ExceptionExtendedUser {
        base: W_ExceptionExtended {
            base: W_BaseException {
                ob_header: PyObject {
                    ob_type: &EXCEPTION_EXTENDED_USER_TYPE,
                    w_class: roots.get(header_slot),
                },
                kind,
                args_w: std::ptr::null_mut(),
                w_cause: PY_NULL,
                w_context: PY_NULL,
                w_traceback: PY_NULL,
                suppress_context: false,
                w_dict: PY_NULL,
            },
            w_object: PY_NULL,
            w_start: PY_NULL,
            w_end: PY_NULL,
            w_reason: PY_NULL,
            w_encoding: PY_NULL,
            w_errno: PY_NULL,
            w_winerror: PY_NULL,
            w_strerror: PY_NULL,
            w_filename: PY_NULL,
            w_filename2: PY_NULL,
            written: -1,
            w_code: PY_NULL,
            w_value: PY_NULL,
            w_exc_name: PY_NULL,
            w_attr_obj: PY_NULL,
            w_import_path: PY_NULL,
            w_import_name_from: PY_NULL,
            w_import_msg: PY_NULL,
            w_syntax_msg: PY_NULL,
            w_syntax_filename: PY_NULL,
            w_syntax_lineno: PY_NULL,
            w_syntax_offset: PY_NULL,
            w_syntax_text: PY_NULL,
            w_syntax_end_lineno: PY_NULL,
            w_syntax_end_offset: PY_NULL,
            w_syntax_print_file_and_line: PY_NULL,
            w_syntax_metadata: PY_NULL,
            w_group_message: PY_NULL,
            w_group_exceptions: PY_NULL,
            w_group_exceptions_repr: PY_NULL,
        },
        map: std::ptr::null(),
        storage: std::ptr::null_mut(),
    });
    if obj.is_null() {
        return PY_NULL;
    }
    let obj_slot = roots.pin_roots(&[obj as PyObjectRef]);
    // `mapdict.py MapdictStorageMixin._mapdict_init_empty`: restore the
    // rooted terminator after malloc, then store the map and null storage.
    // The barrier covers a managed malloc that spilled into old generation.
    let obj = roots.get(obj_slot) as *mut W_ExceptionExtendedUser;
    crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
    unsafe {
        (*obj).map = roots.get(map_slot) as crate::mapdict::MapRef;
        (*obj).storage = std::ptr::null_mut();
    }
    // `objspace.py allocate_instance` registers only `hasuserdel` classes.
    if unsafe { crate::typeobject::w_type_get_hasuserdel(roots.get(class_slot)) } {
        register_user_finalizer(roots.get(obj_slot))
    } else {
        roots.get(obj_slot)
    }
}

/// Per-`ExcKind` class-pointer registry. Populated by
/// `pyre-interpreter::builtins::register_exc_class` during
/// `install_default_builtins`; consumed by `w_exception_new` so each
/// builtin-raised exception's `ob_header.w_class` points at the
/// specific class object (rather than the generic `EXCEPTION_TYPE`).
/// PyPy's equivalent is the `space.w_TypeError` / `space.w_ValueError`
/// / ... attributes on `ObjSpace`.
///
/// The builtin `W_TypeObject` identities and this registry are process-global.
/// A class installed by one execution-context thread must therefore be the
/// same class used to stamp and match exceptions on every other thread.
/// Registration is first-writer-wins so rebuilding a builtins dictionary
/// cannot replace a canonical class. The pointer is stored as `usize` because
/// `PyObjectRef` itself is neither `Send` nor `Sync`; builtin type objects are
/// immortal and process-global.
/// One slot per `ExcKind` variant.  Indexed by `kind as u8 as usize`,
/// so `EXC_KIND_COUNT - 1` is the largest valid index.  Public so
/// downstream crates (e.g. pyre-jit's GC init) can size per-kind
/// arrays against the same authoritative bound.  Anchored on the
/// highest-numbered variant so adding new ExcKinds at the end of the
/// enum extends the bound automatically.
pub const EXC_KIND_COUNT: usize = (ExcKind::EOFError as u8 as usize) + 1;

static EXC_CLASS_BY_KIND: [std::sync::atomic::AtomicUsize; EXC_KIND_COUNT] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; EXC_KIND_COUNT];

/// Register `cls` for `kind` if the process-global slot is empty and return
/// the canonical class selected by the first writer.
pub fn register_exc_class_for_kind(kind: ExcKind, cls: PyObjectRef) -> PyObjectRef {
    let slot = &EXC_CLASS_BY_KIND[kind as u8 as usize];
    match slot.compare_exchange(
        0,
        cls as usize,
        std::sync::atomic::Ordering::AcqRel,
        std::sync::atomic::Ordering::Acquire,
    ) {
        Ok(_) => cls,
        Err(canonical) => canonical as PyObjectRef,
    }
}

/// Reads the process-global `EXC_CLASS_BY_KIND`, a root the tracer cannot
/// type, so the JIT residualises the read.  It is elidable: a slot is written
/// once, by `register_exc_class_for_kind`'s first writer, and an instance of
/// a kind exists only after its class was registered (the internal raise paths
/// build instances of the init-time kinds only), so a read made for a live
/// instance never observes the slot's empty state.  The residual call resolves
/// its address by qualified path in `jit_trace_fnaddrs`.
///
/// `#[inline(never)]` keeps rustc from pasting the atomic `usize` load into a
/// looked-inside malloc (`error.py OperationError.setup` /
/// `operation_error_setup`): that load is an Int, and a Ptr field store of it
/// is the integer the compiled `exception_match` then dereferences.
#[inline(never)]
#[majit_macros::elidable]
pub fn lookup_exc_class_for_kind(kind: ExcKind) -> PyObjectRef {
    EXC_CLASS_BY_KIND[kind as u8 as usize].load(std::sync::atomic::Ordering::Acquire) as PyObjectRef
}

/// True when `cls` is one of the canonical process-global builtin exception
/// classes registered via `register_exc_class_for_kind` — i.e. its
/// constructor is the Rust `descr_init` (no Python `__init__`).
pub fn is_canonical_exc_class(cls: PyObjectRef) -> bool {
    !cls.is_null()
        && EXC_CLASS_BY_KIND
            .iter()
            .any(|slot| slot.load(std::sync::atomic::Ordering::Acquire) == cls as usize)
}

/// Canonical `ExcKind` for `cls` when `cls` is a registered builtin
/// exception class.  Heap subclasses are not registered and answer `None`.
///
/// The atomic slot read stays in [`lookup_exc_class_for_kind`] (`@jit.elidable`
/// on that helper, same as the process-global class table). This body is a
/// signed trip over the contiguous discriminants so the prepass lifts the
/// graph (`rpython/annotator/builtin.py` `builtin_range`).  The exclusive
/// `0..MAX + 1` is `range(MAX + 1)`; an inclusive `..=` has no `range()`
/// counterpart and leaves `RangeInclusive::next` unregistered.
// `policy.py JitPolicy.look_inside_graph` requires unroll_safe for a
// helper with a loop. This bounded scan of builtin class discriminants must
// remain visible when OperationError.setup's carrier is constructed; otherwise
// its unbound residual blocks the entire int.__new__ descent, even when the
// MemoryError arm is not taken.
#[majit_macros::unroll_safe]
pub fn kind_of_canonical_exc_class(cls: PyObjectRef) -> Option<ExcKind> {
    if cls.is_null() {
        return None;
    }
    for raw in 0..ExcKind::MAX_DISCRIMINANT + 1 {
        let kind = unsafe { std::mem::transmute::<u8, ExcKind>(raw) };
        if lookup_exc_class_for_kind(kind) == cls {
            return Some(kind);
        }
    }
    None
}

/// The canonical kind whose instance layout `cls` extends.
///
/// `typeobject.py find_best_base` picks the most derived base layout, so
/// `class VS(ValueError, StopIteration)` carries StopIteration's fields even
/// though ValueError supplies `__new__`.  Allocating by `kind` alone hands
/// `StopIteration.__init__` a slim object to write `w_value` past.
pub fn exception_layout_kind_for_class(kind: ExcKind, cls: PyObjectRef) -> ExcKind {
    if cls.is_null() {
        return kind;
    }
    let own = lookup_exc_class_for_kind(kind);
    if own.is_null() {
        return kind;
    }
    if unsafe { crate::typeobject::w_type_get_layout_ptr(cls) }
        == unsafe { crate::typeobject::w_type_get_layout_ptr(own) }
    {
        return kind;
    }
    let mut cur = cls;
    while !cur.is_null() {
        if let Some(found) = kind_of_canonical_exc_class(cur) {
            return found;
        }
        cur = unsafe { crate::typeobject::w_type_get_best_base(cur) };
    }
    kind
}

fn layout_typedef(w_type: PyObjectRef) -> *const crate::typedef::TypeDef {
    if w_type.is_null() {
        return std::ptr::null();
    }
    let layout = unsafe { crate::typeobject::w_type_get_layout_ptr(w_type) };
    if layout.is_null() {
        std::ptr::null()
    } else {
        unsafe { (*layout).typedef }
    }
}

/// Whether instances of `cls` take the layout of the canonical class of
/// `kind`: `self.layout.typedef is w_subtype.layout.typedef`
/// (`typeobject.py check_user_subclass`).
///
/// Elidable: `__bases__` assignment keeps the layout, so neither TypeDef
/// changes during the life of the two classes.
#[inline(never)]
#[majit_macros::elidable]
pub fn exc_shares_layout(kind: ExcKind, cls: PyObjectRef) -> bool {
    std::ptr::eq(
        layout_typedef(cls),
        layout_typedef(lookup_exc_class_for_kind(kind)),
    )
}

/// The `tp_new` functions of the builtin exceptions. Every class that is not
/// listed takes `BaseException_new`, also when it adds instance fields.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ExcTpNew {
    BaseException,
    MemoryError,
    OSError,
    BaseExceptionGroup,
}

/// The `tp_new` that `cls` inherits along `__base__`.
///
/// `OSError` and `BaseExceptionGroup` own a layout, which names them for
/// every subclass. `MemoryError` has the layout of `Exception`, so it is
/// searched for along the best bases.
fn exc_tp_new(cls: PyObjectRef) -> ExcTpNew {
    let typedef = layout_typedef(cls);
    if !typedef.is_null() {
        let instance_type = unsafe { (*typedef).instance_type };
        if std::ptr::eq(instance_type, &EXC_OS_ERROR_TYPE) {
            return ExcTpNew::OSError;
        }
        if std::ptr::eq(instance_type, &EXC_BASE_EXCEPTION_GROUP_LAYOUT_TYPE) {
            return ExcTpNew::BaseExceptionGroup;
        }
    }
    let memory_error = lookup_exc_class_for_kind(ExcKind::MemoryError);
    let mut cur = cls;
    while !cur.is_null() {
        if std::ptr::eq(cur, memory_error) {
            return ExcTpNew::MemoryError;
        }
        cur = unsafe { crate::typeobject::w_type_get_best_base(cur) };
    }
    ExcTpNew::BaseException
}

/// Whether the exception classes `w_self` and `cls` inherit the same `tp_new`,
/// which is what lets `w_self.__new__` allocate `cls`.
///
/// `typeobject.py check_user_subclass` compares the layout TypeDef instead.
/// That refuses `ValueError.__new__(VS)` for
/// `class VS(ValueError, StopIteration)` and accepts
/// `Exception.__new__(MemoryError)`; `tp_new_wrapper` answers the opposite for
/// both.
pub fn exc_shares_tp_new(w_self: PyObjectRef, cls: PyObjectRef) -> bool {
    exc_tp_new(w_self) == exc_tp_new(cls)
}

/// Whether `cls` reaches `w_self` along the best bases with the same layout
/// and without passing `MemoryError`. `w_self.__new__` may then allocate `cls`:
/// it is a subtype, and no class between the two brings another `tp_new`.
///
/// This answers the ordinary subclass in as many steps as it is levels away.
/// False is not a refusal; [`exc_shares_tp_new`] decides the rest.
pub fn inherits_tp_new_directly(w_self: PyObjectRef, cls: PyObjectRef) -> bool {
    if !std::ptr::eq(layout_typedef(w_self), layout_typedef(cls)) {
        return false;
    }
    let memory_error = lookup_exc_class_for_kind(ExcKind::MemoryError);
    let mut cur = cls;
    while !cur.is_null() {
        if std::ptr::eq(cur, w_self) {
            return true;
        }
        if std::ptr::eq(cur, memory_error) {
            return false;
        }
        cur = unsafe { crate::typeobject::w_type_get_best_base(cur) };
    }
    false
}

/// Allocate for `cls(...)`, where `cls` may be a heap subclass whose best
/// base owns a wider layout than the class that supplied `__new__`.
///
/// `cls` is the Python class `allocate_instance` compares against the
/// realbase. Null `cls` falls back to the canonical class of the layout kind.
#[majit_macros::dont_look_inside]
pub fn w_exception_new_empty_for_class(kind: ExcKind, cls: PyObjectRef) -> PyObjectRef {
    let layout_kind = exception_layout_kind_for_class(kind, cls);
    let w_class = if cls.is_null() {
        canonical_exc_class(layout_kind)
    } else {
        cls
    };
    allocate_exception(layout_kind, w_class, false, false, None)
}

// `space.allocate_instance(W_Unicode*Error, w_subtype)` for the exact
// class, followed by `descr_new_base_exception`'s `exc.args_w = args_w`.
//
// Looked inside, unlike [`allocate_exception`]: the type word is the one
// realbase constant, so the cluster is the `malloc(STRUCT)` shape
// `fuse_boxing_alloc` lowers to `new_with_vtable` plus one `setfield` per
// member, and the instance stays a virtual where it does not escape. The
// literal is spelled out here because that pass reads the struct and its
// field stores off one graph.
//
// `malloc_typed_managed` does not collect, so `args_w` needs no root across
// it. A full nursery spills the instance old; the creation barrier there
// remembers the `args_w` edge [`alloc_exception_nursery`] describes.
//
// `w_class` must be the canonical class of the kind: a subclass takes the
// `_getusercls` layout through [`w_exception_new_empty_for_class`].
macro_rules! unicode_error_allocator {
    ($(#[$doc:meta])* $name:ident, $layout:ident, $pytype:ident, $kind:ident) => {
        $(#[$doc])*
        pub fn $name(
            w_class: PyObjectRef,
            args_w: *mut crate::object_array::FixedObjectArray,
        ) -> PyObjectRef {
            crate::lltype::malloc_typed_managed($layout {
                base: W_ExceptionExtended {
                    base: W_BaseException {
                        ob_header: PyObject {
                            ob_type: &$pytype as *const PyType,
                            w_class,
                        },
                        kind: ExcKind::$kind,
                        args_w,
                        w_cause: PY_NULL,
                        w_context: PY_NULL,
                        w_traceback: PY_NULL,
                        suppress_context: false,
                        w_dict: PY_NULL,
                    },
                    w_object: PY_NULL,
                    w_start: PY_NULL,
                    w_end: PY_NULL,
                    w_reason: PY_NULL,
                    w_encoding: PY_NULL,
                    w_errno: PY_NULL,
                    w_winerror: PY_NULL,
                    w_strerror: PY_NULL,
                    w_filename: PY_NULL,
                    w_filename2: PY_NULL,
                    written: -1,
                    w_code: PY_NULL,
                    w_value: PY_NULL,
                    w_exc_name: PY_NULL,
                    w_attr_obj: PY_NULL,
                    w_import_path: PY_NULL,
                    w_import_name_from: PY_NULL,
                    w_import_msg: PY_NULL,
                    w_syntax_msg: PY_NULL,
                    w_syntax_filename: PY_NULL,
                    w_syntax_lineno: PY_NULL,
                    w_syntax_offset: PY_NULL,
                    w_syntax_text: PY_NULL,
                    w_syntax_end_lineno: PY_NULL,
                    w_syntax_end_offset: PY_NULL,
                    w_syntax_print_file_and_line: PY_NULL,
                    w_syntax_metadata: PY_NULL,
                    w_group_message: PY_NULL,
                    w_group_exceptions: PY_NULL,
                    w_group_exceptions_repr: PY_NULL,
                },
            }) as PyObjectRef
        }
    };
}

unicode_error_allocator!(
    /// `allocate_instance(W_UnicodeEncodeError, w_subtype)` and `exc.args_w = args_w`.
    w_unicode_encode_error_allocate,
    W_UnicodeEncodeError,
    EXC_UNICODE_ENCODE_ERROR_TYPE,
    UnicodeEncodeError
);
unicode_error_allocator!(
    /// `allocate_instance(W_UnicodeDecodeError, w_subtype)` and `exc.args_w = args_w`.
    w_unicode_decode_error_allocate,
    W_UnicodeDecodeError,
    EXC_UNICODE_DECODE_ERROR_TYPE,
    UnicodeDecodeError
);
unicode_error_allocator!(
    /// `allocate_instance(W_UnicodeTranslateError, w_subtype)` and `exc.args_w = args_w`.
    w_unicode_translate_error_allocate,
    W_UnicodeTranslateError,
    EXC_UNICODE_TRANSLATE_ERROR_TYPE,
    UnicodeTranslateError
);

/// `objspace.py StdObjSpace.allocate_instance` for a builtin exception whose
/// class word is already known. `interp_exceptions.py descr_new_base_exception`
/// (`_new`) calls this, then stores `exc.args_w` and runs `basecls.__init__`.
///
/// Looked inside: the type word is this realbase constant, so
/// `fuse_boxing_alloc` lowers to `new_with_vtable` plus one `setfield` per
/// member (same as `unicode_error_allocator`). `allocate_exception` /
/// `w_exception_new_empty_impl` pick the type word at runtime and residualise.
macro_rules! exception_setup_empty_extended {
    ($(#[$doc:meta])* $name:ident, $layout:ident, $pytype:ident, $kind:ident) => {
        $(#[$doc])*
        #[inline(never)]
        pub fn $name(w_class: PyObjectRef) -> PyObjectRef {
            crate::lltype::malloc_typed_managed($layout {
                base: W_ExceptionExtended {
                    base: W_BaseException {
                        ob_header: PyObject {
                            ob_type: &$pytype as *const PyType,
                            w_class,
                        },
                        kind: ExcKind::$kind,
                        args_w: std::ptr::null_mut(),
                        w_cause: PY_NULL,
                        w_context: PY_NULL,
                        w_traceback: PY_NULL,
                        suppress_context: false,
                        w_dict: PY_NULL,
                    },
                    w_object: PY_NULL,
                    w_start: PY_NULL,
                    w_end: PY_NULL,
                    w_reason: PY_NULL,
                    w_encoding: PY_NULL,
                    w_errno: PY_NULL,
                    w_winerror: PY_NULL,
                    w_strerror: PY_NULL,
                    w_filename: PY_NULL,
                    w_filename2: PY_NULL,
                    written: -1,
                    w_code: PY_NULL,
                    w_value: PY_NULL,
                    w_exc_name: PY_NULL,
                    w_attr_obj: PY_NULL,
                    w_import_path: PY_NULL,
                    w_import_name_from: PY_NULL,
                    w_import_msg: PY_NULL,
                    w_syntax_msg: PY_NULL,
                    w_syntax_filename: PY_NULL,
                    w_syntax_lineno: PY_NULL,
                    w_syntax_offset: PY_NULL,
                    w_syntax_text: PY_NULL,
                    w_syntax_end_lineno: PY_NULL,
                    w_syntax_end_offset: PY_NULL,
                    w_syntax_print_file_and_line: PY_NULL,
                    w_syntax_metadata: PY_NULL,
                    w_group_message: PY_NULL,
                    w_group_exceptions: PY_NULL,
                    w_group_exceptions_repr: PY_NULL,
                },
            }) as PyObjectRef
        }
    };
}

macro_rules! exception_setup_empty_extended_kind {
    ($(#[$doc:meta])* $name:ident, $layout:ident, $pytype:ident) => {
        $(#[$doc])*
        #[inline(never)]
        pub fn $name(kind: ExcKind, w_class: PyObjectRef) -> PyObjectRef {
            crate::lltype::malloc_typed_managed($layout {
                base: W_ExceptionExtended {
                    base: W_BaseException {
                        ob_header: PyObject {
                            ob_type: &$pytype as *const PyType,
                            w_class,
                        },
                        kind,
                        args_w: std::ptr::null_mut(),
                        w_cause: PY_NULL,
                        w_context: PY_NULL,
                        w_traceback: PY_NULL,
                        suppress_context: false,
                        w_dict: PY_NULL,
                    },
                    w_object: PY_NULL,
                    w_start: PY_NULL,
                    w_end: PY_NULL,
                    w_reason: PY_NULL,
                    w_encoding: PY_NULL,
                    w_errno: PY_NULL,
                    w_winerror: PY_NULL,
                    w_strerror: PY_NULL,
                    w_filename: PY_NULL,
                    w_filename2: PY_NULL,
                    written: -1,
                    w_code: PY_NULL,
                    w_value: PY_NULL,
                    w_exc_name: PY_NULL,
                    w_attr_obj: PY_NULL,
                    w_import_path: PY_NULL,
                    w_import_name_from: PY_NULL,
                    w_import_msg: PY_NULL,
                    w_syntax_msg: PY_NULL,
                    w_syntax_filename: PY_NULL,
                    w_syntax_lineno: PY_NULL,
                    w_syntax_offset: PY_NULL,
                    w_syntax_text: PY_NULL,
                    w_syntax_end_lineno: PY_NULL,
                    w_syntax_end_offset: PY_NULL,
                    w_syntax_print_file_and_line: PY_NULL,
                    w_syntax_metadata: PY_NULL,
                    w_group_message: PY_NULL,
                    w_group_exceptions: PY_NULL,
                    w_group_exceptions_repr: PY_NULL,
                },
            }) as PyObjectRef
        }
    };
}

exception_setup_empty_extended!(
    /// Empty `W_StopIteration` (`interp_exceptions.py W_StopIteration`).
    w_stop_iteration_setup_empty,
    W_StopIteration,
    EXC_STOP_ITERATION_TYPE,
    StopIteration
);
exception_setup_empty_extended!(
    /// Empty `W_AttributeError`.
    w_attribute_error_setup_empty,
    W_AttributeError,
    EXC_ATTRIBUTE_ERROR_TYPE,
    AttributeError
);
exception_setup_empty_extended!(
    /// Empty `W_SyntaxError`.
    w_syntax_error_setup_empty,
    W_SyntaxError,
    EXC_SYNTAX_ERROR_TYPE,
    SyntaxError
);
exception_setup_empty_extended!(
    /// Empty `W_SystemExit`.
    w_system_exit_setup_empty,
    W_SystemExit,
    EXC_SYSTEM_EXIT_TYPE,
    SystemExit
);
exception_setup_empty_extended!(
    /// Empty `W_UnicodeEncodeError`.
    w_unicode_encode_error_setup_empty,
    W_UnicodeEncodeError,
    EXC_UNICODE_ENCODE_ERROR_TYPE,
    UnicodeEncodeError
);
exception_setup_empty_extended!(
    /// Empty `W_UnicodeDecodeError`.
    w_unicode_decode_error_setup_empty,
    W_UnicodeDecodeError,
    EXC_UNICODE_DECODE_ERROR_TYPE,
    UnicodeDecodeError
);
exception_setup_empty_extended!(
    /// Empty `W_UnicodeTranslateError`.
    w_unicode_translate_error_setup_empty,
    W_UnicodeTranslateError,
    EXC_UNICODE_TRANSLATE_ERROR_TYPE,
    UnicodeTranslateError
);
exception_setup_empty_extended_kind!(
    /// Empty `W_ImportError` / `ModuleNotFoundError` (shared realbase).
    w_import_error_setup_empty,
    W_ImportError,
    EXC_IMPORT_ERROR_TYPE
);

/// Empty `W_OSError` / `FileNotFoundError` (shared realbase). Its STRUCT is
/// [`W_ExceptionExtended`] itself, whose published vtable is this type word.
#[inline(never)]
pub fn w_os_error_setup_empty(kind: ExcKind, w_class: PyObjectRef) -> PyObjectRef {
    crate::lltype::malloc_typed_managed(W_ExceptionExtended {
        base: W_BaseException {
            ob_header: PyObject {
                ob_type: &EXC_OS_ERROR_TYPE as *const PyType,
                w_class,
            },
            kind,
            args_w: std::ptr::null_mut(),
            w_cause: PY_NULL,
            w_context: PY_NULL,
            w_traceback: PY_NULL,
            suppress_context: false,
            w_dict: PY_NULL,
        },
        w_object: PY_NULL,
        w_start: PY_NULL,
        w_end: PY_NULL,
        w_reason: PY_NULL,
        w_encoding: PY_NULL,
        w_errno: PY_NULL,
        w_winerror: PY_NULL,
        w_strerror: PY_NULL,
        w_filename: PY_NULL,
        w_filename2: PY_NULL,
        written: -1,
        w_code: PY_NULL,
        w_value: PY_NULL,
        w_exc_name: PY_NULL,
        w_attr_obj: PY_NULL,
        w_import_path: PY_NULL,
        w_import_name_from: PY_NULL,
        w_import_msg: PY_NULL,
        w_syntax_msg: PY_NULL,
        w_syntax_filename: PY_NULL,
        w_syntax_lineno: PY_NULL,
        w_syntax_offset: PY_NULL,
        w_syntax_text: PY_NULL,
        w_syntax_end_lineno: PY_NULL,
        w_syntax_end_offset: PY_NULL,
        w_syntax_print_file_and_line: PY_NULL,
        w_syntax_metadata: PY_NULL,
        w_group_message: PY_NULL,
        w_group_exceptions: PY_NULL,
        w_group_exceptions_repr: PY_NULL,
    }) as PyObjectRef
}

exception_setup_empty_extended_kind!(
    /// Empty `W_NameError` / `UnboundLocalError` (shared realbase).
    w_name_error_setup_empty,
    W_NameError,
    EXC_NAME_ERROR_TYPE
);

/// Slim `W_BaseException` empty instance. `ob_type` is `&EXCEPTION_TYPE`;
/// `w_class` stays the argument.
///
/// Looked inside: the type word is this realbase constant, so
/// `fuse_boxing_alloc` lowers to `new_with_vtable` plus one `setfield` per
/// member (same as `exception_setup_empty_extended`). The literal is spelled
/// out here because that pass reads the struct and its field stores off one
/// graph. Field values match [`w_exception_base_defaults`], which other
/// callers still use.
#[inline(never)]
pub fn w_base_exception_setup_empty(kind: ExcKind, w_class: PyObjectRef) -> PyObjectRef {
    crate::lltype::malloc_typed_managed(W_BaseException {
        ob_header: PyObject {
            ob_type: &EXCEPTION_TYPE as *const PyType,
            w_class,
        },
        kind,
        args_w: std::ptr::null_mut(),
        w_cause: PY_NULL,
        w_context: PY_NULL,
        w_traceback: PY_NULL,
        suppress_context: false,
        w_dict: PY_NULL,
    }) as PyObjectRef
}

/// `objspace.py StdObjSpace.allocate_instance` for a builtin exception class.
/// `interp_exceptions.py descr_new_base_exception` (`_new`) is the caller:
/// `exc = space.allocate_instance(cls, w_subtype)` then `exc.args_w = args_w`.
///
/// Each arm's malloc is a realbase-constant cluster so the walker records
/// `new_with_vtable` + `setfield`. Canonical class identity is not realbase
/// storage (`interp_exceptions.py` `_new_exception`). Every `_new_exception`
/// class — fieldless `ValueError` / `TypeError` / `Exception` as well as
/// `ModuleNotFoundError` / `FileNotFoundError` / `UnboundLocalError` —
/// allocates the realbase's `_getusercls` layout plus `user_setup`.
/// [`exc_instance_is_user_layout`] makes that choice.
///
/// `#[inline(never)]` so rustc does not fold this match into `descr_new`;
/// `look_inside_graph` then records the taken-arm malloc
/// (`jtransform.py rewrite_op_malloc` / `fuse_boxing_alloc`).
#[inline(never)]
pub fn w_exception_setup_empty(kind: ExcKind, w_class: PyObjectRef) -> PyObjectRef {
    if exc_instance_is_user_layout(kind, w_class) {
        // `objspace.py allocate_instance` USER arm: `_getusercls` plus
        // `user_setup`. The two USER layouts have one type word each.
        if exc_kind_uses_extended_layout(kind) {
            return w_exception_new_empty_extended_user(kind, w_class);
        }
        return w_exception_new_empty_builtin_user(kind, w_class);
    }
    match kind {
        ExcKind::StopIteration => w_stop_iteration_setup_empty(w_class),
        ExcKind::AttributeError => w_attribute_error_setup_empty(w_class),
        ExcKind::SyntaxError => w_syntax_error_setup_empty(w_class),
        ExcKind::SystemExit => w_system_exit_setup_empty(w_class),
        ExcKind::UnicodeEncodeError => w_unicode_encode_error_setup_empty(w_class),
        ExcKind::UnicodeDecodeError => w_unicode_decode_error_setup_empty(w_class),
        ExcKind::UnicodeTranslateError => w_unicode_translate_error_setup_empty(w_class),
        ExcKind::ImportError | ExcKind::ModuleNotFoundError => {
            w_import_error_setup_empty(kind, w_class)
        }
        ExcKind::OSError | ExcKind::FileNotFoundError => w_os_error_setup_empty(kind, w_class),
        ExcKind::NameError | ExcKind::UnboundLocalError => w_name_error_setup_empty(kind, w_class),
        _ => w_base_exception_setup_empty(kind, w_class),
    }
}

/// Group allocation: `kind` stays slim (`Exception` / `BaseException`) while
/// the bytes are [`W_ExceptionExtended`] or [`W_ExceptionExtendedUser`].
///
/// `user_layout` is `w_subtype is not W_BaseExceptionGroup` after
/// `W_BaseExceptionGroup.descr_new` promotes an all-Exception payload to
/// `ExceptionGroup`. Exact `BaseExceptionGroup` passes `false` and keeps
/// `exc_kind_to_pytype(kind)` as its vtable.
#[majit_macros::dont_look_inside]
pub fn w_exception_new_empty_extended_for_class(
    kind: ExcKind,
    cls: PyObjectRef,
    user_layout: bool,
) -> PyObjectRef {
    let w_class = if cls.is_null() {
        canonical_exc_class(kind)
    } else {
        cls
    };
    allocate_exception(kind, w_class, false, true, Some(user_layout))
}

/// `interp_exceptions.py W_BaseException.descr_getargs` parity —
///
/// ```python
/// def descr_getargs(self, space):
///     return space.newtuple(self.args_w)
/// ```
///
/// Returns a new tuple for the internal list, or an empty tuple when
/// the exception was constructed without `descr_init` (`args_w` stays
/// `PY_NULL`). Each call allocates a new tuple header, so
/// `e.args is e.args` is false.
///
/// `newtuple` / `wraptuple`: length 2 is `makespecialisedtuple`. Every
/// other length is `W_TupleObject(args_w)`, which stores that array.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_args(obj: PyObjectRef) -> PyObjectRef {
    unsafe {
        let stored = (*(obj as *const W_BaseException)).args_w;
        if stored.is_null() {
            return crate::tupleobject::w_tuple_new(Vec::new());
        }
        // `wraptuple`: length 2 copies through `wraptuple2` and leaves
        // `args_w` on the exception. Every other length adopts the array.
        crate::tupleobject::wraptuple(stored as *mut crate::object_array::ItemsBlock)
    }
}

/// Build the `args_w` storage for an exception.
///
/// `FixedSizeListRepr`: one `GcArray` of `W_Root` (`ll_fixed_newlist`).
pub fn w_exception_args_new(items: &[PyObjectRef]) -> *mut crate::object_array::FixedObjectArray {
    rlist_new(items)
}

/// `interp_exceptions.py descr_new_base_exception` with no positional
/// arguments: `exc.args_w = []` (`rlist.py ll_fixed_newlist` of length 0).
/// Looked inside so `fuse_boxing_alloc` records the empty item array
/// instead of residualising [`rlist_new`].
#[inline(never)]
pub fn w_exception_args_new0() -> *mut crate::object_array::FixedObjectArray {
    unsafe {
        crate::lltype::malloc_varsize_clear::<crate::object_array::ItemsBlock>(0)
            as *mut crate::object_array::FixedObjectArray
    }
}

/// `interp_exceptions.py W_BaseException.descr_init` with one argument:
/// `rlist.py ll_fixed_newlist` followed by one item store.
#[inline(never)]
pub fn w_exception_args_new1(msg: PyObjectRef) -> *mut crate::object_array::FixedObjectArray {
    let roots = crate::gc_roots::push_roots();
    let msg_slot = roots.pin_roots(&[msg]);
    let args = unsafe { crate::lltype::malloc_varsize_clear::<crate::object_array::ItemsBlock>(1) };
    if args.is_null() {
        return std::ptr::null_mut();
    }
    let args_slot = roots.pin_roots(&[args as PyObjectRef]);
    let args = roots.get(args_slot) as *mut crate::object_array::ItemsBlock;
    // The varsize malloc collects; fill from the restored message root.
    unsafe { crate::object_array::items_block_set_ref(args, 0, roots.get(msg_slot)) };
    roots.get(args_slot) as *mut crate::object_array::FixedObjectArray
}

/// `interp_exceptions.py W_OSError._init_error` when a filename is present:
/// `self.args_w = [w_errno, w_strerror]`. `rlist.py ll_fixed_newlist` of
/// length 2 followed by two item stores.
#[inline(never)]
pub fn w_exception_args_new2(
    first: PyObjectRef,
    second: PyObjectRef,
) -> *mut crate::object_array::FixedObjectArray {
    let roots = crate::gc_roots::push_roots();
    let first_slot = roots.pin_roots(&[first, second]);
    let second_slot = first_slot + 1;
    let args = unsafe { crate::lltype::malloc_varsize_clear::<crate::object_array::ItemsBlock>(2) };
    if args.is_null() {
        return std::ptr::null_mut();
    }
    let args_slot = roots.pin_roots(&[args as PyObjectRef]);
    let args = roots.get(args_slot) as *mut crate::object_array::ItemsBlock;
    // The varsize malloc collects; fill from the restored item roots.
    unsafe { crate::object_array::items_block_set_ref(args, 0, roots.get(first_slot)) };
    unsafe { crate::object_array::items_block_set_ref(args, 1, roots.get(second_slot)) };
    roots.get(args_slot) as *mut crate::object_array::FixedObjectArray
}

/// `ll_fixed_newlist` — `malloc` the item array, including length 0.
///
/// `Arguments.__init__` fixes `arguments_w` with `make_sure_not_resized`,
/// `descr_new` stores that list on `exc.args_w`, and `descr_setargs`
/// stores `space.fixedview`. The resizable LIST header is a different
/// repr and is not allocated here.
#[majit_macros::dont_look_inside]
pub fn rlist_new(items: &[PyObjectRef]) -> *mut crate::object_array::FixedObjectArray {
    let _roots = crate::gc_roots::push_roots();
    // One call for the whole slice: it may point into a nursery array,
    // which a safepoint between two pins would move.
    let n = items.len();
    let items_base = crate::gc_roots::pin_roots(items);
    // Exact-size `malloc(ITEMARRAY, length)`, including 0.
    // `alloc_list_items_block_gc` would clamp empty to `cap.max(1)`.
    // Fill from the pinned slots, not a Vec snapshot — the block malloc
    // can collect.
    unsafe {
        crate::object_array::alloc_tuple_items_block_gc(items_base, n)
            as *mut crate::object_array::FixedObjectArray
    }
}

/// `ll_fixed_length` — `len` of the item array.
#[inline]
pub unsafe fn rlist_len(list: *mut crate::object_array::FixedObjectArray) -> usize {
    if list.is_null() {
        return 0;
    }
    unsafe { (*list).len() }
}

/// `ll_fixed_getitem_fast` for a known-in-bounds index.
#[inline]
pub unsafe fn rlist_getitem(
    list: *mut crate::object_array::FixedObjectArray,
    index: usize,
) -> PyObjectRef {
    debug_assert!(index < unsafe { rlist_len(list) });
    unsafe { (*list).as_slice()[index] }
}

/// Raw `args_w` storage for JIT field mirrors.  Unlike
/// [`w_exception_get_args`], this does not allocate the public tuple view.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_args_storage(
    obj: PyObjectRef,
) -> *mut crate::object_array::FixedObjectArray {
    unsafe { (*(obj as *const W_BaseException)).args_w }
}

/// `interp_exceptions.py W_BaseException.descr_init` /
/// `:156-157 descr_setargs` parity —
///
/// ```python
/// def descr_init(self, space, args_w):
///     self.args_w = args_w
///
/// def descr_setargs(self, space, w_newargs):
///     self.args_w = space.fixedview(w_newargs)
/// ```
///
/// Stores the fixed-size array `space.fixedview` produced.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_args(
    obj: PyObjectRef,
    args_list: *mut crate::object_array::FixedObjectArray,
) {
    unsafe {
        // The barrier precedes the store it guards, spelled as the
        // `gc_hook` call: `handle_write_barrier_setfield` then owns it in
        // a traced body and no residual call escapes the instance.
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_BaseException)).args_w = args_list;
    }
}

/// `interp_exceptions.py descr_getcause` parity —
///
/// ```python
/// def descr_getcause(self, space):
///     return self.w_cause
/// ```
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_cause(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_BaseException)).w_cause }
}

/// `interp_exceptions.py descr_setcause` parity — writes the
/// `w_cause` slot.  Type validation (None or BaseException subclass
/// instance) is enforced at the call site (`baseobjspace::setattr_str`).
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_cause(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        // Barrier precedes the store, spelled as the `gc_hook` call so
        // `drop_guarded_gc_write_barriers` / `handle_write_barrier_setfield`
        // own it in a traced body (same as `w_exception_set_args`).
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_BaseException)).w_cause = value;
    }
}

/// `interp_exceptions.py descr_getcontext` parity —
///
/// ```python
/// def descr_getcontext(self, space):
///     return self.w_context
/// ```
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_context(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_BaseException)).w_context }
}

/// `interp_exceptions.py descr_setcontext` parity — writes
/// the `w_context` slot.  Type validation lives in
/// `baseobjspace::setattr_str`.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_context(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_BaseException)).w_context = value;
    }
}

/// Direct `w_traceback` / `_application_traceback` field read. Not
/// `descr_gettraceback`.
///
/// `interp_exceptions.py descr_gettraceback` and `error.py
/// OperationError.get_traceback` are this read plus
/// `tb.frame.mark_as_escaped()`; that mark lives in
/// `pytraceback::mark_traceback_escaped`, since the frame type is not
/// visible from this crate. Callers mirroring either getter pair the two;
/// callers mirroring a direct `_application_traceback` read (printing,
/// chain trimming) use this alone.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_traceback(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_BaseException)).w_traceback }
}

/// `interp_exceptions.py descr_settraceback` parity — writes
/// the `w_traceback` slot.  Type validation lives in
/// `baseobjspace::setattr_str`.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_traceback(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        // Barrier precedes the store, spelled as the `gc_hook` call so
        // `drop_guarded_gc_write_barriers` / `handle_write_barrier_setfield`
        // own it in a traced body (same as `w_exception_set_args`;
        // `framework.py` `FrameworkGCTransformer.transform_generic_set`).
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_BaseException)).w_traceback = value;
    }
}

// W_BaseException.getdict / setdict run under PyPy's GIL
// (`pypy/module/exceptions/interp_exceptions.py`). The stripe covers a
// mutator that has dropped the GIL. Keyed on instance_getclass: exceptions move.
static EXCEPTION_DICT_LOCKS: crate::objlock::LockFamily = crate::objlock::LockFamily::new();

/// The guard is the zero word while `gil_disabled` is unpublished.
unsafe fn w_exception_dict_lock(obj: PyObjectRef) -> crate::objlock::ObjectLockGuard {
    let disabled = crate::gil_ready::gil_disabled_word();
    let lock = if disabled != 0 {
        unsafe { w_exception_dict_lock_acquire(obj) }
    } else {
        0
    };
    unsafe { crate::objlock::ObjectLockGuard::from_word(lock) }
}

/// # Safety
/// `obj` must be a live exception. The caller must release the returned handle
/// exactly once on the acquiring thread.
#[majit_macros::dont_look_inside]
unsafe fn w_exception_dict_lock_acquire(obj: PyObjectRef) -> usize {
    // Key the stripe on the class's identity hash, which survives a move of
    // the instance or of a heap class.
    EXCEPTION_DICT_LOCKS.acquire(unsafe { crate::mapdict::instance_getclass(obj) } as usize)
}

pub fn exception_dict_locks_after_fork_child() {
    EXCEPTION_DICT_LOCKS.after_fork_child();
}

/// `interp_exceptions.py getdict` parity —
///
/// ```python
/// def getdict(self, space):
///     if self.w_dict is None:
///         self.w_dict = space.newdict(instance=True)
///     return self.w_dict
/// ```
///
/// The interpreter `getdict` miss allocates through `make_instance_dict`
/// and stores with [`w_exception_install_dict`]. This helper keeps the
/// `space.newdict(instance=True)` path (`w_dict_new_instance`) for
/// callers that cannot cross into the interpreter.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_getdict(obj: PyObjectRef) -> PyObjectRef {
    unsafe {
        let existing = w_exception_peek_dict(obj);
        if !existing.is_null() {
            return existing;
        }
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(obj);
        let w_dict = crate::dictmultiobject::w_dict_new_instance();
        let dict_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(w_dict);
        w_exception_install_dict(
            crate::gc_roots::shadow_stack_get(obj_slot),
            crate::gc_roots::shadow_stack_get(dict_slot),
        )
    }
}

/// Miss tail of `interp_exceptions.py getdict`: pin, lock, recheck, store,
/// barrier. The caller has already allocated `w_dict`.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`. `w_dict` must be a live
/// dict (or null, in which case the store is still a field write).
#[inline]
pub unsafe fn w_exception_install_dict(obj: PyObjectRef, w_dict: PyObjectRef) -> PyObjectRef {
    unsafe {
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(obj);
        let dict_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(w_dict);
        let _guard = w_exception_dict_lock(crate::gc_roots::shadow_stack_get(obj_slot));
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let exc = obj as *mut W_BaseException;
        if !(*exc).w_dict.is_null() {
            return (*exc).w_dict;
        }
        (*exc).w_dict = crate::gc_roots::shadow_stack_get(dict_slot);
        exception_write_barrier(obj);
        (*exc).w_dict
    }
}

/// `descr_reduce` reads `self.w_dict` WITHOUT allocating it — returns the
/// raw slot (`PY_NULL` when unset), so a `__reduce__` over an attribute-less
/// exception does not leave behind a fresh empty instance dict.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_peek_dict(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_BaseException)).w_dict }
}

/// `interp_exceptions.py setdict` parity — writes the `w_dict`
/// slot.  The non-dict `TypeError` check lives in the caller
/// (`baseobjspace::setdict`).
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_setdict(obj: PyObjectRef, w_dict: PyObjectRef) {
    unsafe {
        // Contended stripe wait may collect: the receiver and dict are rooted across it and reloaded.
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(obj);
        let value_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(w_dict);
        let _guard = w_exception_dict_lock(crate::gc_roots::shadow_stack_get(obj_slot));
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let w_dict = crate::gc_roots::shadow_stack_get(value_slot);
        (*(obj as *mut W_BaseException)).w_dict = w_dict;
        exception_write_barrier(obj);
    }
}

/// `interp_exceptions.py descr_getsuppresscontext` parity —
///
/// ```python
/// def descr_getsuppresscontext(self, space):
///     return space.newbool(self.suppress_context)
/// ```
///
/// Returns the raw bool; the caller wraps with `w_bool_from`.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_suppress_context(obj: PyObjectRef) -> bool {
    unsafe { (*(obj as *const W_BaseException)).suppress_context }
}

/// `interp_exceptions.py descr_setsuppresscontext` parity —
/// writes the `suppress_context` slot after the caller has resolved
/// `space.bool_w(w_value)` into a Rust bool.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_suppress_context(obj: PyObjectRef, value: bool) {
    unsafe {
        (*(obj as *mut W_BaseException)).suppress_context = value;
    }
}

// ─── Unicode*Error per-class field accessors ────────────────────────
//
// `interp_exceptions.py W_UnicodeTranslateError.typedef`
// (and `:1080-1084 W_UnicodeDecodeError.typedef` /
// `:1200-1204 W_UnicodeEncodeError.typedef`) wire each field via
// `readwrite_attrproperty_w('w_object', ...)` etc.  Pyre's
// `baseobjspace::getattr_str` and `setattr` arms dispatch on the
// attribute name + ExcKind and route here.
//
// All five accessors return `space.w_None` (resolved by the caller)
// when the slot is `PY_NULL`, matching PyPy's class-default
// `w_object = None` etc. — `descr_str` checks `if self.object is
// None:` and short-circuits to `""`.

/// `interp_exceptions.py readwrite_attrproperty_w('w_object', ...)`
/// — `e.object` reader.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_object(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_object }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_object', ...)`
/// — `e.object = ...` writer.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_object(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_ExceptionExtended)).w_object = value;
    }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_start', ...)`
/// — `e.start` reader.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_start(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_start }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_start', ...)`
/// — `e.start = ...` writer.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_start(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_ExceptionExtended)).w_start = value;
    }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_end', ...)`
/// — `e.end` reader.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_end(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_end }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_end', ...)`
/// — `e.end = ...` writer.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_end(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_ExceptionExtended)).w_end = value;
    }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_reason', ...)`
/// — `e.reason` reader.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_reason(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_reason }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_reason', ...)`
/// — `e.reason = ...` writer.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_reason(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_ExceptionExtended)).w_reason = value;
    }
}

/// `interp_exceptions.py` `readwrite_attrproperty_w('w_encoding',
/// W_UnicodeDecodeError)` / `readwrite_attrproperty_w('w_encoding',
/// W_UnicodeEncodeError)` — `e.encoding` reader (Decode / Encode only;
/// Translate has no encoding field but the slot is still backed by
/// `PY_NULL`).
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_encoding(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_encoding }
}

/// `interp_exceptions.py` `readwrite_attrproperty_w('w_encoding',
/// W_UnicodeDecodeError)` / `readwrite_attrproperty_w('w_encoding',
/// W_UnicodeEncodeError)` — `e.encoding = ...` writer.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_encoding(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_ExceptionExtended)).w_encoding = value;
    }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_errno', ...)`
/// — `e.errno` reader.  `PY_NULL` means the slot was never written
/// (the `errno` getattr arm then derives the value from `args_w`).
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_errno(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_errno }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_errno', ...)`
/// — `e.errno = ...` writer.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_errno(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_errno = value;
        exception_write_barrier(obj);
    }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_winerror', ...)`
/// — `e.winerror` reader.  `PY_NULL` means no Windows error code was
/// supplied, which is every instance off Windows and the ones built from
/// an errno on it.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_winerror(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_winerror }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_winerror', ...)`
/// — `e.winerror = ...` writer.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_winerror(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_winerror = value;
        exception_write_barrier(obj);
    }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_strerror', ...)`
/// — `e.strerror` reader.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_strerror(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_strerror }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_strerror', ...)`
/// — `e.strerror = ...` writer.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_strerror(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_strerror = value;
        exception_write_barrier(obj);
    }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_filename', ...)`
/// — `e.filename` reader.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_filename(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_filename }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_filename', ...)`
/// — `e.filename = ...` writer.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_filename(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_filename = value;
        exception_write_barrier(obj);
    }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_filename2', ...)`
/// — `e.filename2` reader.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_filename2(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_filename2 }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_filename2', ...)`
/// — `e.filename2 = ...` writer.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_filename2(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_filename2 = value;
        exception_write_barrier(obj);
    }
}

/// `interp_exceptions.py W_OSError.descr_{get,set,del}_written`.
/// `-1` is the unset sentinel; the descriptor converts values before storing.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_written(obj: PyObjectRef) -> i64 {
    unsafe { (*(obj as *const W_ExceptionExtended)).written }
}

/// Store the `W_OSError.written` integer slot.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_written(obj: PyObjectRef, value: i64) {
    unsafe { (*(obj as *mut W_ExceptionExtended)).written = value };
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_code', ...)`
/// — `e.code` reader.  `PY_NULL` is the class default `None`.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_code(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_code }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_code', ...)`
/// — `e.code = ...` writer.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_code(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        // Same barrier spelling as [`w_exception_set_args`].
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_ExceptionExtended)).w_code = value;
    }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_value', ...)` —
/// `StopIteration.value` reader.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_value(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_value }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_value', ...)` —
/// `StopIteration.value = ...` writer.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_value(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        // Same barrier spelling as [`w_exception_set_args`].
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_ExceptionExtended)).w_value = value;
    }
}

/// Shared `e.name` reader for ImportError / NameError / AttributeError
/// (`readwrite_attrproperty_w('w_name', ...)`).
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_name(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_exc_name }
}

/// Shared `e.name = ...` writer for ImportError / NameError /
/// AttributeError.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_name(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        // Same barrier spelling as [`w_exception_set_args`].
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_ExceptionExtended)).w_exc_name = value;
    }
}

/// `e.obj` reader (W_AttributeError).
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_attr_obj(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_attr_obj }
}

/// `e.obj = ...` writer (W_AttributeError).
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_attr_obj(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        // Same barrier spelling as [`w_exception_set_args`].
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_ExceptionExtended)).w_attr_obj = value;
    }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_path', ...)`
/// — `e.path` reader (W_ImportError).
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_import_path(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_import_path }
}

/// `e.path = ...` writer (W_ImportError).
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_import_path(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        // Same barrier spelling as [`w_exception_set_args`].
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_ExceptionExtended)).w_import_path = value;
    }
}

/// `e.name_from` reader (W_ImportError).
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_import_name_from(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_import_name_from }
}

/// `e.name_from = ...` writer (W_ImportError).
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_import_name_from(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        // Same barrier spelling as [`w_exception_set_args`].
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_ExceptionExtended)).w_import_name_from = value;
    }
}

/// `interp_exceptions.py readwrite_attrproperty_w('w_msg', ...)`
/// — `e.msg` reader (W_ImportError).  `PY_NULL` means the slot was never
/// written (the `msg` getattr arm then derives the value from `args_w`).
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_import_msg(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_import_msg }
}

/// `e.msg = ...` writer (W_ImportError).
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_set_import_msg(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        // Same barrier spelling as [`w_exception_set_args`].
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_ExceptionExtended)).w_import_msg = value;
    }
}

/// `interp_exceptions.py W_SyntaxError.w_filename` reader.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_get_syntax_filename(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_syntax_filename }
}

/// `interp_exceptions.py W_SyntaxError.w_filename` writer.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_set_syntax_filename(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_syntax_filename = value;
        exception_write_barrier(obj);
    }
}

/// `interp_exceptions.py W_SyntaxError.w_lineno` reader.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_get_syntax_lineno(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_syntax_lineno }
}

/// `interp_exceptions.py W_SyntaxError.w_lineno` writer.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_set_syntax_lineno(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_syntax_lineno = value;
        exception_write_barrier(obj);
    }
}

/// `interp_exceptions.py W_SyntaxError.w_offset` reader.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_get_syntax_offset(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_syntax_offset }
}

/// `interp_exceptions.py W_SyntaxError.w_offset` writer.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_set_syntax_offset(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_syntax_offset = value;
        exception_write_barrier(obj);
    }
}

/// `interp_exceptions.py W_SyntaxError.w_text` reader.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_get_syntax_text(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_syntax_text }
}

/// `interp_exceptions.py W_SyntaxError.w_text` writer.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_set_syntax_text(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_syntax_text = value;
        exception_write_barrier(obj);
    }
}

/// `interp_exceptions.py W_SyntaxError.w_msg` reader.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_get_syntax_msg(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_syntax_msg }
}

/// `interp_exceptions.py W_SyntaxError.w_msg` writer.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_set_syntax_msg(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        // Same barrier spelling as [`w_exception_set_args`].
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
        (*(obj as *mut W_ExceptionExtended)).w_syntax_msg = value;
    }
}

/// `interp_exceptions.py W_SyntaxError.w_print_file_and_line` reader.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_get_syntax_print_file_and_line(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_syntax_print_file_and_line }
}

/// `interp_exceptions.py W_SyntaxError.w_print_file_and_line` writer.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_set_syntax_print_file_and_line(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_syntax_print_file_and_line = value;
        exception_write_barrier(obj);
    }
}

/// `interp_exceptions.py W_SyntaxError.w_end_lineno` reader.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_get_syntax_end_lineno(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_syntax_end_lineno }
}

/// `interp_exceptions.py W_SyntaxError.w_end_lineno` writer.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_set_syntax_end_lineno(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_syntax_end_lineno = value;
        exception_write_barrier(obj);
    }
}

/// `interp_exceptions.py W_SyntaxError.w_end_offset` reader.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_get_syntax_end_offset(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_syntax_end_offset }
}

/// `interp_exceptions.py W_SyntaxError.w_end_offset` writer.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_set_syntax_end_offset(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_syntax_end_offset = value;
        exception_write_barrier(obj);
    }
}

/// CPython 3.14 `SyntaxError._metadata` reader.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_get_syntax_metadata(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_syntax_metadata }
}

/// CPython 3.14 `SyntaxError._metadata` writer.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_set_syntax_metadata(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_syntax_metadata = value;
        exception_write_barrier(obj);
    }
}

/// `interp_group.py` `exc.w_message` reader.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_get_group_message(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_group_message }
}

/// `interp_group.py` `exc.w_message` writer.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_set_group_message(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_group_message = value;
        exception_write_barrier(obj);
    }
}

/// `interp_group.py` `exc.w_exceptions` reader.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_get_group_exceptions(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_group_exceptions }
}

/// `interp_group.py` `exc.w_exceptions` writer.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_set_group_exceptions(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_group_exceptions = value;
        exception_write_barrier(obj);
    }
}

/// Constructor-time `repr` of the sequence `descr_new` received.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_get_group_exceptions_repr(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_ExceptionExtended)).w_group_exceptions_repr }
}

/// Constructor-time `repr` of the sequence `descr_new` received.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_exception_set_group_exceptions_repr(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_ExceptionExtended)).w_group_exceptions_repr = value;
        exception_write_barrier(obj);
    }
}

/// `compile.py` `memory_error = MemoryError()` parity — module-level
/// singleton instance the JIT raises through
/// `PropagateExceptionDescr.handle_fail` when a malloc helper returns
/// NULL.  RPython allocates the singleton at translation time
/// (`exceptiondata.py get_standard_ll_exc_instance` /
/// `rclass.py get_reusable_prebuilt_instance`; `compile.py` `memory_error`
/// likewise). pyre keeps `OnceLock::get_or_init` as the accessor;
/// `install_default_builtins` calls this after `MemoryError` is
/// registered so the init closure is unreachable at OOM: the type and
/// its terminator exist, and a MiniMark max-heap breach does not
/// `malloc_typed` the instance.
///
/// Low-level only (`compile.py memory_error` /
/// `exceptiondata.py get_standard_ll_exc_instance`). The Python carrier is
/// a fresh `OperationError(w_MemoryError, w_None)`
/// (`pyopcode.py handle_asynchronous_error`).
///
/// Stored as `usize` because `PyObjectRef` is `*mut PyObject`, which is
/// neither `Send` nor `Sync` — `OnceLock<usize>` is the standard escape
/// hatch.  The `W_BaseException` lives forever: it is cached in the
/// GC-invisible `OnceLock` and baked into JIT constant pools, so it must
/// stay immortal (`w_exception_new_prebuilt_immortal`), never GC-swept.
pub fn memory_error_singleton() -> PyObjectRef {
    *MEMORY_ERROR_SINGLETON
        .get_or_init(|| w_exception_new_prebuilt_immortal(ExcKind::MemoryError) as usize)
        as PyObjectRef
}

/// The prebuilt singleton when startup has already materialized it.
///
/// Reads the cell only (`OnceLock::get`); does not allocate. None means
/// the accessor's init closure has not run yet.
pub fn memory_error_singleton_prebuilt() -> Option<PyObjectRef> {
    MEMORY_ERROR_SINGLETON.get().map(|&raw| raw as PyObjectRef)
}

static MEMORY_ERROR_SINGLETON: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// `exceptiondata.py ExceptionData.get_standard_ll_exc_instance` for the
/// low-level MemoryError cell (`compile.py memory_error`) when startup has
/// already filled it. Null before that.
///
/// `@jit.elidable`: the cell is written once and never relocated. A
/// look-inside `runtime_ops::is_standard_ll_memory_error_value` ptr-eq against
/// the baked constant (`rewrite.py _optimize_oois_ooisnot`) folds a virtual
/// exception to false without forcing the box; the true arm residualizes
/// `take_owed_memory_error`.
#[majit_macros::elidable_cannot_raise]
pub fn standard_ll_memory_error_instance() -> PyObjectRef {
    memory_error_singleton_prebuilt().unwrap_or(std::ptr::null_mut())
}

/// Residual-call exception publisher: the same write
/// `runtime_ops::jit_publish_residual_error` performs (`BH_LAST_EXC_VALUE`
/// plus the raiser that fills backend `JIT_EXC_VALUE`).
///
/// pyre-object cannot name those cells (no majit-backend / majit-metainterp
/// dependency). `register_jit_exc_raiser` installs this hook so rstr helpers
/// raise through that existing pair instead of a parallel channel.
type ResidualExcPublisher = extern "C" fn(i64);
majit_gc::oncelock_fn_static!(
    static RESIDUAL_EXC_PUBLISHER: std::sync::OnceLock<ResidualExcPublisher>
);

pub fn register_residual_exc_publisher(f: ResidualExcPublisher) {
    let _ = RESIDUAL_EXC_PUBLISHER.set(f);
}

/// Convert an exception-cell word into the application-level exception value
/// returned by [`rpyexc_fetch`].  The interpreter installs
/// `error::exc_cell_w_value`; this lower object-space crate cannot name the
/// `PyErrorObject` carrier directly.
type ResidualExcValueConverter = extern "C" fn(PyObjectRef) -> PyObjectRef;
majit_gc::oncelock_fn_static!(
    static RESIDUAL_EXC_VALUE_CONVERTER: std::sync::OnceLock<ResidualExcValueConverter>
);

pub fn register_residual_exc_value_converter(f: ResidualExcValueConverter) {
    let _ = RESIDUAL_EXC_VALUE_CONVERTER.set(f);
}

/// Non-destructive read of the residual-call exception word
/// (`llmodel.py` `pos_exc_value` / `rpyexc_occurred`). The compiled
/// `GUARD_NO_EXCEPTION` path resets the backend cell
/// (`assembler.py` `_store_and_reset_exception`); peek that cell so a
/// consumed raise is not a leftover for the next dict probe.
///
/// Last-writer-wins: interpreter tests install a `BH_LAST_EXC_VALUE` peek
/// first, and `install_jit_call_bridge` then points at the backend cell.
type ResidualExcWordFn = extern "C" fn() -> i64;
static RESIDUAL_EXC_PEEK: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());
static RESIDUAL_EXC_FETCH: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

fn store_residual_exc_word_fn(slot: &std::sync::atomic::AtomicPtr<()>, f: ResidualExcWordFn) {
    slot.store(
        f as *const () as *mut (),
        std::sync::atomic::Ordering::Release,
    );
}

#[majit_macros::no_random_effects_on_gcobjs]
fn load_residual_exc_word_fn(slot: &std::sync::atomic::AtomicPtr<()>) -> Option<ResidualExcWordFn> {
    let p = slot.load(std::sync::atomic::Ordering::Acquire);
    if p.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute::<*mut (), ResidualExcWordFn>(p) })
    }
}

pub fn register_residual_exc_peek(f: ResidualExcWordFn) {
    store_residual_exc_word_fn(&RESIDUAL_EXC_PEEK, f);
}

pub fn register_residual_exc_fetch(f: ResidualExcWordFn) {
    store_residual_exc_word_fn(&RESIDUAL_EXC_FETCH, f);
}

/// Interpreter-test fallback: do not replace a production backend peek
/// `install_jit_call_bridge` already installed.
pub fn register_residual_exc_peek_if_unset(f: ResidualExcWordFn) {
    let _ = RESIDUAL_EXC_PEEK.compare_exchange(
        std::ptr::null_mut(),
        f as *const () as *mut (),
        std::sync::atomic::Ordering::AcqRel,
        std::sync::atomic::Ordering::Acquire,
    );
}

pub fn register_residual_exc_fetch_if_unset(f: ResidualExcWordFn) {
    let _ = RESIDUAL_EXC_FETCH.compare_exchange(
        std::ptr::null_mut(),
        f as *const () as *mut (),
        std::sync::atomic::Ordering::AcqRel,
        std::sync::atomic::Ordering::Acquire,
    );
}

/// `exceptiontransform.py` `rpyexc_raise`: write the one ll exception
/// state. Production dual-writes `BH_LAST_EXC_VALUE` and the backend
/// `JIT_EXC_VALUE` through the publisher `register_jit_exc_raiser`
/// installs.
#[majit_macros::dont_look_inside]
pub extern "C" fn rpyexc_raise(obj: PyObjectRef) {
    std::hint::black_box(7u32);
    if let Some(publish) = RESIDUAL_EXC_PUBLISHER.get() {
        publish(obj as i64);
    }
}

/// `exceptiontransform.py` `rpyexc_occurred`.
///
/// `dont_look_inside`: the installed cell has no extractable graph
/// (`has_hash_str_hook`). Distinct `black_box` datum so the residual
/// fnaddr is not folded onto a sibling predicate.
///
/// The installed cell is called from this body, not from a closure, so
/// the GC root analysis sees the indirect call inside this wrapper and
/// resolves it to its closed family (`HOOK_CALL_FAMILIES`).
#[majit_macros::dont_look_inside]
pub extern "C" fn rpyexc_occurred() -> bool {
    std::hint::black_box(8u32);
    match load_residual_exc_word_fn(&RESIDUAL_EXC_PEEK) {
        Some(peek) => peek() != 0,
        None => false,
    }
}

/// `exceptiontransform.py` `rpyexc_fetch_exception` / `rpyexc_clear`.
/// Returns null when no exception is pending (unlike the MemoryError
/// fallback on the interpreter's allocation path).
#[majit_macros::dont_look_inside]
pub extern "C" fn rpyexc_fetch() -> PyObjectRef {
    std::hint::black_box(9u32);
    rpyexc_value(rpyexc_fetch_exception())
}

/// Fetch the carrier itself, before OperationError.get_w_value. A checked
/// handler propagates that same exception, including its traceback.
pub fn rpyexc_fetch_exception() -> PyObjectRef {
    match load_residual_exc_word_fn(&RESIDUAL_EXC_FETCH) {
        Some(fetch) => fetch() as PyObjectRef,
        None => std::ptr::null_mut(),
    }
}

/// Convert the word already consumed by the handler. The JIT receives
/// it from the exception link (flatten.py insert_renamings).
#[majit_macros::dont_look_inside]
pub extern "C" fn rpyexc_value(value: PyObjectRef) -> PyObjectRef {
    match RESIDUAL_EXC_VALUE_CONVERTER.get() {
        Some(convert) if !value.is_null() => convert(value),
        _ => value,
    }
}

#[cfg(test)]
thread_local! {
    static TEST_RPYEXC: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
extern "C" fn test_rpyexc_raise(value: i64) {
    TEST_RPYEXC.with(|cell| cell.set(value));
}

#[cfg(test)]
extern "C" fn test_rpyexc_peek() -> i64 {
    TEST_RPYEXC.with(|cell| cell.get())
}

#[cfg(test)]
extern "C" fn test_rpyexc_fetch() -> i64 {
    TEST_RPYEXC.with(|cell| cell.replace(0))
}

/// Install a process-local rpyexc cell for `pyre-object` lib tests that
/// never reach `register_jit_exc_raiser`. The value is thread-local so
/// parallel `#[test]` threads do not share a raise.
#[cfg(test)]
pub fn install_test_rpyexc() {
    let _ = memory_error_singleton();
    let _ = RESIDUAL_EXC_PUBLISHER.set(test_rpyexc_raise);
    register_residual_exc_peek(test_rpyexc_peek);
    register_residual_exc_fetch(test_rpyexc_fetch);
}

/// Raise MemoryError from a residual helper that is about to return null.
///
/// `rstr.py` `LLHelpers.ll_strconcat` / `ll_str_mul` and `ll_str.py`
/// `ll_int2dec` raise MemoryError synchronously (`mallocstr` / `ovfcheck`).
/// `exceptiontransform.py` carries that in the one ll exception state; the
/// JIT reads it after a residual call (`llmodel.py` `_store_exception`,
/// `pyjitpl.py` `handle_possible_exception`).
///
/// [`rpyexc_raise`] of the prebuilt instance, whose publisher stores the
/// paired low-level carrier into `JIT_EXC_VALUE` / `BH_LAST_EXC_VALUE`. This
/// runs after a refused allocation, so it reads the instance startup made
/// (`exceptiondata.py get_standard_ll_exc_instance`) and never makes one.
/// Before that, or with no publisher, do nothing: the
/// null return is the interpreter's carrier (`runtime_ops::obj_or_memory_error`).
///
/// `dont_look_inside`: the installed publisher has no extractable graph, as
/// in [`rpyexc_raise`].
#[majit_macros::dont_look_inside]
pub fn publish_memory_error() {
    let w_memory_error = standard_ll_memory_error_instance();
    if !w_memory_error.is_null() {
        rpyexc_raise(w_memory_error);
    }
}

/// Raise OverflowError from a residual helper that is about to return a dummy.
///
/// `rbigint.toint` raises bare OverflowError (`rpython/rlib/rbigint.py`).
/// Same publisher channel as [`publish_memory_error`]: the empty prebuilt
/// instance (`rtyper/exceptiondata.py get_standard_ll_exc_instance`).
pub fn publish_overflow_error() {
    if let Some(publish) = RESIDUAL_EXC_PUBLISHER.get() {
        publish(standard_exc_instance(ExcKind::OverflowError) as i64);
    }
}

/// `rbigint.divmod` / `int_divmod` / `_divrem` raise bare ZeroDivisionError
/// (`rpython/rlib/rbigint.py`). Same publisher channel as [`publish_overflow_error`].
pub fn publish_zero_division_error() {
    if let Some(publish) = RESIDUAL_EXC_PUBLISHER.get() {
        publish(standard_exc_instance(ExcKind::ZeroDivisionError) as i64);
    }
}

static STANDARD_EXC_INSTANCES: [std::sync::OnceLock<usize>; EXC_KIND_COUNT] =
    [const { std::sync::OnceLock::new() }; EXC_KIND_COUNT];

/// Visit every immortal exception singleton that has actually been created.
///
/// The singletons themselves are `malloc_typed` and outlive every collection,
/// but the `args_w` / `w_traceback` / `w_context` a raise attaches to them are
/// ordinary GC-managed objects. Because the holder is not managed, neither the
/// write barrier nor major seeding reaches those children, so they survive only
/// while some raw carrier happens to be parked on the singleton. Enumerating
/// them here lets a root walker forward the children per object instead.
///
/// Only initialized slots are reported — reading through `get()` never forces
/// an allocation, which must not happen from inside a collection.
pub fn for_each_immortal_exception_singleton(mut visit: impl FnMut(PyObjectRef)) {
    if let Some(&raw) = MEMORY_ERROR_SINGLETON.get() {
        visit(raw as PyObjectRef);
    }
    for slot in STANDARD_EXC_INSTANCES.iter() {
        if let Some(&raw) = slot.get() {
            visit(raw as PyObjectRef);
        }
    }
    if let Ok(table) = PREBUILT_EXC_WITH_MESSAGE.lock() {
        for (_, _, raw) in table.iter() {
            visit(*raw as PyObjectRef);
        }
    }
}

/// `rpython/rtyper/exceptiondata.py get_standard_ll_exc_instance`
/// parity — return the reusable prebuilt instance for `kind`.  RPython's
/// `r_inst.get_reusable_prebuilt_instance()` materialises a single
/// instance per classdef at rtyper construction time and reuses it for
/// every `flatten.py self.emitline("raise", c)` call site (the
/// `_ovf` direct raise path).
///
/// Pyre allocates per `ExcKind` lazily on first access; the resulting
/// pointer is valid for the lifetime of the process and stable across
/// calls so a JIT'd constant pool can carry it as an immediate pointer.
/// Same `OnceLock<usize>` escape hatch as `memory_error_singleton`
/// because `PyObjectRef` is neither `Send` nor `Sync`.
pub fn standard_exc_instance(kind: ExcKind) -> PyObjectRef {
    let slot = &STANDARD_EXC_INSTANCES[kind as u8 as usize];
    *slot.get_or_init(|| w_exception_new_prebuilt_immortal(kind) as usize) as PyObjectRef
}

/// Identify an already-materialised reusable exception instance without
/// creating any missing singleton.
///
/// `rpython/rtyper/exceptiondata.py ExceptionData.get_standard_ll_exc_instance`
/// stores one reusable prebuilt instance on each `InstanceRepr`. `get()` is
/// required here: discovering the value must never allocate.
pub fn standard_exc_instance_kind_prebuilt(value: PyObjectRef) -> Option<ExcKind> {
    STANDARD_EXC_INSTANCES.iter().find_map(|slot| {
        slot.get()
            .filter(|&&raw| raw == value as usize)
            .map(|_| unsafe { w_exception_get_kind(value) })
    })
}

static PREBUILT_EXC_WITH_MESSAGE: std::sync::Mutex<Vec<(u8, String, usize)>> =
    std::sync::Mutex::new(Vec::new());

/// Immortal exception instance with one text argument.
///
/// Empty `message` is [`standard_exc_instance`]. A repeated `(kind, message)`
/// returns the same object. The instance (`w_exception_new_prebuilt_immortal`),
/// its `args_w` `GcArray(OBJECTPTR)` (`alloc_tuple_items_block_immortal`),
/// and the message string (`w_str_from_wtf8_immortal`) are prebuilts:
/// `rpython/rtyper/exceptiondata.py` `get_standard_ll_exc_instance` /
/// `rpython/memory/gc/base.py` `init_gc_object_immortal` objects have no
/// nursery life, so loading a jitcode constant does not collect.
/// [`for_each_immortal_exception_singleton`] still visits the instance so a
/// `w_traceback` / `w_context` a later raise attaches stays reachable.
pub fn prebuilt_exception_with_message(kind: ExcKind, message: &str) -> PyObjectRef {
    if message.is_empty() {
        return standard_exc_instance(kind);
    }
    if let Some((_, _, raw)) = PREBUILT_EXC_WITH_MESSAGE
        .lock()
        .unwrap()
        .iter()
        .find(|(k, text, _)| *k == kind as u8 && text == message)
    {
        return *raw as PyObjectRef;
    }
    let exc = w_exception_new_prebuilt_immortal(kind);
    let text = crate::unicodeobject::w_str_from_wtf8_immortal(Wtf8Buf::from(message));
    let args = unsafe {
        crate::object_array::alloc_tuple_items_block_immortal(&[text])
            as *mut crate::object_array::FixedObjectArray
    };
    unsafe { w_exception_set_args(exc, args) };
    PREBUILT_EXC_WITH_MESSAGE
        .lock()
        .unwrap()
        .push((kind as u8, message.to_string(), exc as usize));
    exc
}

/// Check if an object is an exception instance.
///
/// Uses `ll_isinstance` against the `BaseException` root
/// (`EXCEPTION_TYPE`); every per-kind exception `PyType` is registered
/// as a descendant via `all_foreign_pytypes`, so the
/// `subclassrange_{min,max}` check (`rclass.py ll_issubclass`) matches
/// every subclass without pointer-identity coupling.
///
/// Subclass ranges are stamped by interpreter/JIT startup before Python runs,
/// matching RPython's rtyper-time initialization.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
#[inline]
pub unsafe fn is_exception(obj: PyObjectRef) -> bool {
    // rclass.py ll_isinstance reads the once-published vtable directly.
    unsafe { ll_isinstance(obj, &EXCEPTION_TYPE) }
}

/// Get the exception kind tag.
///
/// # Safety
/// `obj` must point to a valid `W_BaseException`.
#[inline]
pub unsafe fn w_exception_get_kind(obj: PyObjectRef) -> ExcKind {
    unsafe { (*(obj as *const W_BaseException)).kind }
}

/// The raw tag byte, read without interpreting it as an `ExcKind`.
///
/// # Safety
/// `obj` must be non-null and point to at least
/// `offset_of!(W_BaseException, kind) + 1` readable bytes.
#[inline]
pub unsafe fn w_exception_kind_byte(obj: PyObjectRef) -> u8 {
    unsafe {
        std::ptr::addr_of!((*(obj as *const W_BaseException)).kind)
            .cast::<u8>()
            .read()
    }
}

/// `w_exception_get_kind` for a value whose provenance is not proven — a raw
/// resume word handed back by the blackhole, say.
///
/// `blackhole.py _exit_frame_with_exception` casts its value to
/// GCREF and every later classification runs through a genuine class lookup
/// (`bh_classof` / `space.exception_match`, i.e. the `rclass.py ll_issubclass`
/// subclass ranges).  Pyre reads a `#[repr(u8)]` tag out of the object
/// instead, which turns a bad value into an out-of-range index into a
/// bounds-check-free jump table (`ExcKind::MAX_DISCRIMINANT`).  This restores
/// the class check in front of the tag read: `is_exception` is the
/// `ll_isinstance` port.
///
/// The class check runs *before* the tag range check. `kind` is a tail field
/// past `ob_header`, so reading it out of a value that is not an exception can
/// read past the object — `W_NoneObject` is a bare header and ends exactly
/// where `kind` starts. `ob_type` sits at offset 0, so the class check needs
/// only the header to be readable, and once `is_exception` holds the object is
/// a `W_BaseException` and the tag load is in bounds. The range check stays
/// after it because the class check does not prove the byte is a live
/// discriminant, and that byte is what indexes the jump table.
///
/// The screens stop at the shape of `ob_type`: they do not prove it addresses
/// a live type. `is_exception` reads the subclass range through it, so an
/// aligned non-null word that is not a type header still faults. Proving it
/// would need a heap-membership test, and the only one available (`is_tracked`)
/// runs as a `gc_op`, which asserts GIL ownership and takes the reentry guard —
/// neither is something a classification on the blackhole resume path may take
/// on. The caller's contract carries that obligation instead.
///
/// # Safety
/// `obj` must be null or point to at least `size_of::<PyObject>()` readable
/// bytes, and its `ob_type` must be null or address a readable type header.
#[inline]
pub unsafe fn w_exception_kind_checked(obj: PyObjectRef) -> Option<ExcKind> {
    // Every screen below precedes the dereference it protects, so that a value
    // which is not an object at all is rejected rather than faulting:
    // alignment before the `ob_type` load, `ob_type`'s own shape before
    // `ll_issubclass` reads the subclass range through it, and the class
    // before the tail-field tag load.
    if obj.is_null() || !(obj as usize).is_multiple_of(align_of::<W_BaseException>()) {
        return None;
    }
    let ob_type = unsafe { (*obj).ob_type };
    if ob_type.is_null()
        || !(ob_type as usize).is_multiple_of(align_of::<crate::pyobject::PyType>())
    {
        return None;
    }
    if !unsafe { is_exception(obj) } {
        return None;
    }
    if unsafe { w_exception_kind_byte(obj) } > ExcKind::MAX_DISCRIMINANT {
        return None;
    }
    Some(unsafe { w_exception_get_kind(obj) })
}

/// Reads the caught exception's `kind` discriminant as an integer, the
/// residual-callable twin of `w_exception_get_kind`.  The tracer cannot
/// model the raw pointer read, so the JIT residualises the call rather than
/// tracing into it (`@dont_look_inside`); the residual resolves its address
/// by qualified path in `jit_trace_fnaddrs`.  A non-inline standalone graph
/// (unlike the `#[inline]` accessor) is what the census residualises.
#[majit_macros::dont_look_inside]
#[expect(
    clippy::not_unsafe_ptr_arg_deref,
    reason = "PyObjectRef is a GC-managed VM handle whose validity is established at the interpreter boundary; this item is the safe object-space facade"
)]
pub fn exc_kind_discriminant(evalue: PyObjectRef) -> i64 {
    // Safety: `evalue` is a valid `W_BaseException` (the caught exception).
    unsafe { w_exception_get_kind(evalue) as i64 }
}

/// Get the Python type name string for an ExcKind.
pub fn exc_kind_name(kind: ExcKind) -> &'static str {
    match kind {
        ExcKind::BaseException => "BaseException",
        ExcKind::Exception => "Exception",
        ExcKind::TypeError => "TypeError",
        ExcKind::ValueError => "ValueError",
        ExcKind::ZeroDivisionError => "ZeroDivisionError",
        ExcKind::NameError => "NameError",
        ExcKind::UnboundLocalError => "UnboundLocalError",
        ExcKind::IndexError => "IndexError",
        ExcKind::KeyError => "KeyError",
        ExcKind::AttributeError => "AttributeError",
        ExcKind::RuntimeError => "RuntimeError",
        ExcKind::StopIteration => "StopIteration",
        ExcKind::StopAsyncIteration => "StopAsyncIteration",
        ExcKind::OverflowError => "OverflowError",
        ExcKind::ArithmeticError => "ArithmeticError",
        ExcKind::ImportError => "ImportError",
        ExcKind::ModuleNotFoundError => "ModuleNotFoundError",
        ExcKind::NotImplementedError => "NotImplementedError",
        ExcKind::AssertionError => "AssertionError",
        ExcKind::ReferenceError => "ReferenceError",
        ExcKind::GeneratorExit => "GeneratorExit",
        ExcKind::RecursionError => "RecursionError",
        ExcKind::OSError => "OSError",
        ExcKind::FileNotFoundError => "FileNotFoundError",
        ExcKind::UnicodeDecodeError => "UnicodeDecodeError",
        ExcKind::UnicodeEncodeError => "UnicodeEncodeError",
        ExcKind::SystemExit => "SystemExit",
        ExcKind::MemoryError => "MemoryError",
        ExcKind::SystemError => "SystemError",
        ExcKind::EOFError => "EOFError",
        ExcKind::LookupError => "LookupError",
        ExcKind::UnicodeError => "UnicodeError",
        ExcKind::UnicodeTranslateError => "UnicodeTranslateError",
        ExcKind::SyntaxError => "SyntaxError",
        ExcKind::BufferError => "BufferError",
    }
}

/// Check if `exc_kind` matches `type_name`, considering Python's
/// exception hierarchy (e.g. ZeroDivisionError is-a ArithmeticError
/// is-a Exception is-a BaseException).
pub fn exc_kind_matches(kind: ExcKind, type_name: &str) -> bool {
    if type_name == "BaseException" {
        return true;
    }
    if type_name == "Exception" {
        return !matches!(
            kind,
            ExcKind::BaseException | ExcKind::GeneratorExit | ExcKind::SystemExit
        );
    }
    if type_name == "ArithmeticError" {
        return matches!(
            kind,
            ExcKind::ArithmeticError | ExcKind::ZeroDivisionError | ExcKind::OverflowError
        );
    }
    if type_name == "RuntimeError" {
        return matches!(kind, ExcKind::RuntimeError | ExcKind::RecursionError);
    }
    if type_name == "NameError" {
        return matches!(kind, ExcKind::NameError | ExcKind::UnboundLocalError);
    }
    // ImportError hierarchy — ModuleNotFoundError is-a ImportError.
    if type_name == "ImportError" {
        return matches!(kind, ExcKind::ImportError | ExcKind::ModuleNotFoundError);
    }
    // OSError hierarchy — FileNotFoundError is-a OSError is-a Exception.
    // IOError / EnvironmentError are aliases for OSError in Python 3.
    if type_name == "OSError" || type_name == "IOError" || type_name == "EnvironmentError" {
        return matches!(kind, ExcKind::OSError | ExcKind::FileNotFoundError);
    }
    // Unicode errors are subclasses of UnicodeError which is a
    // subclass of ValueError, so "ValueError" matches everything in
    // the UnicodeError subtree too.
    if type_name == "ValueError" {
        return matches!(
            kind,
            ExcKind::ValueError
                | ExcKind::UnicodeError
                | ExcKind::UnicodeDecodeError
                | ExcKind::UnicodeEncodeError
                | ExcKind::UnicodeTranslateError
        );
    }
    if type_name == "UnicodeError" {
        return matches!(
            kind,
            ExcKind::UnicodeError
                | ExcKind::UnicodeDecodeError
                | ExcKind::UnicodeEncodeError
                | ExcKind::UnicodeTranslateError
        );
    }
    // LookupError is the intermediate parent of IndexError and KeyError
    // (`interp_exceptions.py` `W_LookupError`).
    if type_name == "LookupError" {
        return matches!(
            kind,
            ExcKind::LookupError | ExcKind::IndexError | ExcKind::KeyError
        );
    }
    exc_kind_name(kind) == type_name
}

/// Convert a Python exception type name to an ExcKind.
pub fn exc_kind_from_name(name: &str) -> Option<ExcKind> {
    match name {
        "BaseException" => Some(ExcKind::BaseException),
        "Exception" => Some(ExcKind::Exception),
        "TypeError" => Some(ExcKind::TypeError),
        "ValueError" => Some(ExcKind::ValueError),
        "ZeroDivisionError" => Some(ExcKind::ZeroDivisionError),
        "NameError" => Some(ExcKind::NameError),
        "UnboundLocalError" => Some(ExcKind::UnboundLocalError),
        "IndexError" => Some(ExcKind::IndexError),
        "KeyError" => Some(ExcKind::KeyError),
        "AttributeError" => Some(ExcKind::AttributeError),
        "RuntimeError" => Some(ExcKind::RuntimeError),
        "StopIteration" => Some(ExcKind::StopIteration),
        "StopAsyncIteration" => Some(ExcKind::StopAsyncIteration),
        "OverflowError" => Some(ExcKind::OverflowError),
        "ArithmeticError" => Some(ExcKind::ArithmeticError),
        "ImportError" => Some(ExcKind::ImportError),
        "ModuleNotFoundError" => Some(ExcKind::ModuleNotFoundError),
        "NotImplementedError" => Some(ExcKind::NotImplementedError),
        "AssertionError" => Some(ExcKind::AssertionError),
        "ReferenceError" => Some(ExcKind::ReferenceError),
        "GeneratorExit" => Some(ExcKind::GeneratorExit),
        // `rpython/rlib/rstackovf.py StackOverflow` is a
        // `RuntimeError` subclass that RPython's rtyper synthesizes
        // catch/convert code for; `rpython/annotator/exception.py:3`
        // lists `_StackOverflow` in the standard set so
        // `get_standard_ll_exc_instance_by_class` has a prebuilt
        // instance for it.  Pyre doesn't have an LL-side StackOverflow
        // class — the stack-check slowpath raises a Python-level
        // `RecursionError` directly (`eval.rs stack_check_slow
        // path → pos_exception()`) — so we alias the RPython name to
        // pyre's `RecursionError` ExcKind: every consumer that looks
        // up the standard pointer receives the singleton instance
        // whose `kind` is the user-visible class, matching what user
        // code would catch.
        "RecursionError" | "_StackOverflow" | "StackOverflow" => Some(ExcKind::RecursionError),
        "OSError" | "IOError" | "EnvironmentError" => Some(ExcKind::OSError),
        "FileNotFoundError" => Some(ExcKind::FileNotFoundError),
        "UnicodeDecodeError" => Some(ExcKind::UnicodeDecodeError),
        "UnicodeEncodeError" => Some(ExcKind::UnicodeEncodeError),
        "SystemExit" => Some(ExcKind::SystemExit),
        "MemoryError" => Some(ExcKind::MemoryError),
        "SystemError" => Some(ExcKind::SystemError),
        "EOFError" => Some(ExcKind::EOFError),
        "LookupError" => Some(ExcKind::LookupError),
        "UnicodeError" => Some(ExcKind::UnicodeError),
        "UnicodeTranslateError" => Some(ExcKind::UnicodeTranslateError),
        "SyntaxError" => Some(ExcKind::SyntaxError),
        "BufferError" => Some(ExcKind::BufferError),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The standalone pyre-object test binary does not run interpreter startup.
    fn seed_subclass_ranges() {
        crate::pyobject::ensure_object_subclass_ranges_initialized();
    }

    /// A byte that is not a live discriminant must not reach `kind_from_exc`:
    /// that match has no wildcard arm, so an out-of-range byte indexes a
    /// bounds-check-free jump table.
    ///
    /// The subject is a stack copy of a real exception, so it clears the
    /// alignment and class screens and the tag range is the gate under test.
    /// A `[u8; N]` buffer would not: its alignment is 1 and its header is
    /// null, so either of the earlier screens could be the one that rejects.
    #[test]
    fn test_kind_checked_rejects_out_of_range_tag() {
        seed_subclass_ranges();
        let live = w_exception_new(ExcKind::ValueError, "bad value");
        let mut copy: W_BaseException = unsafe { std::ptr::read(live as *const W_BaseException) };
        let obj = std::ptr::addr_of_mut!(copy) as PyObjectRef;
        assert_eq!(
            unsafe { w_exception_kind_checked(obj) },
            Some(ExcKind::ValueError),
            "the copy must pass every screen before the tag is corrupted"
        );
        let tag = std::ptr::addr_of_mut!(copy.kind).cast::<u8>();
        for raw in [ExcKind::MAX_DISCRIMINANT + 1, 128, 160, u8::MAX] {
            unsafe { tag.write(raw) };
            assert_eq!(
                unsafe { w_exception_kind_checked(obj) },
                None,
                "tag byte {raw} must be rejected"
            );
        }
    }

    /// The class screen rejects a word whose header is not an exception type
    /// without ever loading the tail field the tag lives in.
    #[test]
    fn test_kind_checked_rejects_non_exception_header() {
        seed_subclass_ranges();
        let buf = [0usize; std::mem::size_of::<W_BaseException>() / 8];
        assert_eq!(
            unsafe { w_exception_kind_checked(buf.as_ptr() as PyObjectRef) },
            None
        );
        assert_eq!(
            unsafe { w_exception_kind_checked(crate::noneobject::w_none()) },
            None
        );
    }

    #[test]
    fn test_kind_checked_accepts_real_exception() {
        seed_subclass_ranges();
        for kind in [ExcKind::ValueError, ExcKind::EOFError] {
            let obj = w_exception_new(kind, "bad value");
            assert_eq!(unsafe { w_exception_kind_checked(obj) }, Some(kind));
        }
        assert_eq!(
            unsafe { w_exception_kind_checked(std::ptr::null_mut()) },
            None
        );
    }

    #[test]
    fn test_exc_kind_matches_hierarchy() {
        assert!(exc_kind_matches(
            ExcKind::ZeroDivisionError,
            "ZeroDivisionError"
        ));
        assert!(exc_kind_matches(
            ExcKind::ZeroDivisionError,
            "ArithmeticError"
        ));
        assert!(exc_kind_matches(ExcKind::ZeroDivisionError, "Exception"));
        assert!(exc_kind_matches(
            ExcKind::ZeroDivisionError,
            "BaseException"
        ));
        assert!(!exc_kind_matches(ExcKind::ZeroDivisionError, "ValueError"));
        assert!(exc_kind_matches(
            ExcKind::UnboundLocalError,
            "UnboundLocalError"
        ));
        assert!(exc_kind_matches(ExcKind::UnboundLocalError, "NameError"));
        assert!(exc_kind_matches(ExcKind::UnboundLocalError, "Exception"));
        assert!(exc_kind_matches(
            ExcKind::UnboundLocalError,
            "BaseException"
        ));
    }

    #[test]
    fn test_exc_kind_from_name_roundtrip() {
        // Every variant of ExcKind must round-trip through
        // exc_kind_name → exc_kind_from_name so the per-kind class
        // registry (`register_exc_class_for_kind`) plumbed by
        // pyre-interpreter::builtins::register_exc_class can install a
        // class pointer for every `w_exception_new(kind, ...)` callsite.
        // A gap here would leave that kind's `ob_header.w_class` at the
        // generic `EXCEPTION_TYPE` stub, breaking the "the object's
        // class is the exception type" invariant on the w_class read
        // path.
        for kind in [
            ExcKind::BaseException,
            ExcKind::Exception,
            ExcKind::TypeError,
            ExcKind::ValueError,
            ExcKind::ZeroDivisionError,
            ExcKind::NameError,
            ExcKind::UnboundLocalError,
            ExcKind::IndexError,
            ExcKind::KeyError,
            ExcKind::AttributeError,
            ExcKind::RuntimeError,
            ExcKind::StopIteration,
            ExcKind::StopAsyncIteration,
            ExcKind::OverflowError,
            ExcKind::ArithmeticError,
            ExcKind::ImportError,
            ExcKind::NotImplementedError,
            ExcKind::AssertionError,
            ExcKind::ReferenceError,
            ExcKind::GeneratorExit,
            ExcKind::RecursionError,
            ExcKind::OSError,
            ExcKind::FileNotFoundError,
            ExcKind::UnicodeDecodeError,
            ExcKind::UnicodeEncodeError,
            ExcKind::SystemExit,
            ExcKind::MemoryError,
            ExcKind::SystemError,
            ExcKind::EOFError,
            ExcKind::LookupError,
            ExcKind::UnicodeError,
            ExcKind::UnicodeTranslateError,
            ExcKind::BufferError,
        ] {
            let name = exc_kind_name(kind);
            assert_eq!(
                exc_kind_from_name(name),
                Some(kind),
                "exc_kind_from_name({name:?}) round-trip failed for {kind:?}",
            );
        }
    }

    #[test]
    fn memory_error_singleton_is_idempotent_and_typed() {
        seed_subclass_ranges();
        let a = memory_error_singleton();
        let b = memory_error_singleton();
        assert_eq!(a as usize, b as usize, "singleton must be stable");
        assert_eq!(
            memory_error_singleton_prebuilt().map(|p| p as usize),
            Some(a as usize),
            "get_or_init leaves the cell occupied; prebuilt reads it without allocating"
        );
        unsafe {
            assert!(is_exception(a));
            assert_eq!(w_exception_get_kind(a), ExcKind::MemoryError);
            // Empty message → no constructor args (`args == ()`).
            assert_eq!(crate::tupleobject::w_tuple_len(w_exception_get_args(a)), 0);
        }
    }

    #[test]
    fn user_unmanaged_offsets_include_the_map_slot() {
        assert!(
            W_BASE_EXCEPTION_USER_GC_PTR_OFFSETS.contains(&EXC_USER_MAP_OFFSET),
            "immortal USER MemoryError map is the class terminator; the unmanaged walker must forward it"
        );
        assert!(W_BASE_EXCEPTION_USER_GC_PTR_OFFSETS.contains(&EXC_USER_STORAGE_OFFSET));
    }

    #[test]
    fn extended_user_unmanaged_offsets_include_the_map_slot() {
        assert!(
            W_EXCEPTION_EXTENDED_USER_GC_PTR_OFFSETS.contains(&EXC_EXTENDED_USER_MAP_OFFSET),
            "immortal USER extended exception map is the class terminator; the unmanaged walker must forward it"
        );
        assert!(
            W_EXCEPTION_EXTENDED_USER_GC_PTR_OFFSETS.contains(&EXC_EXTENDED_USER_STORAGE_OFFSET)
        );
    }

    #[test]
    fn standard_exc_instance_is_idempotent_and_per_kind_distinct() {
        seed_subclass_ranges();
        // RPython `get_standard_ll_exc_instance` returns the same
        // prebuilt instance pointer across repeated lookups (it's the
        // `_reusable_prebuilt_instance` slot on the InstanceRepr).
        // Pyre matches by caching per-`ExcKind`; the test pins both
        // the idempotence (same kind → same pointer) and the per-kind
        // distinctness (different kinds → different pointers, so the
        // JIT cannot accidentally merge `raise OverflowError` and
        // `raise ZeroDivisionError` into the same singleton).
        let overflow_a = standard_exc_instance(ExcKind::OverflowError);
        let overflow_b = standard_exc_instance(ExcKind::OverflowError);
        assert_eq!(
            overflow_a as usize, overflow_b as usize,
            "per-kind singleton must be stable across calls"
        );
        let zerodiv = standard_exc_instance(ExcKind::ZeroDivisionError);
        assert_ne!(
            overflow_a as usize, zerodiv as usize,
            "distinct ExcKinds must yield distinct singleton pointers"
        );
        unsafe {
            assert!(is_exception(overflow_a));
            assert_eq!(w_exception_get_kind(overflow_a), ExcKind::OverflowError);
            assert_eq!(w_exception_get_kind(zerodiv), ExcKind::ZeroDivisionError);
            assert!(std::ptr::eq(
                (*zerodiv).ob_type,
                exc_kind_to_pytype(ExcKind::ZeroDivisionError)
            ));
        }
    }

    #[test]
    fn immortal_singleton_enumeration_reports_created_and_forces_none() {
        seed_subclass_ranges();
        // The root walker forwards each reported singleton's reference slots,
        // so the enumeration must cover every singleton that exists — and must
        // never itself create one, since it runs from inside a collection.
        let mem = memory_error_singleton();
        let key = standard_exc_instance(ExcKind::KeyError);

        let mut seen = Vec::new();
        for_each_immortal_exception_singleton(|exc| seen.push(exc as usize));
        assert!(
            seen.contains(&(mem as usize)),
            "MemoryError singleton must be reported once created"
        );
        assert!(
            seen.contains(&(key as usize)),
            "per-kind singleton must be reported once created"
        );
        let prebuilt_n = PREBUILT_EXC_WITH_MESSAGE.lock().unwrap().len();
        assert!(
            seen.len() <= EXC_KIND_COUNT + 1 + prebuilt_n,
            "enumeration is bounded by the per-kind slots, MemoryError, and interned (kind, message) prebuilts"
        );

        // Enumerating must not initialize a slot: a second pass still reports
        // every singleton the first one did, stays within the bound, and hands
        // back real exception objects.  The slots are process-global and the
        // test binary runs its cases concurrently, so a sibling case creating
        // another kind in between makes the second set a superset — comparing
        // the two for equality would fail on that alone.
        let mut again = Vec::new();
        for_each_immortal_exception_singleton(|exc| again.push(exc as usize));
        for raw in &seen {
            assert!(again.contains(raw), "enumeration must not drop a singleton");
        }
        let prebuilt_n = PREBUILT_EXC_WITH_MESSAGE.lock().unwrap().len();
        assert!(
            again.len() <= EXC_KIND_COUNT + 1 + prebuilt_n,
            "enumeration is bounded by the per-kind slots, MemoryError, and interned (kind, message) prebuilts"
        );
        for &raw in &again {
            assert!(unsafe { is_exception(raw as PyObjectRef) });
        }
    }

    #[test]
    fn prebuilt_exception_with_message_instance_args_and_text_are_immortal() {
        seed_subclass_ranges();
        let exc = prebuilt_exception_with_message(ExcKind::ValueError, "some text");
        let again = prebuilt_exception_with_message(ExcKind::ValueError, "some text");
        assert_eq!(
            exc as usize, again as usize,
            "repeated (kind, message) must return the same object"
        );
        assert!(
            !majit_gc::gc_is_nursery_object(exc as usize),
            "prebuilt exception instance is not a nursery object"
        );
        let args = unsafe { w_exception_get_args_storage(exc) };
        assert!(
            majit_gc::header::is_immortal_header_payload(args as usize),
            "prebuilt args_w GcArray is immortal"
        );
        assert_eq!(unsafe { rlist_len(args) }, 1);
        let text = unsafe { rlist_getitem(args, 0) };
        assert!(
            majit_gc::header::is_immortal_header_payload(text as usize),
            "prebuilt exception message string is immortal"
        );
        assert_eq!(
            unsafe { crate::unicodeobject::w_str_get_wtf8(text) },
            Wtf8::new("some text"),
        );
        let mut seen = Vec::new();
        for_each_immortal_exception_singleton(|obj| seen.push(obj as usize));
        assert!(
            seen.contains(&(exc as usize)),
            "for_each_immortal_exception_singleton must visit the prebuilt instance"
        );
    }

    #[test]
    fn w_exception_gc_type_id_matches_descr() {
        assert_eq!(W_BASE_EXCEPTION_GC_TYPE_ID, 31);
        assert_eq!(
            <W_BaseException as crate::lltype::GcType>::type_id(),
            W_BASE_EXCEPTION_GC_TYPE_ID
        );
        assert_eq!(
            <W_BaseException as crate::lltype::GcType>::SIZE,
            W_BASE_EXCEPTION_SIZE
        );
        assert_eq!(
            <W_ExceptionExtended as crate::lltype::GcType>::SIZE,
            W_EXCEPTION_EXTENDED_SIZE
        );
        assert_eq!(W_EXCEPTION_EXTENDED_GC_TYPE_ID, 214);
        assert_eq!(W_BASE_EXCEPTION_USER_GC_TYPE_ID, 215);
        assert_eq!(W_EXCEPTION_EXTENDED_USER_GC_TYPE_ID, 216);
        assert_eq!(
            <W_ExceptionExtended as crate::lltype::GcType>::type_id(),
            W_EXCEPTION_EXTENDED_GC_TYPE_ID
        );
        assert_eq!(
            <W_BaseExceptionUser as crate::lltype::GcType>::type_id(),
            W_BASE_EXCEPTION_USER_GC_TYPE_ID
        );
        assert_eq!(
            <W_ExceptionExtendedUser as crate::lltype::GcType>::type_id(),
            W_EXCEPTION_EXTENDED_USER_GC_TYPE_ID
        );
        assert_eq!(
            <W_BaseExceptionUser as crate::lltype::GcType>::SIZE,
            W_BASE_EXCEPTION_USER_SIZE
        );
        assert_eq!(
            <W_ExceptionExtendedUser as crate::lltype::GcType>::SIZE,
            W_EXCEPTION_EXTENDED_USER_SIZE
        );
        assert_eq!(EXCEPTION_TYPE.weakref_offset, 0);
        assert_eq!(EXCEPTION_TYPE.mapdict_offset, 0);
        assert_eq!(BASE_EXCEPTION_USER_TYPE.weakref_offset, 0);
        assert_eq!(EXCEPTION_EXTENDED_USER_TYPE.weakref_offset, 0);
        assert_ne!(BASE_EXCEPTION_USER_TYPE.mapdict_offset, 0);
        assert_ne!(EXCEPTION_EXTENDED_USER_TYPE.mapdict_offset, 0);
        assert!(
            W_BASE_EXCEPTION_SIZE <= 80,
            "slim W_BaseException must stay near PyPy SizeDescr 72, got {}",
            W_BASE_EXCEPTION_SIZE
        );
        assert!(
            W_EXCEPTION_EXTENDED_SIZE > W_BASE_EXCEPTION_SIZE,
            "extended layout must be larger than the slim base"
        );
    }

    #[test]
    fn rlist_new_roundtrip() {
        let a = crate::intobject::w_int_new(7);
        let b = crate::intobject::w_int_new(8);
        let list = rlist_new(&[a, b]);
        assert_eq!(unsafe { rlist_len(list) }, 2);
        assert_eq!(
            unsafe { crate::intobject::w_int_get_value(rlist_getitem(list, 0)) },
            7
        );
        assert_eq!(
            unsafe { crate::intobject::w_int_get_value(rlist_getitem(list, 1)) },
            8
        );
        let empty = rlist_new(&[]);
        assert!(
            !empty.is_null(),
            "ll_fixed_newlist mallocs a 0-length array"
        );
        assert_eq!(unsafe { rlist_len(empty) }, 0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn residual_exception_and_rlist_entries_are_published() {
        let mut impl_row = None;
        let mut rlist_rows = Vec::new();
        majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
            if desc.path == "pyre_object::interp_exceptions::w_exception_new_empty_impl" {
                impl_row = Some((desc.get() != 0, desc.arity, desc.abi));
            }
            if desc.path == "pyre_object::interp_exceptions::rlist_new" {
                rlist_rows.push((desc.get() != 0, desc.arity, desc.abi));
            }
        });
        assert_eq!(impl_row, Some((true, 2, "ww>w")));
        assert_eq!(rlist_rows, vec![(true, 1, "w>w")]);
    }

    #[test]
    fn get_args_adopts_fixed_list_except_pair() {
        let exc = w_exception_new_empty(ExcKind::ValueError);
        let stored = w_exception_args_new(&[
            crate::intobject::w_int_new(1),
            crate::intobject::w_int_new(2),
            crate::intobject::w_int_new(3),
        ]);
        unsafe { w_exception_set_args(exc, stored) };
        let first = unsafe { w_exception_get_args(exc) };
        let second = unsafe { w_exception_get_args(exc) };
        assert!(!std::ptr::eq(first, second));
        assert_eq!(unsafe { crate::tupleobject::w_tuple_len(first) }, 3);
        let adopted = unsafe {
            (*(first as *const crate::tupleobject::W_TupleObject)).wrappeditems
                as *mut crate::object_array::FixedObjectArray
        };
        assert!(std::ptr::eq(adopted, stored));
        let adopted_again = unsafe {
            (*(second as *const crate::tupleobject::W_TupleObject)).wrappeditems
                as *mut crate::object_array::FixedObjectArray
        };
        assert!(std::ptr::eq(adopted_again, stored));

        let pair = w_exception_args_new(&[
            crate::intobject::w_int_new(4),
            crate::intobject::w_int_new(5),
        ]);
        unsafe { w_exception_set_args(exc, pair) };
        let specialised = unsafe { w_exception_get_args(exc) };
        assert_eq!(unsafe { crate::tupleobject::w_tuple_len(specialised) }, 2);
        assert_eq!(
            unsafe {
                crate::intobject::w_int_get_value(
                    crate::tupleobject::w_tuple_getitem(specialised, 0).unwrap(),
                )
            },
            4
        );
        assert_eq!(
            unsafe {
                crate::intobject::w_int_get_value(
                    crate::tupleobject::w_tuple_getitem(specialised, 1).unwrap(),
                )
            },
            5
        );
    }

    /// Install `kind`'s realbase instantiate slot and class registry.
    ///
    /// The pyre-object test binary never runs `init_typeobjects`. A null
    /// instantiate reads as the exact realbase, so `ValueError()` would stay
    /// on `EXCEPTION_TYPE` until a distinct class is registered. Only this
    /// test registers these kinds. If the slot already holds a class, keep
    /// that class: overwriting a foreign instantiate would retarget every
    /// later exact construction in this process.
    fn install_realbase(kind: ExcKind, tp: &'static PyType) -> PyObjectRef {
        let shell = crate::typeobject::w_type_alloc_builtin();
        let installed = tp.instantiate.compare_exchange(
            std::ptr::null_mut(),
            shell,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        );
        let instantiate = match installed {
            Ok(_) => shell,
            Err(existing) => existing,
        };
        let registered = register_exc_class_for_kind(kind, instantiate);
        if installed.is_ok() && !std::ptr::eq(registered, shell) {
            set_instantiate(tp, registered);
        }
        registered
    }

    #[test]
    fn allocate_instance_stamps_user_layout_unless_class_is_realbase() {
        seed_subclass_ranges();
        let base_cls = install_realbase(ExcKind::BaseException, &EXCEPTION_TYPE);
        let value_shell = crate::typeobject::w_type_alloc_builtin();
        let value_cls = register_exc_class_for_kind(ExcKind::ValueError, value_shell);
        assert!(
            !std::ptr::eq(value_cls, base_cls),
            "ValueError must not be the BaseException realbase"
        );
        let _os_cls = install_realbase(ExcKind::OSError, &EXC_OS_ERROR_TYPE);
        let perm = crate::typeobject::w_type_alloc_builtin();

        let base = w_exception_new_empty(ExcKind::BaseException);
        let value = w_exception_new_empty(ExcKind::ValueError);
        let os = w_exception_new_empty(ExcKind::OSError);
        let perm_exc = w_exception_new_empty_for_class(ExcKind::OSError, perm);
        unsafe {
            assert!(std::ptr::eq((*base).ob_type, &EXCEPTION_TYPE));
            assert!(std::ptr::eq((*value).ob_type, &BASE_EXCEPTION_USER_TYPE));
            assert!(std::ptr::eq((*os).ob_type, &EXC_OS_ERROR_TYPE));
            assert!(std::ptr::eq(
                (*perm_exc).ob_type,
                &EXCEPTION_EXTENDED_USER_TYPE
            ));
            assert!(is_exception(base));
            assert!(is_exception(value));
            assert!(is_exception(os));
            assert!(is_exception(perm_exc));
            assert_eq!(w_exception_get_kind(base), ExcKind::BaseException);
            assert_eq!(w_exception_get_kind(value), ExcKind::ValueError);
            assert_eq!(w_exception_get_kind(os), ExcKind::OSError);
            assert_eq!(w_exception_get_kind(perm_exc), ExcKind::OSError);
        }
    }
    #[test]
    fn builtin_user_zero_division_allocator_matches_allocate_exception() {
        seed_subclass_ranges();
        let base_cls = install_realbase(ExcKind::BaseException, &EXCEPTION_TYPE);
        let roots = crate::gc_roots::push_roots();
        let shell = crate::typeobject::w_type_alloc_builtin();
        let class = register_exc_class_for_kind(ExcKind::ZeroDivisionError, shell);
        let class_slot = roots.pin_roots(&[class]);
        assert_ne!(roots.get(class_slot), base_cls);
        assert!(!unsafe { crate::typeobject::w_type_get_hasuserdel(roots.get(class_slot)) });
        if unsafe { crate::typeobject::w_type_get_terminator(roots.get(class_slot)).is_null() } {
            let term = crate::lltype::malloc_typed_managed(crate::mapdict::DictTerminator {
                base: crate::mapdict::Terminator {
                    base: crate::mapdict::AbstractAttribute {
                        super_: crate::pyobject::InstanceHeader {
                            typeptr: &crate::mapdict::DICT_TERMINATOR_CLASS,
                        },
                        terminator: std::ptr::null(),
                        cache_attrs: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
                    },
                    w_cls: roots.get(class_slot),
                    allow_unboxing: std::cell::Cell::new(true),
                    mutate_allow_unboxing: crate::quasiimmut::null_mutate_word(),
                    mutate_allow_unboxing_lock: crate::quasiimmut::null_mutate_lock(),
                },
                devolved_dict_terminator: std::cell::Cell::new(std::ptr::null()),
            });
            assert!(!term.is_null());
            let term_slot = roots.pin_roots(&[term as PyObjectRef]);
            let term = roots.get(term_slot) as *mut crate::mapdict::DictTerminator;
            unsafe { (*term).base.base.terminator = term as crate::mapdict::MapRef };
            crate::gc_hook::try_gc_write_barrier(term as crate::gc_hook::GCREF);
            unsafe {
                crate::typeobject::w_type_set_terminator(
                    roots.get(class_slot),
                    roots.get(term_slot) as crate::mapdict::MapRef,
                );
            }
        }
        let expected = allocate_exception(
            ExcKind::ZeroDivisionError,
            roots.get(class_slot),
            false,
            false,
            None,
        );
        assert!(!expected.is_null());
        let expected_slot = roots.pin_roots(&[expected]);
        let actual =
            w_exception_new_empty_builtin_user(ExcKind::ZeroDivisionError, roots.get(class_slot));
        assert!(!actual.is_null());
        let actual_slot = roots.pin_roots(&[actual]);
        let expected = roots.get(expected_slot) as *const W_BaseExceptionUser;
        let actual = roots.get(actual_slot) as *const W_BaseExceptionUser;
        unsafe {
            assert_eq!(
                (*actual).base.ob_header.ob_type,
                &BASE_EXCEPTION_USER_TYPE as *const PyType
            );
            assert_eq!(
                (*actual).base.ob_header.ob_type,
                (*expected).base.ob_header.ob_type
            );
            assert_eq!(
                (*actual).base.ob_header.w_class,
                (*expected).base.ob_header.w_class
            );
            assert_eq!((*actual).map, (*expected).map);
            assert_eq!(
                (*actual).map,
                crate::typeobject::w_type_get_terminator(roots.get(class_slot))
            );
            assert!(!(*actual).map.is_null());
            assert!((*actual).storage.is_null());
            assert!((*expected).storage.is_null());
            assert_eq!(
                crate::mapdict::map_terminator_w_cls((*actual).map),
                roots.get(class_slot)
            );
            assert_eq!(
                crate::mapdict::instance_getclass(roots.get(actual_slot)),
                roots.get(class_slot)
            );
            assert_eq!(
                crate::mapdict::instance_getclass(roots.get(actual_slot)),
                crate::mapdict::instance_getclass(roots.get(expected_slot))
            );
            assert_eq!((*actual).base.kind, ExcKind::ZeroDivisionError);
            assert!((*actual).base.args_w.is_null());
            assert!((*actual).base.w_cause.is_null());
            assert!((*actual).base.w_context.is_null());
            assert!((*actual).base.w_traceback.is_null());
            assert!(!(*actual).base.suppress_context);
            assert!((*actual).base.w_dict.is_null());
        }
    }

    #[test]
    fn exception_args_new1_preserves_the_message() {
        let roots = crate::gc_roots::push_roots();
        let msg = crate::w_str_new_managed("division by zero");
        let msg_slot = roots.pin_roots(&[msg]);
        let args = w_exception_args_new1(roots.get(msg_slot));
        assert!(!args.is_null());
        unsafe {
            assert_eq!(rlist_len(args), 1);
            assert_eq!(rlist_getitem(args, 0), roots.get(msg_slot));
        }
    }

    /// `allocate_instance` / `allocate_exception` for the registered class
    /// must pick the same physical type as [`w_exception_setup_empty`].
    /// `exc_realbase_kind` maps every fieldless `_new_exception` class to
    /// `BaseException`, so a slim `EXCEPTION_TYPE` malloc here is a
    /// layout miss for `ValueError` as well as for `ModuleNotFoundError`.
    #[test]
    fn empty_shell_matches_allocator_physical_layout() {
        seed_subclass_ranges();
        let base_cls = install_realbase(ExcKind::BaseException, &EXCEPTION_TYPE);
        let os_cls = install_realbase(ExcKind::OSError, &EXC_OS_ERROR_TYPE);
        let import_cls = install_realbase(ExcKind::ImportError, &EXC_IMPORT_ERROR_TYPE);
        let name_cls = install_realbase(ExcKind::NameError, &EXC_NAME_ERROR_TYPE);
        let register = |kind: ExcKind| {
            register_exc_class_for_kind(kind, crate::typeobject::w_type_alloc_builtin())
        };
        let cases = [
            (ExcKind::BaseException, base_cls),
            (ExcKind::OSError, os_cls),
            (ExcKind::ImportError, import_cls),
            (ExcKind::NameError, name_cls),
            (ExcKind::ValueError, register(ExcKind::ValueError)),
            (ExcKind::TypeError, register(ExcKind::TypeError)),
            (ExcKind::Exception, register(ExcKind::Exception)),
            (ExcKind::KeyError, register(ExcKind::KeyError)),
            (
                ExcKind::ModuleNotFoundError,
                register(ExcKind::ModuleNotFoundError),
            ),
            (
                ExcKind::FileNotFoundError,
                register(ExcKind::FileNotFoundError),
            ),
            (
                ExcKind::UnboundLocalError,
                register(ExcKind::UnboundLocalError),
            ),
        ];
        for (kind, cls) in cases {
            let shell = w_exception_setup_empty(kind, cls);
            let allocated = w_exception_new_empty_for_class(kind, cls);
            unsafe {
                assert!(
                    std::ptr::eq((*shell).ob_type, (*allocated).ob_type),
                    "{kind:?}: empty-shell ob_type {:p} != allocator {:p}",
                    (*shell).ob_type,
                    (*allocated).ob_type
                );
                assert_eq!(
                    exc_typeptr_is_user_layout((*shell).ob_type),
                    exc_instance_is_user_layout(kind, cls),
                    "{kind:?}: user-layout flag must follow allocate_instance"
                );
                assert_eq!(w_exception_get_kind(shell), kind);
                assert_eq!(w_exception_get_kind(allocated), kind);
            }
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__interp_exceptions.rs"
    ));
}
