//! `_pickle.Unpickler` — `interp_pickle.py W_Unpickler` (atom + container subset).

use pyre_object::PyObjectRef;
use pyre_object::rlist::{self, RList};

use pyre_interpreter::PyError;

use super::{
    HIGHEST_PROTOCOL, calc_binsize, call_fn, call_meth, decode_long, import_module, op,
    parse_int_text, str_from_utf8, unpickling_error, unpickling_error_class,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum PackedListKind {
    Ascii,
    Bytes,
}

fn packed_list_sentinel_called(_args: &[PyObjectRef]) -> pyre_interpreter::PyResult {
    Err(unpickling_error(
        "internal packed-list unpickler sentinel is not callable",
    ))
}

/// Process-global stand-ins for PyPy's two `_W_*ListUnpickler` instances.
///
/// The objects made by `make_builtin_function` are shared by every thread.
/// They never escape the unpickler stack: GLOBAL installs one and REDUCE
/// consumes it by identity.  The cache is a `RootedOnceRef` so a move
/// rewrites the slot.
fn packed_list_sentinel(kind: PackedListKind) -> PyObjectRef {
    static ASCII: pyre_object::gc_roots::RootedOnceRef =
        pyre_object::gc_roots::RootedOnceRef::new();
    static BYTES: pyre_object::gc_roots::RootedOnceRef =
        pyre_object::gc_roots::RootedOnceRef::new();
    match kind {
        PackedListKind::Ascii => ASCII.get_or_init(new_ascii_list_sentinel),
        PackedListKind::Bytes => BYTES.get_or_init(new_bytes_list_sentinel),
    }
}

fn new_ascii_list_sentinel() -> PyObjectRef {
    pyre_interpreter::make_builtin_function("_ascii_list_unpickle", packed_list_sentinel_called)
}

fn new_bytes_list_sentinel() -> PyObjectRef {
    pyre_interpreter::make_builtin_function("_bytes_list_unpickle", packed_list_sentinel_called)
}

/// Clear `running` through the live shadow-stack owner after a moving
/// collection.  Holding `&mut self.running` would target evacuated memory.
struct RunningGuard {
    self_slot: usize,
}

impl Drop for RunningGuard {
    fn drop(&mut self) {
        let me = cur(self.self_slot);
        me.running = false;
        // Breaks the cycle a bound method of this unpickler makes.
        me.w_pers_load_func = pyre_object::PY_NULL;
    }
}

const MEMO_SIZE: usize = 32;

// CPython 3.14 Modules/_pickle.c:pickle_exec CREATE_TYPEs
// unpickler_type_spec; the spec is an immutable heap type.
#[pyre_interpreter::pyre_class("_pickle.Unpickler", cpython_heaptype, user_layout)]
pub struct W_Unpickler {
    w_file_read: PyObjectRef,
    w_file_readline: PyObjectRef,
    /// Bound optional `peek` of the input stream, `None` when absent.
    w_file_peek: PyObjectRef,
    /// Bound optional `readinto` of the input stream, `None` when absent.
    w_file_readinto: PyObjectRef,
    /// `interp_pickle.py W_Unpickler.load` `self.stack = []`: an `RList`,
    /// `PY_NULL` outside `load` before the first one. Declared as `PyObjectRef`
    /// because that is the spelling `pyre_class` traces.
    stack: PyObjectRef,
    /// `self.metastack = []`: an `RList` of `RList`s.
    metastack: PyObjectRef,
    /// Dense memo: an `RList` of length `memo_size`, unset slots `PY_NULL`.
    /// The field itself is `PY_NULL` until a memo is made.
    memo: PyObjectRef,
    /// Sparse backup memo (`_Unpickler_MemoPut`); `None` while unset.
    w_memo_dict: PyObjectRef,
    /// [3.15-spec] the number of filled slots, which MEMOIZE uses as its
    /// index <-> `interp_pickle.py` `memo_index`, one past the highest index;
    /// evidence: v3.15.0 `Modules/_pickle.c load_memoize`, `_Unpickler_MemoPut`.
    memo_len: i64,
    /// Input buffer, an exact `bytes`, or `None` when empty.
    w_input: PyObjectRef,
    /// Length of `w_input`.
    input_len: i64,
    /// Next byte to consume from `w_input`.
    next_read_idx: i64,
    /// Index of the first prefetched byte.
    prefetched_idx: i64,
    /// End of the current frame in `w_input`, or -1.
    frame_end: i64,
    /// `input_len` without the cap of the frame.
    saved_input_len: i64,
    proto: i64,
    /// Apply the `_compat_pickle` py2→py3 name remap at protocol < 3.
    fix_imports: bool,
    /// Encoding for the legacy STRING / BINSTRING / SHORT_BINSTRING decode
    /// (`"ASCII"` by default; `"bytes"` returns the raw bytes object).
    encoding: String,
    /// Decode error handler for the above (`"strict"` by default).
    errors: String,
    /// Out-of-band `buffers` iterator (proto 5), or None.
    w_buffers: PyObjectRef,
    /// `persistent_load` callable set on the instance, or `PY_NULL` when unset
    /// (a subclass may instead override the `persistent_load` method).
    w_persistent_load: PyObjectRef,
    /// `persistent_load` as `load` read it at its start; `PY_NULL` outside `load`.
    w_pers_load_func: PyObjectRef,
    /// CPython `_pickle.c:692` `running`: guards `__init__` and `load`
    /// against re-entering the same unpickler from a reducer or stream.
    running: bool,
}

/// `_Unpickler_New` / `Unpickler.__new__` — empty stream and input buffer.
fn new_unpickler(cls: PyObjectRef) -> Result<PyObjectRef, PyError> {
    let obj = W_Unpickler::allocate_instance(
        W_Unpickler {
            ob: pyre_object::PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            w_file_read: pyre_object::w_none(),
            w_file_readline: pyre_object::w_none(),
            w_file_peek: pyre_object::w_none(),
            w_file_readinto: pyre_object::w_none(),
            stack: pyre_object::PY_NULL,
            metastack: pyre_object::PY_NULL,
            memo: pyre_object::PY_NULL,
            w_memo_dict: pyre_object::w_none(),
            memo_len: 0,
            w_input: pyre_object::w_none(),
            input_len: 0,
            next_read_idx: 0,
            prefetched_idx: 0,
            frame_end: -1,
            saved_input_len: 0,
            proto: 0,
            fix_imports: true,
            encoding: String::from("ASCII"),
            errors: String::from("strict"),
            w_buffers: pyre_object::w_none(),
            w_persistent_load: pyre_object::PY_NULL,
            w_pers_load_func: pyre_object::PY_NULL,
            running: false,
        },
        cls,
    );
    if obj.is_null() {
        Err(pyre_interpreter::runtime_ops::fetch_memory_error())
    } else {
        Ok(obj)
    }
}

/// `None` keeps `default`; a `str` is copied; anything else is TypeError.
fn text_or_default(slot: usize, argument: &str, default: &str) -> Result<String, PyError> {
    let value = pyre_object::gc_roots::shadow_stack_get(slot);
    if unsafe { pyre_object::is_none(value) } {
        Ok(String::from(default))
    } else if unsafe { pyre_object::is_str(value) } {
        Ok(pyre_interpreter::baseobjspace::str_utf8_w(value)?.to_string())
    } else {
        Err(PyError::type_error(format!(
            "Unpickler() argument '{argument}' must be str, not {}",
            pyre_interpreter::baseobjspace::object_functionstr_type_name(value)
        )))
    }
}

#[pyre_interpreter::pyre_methods(
    doc = "Unpickler(file) -> unpickler reading from file.",
    _text_signature_ = "(file, *, fix_imports=True, encoding='ASCII', errors='strict', buffers=())"
)]
impl W_Unpickler {
    #[staticmethod]
    fn __new__(cls: PyObjectRef, _args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
        // Construction arguments are consumed/validated by `__init__`; accept
        // (and ignore) any positional or keyword args here via the whole-slice
        // catch-all so the ctor keyword parameters (fix_imports/encoding/errors/
        // buffers) do not trip an unknown-argument error in `__new__`.
        let _ = _args;
        // `objspace.py` `allocate_instance` validates the requested subtype.
        // The builtin is the base layout; a subclass is `typedef.py`
        // `_getusercls` (`interp_pickle.py` `descr__new__unpickler`).
        // The initial words are `None` or `PY_NULL`, so nothing young is
        // allocated ahead of the instance.
        pyre_interpreter::typedef::check_user_subclass(type_object(), cls)?;
        new_unpickler(cls)
    }

    fn __init__(
        &mut self,
        file: PyObjectRef,
        #[kwonly]
        #[default(pyre_object::boolobject::w_bool_from(true))]
        fix_imports: PyObjectRef,
        #[kwonly]
        #[default(pyre_object::w_none())]
        encoding: PyObjectRef,
        #[kwonly]
        #[default(pyre_object::w_none())]
        errors: PyObjectRef,
        #[kwonly]
        #[default(pyre_object::w_none())]
        buffers: PyObjectRef,
    ) -> Result<(), PyError> {
        // `_pickle.c BEGIN_USING_UNPICKLER`.  Attribute lookup on the input
        // stream may execute arbitrary Python.
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(self as *mut W_Unpickler as PyObjectRef);
        let self_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        for value in [file, fix_imports, encoding, errors, buffers] {
            let _ = pyre_object::gc_roots::pin_root(value);
        }
        let file_slot = self_slot + 1;
        let fix_imports_slot = self_slot + 2;
        let encoding_slot = self_slot + 3;
        let errors_slot = self_slot + 4;
        let buffers_slot = self_slot + 5;
        if cur(self_slot).running {
            return Err(PyError::runtime_error("Unpickler object is already used"));
        }
        cur(self_slot).running = true;
        let _running = RunningGuard { self_slot };
        // `encoding` / `errors` govern the legacy STRING / BINSTRING /
        // SHORT_BINSTRING decode (`_decode_string`); `None` falls back to the
        // `"ASCII"` / `"strict"` defaults. `fix_imports` gates the proto-< 3
        // py2→py3 name remap.
        // `interp_pickle.py:2858` declares `encoding="text"`, `errors="text"`:
        // a non-string (other than the `None` default) is a TypeError.
        let fix_imports = pyre_interpreter::baseobjspace::is_true(
            pyre_object::gc_roots::shadow_stack_get(fix_imports_slot),
        )?;
        let encoding = text_or_default(encoding_slot, "encoding", "ASCII")?;
        let errors = text_or_default(errors_slot, "errors", "strict")?;
        // [3.15-spec] only a repeated `__init__` clears the previous state, so
        // a `persistent_load` assigned before `super().__init__()` stays;
        // evidence: v3.15.0 `Modules/_pickle.c _pickle_Unpickler___init___impl`
        // (`Unpickler_clear` when `read` is set).
        let current = cur(self_slot);
        if !unsafe { pyre_object::is_none(current.w_file_read) } {
            current.w_file_read = pyre_object::w_none();
            current.w_file_readline = pyre_object::w_none();
            current.w_file_peek = pyre_object::w_none();
            current.w_file_readinto = pyre_object::w_none();
            current.stack = pyre_object::PY_NULL;
            current.metastack = pyre_object::PY_NULL;
            current.memo = pyre_object::PY_NULL;
            current.w_memo_dict = pyre_object::w_none();
            current.w_buffers = pyre_object::w_none();
            current.w_persistent_load = pyre_object::PY_NULL;
        }
        current.w_input = pyre_object::w_none();
        current.input_len = 0;
        current.next_read_idx = 0;
        current.prefetched_idx = 0;
        current.saved_input_len = 0;
        current.frame_end = -1;
        // [3.15-spec] the optional `peek` and `readinto` are read first, and
        // used by the reads below <-> `interp_pickle.py _Unframer` calls
        // `read` and `readline` only; evidence: v3.15.0
        // `Modules/_pickle.c _Unpickler_SetInputStream`,
        // `_Unpickler_ReadFromFile`.
        // `_Unpickler_SetInputStream`: peek, readinto, read, readline. A
        // missing `read` or `readline` is TypeError, not AttributeError.
        let w_file_peek = pyre_interpreter::baseobjspace::findattr_result(
            pyre_object::gc_roots::shadow_stack_get(file_slot),
            "peek",
        )?
        .unwrap_or(pyre_object::w_none());
        let _ = pyre_object::gc_roots::pin_root(w_file_peek);
        let peek_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let w_file_readinto = pyre_interpreter::baseobjspace::findattr_result(
            pyre_object::gc_roots::shadow_stack_get(file_slot),
            "readinto",
        )?
        .unwrap_or(pyre_object::w_none());
        let _ = pyre_object::gc_roots::pin_root(w_file_readinto);
        let readinto_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let w_file_read = pyre_interpreter::baseobjspace::findattr_result(
            pyre_object::gc_roots::shadow_stack_get(file_slot),
            "read",
        )?
        .unwrap_or(pyre_object::PY_NULL);
        let _ = pyre_object::gc_roots::pin_root(w_file_read);
        let read_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let w_file_readline = pyre_interpreter::baseobjspace::findattr_result(
            pyre_object::gc_roots::shadow_stack_get(file_slot),
            "readline",
        )?
        .unwrap_or(pyre_object::PY_NULL);
        let _ = pyre_object::gc_roots::pin_root(w_file_readline);
        let readline_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        if pyre_object::gc_roots::shadow_stack_get(read_slot).is_null()
            || pyre_object::gc_roots::shadow_stack_get(readline_slot).is_null()
        {
            return Err(PyError::type_error(
                "file must have 'read' and 'readline' attributes",
            ));
        }
        let current = cur(self_slot);
        current.w_file_peek = pyre_object::gc_roots::shadow_stack_get(peek_slot);
        current.w_file_readinto = pyre_object::gc_roots::shadow_stack_get(readinto_slot);
        current.w_file_read = pyre_object::gc_roots::shadow_stack_get(read_slot);
        current.w_file_readline = pyre_object::gc_roots::shadow_stack_get(readline_slot);
        unpickler_write_barrier(pyre_object::gc_roots::shadow_stack_get(self_slot));
        let current = cur(self_slot);
        current.encoding = encoding;
        current.errors = errors;
        // A non-None `buffers` is consumed as an iterator by NEXT_BUFFER.
        let buffers = pyre_object::gc_roots::shadow_stack_get(buffers_slot);
        let w_buffers = if unsafe { pyre_object::is_none(buffers) } {
            pyre_object::w_none()
        } else {
            pyre_interpreter::baseobjspace::iter(buffers)?
        };
        let _ = pyre_object::gc_roots::pin_root(w_buffers);
        let w_buffers_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let memo = new_memo(MEMO_SIZE)?;
        let _ = pyre_object::gc_roots::pin_root(memo);
        let memo_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let current = cur(self_slot);
        current.w_buffers = pyre_object::gc_roots::shadow_stack_get(w_buffers_slot);
        current.fix_imports = fix_imports;
        current.memo = pyre_object::gc_roots::shadow_stack_get(memo_slot);
        current.proto = 0;
        current.stack = pyre_object::PY_NULL;
        current.metastack = pyre_object::PY_NULL;
        unpickler_write_barrier(pyre_object::gc_roots::shadow_stack_get(self_slot));
        Ok(())
    }

    fn load(&mut self) -> Result<PyObjectRef, PyError> {
        // `_pickle.c BEGIN_USING_UNPICKLER`: reads and REDUCE callbacks
        // must not recursively consume or reset the active opcode stack.
        let self_ptr = self as *mut W_Unpickler as PyObjectRef;
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(self_ptr);
        let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        if cur(slot).running {
            return Err(PyError::runtime_error("Unpickler object is already used"));
        }
        cur(slot).running = true;
        // Declared after `_roots`, so Drop can still reload `slot`.
        let _running = RunningGuard { self_slot: slot };
        if unsafe { pyre_object::is_none(cur(slot).w_file_read) } {
            // interp_pickle.py:2030-2039 — a subclass constructed without a
            // file may provide `read` and `readline` methods itself.
            let Some(w_read) = pyre_interpreter::baseobjspace::findattr_result(
                pyre_object::gc_roots::shadow_stack_get(slot),
                "read",
            )?
            else {
                return Err(not_initialized_error(slot));
            };
            let _ = pyre_object::gc_roots::pin_root(w_read);
            let read_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let Some(w_readline) = pyre_interpreter::baseobjspace::findattr_result(
                pyre_object::gc_roots::shadow_stack_get(slot),
                "readline",
            )?
            else {
                return Err(not_initialized_error(slot));
            };
            let _ = pyre_object::gc_roots::pin_root(w_readline);
            let readline_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let current = cur(slot);
            current.w_file_read = pyre_object::gc_roots::shadow_stack_get(read_slot);
            current.w_file_readline = pyre_object::gc_roots::shadow_stack_get(readline_slot);
            unpickler_write_barrier(pyre_object::gc_roots::shadow_stack_get(slot));
        }
        load_impl(slot)
    }

    /// `Unpickler.find_class(module, name)` — import `module` and resolve
    /// `name` against it. A subclass may override this to control which
    /// globals the unpickler is allowed to import (the standard security
    /// hook). Emits the `pickle.find_class` audit event.
    fn find_class(
        &self,
        mut w_module: PyObjectRef,
        mut w_name: PyObjectRef,
    ) -> Result<PyObjectRef, PyError> {
        // `find_class` is public; reject non-str args before the unchecked
        // `w_str_get_value` reinterpret cast (a non-str would be UB).
        if !unsafe { pyre_object::is_str(w_module) } {
            return Err(PyError::type_error("module name must be a string"));
        }
        if !unsafe { pyre_object::is_str(w_name) } {
            return Err(PyError::type_error(format!(
                "attribute name must be string, not '{}'",
                pyre_interpreter::baseobjspace::object_functionstr_type_name(w_name)
            )));
        }
        let module = unsafe { pyre_object::unicodeobject::w_str_get_value_opt(w_module) };
        let name = unsafe { pyre_object::unicodeobject::w_str_get_value_opt(w_name) };
        let (Some(module), Some(name)) = (module, name) else {
            pyre_object::with_roots!(w_module, w_name => audit_find_class_objects(w_module, w_name))?;
            let module_obj = if let Some(module) = module {
                pyre_object::with_roots!(w_name => import_module(module))?
            } else {
                let modules = pyre_interpreter::importing::sys_modules_dict();
                pyre_object::with_roots!(w_name => unsafe {
                    pyre_object::w_dict_lookup(modules, w_module)
                })
                .ok_or_else(|| {
                    PyError::new(
                        pyre_interpreter::PyErrorKind::ModuleNotFoundError,
                        "No module named by surrogate identifier",
                    )
                })?
            };
            let (resolved, _) =
                crate::module::_pickle::getattribute_dotted_obj(module_obj, w_name)?;
            return Ok(resolved);
        };
        let module = module.to_string();
        let name = name.to_string();
        audit_find_class(&module, &name)?;
        // protocol < 3 with `fix_imports` applies the py2 → py3 `_compat_pickle`
        // forward map before resolution; otherwise the name resolves literally.
        let (module, name) = if self.proto < 3 && self.fix_imports {
            crate::module::_pickle::compat_map(&module, &name, false)?
        } else {
            (module, name)
        };
        // `interp_pickle.py`: after importing, read the live module
        // and let its actual getattr failure propagate.  In particular,
        // protocol < 4 treats a dotted name as one literal attribute and
        // reports the module's normal AttributeError; protocol >= 4 walks the
        // qualname component by component.
        if module == "builtins"
            && !name.contains('.')
            && let Some(obj) = crate::module::_pickle::lookup_builtin(&name)
        {
            return Ok(obj);
        }
        let w_module = crate::module::_pickle::import_module(&module)?;
        if self.proto >= 4 {
            match resolve_dotted_find_class(w_module, &name) {
                Ok(value) => Ok(value),
                Err(error)
                    if error.kind == pyre_interpreter::PyErrorKind::AttributeError
                        && name.contains('.') =>
                {
                    Err(attribute_error_with_context(
                        format!(
                            "Can't resolve path '{}' on module '{}'",
                            name.replace('\\', "\\\\").replace('\'', "\\'"),
                            module.replace('\\', "\\\\").replace('\'', "\\'")
                        ),
                        error,
                    ))
                }
                Err(error) => Err(error),
            }
        } else {
            pyre_interpreter::baseobjspace::getattr_str(w_module, &name)
        }
    }

    /// `_pickle.c:_pickle_Unpickler_persistent_load_impl` — the base hook is a
    /// real method which reports that no resolver was supplied.  Keeping the
    /// descriptor in the type dict gives it the same GC owner as every other
    /// interp2app method.
    fn __persistent_load_default(&self, _pid: PyObjectRef) -> Result<PyObjectRef, PyError> {
        Err(unpickling_error(
            "A load persistent id instruction was encountered, but no persistent_load function was specified.",
        ))
    }

    /// `Unpickler.persistent_load` — bind the base method while the
    /// per-instance override slot is empty; assignment/deletion changes only
    /// that slot.  Subclass methods still win through normal MRO lookup.
    #[getter]
    fn persistent_load(&self) -> Result<PyObjectRef, PyError> {
        if !self.w_persistent_load.is_null() {
            return Ok(self.w_persistent_load);
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(self as *const W_Unpickler as PyObjectRef);
        let self_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let cls = type_object();
        let _ = pyre_object::gc_roots::pin_root(cls);
        let cls_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let descr = pyre_interpreter::runtime_ops::type_dict_lookup(
            pyre_object::gc_roots::shadow_stack_get(cls_slot),
            "__persistent_load_default",
        )
        .ok_or_else(|| PyError::runtime_error("lost Unpickler.persistent_load descriptor"))?;
        let _ = pyre_object::gc_roots::pin_root(descr);
        let descr_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        Ok(pyre_object::w_method_new(
            pyre_object::gc_roots::shadow_stack_get(descr_slot),
            pyre_object::gc_roots::shadow_stack_get(self_slot),
            pyre_object::gc_roots::shadow_stack_get(cls_slot),
        ))
    }

    #[setter]
    fn set_persistent_load(&mut self, w_value: PyObjectRef) {
        self.w_persistent_load = w_value;
        unpickler_write_barrier(self as *mut W_Unpickler as PyObjectRef);
    }

    #[deleter("persistent_load")]
    fn del_persistent_load(&mut self) {
        self.w_persistent_load = pyre_object::PY_NULL;
    }

    /// `Unpickler.memo` — a fresh `UnpicklerMemoProxy` viewing this unpickler's
    /// memo (CPython hands back a new proxy on each access).
    #[getter]
    fn memo(&self) -> PyObjectRef {
        let self_obj = self as *const W_Unpickler as PyObjectRef;
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(self_obj);
        let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        memo_proxy::type_object();
        let proxy = UnpicklerMemoProxy::allocate(UnpicklerMemoProxy {
            ob: pyre_object::PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            w_unpickler: pyre_object::PY_NULL,
        });
        // Ordinary young proxy; the unpickler stays rooted because allocate does not collect.
        if let Some(px) = UnpicklerMemoProxy::from_obj(proxy) {
            px.w_unpickler = pyre_object::gc_roots::shadow_stack_get(slot);
            unpickler_write_barrier(proxy);
        }
        proxy
    }

    /// `Unpickler.memo` setter — `Unpickler_set_memo`.
    ///
    /// A proxy copies the source's dense array only (`_Unpickler_NewMemo` +
    /// `Py_XNewRef` each `memo[i]`); neither side's `memo_dict` is copied or
    /// cleared. A dict allocates `_Unpickler_NewMemo(len(dict))`, then
    /// `_Unpickler_MemoPut(self, idx, value)` each pair against the *current*
    /// memo, then `_Unpickler_MemoCleanup` and installs that empty array — so
    /// sparse keys survive in `w_memo_dict` and dense keys leave with the old
    /// array.
    #[setter]
    fn set_memo(&mut self, w_value: PyObjectRef) -> Result<(), PyError> {
        let self_obj = self as *mut W_Unpickler as PyObjectRef;
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(self_obj);
        let self_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let _ = pyre_object::gc_roots::pin_root(w_value);
        let value_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let w_value = pyre_object::gc_roots::shadow_stack_get(value_slot);
        if let Some(px) = UnpicklerMemoProxy::from_obj(w_value) {
            let src = px.w_unpickler;
            let _ = pyre_object::gc_roots::pin_root(src);
            let src_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let mut src_memo = cur(src_slot).memo;
            let copied = if src_memo.is_null() {
                new_memo(0)?
            } else {
                let copied = pyre_object::with_roots!(src_memo => unsafe {
                    rlist::ll_copy(src_memo as *mut RList)
                });
                if copied.is_null() {
                    return Err(pyre_interpreter::runtime_ops::fetch_memory_error());
                }
                copied as PyObjectRef
            };
            let _ = pyre_object::gc_roots::pin_root(copied);
            let new_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            memo_replace_dense(self_slot, pyre_object::gc_roots::shadow_stack_get(new_slot));
        } else if unsafe { pyre_object::is_dict(w_value) } {
            memo_assign_from_dict(
                self_slot,
                pyre_object::gc_roots::shadow_stack_get(value_slot),
            )?;
        } else {
            return Err(PyError::type_error(format!(
                "'memo' attribute must be an UnpicklerMemoProxy object or dict, not {}",
                pyre_interpreter::baseobjspace::object_functionstr_type_name(
                    pyre_object::gc_roots::shadow_stack_get(value_slot),
                ),
            )));
        }
        Ok(())
    }

    /// `Unpickler.memo` is not deletable.
    #[deleter("memo")]
    fn del_memo(&self) -> Result<(), PyError> {
        Err(PyError::type_error("attribute deletion is not supported"))
    }
}

/// The native CPython 3.14 `_pickle` path does not apply pickle.py's
/// `<locals>` pre-check while resolving a protocol-4 global: each component
/// reaches `getattr`, and the path-level error retains that failure as its
/// context.  Keep this load-only detail separate from the PyPy-derived
/// `getattribute_dotted`, which is also used by the dump-side verifier.
fn resolve_dotted_find_class(
    mut object: PyObjectRef,
    qualname: &str,
) -> Result<PyObjectRef, PyError> {
    for component in qualname.split('.') {
        object = pyre_interpreter::baseobjspace::getattr_str(object, component)?;
    }
    Ok(object)
}

/// CPython `_pickle.Unpickler.find_class` preserves the AttributeError raised
/// by an intermediate dotted-path lookup as the context of its path-level
/// AttributeError.  Keep both objects alive while linking the chain.
fn attribute_error_with_context(message: String, mut context: PyError) -> PyError {
    let _roots = pyre_object::gc_roots::push_roots();
    let w_context = context.to_exc_object();
    let _ = pyre_object::gc_roots::pin_root(w_context);
    let context_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let mut error = PyError::attribute_error(message);
    let w_error = error.to_exc_object();
    unsafe {
        pyre_object::interp_exceptions::w_exception_set_context(
            w_error,
            pyre_object::gc_roots::shadow_stack_get(context_slot),
        );
    }
    error
}

/// `interp_pickle.py UnpicklerMemoProxy` — a live view of an unpickler's
/// memo. `copy` / `clear` / assignment follow the 3.15 dense-array surface.
///
/// Held in its own module so `#[pyre_methods]` emits a `type_object()` that
/// does not clash with `W_Unpickler`'s (each impl emits a module-scoped one).
pub use memo_proxy::UnpicklerMemoProxy;

mod memo_proxy {
    use super::*;

    // Modules/_pickle.c:pickle_exec CREATE_TYPEs unpickler_memoproxy_spec too.
    #[pyre_interpreter::pyre_class("_pickle.UnpicklerMemoProxy", cpython_heaptype)]
    pub struct UnpicklerMemoProxy {
        pub(super) w_unpickler: PyObjectRef,
    }

    #[pyre_interpreter::pyre_methods(doc = "Proxy for an Unpickler's memo.")]
    impl UnpicklerMemoProxy {
        /// `_pickle_UnpicklerMemoProxy_copy_impl` — occupied dense-array slots
        /// only; `memo_dict` is not included.
        fn copy(&self) -> Result<PyObjectRef, PyError> {
            let _roots = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(self.w_unpickler);
            let unpickler_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let w_dict = pyre_object::dictmultiobject::w_dict_new();
            let _ = pyre_object::gc_roots::pin_root(w_dict);
            let dict_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            for i in 0..memo_size(unpickler_slot) {
                let v =
                    unsafe { rlist::ll_getitem_fast(cur(unpickler_slot).memo as *mut RList, i) };
                if !v.is_null() {
                    // `w_dict_setitem` boxes the int key (`w_int_new`), which
                    // may collect and move `v`; pin it across the store.
                    let _r = pyre_object::gc_roots::push_roots();
                    let _ = pyre_object::gc_roots::pin_root(v);
                    let v_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                    let w_dict = pyre_object::gc_roots::shadow_stack_get(dict_slot);
                    unsafe {
                        pyre_object::dictmultiobject::w_dict_setitem(
                            w_dict,
                            i as i64,
                            pyre_object::gc_roots::shadow_stack_get(v_slot),
                        )
                    };
                }
            }
            Ok(pyre_object::gc_roots::shadow_stack_get(dict_slot))
        }

        /// `_pickle_UnpicklerMemoProxy_clear_impl` — a fresh dense memo of the
        /// current `memo_size`, `memo_dict` set to `None`, `memo_len` reset to 0.
        fn clear(&self) -> Result<(), PyError> {
            let _roots = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(self.w_unpickler);
            let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let new = new_memo(memo_size(slot))?;
            let _ = pyre_object::gc_roots::pin_root(new);
            let new_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let me = super::cur(slot);
            me.w_memo_dict = pyre_object::w_none();
            me.memo_len = 0;
            me.memo = pyre_object::gc_roots::shadow_stack_get(new_slot);
            super::unpickler_write_barrier(me as *mut W_Unpickler as PyObjectRef);
            Ok(())
        }
    }
}

/// Re-read the (possibly relocated) unpickler from the pinned shadow slot.
#[inline]
fn cur(slot: usize) -> &'static mut W_Unpickler {
    unsafe { &mut *(pyre_object::gc_roots::shadow_stack_get(slot) as *mut W_Unpickler) }
}

/// Old-to-young / incremental-mark write barrier for a store into the
/// unpickler's own GC-pointer fields (`stack` / `metastack` / `memo` /
/// `w_input` / …). RPython's GC transform emits `ll_writebarrier` after every
/// such store; the hand-written port must call it, or an incremental major
/// collection sweeps a freshly stored (white) child that the already-marked
/// unpickler still references — leaving a dangling field the next mark trips
/// over.
#[inline]
fn unpickler_write_barrier(obj: PyObjectRef) {
    pyre_object::gc_hook::try_gc_write_barrier(obj as pyre_object::gc_hook::GCREF);
}

/// The error of `load` on an unpickler without an input stream.
#[majit_macros::dont_look_inside]
fn not_initialized_error(slot: usize) -> PyError {
    let t = pyre_interpreter::baseobjspace::object_functionstr_type_name(
        pyre_object::gc_roots::shadow_stack_get(slot),
    );
    unpickling_error(&format!(
        "Unpickler.__init__() was not called by {t}.__init__()"
    ))
}

/// `load` after the running guard and the subclass file fallback.
fn load_impl(slot: usize) -> Result<PyObjectRef, PyError> {
    // Fresh stack each load; the memo persists across `load` calls so a
    // later object can back-reference one memoized by an earlier load
    // (lazily created when the unpickler was built only via `__new__`).
    let stack = new_rlist()?;
    let me = cur(slot);
    me.stack = stack;
    unpickler_write_barrier(me as *mut W_Unpickler as PyObjectRef);
    let metastack = new_rlist()?;
    let me = cur(slot);
    me.metastack = metastack;
    unpickler_write_barrier(me as *mut W_Unpickler as PyObjectRef);
    if cur(slot).memo.is_null() {
        let memo = new_memo(MEMO_SIZE)?;
        let me = cur(slot);
        me.memo = memo;
        unpickler_write_barrier(me as *mut W_Unpickler as PyObjectRef);
    }
    cur(slot).proto = 0;

    // [3.15-spec] `persistent_load` is read once, before the first opcode. The
    // base type has the method, so an AttributeError is the getter's own <->
    // `interp_pickle.py` reads it at each PERSID / BINPERSID and hides the
    // errors; evidence: v3.15.0 `Modules/_pickle.c load` (`PyObject_GetAttr`).
    let w_pers_load_func = pyre_interpreter::baseobjspace::getattr_str(
        pyre_object::gc_roots::shadow_stack_get(slot),
        "persistent_load",
    )?;
    let me = cur(slot);
    me.w_pers_load_func = w_pers_load_func;
    unpickler_write_barrier(me as *mut W_Unpickler as PyObjectRef);

    loop {
        let opcode = read_opcode(slot)?;
        if opcode == op::STOP {
            skip_consumed(slot)?;
            return pop(slot);
        }
        dispatch(slot, opcode)?;
    }
}

/// `_pickle_loads_impl` — unpickle from a bytes-like object.
pub(super) fn loads(
    data: PyObjectRef,
    fix_imports: PyObjectRef,
    encoding: PyObjectRef,
    errors: PyObjectRef,
    buffers: PyObjectRef,
) -> Result<PyObjectRef, PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(data);
    let data_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(fix_imports);
    let fix_imports_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(encoding);
    let encoding_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(errors);
    let errors_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(buffers);
    let buffers_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let unpickler = new_unpickler(type_object())?;
    let _ = pyre_object::gc_roots::pin_root(unpickler);
    let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let fix_imports = pyre_interpreter::baseobjspace::is_true(
        pyre_object::gc_roots::shadow_stack_get(fix_imports_slot),
    )?;
    let encoding = text_or_default(encoding_slot, "encoding", "ASCII")?;
    let errors = text_or_default(errors_slot, "errors", "strict")?;
    set_string_input(slot, pyre_object::gc_roots::shadow_stack_get(data_slot))?;
    let buffers = pyre_object::gc_roots::shadow_stack_get(buffers_slot);
    let w_buffers = if unsafe { pyre_object::is_none(buffers) } {
        pyre_object::w_none()
    } else {
        pyre_interpreter::baseobjspace::iter(buffers)?
    };
    let current = cur(slot);
    current.encoding = encoding;
    current.errors = errors;
    current.fix_imports = fix_imports;
    current.w_buffers = w_buffers;
    unpickler_write_barrier(pyre_object::gc_roots::shadow_stack_get(slot));
    load_impl(slot)
}

// ── stack / metastack helpers ────────────────────────────────────────

/// `Pdata_stack_underflow`.
fn stack_underflow(slot: usize) -> PyError {
    // [3.15-spec] one message, or "unexpected MARK found" under a MARK <->
    // `interp_pickle.py` `data_pop` / `_stack_top` name the opcode; evidence:
    // v3.15.0 `Modules/_pickle.c Pdata_stack_underflow`.
    if unsafe { rlist::ll_length(cur(slot).metastack as *mut RList) } > 0 {
        unpickling_error("unexpected MARK found")
    } else {
        unpickling_error("unpickling stack underflow")
    }
}

fn push(slot: usize, obj: PyObjectRef) -> Result<(), PyError> {
    if !unsafe { rlist::ll_append(cur(slot).stack as *mut RList, obj) } {
        return Err(pyre_interpreter::runtime_ops::fetch_memory_error());
    }
    Ok(())
}

/// `data_pop` — pop the top of the current stack.
fn pop(slot: usize) -> Result<PyObjectRef, PyError> {
    let stack = cur(slot).stack as *mut RList;
    if unsafe { rlist::ll_length(stack) } == 0 {
        return Err(stack_underflow(slot));
    }
    let obj = unsafe { rlist::ll_pop_default(stack) };
    if pyre_object::gc_hook::gc_alloc_failed_pending() {
        return Err(pyre_interpreter::runtime_ops::fetch_memory_error());
    }
    Ok(obj)
}

/// `_stack_top` — the top of the current stack without removing it.
fn top(slot: usize) -> Result<PyObjectRef, PyError> {
    let stack = cur(slot).stack as *mut RList;
    let n = unsafe { rlist::ll_length(stack) };
    if n == 0 {
        return Err(stack_underflow(slot));
    }
    Ok(unsafe { rlist::ll_getitem_fast(stack, n - 1) })
}

/// Replace the current stack top. The stack is not empty.
fn set_top(slot: usize, obj: PyObjectRef) {
    let stack = cur(slot).stack as *mut RList;
    unsafe {
        rlist::ll_setitem_fast(stack, rlist::ll_length(stack) - 1, obj);
    }
}

fn new_rlist() -> Result<PyObjectRef, PyError> {
    let stack = rlist::ll_newemptylist();
    if stack.is_null() {
        Err(pyre_interpreter::runtime_ops::fetch_memory_error())
    } else {
        Ok(stack as PyObjectRef)
    }
}

/// `_Unpickler_NewMemo`: a list of `size` unset slots.
fn new_memo(size: usize) -> Result<PyObjectRef, PyError> {
    let mut memo = new_rlist()?;
    if size > 0 {
        // `ll_new_items_array` clears a new array, so the added slots are `PY_NULL`.
        pyre_object::with_roots!(memo => unsafe {
            rlist::ll_list_resize_ge(memo as *mut RList, size as i64)
        });
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return Err(pyre_interpreter::runtime_ops::fetch_memory_error());
        }
    }
    Ok(memo)
}

/// `load_mark` — save the current stack and start a fresh one.
fn mark(slot: usize) -> Result<(), PyError> {
    let new = new_rlist()?;
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(new);
    let new_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    if !unsafe { rlist::ll_append(cur(slot).metastack as *mut RList, cur(slot).stack) } {
        return Err(pyre_interpreter::runtime_ops::fetch_memory_error());
    }
    let me = cur(slot);
    me.stack = pyre_object::gc_roots::shadow_stack_get(new_slot);
    unpickler_write_barrier(me as *mut W_Unpickler as PyObjectRef);
    Ok(())
}

/// `pop_mark` — return the items pushed since the last MARK and restore the
/// previous stack.
fn pop_mark(slot: usize) -> Result<PyObjectRef, PyError> {
    // [3.15-spec] message <-> `interp_pickle.py pop_mark` "no items on stack";
    // evidence: v3.15.0 `Modules/_pickle.c marker`.
    if unsafe { rlist::ll_length(cur(slot).metastack as *mut RList) } == 0 {
        return Err(unpickling_error("could not find MARK"));
    }
    let mut items = cur(slot).stack;
    let prev = pyre_object::with_roots!(items => unsafe {
        rlist::ll_pop_default(cur(slot).metastack as *mut RList)
    });
    if pyre_object::gc_hook::gc_alloc_failed_pending() {
        return Err(pyre_interpreter::runtime_ops::fetch_memory_error());
    }
    let me = cur(slot);
    me.stack = prev;
    unpickler_write_barrier(me as *mut W_Unpickler as PyObjectRef);
    Ok(items)
}

// ── out-of-band buffers ──────────────────────────────────────────────

/// `load_next_buffer` (NEXT_BUFFER) — push the next buffer from the
/// `buffers` iterator given at construction.
fn load_next_buffer(slot: usize) -> Result<(), PyError> {
    let w_buffers = cur(slot).w_buffers;
    if unsafe { pyre_object::is_none(w_buffers) } {
        return Err(unpickling_error(
            "pickle stream refers to out-of-band data but no *buffers* argument was given",
        ));
    }
    let next_buf = pyre_interpreter::baseobjspace::next(w_buffers);
    let w_buf = match next_buf {
        Ok(b) => b,
        Err(e) => {
            let (stop, e) = e.matches_stop_iteration_keep();
            return Err(if stop {
                unpickling_error("not enough out-of-band buffers")
            } else {
                e
            });
        }
    };
    push(slot, w_buf)
}

/// `load_readonly_buffer` (READONLY_BUFFER) — replace the top buffer with a
/// read-only memoryview onto it.
fn load_readonly_buffer(slot: usize) -> Result<(), PyError> {
    let mut w_buf = top(slot)?;
    let w_memoryview = pyre_object::with_roots!(w_buf => memoryview_type())?;
    let w_mv = call_fn(w_memoryview, &[w_buf])?;
    let w_readonly = call_meth(w_mv, "toreadonly", &[])?;
    set_top(slot, w_readonly);
    Ok(())
}

/// The `memoryview` builtin type via `space.builtin`.
fn memoryview_type() -> Result<PyObjectRef, PyError> {
    crate::module::_pickle::lookup_builtin("memoryview")
        .ok_or_else(|| unpickling_error("memoryview type unavailable"))
}

// ── memo helpers ─────────────────────────────────────────────────────

fn memo_size(slot: usize) -> usize {
    let memo = cur(slot).memo;
    if memo.is_null() {
        0
    } else {
        unsafe { rlist::ll_length(memo as *mut RList) }
    }
}

/// `_Unpickler_ResizeMemoList`.
fn memo_resize(slot: usize, new_size: usize) -> Result<(), PyError> {
    if cur(slot).memo.is_null() {
        let memo = new_memo(new_size)?;
        let me = cur(slot);
        me.memo = memo;
        unpickler_write_barrier(me as *mut W_Unpickler as PyObjectRef);
        return Ok(());
    }
    // An RList is a GC object of its own; `cur(slot)` keeps it alive, and
    // `ll_list_resize_ge` roots its argument itself.
    let memo = cur(slot).memo;
    unsafe {
        rlist::ll_list_resize_ge(memo as *mut RList, new_size as i64);
    }
    if pyre_object::gc_hook::gc_alloc_failed_pending() {
        Err(pyre_interpreter::runtime_ops::fetch_memory_error())
    } else {
        Ok(())
    }
}

fn memo_not_found(i: i64) -> PyError {
    unpickling_error(&format!("Memo value not found at index {i}"))
}

/// `_Unpickler_MemoPut` — store `w_val` at index `i`. A dense index grows the
/// list (NULL-filling any gap); a sparse index (`i >= memo_size` and
/// `i > memo_len * 2`) goes into `w_memo_dict` instead.
fn memo_put(slot: usize, i: i64, mut w_val: PyObjectRef) -> Result<(), PyError> {
    if i >= memo_size(slot) as i64 {
        if i > cur(slot).memo_len.saturating_mul(2) {
            let _roots = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(w_val);
            let val_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            if unsafe { pyre_object::is_none(cur(slot).w_memo_dict) } {
                let w_dict = pyre_object::dictmultiobject::w_dict_new();
                let me = cur(slot);
                me.w_memo_dict = w_dict;
                unpickler_write_barrier(me as *mut W_Unpickler as PyObjectRef);
            }
            let _ = pyre_object::gc_roots::pin_root(cur(slot).w_memo_dict);
            let dict_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            unsafe {
                pyre_object::dictmultiobject::w_dict_setitem(
                    pyre_object::gc_roots::shadow_stack_get(dict_slot),
                    i,
                    pyre_object::gc_roots::shadow_stack_get(val_slot),
                )
            };
            return Ok(());
        }
        pyre_object::with_roots!(w_val => memo_resize(
            slot,
            std::cmp::max(i.saturating_mul(2), i.saturating_add(1)) as usize,
        ))?;
    }
    let memo = cur(slot).memo as *mut RList;
    let was_unset = unsafe { rlist::ll_getitem_fast(memo, i as usize) }.is_null();
    unsafe { rlist::ll_setitem_fast(memo, i as usize, w_val) };
    if was_unset {
        cur(slot).memo_len += 1;
    }
    Ok(())
}

/// `load_memoize` — store `w_val` at `memo_len`.
fn memo_append(slot: usize, w_val: PyObjectRef) -> Result<(), PyError> {
    memo_put(slot, cur(slot).memo_len, w_val)
}

fn memo_get(slot: usize, i: i64) -> Result<PyObjectRef, PyError> {
    // A negative index must not wrap; treat it as absent.
    if i < 0 {
        return Err(memo_not_found(i));
    }
    let size = memo_size(slot);
    if (i as usize) < size {
        let v = unsafe { rlist::ll_getitem_fast(cur(slot).memo as *mut RList, i as usize) };
        if !v.is_null() {
            return Ok(v);
        }
    }
    if unsafe { pyre_object::is_none(cur(slot).w_memo_dict) } {
        return Err(memo_not_found(i));
    }
    // `_Unpickler_MemoGet`: box the index, then either migrate a dict entry
    // into a live slot or read it in place. `w_int_new` can collect.
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(cur(slot).w_memo_dict);
    let dict_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let w_key = pyre_object::w_int_new(i);
    let _ = pyre_object::gc_roots::pin_root(w_key);
    let key_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let size = memo_size(slot);
    let w_memo_dict = pyre_object::gc_roots::shadow_stack_get(dict_slot);
    let w_key = pyre_object::gc_roots::shadow_stack_get(key_slot);
    let found = if (i as usize) < size {
        match unsafe { pyre_object::dictmultiobject::w_dict_pop_checked(w_memo_dict, w_key) } {
            Ok(Some(v)) => {
                let _ = pyre_object::gc_roots::pin_root(v);
                let val_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                unsafe {
                    rlist::ll_setitem_fast(
                        cur(slot).memo as *mut RList,
                        i as usize,
                        pyre_object::gc_roots::shadow_stack_get(val_slot),
                    )
                };
                Some(pyre_object::gc_roots::shadow_stack_get(val_slot))
            }
            _ => None,
        }
    } else {
        unsafe { pyre_object::dictmultiobject::w_dict_lookup(w_memo_dict, w_key) }
    };
    match found {
        Some(v) if !v.is_null() => Ok(v),
        _ => Err(memo_not_found(i)),
    }
}

/// Replace the dense memo. `w_memo_dict` is left as-is:
/// `_Unpickler_MemoCleanup` does not touch `memo_dict`. Callers that drop it
/// (`_pickle_UnpicklerMemoProxy_clear_impl`, `Unpickler_clear`) do so themselves.
fn memo_replace_dense(slot: usize, memo: PyObjectRef) {
    let me = cur(slot);
    me.memo = memo;
    unpickler_write_barrier(me as *mut W_Unpickler as PyObjectRef);
}

/// `Unpickler_set_memo` dict branch: `_Unpickler_NewMemo(PyDict_GET_SIZE)`,
/// `_Unpickler_MemoPut` each pair against the current memo, then
/// `_Unpickler_MemoCleanup` and install the empty array.
fn memo_assign_from_dict(self_slot: usize, w_mapping: PyObjectRef) -> Result<(), PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_mapping);
    let mapping_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let n = unsafe {
        pyre_object::dictmultiobject::w_dict_len(pyre_object::gc_roots::shadow_stack_get(
            mapping_slot,
        ))
    };
    let replacement = new_memo(n)?;
    let _ = pyre_object::gc_roots::pin_root(replacement);
    let new_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let pairs = unsafe {
        pyre_object::dictmultiobject::w_dict_items(pyre_object::gc_roots::shadow_stack_get(
            mapping_slot,
        ))
    };
    let mut flat = Vec::with_capacity(pairs.len() * 2);
    for (k, v) in pairs {
        flat.push(k);
        flat.push(v);
    }
    let n_flat = flat.len();
    let base = pyre_object::gc_roots::pin_roots(&flat);
    for i in (0..n_flat).step_by(2) {
        let w_key = pyre_object::gc_roots::shadow_stack_get(base + i);
        if unsafe { !pyre_object::is_int_or_long(w_key) } {
            return Err(PyError::type_error("memo key must be integers"));
        }
        let idx = pyre_interpreter::baseobjspace::int_w(w_key)?;
        if idx < 0 {
            return Err(PyError::value_error("memo key must be positive integers."));
        }
        memo_put(
            self_slot,
            idx,
            pyre_object::gc_roots::shadow_stack_get(base + i + 1),
        )?;
    }
    memo_replace_dense(self_slot, pyre_object::gc_roots::shadow_stack_get(new_slot));
    Ok(())
}

// ── reading ──────────────────────────────────────────────────────────

fn eof_error(message: &str) -> PyError {
    PyError::new(pyre_interpreter::PyErrorKind::EOFError, message)
}

fn truncated() -> PyError {
    unpickling_error("pickle data was truncated")
}

/// `_Unpickler_ReadFromFile`: the first file read is capped here, then the
/// buffer grows geometrically so a truncated stream cannot force one
/// allocation of the declared size (`MIN_READ_BUF_SIZE`).
const MIN_READ_BUF_SIZE: usize = 1 << 20;
const PREFETCH: usize = 8192 * 16;

fn buffer_remaining(me: &W_Unpickler) -> u64 {
    if me.input_len >= me.next_read_idx {
        (me.input_len - me.next_read_idx) as u64
    } else {
        0
    }
}

/// Copy `n` bytes from `w_input` starting at `start`. The buffer is exact
/// `bytes`; the caller copies immediately so the slice is not held across a
/// Python call.
fn copy_from_input(slot: usize, start: i64, n: usize) -> Vec<u8> {
    let w_input = cur(slot).w_input;
    let data = unsafe { pyre_object::bytesobject::w_bytes_data(w_input) };
    let start = start as usize;
    data[start..start + n].to_vec()
}

/// `_Unpickler_SetStringInput` — pin `w_data` across the buffer view.
fn bytes_like_input(w_data: PyObjectRef) -> Result<PyObjectRef, PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_data);
    let data_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    match pyre_interpreter::typedef::buffer_as_bytes_like(pyre_object::gc_roots::shadow_stack_get(
        data_slot,
    ))? {
        None => {
            let name = pyre_interpreter::baseobjspace::object_functionstr_type_name(
                pyre_object::gc_roots::shadow_stack_get(data_slot),
            );
            Err(PyError::type_error(format!(
                "a bytes-like object is required, not '{name}'"
            )))
        }
        Some(x) => {
            if unsafe { pyre_object::is_exact_type(x, &pyre_object::bytesobject::BYTES_TYPE) } {
                Ok(x)
            } else {
                let _ = pyre_object::gc_roots::pin_root(x);
                let x_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                let raw = unsafe {
                    pyre_object::bytesobject::bytes_like_data(
                        pyre_object::gc_roots::shadow_stack_get(x_slot),
                    )
                }
                .to_vec();
                Ok(pyre_object::w_bytes_from_bytes(&raw))
            }
        }
    }
}

/// `_Unpickler_SetStringInput`.
fn set_string_input(slot: usize, w_data: PyObjectRef) -> Result<usize, PyError> {
    let w_bytes = bytes_like_input(w_data)?;
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_bytes);
    let bytes_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let w_bytes = pyre_object::gc_roots::shadow_stack_get(bytes_slot);
    let len = unsafe { pyre_object::bytesobject::w_bytes_len(w_bytes) };
    let me = cur(slot);
    me.w_input = w_bytes;
    me.input_len = len as i64;
    me.next_read_idx = 0;
    me.prefetched_idx = len as i64;
    me.frame_end = -1;
    unpickler_write_barrier(pyre_object::gc_roots::shadow_stack_get(slot));
    Ok(len)
}

/// `_Unpickler_EndFrame`.
fn end_frame(slot: usize) {
    let me = cur(slot);
    me.input_len = me.saved_input_len;
    me.frame_end = -1;
}

/// `_Unpickler_LeaveFrame`.
fn leave_frame(slot: usize, straddle: bool) -> Result<(), PyError> {
    if straddle {
        Err(unpickling_error("pickle exhausted before end of frame"))
    } else {
        end_frame(slot);
        Ok(())
    }
}

/// `_Unpickler_SkipConsumed`.
fn skip_consumed(slot: usize) -> Result<(), PyError> {
    let consumed = cur(slot).next_read_idx - cur(slot).prefetched_idx;
    if consumed <= 0 {
        return Ok(());
    }
    let _ = call_with_int(cur(slot).w_file_read, consumed)?;
    cur(slot).prefetched_idx = cur(slot).next_read_idx;
    Ok(())
}

fn call_with_int(callable: PyObjectRef, n: i64) -> Result<PyObjectRef, PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(callable);
    let call_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let w_n = pyre_object::w_int_new(n);
    let _ = pyre_object::gc_roots::pin_root(w_n);
    let n_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    call_fn(
        pyre_object::gc_roots::shadow_stack_get(call_slot),
        &[pyre_object::gc_roots::shadow_stack_get(n_slot)],
    )
}

/// `_Unpickler_ReadIntoFromFile` — append exactly `n` bytes to `out`.
fn read_into_from_file(slot: usize, out: &mut Vec<u8>, n: usize) -> Result<(), PyError> {
    if n == 0 {
        return Ok(());
    }
    if unsafe { pyre_object::is_none(cur(slot).w_file_readinto) } {
        let data = call_with_int(cur(slot).w_file_read, n as i64)?;
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(data);
        let data_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let data = pyre_object::gc_roots::shadow_stack_get(data_slot);
        if !unsafe { pyre_object::bytesobject::is_bytes(data) } {
            let ty = pyre_interpreter::typedef::r#type(data)
                .map_or(pyre_object::PY_NULL, |p| p.as_ptr());
            let _ = pyre_object::gc_roots::pin_root(ty);
            let ty_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let ty_repr = unsafe {
                pyre_interpreter::display::py_repr_wtf8(pyre_object::gc_roots::shadow_stack_get(
                    ty_slot,
                ))
            }?;
            return Err(PyError::value_error(
                pyre_interpreter::display::wtf8_format!(
                    "read() returned non-bytes object (",
                    ty_repr,
                    ")"
                ),
            ));
        }
        let len = unsafe { pyre_object::bytesobject::w_bytes_len(data) };
        if len < n {
            return Err(truncated());
        }
        out.extend_from_slice(&unsafe { pyre_object::bytesobject::w_bytes_data(data) }[..n]);
        return Ok(());
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let ba = pyre_object::bytearrayobject::w_bytearray_new(n);
    let _ = pyre_object::gc_roots::pin_root(ba);
    let ba_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let view = pyre_interpreter::builtins::w_memoryview_new(
        pyre_object::gc_roots::shadow_stack_get(ba_slot),
    )?;
    let _ = pyre_object::gc_roots::pin_root(view);
    let view_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(cur(slot).w_file_readinto);
    let readinto_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let result = call_fn(
        pyre_object::gc_roots::shadow_stack_get(readinto_slot),
        &[pyre_object::gc_roots::shadow_stack_get(view_slot)],
    )?;
    let _ = pyre_object::gc_roots::pin_root(result);
    let result_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let result = pyre_object::gc_roots::shadow_stack_get(result_slot);
    if !unsafe { pyre_object::is_int_or_long(result) } {
        return Err(PyError::type_error("an integer is required"));
    }
    let read_size = pyre_interpreter::baseobjspace::int_w(result)?;
    if read_size < 0 {
        return Err(PyError::value_error("readinto() returned negative size"));
    }
    if (read_size as u64) < n as u64 {
        return Err(truncated());
    }
    let ba = pyre_object::gc_roots::shadow_stack_get(ba_slot);
    if unsafe { pyre_object::bytearrayobject::w_bytearray_len(ba) } < n {
        return Err(truncated());
    }
    out.extend_from_slice(&unsafe { pyre_object::bytearrayobject::w_bytearray_data(ba) }[..n]);
    Ok(())
}

/// `_Unpickler_ReadFromFile` for a byte count.
fn read_from_file(slot: usize, n: usize) -> Result<usize, PyError> {
    skip_consumed(slot)?;
    if !unsafe { pyre_object::is_none(cur(slot).w_file_peek) } && n < PREFETCH {
        match call_with_int(cur(slot).w_file_peek, PREFETCH as i64) {
            Err(mut err) => {
                if err.match_(
                    pyre_object::PY_NULL,
                    pyre_interpreter::builtins::lookup_exc_class("NotImplementedError")
                        .unwrap_or(pyre_object::PY_NULL),
                ) {
                    cur(slot).w_file_peek = pyre_object::w_none();
                    unpickler_write_barrier(pyre_object::gc_roots::shadow_stack_get(slot));
                } else {
                    return Err(err);
                }
            }
            Ok(data) => {
                let _roots = pyre_object::gc_roots::push_roots();
                let _ = pyre_object::gc_roots::pin_root(data);
                let data_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                let len =
                    set_string_input(slot, pyre_object::gc_roots::shadow_stack_get(data_slot))?;
                cur(slot).prefetched_idx = 0;
                if n <= len {
                    return Ok(n);
                }
            }
        }
    }
    let first = n.min(MIN_READ_BUF_SIZE);
    let data = call_with_int(cur(slot).w_file_read, first as i64)?;
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(data);
    let data_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    if n == first {
        return set_string_input(slot, pyre_object::gc_roots::shadow_stack_get(data_slot));
    }
    let w_bytes = bytes_like_input(pyre_object::gc_roots::shadow_stack_get(data_slot))?;
    let _ = pyre_object::gc_roots::pin_root(w_bytes);
    let bytes_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let w_bytes = pyre_object::gc_roots::shadow_stack_get(bytes_slot);
    let len = unsafe { pyre_object::bytesobject::w_bytes_len(w_bytes) };
    if len < first {
        return set_string_input(slot, pyre_object::gc_roots::shadow_stack_get(bytes_slot));
    }
    let mut buf = unsafe { pyre_object::bytesobject::w_bytes_data(w_bytes) }[..first].to_vec();
    let mut cursize = first;
    while cursize < n {
        let add = cursize.min(n - cursize);
        read_into_from_file(slot, &mut buf, add)?;
        cursize += add;
    }
    let w_new = pyre_object::w_bytes_from_bytes(&buf);
    let _ = pyre_object::gc_roots::pin_root(w_new);
    let new_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    set_string_input(slot, pyre_object::gc_roots::shadow_stack_get(new_slot))
}

/// `_Unpickler_ReadFromFile` with `READ_WHOLE_LINE`.
fn read_line_from_file(slot: usize) -> Result<usize, PyError> {
    skip_consumed(slot)?;
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(cur(slot).w_file_readline);
    let readline_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let data = call_fn(pyre_object::gc_roots::shadow_stack_get(readline_slot), &[])?;
    let _ = pyre_object::gc_roots::pin_root(data);
    let data_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    set_string_input(slot, pyre_object::gc_roots::shadow_stack_get(data_slot))
}

/// `_Unpickler_Read` + `_Unpickler_ReadImpl`: make `n` bytes available, consume
/// them, and return their start in `w_input`.
fn consume(slot: usize, n: usize) -> Result<i64, PyError> {
    if n as u64 > buffer_remaining(cur(slot)) && cur(slot).frame_end >= 0 {
        leave_frame(slot, cur(slot).next_read_idx < cur(slot).frame_end)?;
    }
    if n as u64 > buffer_remaining(cur(slot)) {
        if unsafe { pyre_object::is_none(cur(slot).w_file_read) } || read_from_file(slot, n)? < n {
            return Err(truncated());
        }
        // The new buffer is read from its start.
        cur(slot).next_read_idx = 0;
    }
    let me = cur(slot);
    let start = me.next_read_idx;
    me.next_read_idx = start + n as i64;
    Ok(start)
}

/// One byte from `w_input` after [`consume`], without copying a Vec.
fn read_byte(slot: usize) -> Result<u8, PyError> {
    let start = consume(slot, 1)?;
    let data = unsafe { pyre_object::bytesobject::w_bytes_data(cur(slot).w_input) };
    Ok(data[start as usize])
}

/// Read the dispatch loop's next opcode byte.
/// `load` turns UnpicklingError (subclasses included) from this read into
/// EOFError "Ran out of input" (`Modules/_pickle.c load`; `interp_pickle.py`
/// `W_Unpickler.load`).
fn read_opcode(slot: usize) -> Result<u8, PyError> {
    match read_byte(slot) {
        Ok(b) => Ok(b),
        Err(mut err) => {
            if err.match_(pyre_object::PY_NULL, unpickling_error_class()) {
                Err(eof_error("Ran out of input"))
            } else {
                Err(err)
            }
        }
    }
}

/// Read one payload byte (from the active frame, else the file).
fn read1(slot: usize) -> Result<u8, PyError> {
    read_byte(slot)
}

/// `_Unframer.read_with_offset` for a fixed-size argument.
fn read_array<const N: usize>(slot: usize) -> Result<[u8; N], PyError> {
    let start = consume(slot, N)? as usize;
    let data = unsafe { pyre_object::bytesobject::w_bytes_data(cur(slot).w_input) };
    let mut out = [0u8; N];
    out.copy_from_slice(&data[start..start + N]);
    Ok(out)
}

/// `_Unpickler_Read`.
fn read(slot: usize, n: usize) -> Result<Vec<u8>, PyError> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let start = consume(slot, n)?;
    Ok(copy_from_input(slot, start, n))
}

/// Append at most `need` buffered bytes and advance `next_read_idx`.
fn take_buffered(slot: usize, out: &mut Vec<u8>, need: usize) -> usize {
    let me = cur(slot);
    let in_buffer = buffer_remaining(me);
    if in_buffer == 0 {
        return 0;
    }
    let to_read = (need as u64).min(in_buffer) as usize;
    let start = me.next_read_idx;
    let chunk = copy_from_input(slot, start, to_read);
    cur(slot).next_read_idx = start + to_read as i64;
    out.extend_from_slice(&chunk);
    to_read
}

/// `_Unpickler_ReadInto` — append `n` bytes to `out`.
fn read_into(slot: usize, out: &mut Vec<u8>, n: usize) -> Result<(), PyError> {
    if n == 0 {
        return Ok(());
    }
    let mut need = n;
    let taken = take_buffered(slot, out, need);
    need -= taken;
    if need == 0 {
        return Ok(());
    }
    if cur(slot).frame_end >= 0 {
        leave_frame(slot, taken > 0)?;
        let taken = take_buffered(slot, out, need);
        need -= taken;
        if need == 0 {
            return Ok(());
        }
    }
    if unsafe { pyre_object::is_none(cur(slot).w_file_read) } {
        return Err(truncated());
    }
    skip_consumed(slot)?;
    read_into_from_file(slot, out, need)
}

/// Loop of `load_counted_binbytes`.
fn read_counted_bytes(slot: usize, size: usize) -> Result<Vec<u8>, PyError> {
    let mut data = Vec::new();
    let mut cursize = size.min(MIN_READ_BUF_SIZE);
    loop {
        let prev = data.len();
        read_into(slot, &mut data, cursize - prev)?;
        if cursize >= size {
            break;
        }
        cursize += cursize.min(size - cursize);
    }
    Ok(data)
}

fn binsize_overflow(what: &str) -> PyError {
    PyError::overflow_error(format!(
        "{what} exceeds system's maximum size of {} bytes",
        isize::MAX
    ))
}

fn dispatch(slot: usize, opcode: u8) -> Result<(), PyError> {
    match opcode {
        x if x == op::PROTO => {
            let p = read1(slot)? as i64;
            if !(0..=HIGHEST_PROTOCOL).contains(&p) {
                return Err(PyError::value_error("unsupported pickle protocol"));
            }
            cur(slot).proto = p;
        }
        x if x == op::FRAME => {
            let sz = read_array::<8>(slot)?;
            // `load_frame`: a new frame must not begin before the current
            // one ends. Its header may lie at the tail of the current frame
            // if it drains it.
            if cur(slot).frame_end >= 0 {
                if cur(slot).next_read_idx < cur(slot).frame_end {
                    return Err(unpickling_error(
                        "beginning of a new frame before end of current frame",
                    ));
                }
                end_frame(slot);
            }
            let frame_size = calc_binsize(&sz).ok_or_else(|| {
                PyError::overflow_error(format!(
                    "FRAME length exceeds system's maximum of {} bytes",
                    isize::MAX
                ))
            })?;
            let start = consume(slot, frame_size)?;
            let me = cur(slot);
            me.next_read_idx = start;
            me.frame_end = start + frame_size as i64;
            me.saved_input_len = me.input_len;
            me.input_len = me.frame_end;
        }
        x if x == op::NONE => push(slot, pyre_object::w_none())?,
        x if x == op::NEWTRUE => push(slot, pyre_object::w_bool_from(true))?,
        x if x == op::NEWFALSE => push(slot, pyre_object::w_bool_from(false))?,
        x if x == op::BININT => {
            let v = i32::from_le_bytes(read_array(slot)?) as i64;
            push(slot, pyre_object::w_int_new(v))?;
        }
        x if x == op::BININT1 => {
            let v = read1(slot)? as i64;
            push(slot, pyre_object::w_int_new(v))?;
        }
        x if x == op::BININT2 => {
            let v = u16::from_le_bytes(read_array(slot)?) as i64;
            push(slot, pyre_object::w_int_new(v))?;
        }
        x if x == op::LONG1 => {
            let n = read1(slot)? as usize;
            let d = read(slot, n)?;
            push(slot, decode_long(&d))?;
        }
        x if x == op::LONG4 => {
            let n = i32::from_le_bytes(read_array(slot)?);
            if n < 0 {
                // Corrupt or hostile pickle -- we never write one like this.
                return Err(unpickling_error("LONG pickle has negative byte count"));
            }
            let d = read(slot, n as usize)?;
            push(slot, decode_long(&d))?;
        }
        x if x == op::BINFLOAT => {
            let f = f64::from_be_bytes(read_array(slot)?);
            push(slot, pyre_object::w_float_new(f))?;
        }
        x if x == op::INT => {
            let s = read_line(slot)?;
            let w = match s.as_str() {
                "00" => pyre_object::w_bool_from(false),
                "01" => pyre_object::w_bool_from(true),
                _ => parse_int_text(&s)?,
            };
            push(slot, w)?;
        }
        x if x == op::LONG => {
            let mut s = read_line(slot)?;
            // strip the Python 2 'L' suffix, if present.
            if s.ends_with('L') {
                s.pop();
            }
            push(slot, parse_int_text(&s)?)?;
        }
        x if x == op::FLOAT => {
            let s = read_line(slot)?;
            let f = s
                .trim()
                .parse::<f64>()
                .map_err(|_| PyError::value_error("could not convert string to float"))?;
            push(slot, pyre_object::w_float_new(f))?;
        }
        x if x == op::UNICODE => {
            // raw-unicode-escape over the line's raw bytes.
            let data = read_line_bytes(slot)?;
            let w_bytes = pyre_object::w_bytes_from_bytes(&data);
            let w_uni = call_meth(
                w_bytes,
                "decode",
                &[pyre_object::w_str_new("raw-unicode-escape")],
            )?;
            push(slot, w_uni)?;
        }
        x if x == op::SHORT_BINUNICODE => {
            let n = read1(slot)? as usize;
            let d = read(slot, n)?;
            push(slot, str_from_utf8(&d)?)?;
        }
        x if x == op::BINUNICODE => {
            let n = u32::from_le_bytes(read_array(slot)?) as usize;
            let d = read(slot, n)?;
            push(slot, str_from_utf8(&d)?)?;
        }
        x if x == op::BINUNICODE8 => {
            let nb = read_array::<8>(slot)?;
            let n = calc_binsize(&nb).ok_or_else(|| binsize_overflow("BINUNICODE"))?;
            let d = read(slot, n)?;
            push(slot, str_from_utf8(&d)?)?;
        }
        x if x == op::SHORT_BINBYTES => {
            let n = read1(slot)? as usize;
            let d = read_counted_bytes(slot, n)?;
            push(slot, pyre_object::w_bytes_from_bytes(&d))?;
        }
        x if x == op::BINBYTES => {
            let n = u32::from_le_bytes(read_array(slot)?) as usize;
            let d = read_counted_bytes(slot, n)?;
            push(slot, pyre_object::w_bytes_from_bytes(&d))?;
        }
        x if x == op::BINBYTES8 => {
            let nb = read_array::<8>(slot)?;
            let n = calc_binsize(&nb).ok_or_else(|| binsize_overflow("BINBYTES"))?;
            let d = read_counted_bytes(slot, n)?;
            push(slot, pyre_object::w_bytes_from_bytes(&d))?;
        }
        // ── legacy protocol-0/1 str ───────────────────────────────────
        x if x == op::STRING => {
            // A protocol-0 quoted py2 str: strip the matching outer quotes,
            // decode the bytes-literal escapes, then apply `encoding`/`errors`.
            let line = read_line_bytes(slot)?;
            let data = strip_string_quotes(&line)?;
            let raw = escape_decode(&data)?;
            let w = decode_string(slot, &raw)?;
            push(slot, w)?;
        }
        x if x == op::BINSTRING => {
            // Deprecated BINSTRING uses a signed 32-bit length.
            let n = i32::from_le_bytes(read_array(slot)?);
            if n < 0 {
                return Err(unpickling_error("BINSTRING pickle has negative byte count"));
            }
            let d = read(slot, n as usize)?;
            let w = decode_string(slot, &d)?;
            push(slot, w)?;
        }
        x if x == op::SHORT_BINSTRING => {
            let n = read1(slot)? as usize;
            let d = read(slot, n)?;
            let w = decode_string(slot, &d)?;
            push(slot, w)?;
        }
        // ── stack ────────────────────────────────────────────────────
        x if x == op::MARK => mark(slot)?,
        x if x == op::POP => {
            if unsafe { rlist::ll_length(cur(slot).stack as *mut RList) } > 0 {
                pop(slot)?;
            } else if unsafe { rlist::ll_length(cur(slot).metastack as *mut RList) } > 0 {
                pop_mark(slot)?;
            } else {
                return Err(stack_underflow(slot));
            }
        }
        x if x == op::POP_MARK => {
            pop_mark(slot)?;
        }
        x if x == op::DUP => {
            let v = top(slot)?;
            push(slot, v)?;
        }
        // ── tuple ─────────────────────────────────────────────────────
        x if x == op::EMPTY_TUPLE => push(slot, pyre_object::tupleobject::w_tuple_new(Vec::new()))?,
        x if x == op::TUPLE => {
            let items = pop_mark(slot)?;
            push(slot, items_to_tuple(items))?;
        }
        x if x == op::TUPLE1 => {
            let a = pop(slot)?;
            push(slot, pyre_object::tupleobject::w_tuple_new(vec![a]))?;
        }
        x if x == op::TUPLE2 => {
            let mut b = pop(slot)?;
            let a = pyre_object::with_roots!(b => pop(slot))?;
            push(slot, pyre_object::tupleobject::w_tuple_new(vec![a, b]))?;
        }
        x if x == op::TUPLE3 => {
            let mut c = pop(slot)?;
            let mut b = pyre_object::with_roots!(c => pop(slot))?;
            let a = pyre_object::with_roots!(b, c => pop(slot))?;
            push(slot, pyre_object::tupleobject::w_tuple_new(vec![a, b, c]))?;
        }
        // ── list ──────────────────────────────────────────────────────
        x if x == op::EMPTY_LIST => push(slot, pyre_object::listobject::w_list_new(Vec::new()))?,
        x if x == op::LIST => {
            let items = pop_mark(slot)?;
            push(slot, items_to_list(items))?;
        }
        x if x == op::APPEND => {
            let mut value = pop(slot)?;
            let w_list = pyre_object::with_roots!(value => top(slot))?;
            call_meth(w_list, "append", &[value])?;
        }
        x if x == op::APPENDS => {
            let items = pop_mark(slot)?;
            // Pin `items` so the `extend`/`append` lookups (which may allocate
            // and collect) do not strand it; re-read the list top per call.
            let _roots = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(items);
            let items_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let w_list = top(slot)?;
            match pyre_interpreter::baseobjspace::findattr_result(w_list, "extend")? {
                Some(extend) if !unsafe { pyre_object::is_none(extend) } => {
                    let _ = pyre_object::gc_roots::pin_root(extend);
                    let extend_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                    let w_items =
                        items_to_list(pyre_object::gc_roots::shadow_stack_get(items_slot));
                    call_fn(
                        pyre_object::gc_roots::shadow_stack_get(extend_slot),
                        &[w_items],
                    )?;
                }
                _ => {
                    // `do_append`: GetAttr `append` even when the item list
                    // is empty (`b'N(e.'` must raise AttributeError).
                    let w_list = top(slot)?;
                    let append = pyre_interpreter::baseobjspace::getattr_str(w_list, "append")?;
                    let _ = pyre_object::gc_roots::pin_root(append);
                    let append_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                    let n = unsafe {
                        rlist::ll_length(
                            pyre_object::gc_roots::shadow_stack_get(items_slot) as *mut RList
                        )
                    };
                    for i in 0..n {
                        let item = unsafe {
                            rlist::ll_getitem_fast(
                                pyre_object::gc_roots::shadow_stack_get(items_slot) as *mut RList,
                                i,
                            )
                        };
                        call_fn(
                            pyre_object::gc_roots::shadow_stack_get(append_slot),
                            &[item],
                        )?;
                    }
                }
            }
        }
        // ── dict ──────────────────────────────────────────────────────
        x if x == op::EMPTY_DICT => push(slot, pyre_object::dictmultiobject::w_dict_new())?,
        x if x == op::DICT => {
            let mut items = pop_mark(slot)?;
            let w_dict =
                pyre_object::with_roots!(items => pyre_object::dictmultiobject::w_dict_new());
            let w_dict = dict_update_from_pairs(w_dict, items, "DICT")?;
            push(slot, w_dict)?;
        }
        x if x == op::SETITEM => {
            let mut value = pop(slot)?;
            let mut key = pyre_object::with_roots!(value => pop(slot))?;
            let w_dict = pyre_object::with_roots!(key, value => top(slot))?;
            pyre_interpreter::baseobjspace::setitem(w_dict, key, value)?;
        }
        x if x == op::SETITEMS => {
            let mut items = pop_mark(slot)?;
            let w_dict = pyre_object::with_roots!(items => top(slot))?;
            dict_update_from_pairs(w_dict, items, "SETITEMS")?;
        }
        // ── set / frozenset ───────────────────────────────────────────
        x if x == op::EMPTY_SET => push(slot, pyre_object::setobject::w_set_new())?,
        x if x == op::FROZENSET => {
            let items = pop_mark(slot)?;
            let w_set = items_to_frozenset(items)?;
            push(slot, w_set)?;
        }
        x if x == op::ADDITEMS => {
            let items = pop_mark(slot)?;
            let _roots = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(items);
            let items_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let w_set = top(slot)?;
            let w_set_type =
                pyre_interpreter::typedef::gettypeobject(&pyre_object::setobject::SET_TYPE);
            if unsafe { pyre_interpreter::baseobjspace::isinstance_w(w_set, w_set_type) } {
                // `PySet_Check`: `set` and its subclasses (not `frozenset`)
                // take the `update` path; `set.update(items)` dispatches
                // through the (possibly overridden) method.
                let _ = pyre_object::gc_roots::pin_root(w_set);
                let set_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                let w_tuple = items_to_tuple(pyre_object::gc_roots::shadow_stack_get(items_slot));
                call_meth(
                    pyre_object::gc_roots::shadow_stack_get(set_slot),
                    "update",
                    &[w_tuple],
                )?;
            } else {
                // `load_additems`: GetAttr `add` even when the item list is
                // empty (`b'N(\x90.'` must raise AttributeError).
                let w_set = top(slot)?;
                let add = pyre_interpreter::baseobjspace::getattr_str(w_set, "add")?;
                let _ = pyre_object::gc_roots::pin_root(add);
                let add_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                let n = unsafe {
                    rlist::ll_length(
                        pyre_object::gc_roots::shadow_stack_get(items_slot) as *mut RList
                    )
                };
                for i in 0..n {
                    let item = unsafe {
                        rlist::ll_getitem_fast(
                            pyre_object::gc_roots::shadow_stack_get(items_slot) as *mut RList,
                            i,
                        )
                    };
                    call_fn(pyre_object::gc_roots::shadow_stack_get(add_slot), &[item])?;
                }
            }
        }
        // ── bytearray ─────────────────────────────────────────────────
        x if x == op::BYTEARRAY8 => {
            let nb = read_array::<8>(slot)?;
            let n = calc_binsize(&nb).ok_or_else(|| binsize_overflow("BYTEARRAY8"))?;
            let d = read_counted_bytes(slot, n)?;
            push(
                slot,
                pyre_object::bytearrayobject::w_bytearray_from_bytes(&d),
            )?;
        }
        // ── proto-5 out-of-band buffers ───────────────────────────────
        x if x == op::NEXT_BUFFER => load_next_buffer(slot)?,
        x if x == op::READONLY_BUFFER => load_readonly_buffer(slot)?,
        // ── global / reduce / build ───────────────────────────────────
        x if x == op::GLOBAL => {
            let module = read_line(slot)?;
            let name = read_line(slot)?;
            // `_pickle.c load_global`: both newline-terminated operands must
            // contain at least one byte. Letting an empty module reach
            // `__import__` leaks its incidental `ValueError("Empty module
            // name")`; the opcode contract reports truncated pickle data.
            if module.is_empty() || name.is_empty() {
                return Err(unpickling_error("pickle data was truncated"));
            }
            // interp_pickle.py:2539-2546 — PyPy's compact homogeneous-list
            // globals are internal sentinels, not importable Python callables.
            if module == "pypy._builtin" {
                let kind = match name.as_str() {
                    "_ascii_list_unpickle" => Some(PackedListKind::Ascii),
                    "_bytes_list_unpickle" => Some(PackedListKind::Bytes),
                    _ => None,
                };
                if let Some(kind) = kind {
                    push(slot, packed_list_sentinel(kind))?;
                    return Ok(());
                }
            }
            let v = call_find_class_names(slot, &module, &name)?;
            push(slot, v)?;
        }
        x if x == op::STACK_GLOBAL => {
            let mut w_name = pop(slot)?;
            let w_module = pyre_object::with_roots!(w_name => pop(slot))?;
            if !unsafe { pyre_object::is_str(w_name) } || !unsafe { pyre_object::is_str(w_module) }
            {
                return Err(unpickling_error("STACK_GLOBAL requires str"));
            }
            let v = call_find_class(slot, w_module, w_name)?;
            push(slot, v)?;
        }
        x if x == op::EXT1 => {
            let code = read1(slot)? as i64;
            get_extension(slot, code)?;
        }
        x if x == op::EXT2 => {
            let code = u16::from_le_bytes(read_array(slot)?) as i64;
            get_extension(slot, code)?;
        }
        x if x == op::EXT4 => {
            let code = i32::from_le_bytes(read_array(slot)?) as i64;
            get_extension(slot, code)?;
        }
        x if x == op::REDUCE => {
            let mut w_args = pop(slot)?;
            let w_func = pyre_object::with_roots!(w_args => top(slot))?;
            let _roots = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(w_args);
            let args_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let _ = pyre_object::gc_roots::pin_root(w_func);
            let func_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            // `_pickle.c:load_reduce` rejects a non-tuple argument list before
            // the callable ever runs, so an iterable operand is a stream error
            // rather than something argument expansion reports.
            if !unsafe { pyre_object::is_tuple(pyre_object::gc_roots::shadow_stack_get(args_slot)) }
            {
                return Err(PyError::type_error("argument list must be a tuple"));
            }
            let packed_kind = if pyre_interpreter::baseobjspace::is_w(
                pyre_object::gc_roots::shadow_stack_get(func_slot),
                packed_list_sentinel(PackedListKind::Ascii),
            ) {
                Some(PackedListKind::Ascii)
            } else if pyre_interpreter::baseobjspace::is_w(
                pyre_object::gc_roots::shadow_stack_get(func_slot),
                packed_list_sentinel(PackedListKind::Bytes),
            ) {
                Some(PackedListKind::Bytes)
            } else {
                None
            };
            if let Some(kind) = packed_kind {
                // interp_pickle.py:2628-2633 — bypass the generic Python call
                // and rebuild the specialized-list payload directly.
                let w_obj = packed_list_from_args(
                    pyre_object::gc_roots::shadow_stack_get(args_slot),
                    kind,
                )?;
                let _ = pyre_object::gc_roots::pin_root(w_obj);
                let result_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                set_top(slot, pyre_object::gc_roots::shadow_stack_get(result_slot));
                return Ok(());
            }
            // PyPy `Arguments(space, [], w_stararg=w_args)` accepts every
            // iterable and delegates non-iterable failure to argument
            // expansion; REDUCE does not impose a tuple-only shortcut.
            let args_arr = pyre_interpreter::argument::combine_starargs_wrapped(
                pyre_object::object_array::prebuilt_empty_object_array(),
                pyre_object::gc_roots::shadow_stack_get(args_slot),
                pyre_object::gc_roots::shadow_stack_get(func_slot),
            )?;
            let _ = pyre_object::gc_roots::pin_root(args_arr as PyObjectRef);
            let arr_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let args_arr = pyre_object::gc_roots::shadow_stack_get(arr_slot)
                as *mut pyre_object::FixedObjectArray;
            let w_obj = call_fn(pyre_object::gc_roots::shadow_stack_get(func_slot), unsafe {
                (*args_arr).as_slice()
            })?;
            let _ = pyre_object::gc_roots::pin_root(w_obj);
            let result_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            // The callable remains in place at stack[-1], matching PyPy's
            // `_stack_top`; replace it with the reduction result.
            set_top(slot, pyre_object::gc_roots::shadow_stack_get(result_slot));
        }
        x if x == op::NEWOBJ => {
            let mut w_args = pop(slot)?;
            let w_cls = pyre_object::with_roots!(w_args => pop(slot))?;
            let w_obj = new_instance_star(w_cls, w_args, None)?;
            push(slot, w_obj)?;
        }
        x if x == op::NEWOBJ_EX => {
            let mut w_kwargs = pop(slot)?;
            let mut w_args = pyre_object::with_roots!(w_kwargs => pop(slot))?;
            let w_cls = pyre_object::with_roots!(w_args, w_kwargs => pop(slot))?;
            let w_obj = new_instance_star(w_cls, w_args, Some(w_kwargs))?;
            push(slot, w_obj)?;
        }
        x if x == op::BUILD => {
            let mut w_state = pop(slot)?;
            let w_inst = pyre_object::with_roots!(w_state => top(slot))?;
            build_instance(w_inst, w_state)?;
        }
        // ── memo ──────────────────────────────────────────────────────
        x if x == op::MEMOIZE => {
            let v = top(slot)?;
            memo_append(slot, v)?;
        }
        x if x == op::PUT => {
            let i = read_line_int(slot)?;
            if i < 0 {
                return Err(PyError::value_error("negative PUT argument"));
            }
            let v = top(slot)?;
            memo_put(slot, i, v)?;
        }
        x if x == op::BINPUT => {
            let i = read1(slot)? as i64;
            let v = top(slot)?;
            memo_put(slot, i, v)?;
        }
        x if x == op::LONG_BINPUT => {
            let i = u32::from_le_bytes(read_array(slot)?) as i64;
            let v = top(slot)?;
            memo_put(slot, i, v)?;
        }
        x if x == op::GET => {
            let i = read_line_int(slot)?;
            let v = memo_get(slot, i)?;
            push(slot, v)?;
        }
        x if x == op::BINGET => {
            let i = read1(slot)? as i64;
            let v = memo_get(slot, i)?;
            push(slot, v)?;
        }
        x if x == op::LONG_BINGET => {
            let i = u32::from_le_bytes(read_array(slot)?) as i64;
            let v = memo_get(slot, i)?;
            push(slot, v)?;
        }
        x if x == op::PERSID => {
            let pid = read_line_bytes(slot)?;
            if !pid.is_ascii() {
                return Err(unpickling_error(
                    "persistent IDs in protocol 0 must be ASCII strings",
                ));
            }
            let w_pid = str_from_utf8(&pid)?;
            let v = persistent_load(slot, w_pid)?;
            push(slot, v)?;
        }
        x if x == op::BINPERSID => {
            let w_pid = pop(slot)?;
            let v = persistent_load(slot, w_pid)?;
            push(slot, v)?;
        }
        x if x == op::INST => {
            let module = read_line(slot)?;
            let name = read_line(slot)?;
            let mut w_cls = call_find_class_names(slot, &module, &name)?;
            let items = pyre_object::with_roots!(w_cls => pop_mark(slot))?;
            let v = instantiate(w_cls, items, 0)?;
            push(slot, v)?;
        }
        x if x == op::OBJ => {
            let items = pop_mark(slot)?;
            let n = unsafe { rlist::ll_length(items as *mut RList) };
            if n == 0 {
                return Err(stack_underflow(slot));
            }
            let w_cls = unsafe { rlist::ll_getitem_fast(items as *mut RList, 0) };
            let v = instantiate(w_cls, items, 1)?;
            push(slot, v)?;
        }
        _ => {
            return Err(unpickling_error("unsupported opcode in this build"));
        }
    }
    Ok(())
}

fn items_to_tuple(items: PyObjectRef) -> PyObjectRef {
    pyre_object::tupleobject::w_tuple_new(unsafe { rlist::ll_items_to_vec(items as *mut RList) })
}

/// `objspace.py newfrozenset`: the items as a tuple, then the ordinary
/// `frozenset` initialization, which raises the error of an element's
/// `__hash__` or `__eq__`.
fn items_to_frozenset(items: PyObjectRef) -> Result<PyObjectRef, PyError> {
    let mut w_tuple = items_to_tuple(items);
    let mut w_set = pyre_object::with_roots!(w_tuple => pyre_object::setobject::w_frozenset_new());
    pyre_object::with_roots!(w_set => pyre_interpreter::typedef::set_init_from_iterable_impl(w_set, w_tuple, true))?;
    Ok(w_set)
}

fn items_to_list(items: PyObjectRef) -> PyObjectRef {
    pyre_object::listobject::w_list_new(unsafe { rlist::ll_items_to_vec(items as *mut RList) })
}

/// PyPy `_ascii_list_from_packed` / `_bytes_list_from_packed`.
///
/// Packed format: four-byte little-endian item count, followed by one-byte
/// length-prefixed payloads.  pyre currently has integer/float/object list
/// strategies but no AsciiList/BytesList strategy, so reconstruction uses the
/// semantically equivalent object-list representation.
fn packed_list_from_args(
    w_args: PyObjectRef,
    kind: PackedListKind,
) -> Result<PyObjectRef, PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let base = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_args);
    let w_zero = pyre_object::w_int_new(0);
    let _ = pyre_object::gc_roots::pin_root(w_zero);
    let w_packed = pyre_interpreter::baseobjspace::getitem(
        pyre_object::gc_roots::shadow_stack_get(base),
        pyre_object::gc_roots::shadow_stack_get(base + 1),
    )?;
    let _ = pyre_object::gc_roots::pin_root(w_packed);
    if unsafe {
        !pyre_interpreter::baseobjspace::isinstance_bytes_w(
            pyre_object::gc_roots::shadow_stack_get(base + 2),
        )
    } {
        return Err(PyError::type_error("expected bytes"));
    }
    let data = unsafe {
        pyre_object::bytesobject::bytes_like_data(pyre_object::gc_roots::shadow_stack_get(base + 2))
    }
    .to_vec();
    let error = match kind {
        PackedListKind::Ascii => "truncated ascii list pickle data",
        PackedListKind::Bytes => "truncated bytes list pickle data",
    };
    if data.len() < 4 {
        return Err(PyError::value_error(error));
    }
    let count = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    let item_base = pyre_object::gc_roots::shadow_stack_len();
    let mut offset = 4usize;
    for _ in 0..count {
        let Some(&length) = data.get(offset) else {
            return Err(PyError::value_error(error));
        };
        offset += 1;
        let end = offset
            .checked_add(length as usize)
            .filter(|&end| end <= data.len())
            .ok_or_else(|| PyError::value_error(error))?;
        let item = match kind {
            PackedListKind::Ascii => {
                let text = std::str::from_utf8(&data[offset..end])
                    .map_err(|_| PyError::value_error(error))?;
                if !text.is_ascii() {
                    return Err(PyError::value_error(error));
                }
                pyre_object::w_str_new_managed(text)
            }
            PackedListKind::Bytes => {
                pyre_object::bytesobject::w_bytes_from_bytes(&data[offset..end])
            }
        };
        let _ = pyre_object::gc_roots::pin_root(item);
        offset = end;
    }
    let items = (item_base..pyre_object::gc_roots::shadow_stack_len())
        .map(pyre_object::gc_roots::shadow_stack_get)
        .collect();
    Ok(pyre_object::w_list_new(items))
}

/// Set `dict[items[2k]] = items[2k+1]` for each pair in a (popped) stack list.
fn dict_update_from_pairs(
    w_dict: PyObjectRef,
    items: PyObjectRef,
    opcode: &str,
) -> Result<PyObjectRef, PyError> {
    // `pop_mark()` detached `items` from the unpickler's traced stack and the
    // DICT opcode passes a freshly allocated dictionary.  Keep both containers
    // alive while key hashing/equality can call back into Python and collect.
    let _roots = pyre_object::gc_roots::push_roots();
    let base = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_dict);
    let _ = pyre_object::gc_roots::pin_root(items);
    let n = unsafe {
        rlist::ll_length(pyre_object::gc_roots::shadow_stack_get(base + 1) as *mut RList)
    };
    if !n.is_multiple_of(2) {
        return Err(unpickling_error(&format!(
            "odd number of items for {opcode}"
        )));
    }
    let mut i = 0;
    let k_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(pyre_object::PY_NULL);
    let v_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(pyre_object::PY_NULL);
    while i < n {
        let current_items = pyre_object::gc_roots::shadow_stack_get(base + 1);
        let k = unsafe { rlist::ll_getitem_fast(current_items as *mut RList, i) };
        pyre_object::gc_roots::shadow_stack_set(k_slot, k);
        let current_items = pyre_object::gc_roots::shadow_stack_get(base + 1);
        let v = unsafe { rlist::ll_getitem_fast(current_items as *mut RList, i + 1) };
        pyre_object::gc_roots::shadow_stack_set(v_slot, v);
        pyre_interpreter::baseobjspace::setitem(
            pyre_object::gc_roots::shadow_stack_get(base),
            pyre_object::gc_roots::shadow_stack_get(k_slot),
            pyre_object::gc_roots::shadow_stack_get(v_slot),
        )?;
        i += 2;
    }
    Ok(pyre_object::gc_roots::shadow_stack_get(base))
}

/// `_Unpickler_Readline` — a newline-terminated line without the newline.
fn read_line_bytes(slot: usize) -> Result<Vec<u8>, PyError> {
    loop {
        let start = cur(slot).next_read_idx;
        let cap = cur(slot).input_len;
        let found =
            if !unsafe { pyre_object::is_none(cur(slot).w_input) } && start >= 0 && cap > start {
                let data = unsafe { pyre_object::bytesobject::w_bytes_data(cur(slot).w_input) };
                let s = start as usize;
                let e = (cap as usize).min(data.len());
                if s < e {
                    data[s..e]
                        .iter()
                        .position(|&b| b == b'\n')
                        .map(|rel| (data[s..s + rel].to_vec(), start + rel as i64 + 1))
                } else {
                    None
                }
            } else {
                None
            };
        if let Some((line, new_idx)) = found {
            cur(slot).next_read_idx = new_idx;
            return Ok(line);
        }
        if cur(slot).frame_end >= 0 {
            leave_frame(slot, cur(slot).next_read_idx < cur(slot).frame_end)?;
            continue;
        }
        if unsafe { pyre_object::is_none(cur(slot).w_file_read) } {
            return Err(truncated());
        }
        let len = read_line_from_file(slot)?;
        if len == 0 {
            return Err(truncated());
        }
        let mut line =
            unsafe { pyre_object::bytesobject::w_bytes_data(cur(slot).w_input) }.to_vec();
        if line.last() != Some(&b'\n') {
            return Err(truncated());
        }
        line.pop();
        cur(slot).next_read_idx = len as i64;
        return Ok(line);
    }
}

fn read_line(slot: usize) -> Result<String, PyError> {
    let bytes = read_line_bytes(slot)?;
    String::from_utf8(bytes)
        .map_err(|err| pyre_interpreter::typedef::utf8_decode_error(err.as_bytes()))
}

/// Read a newline-terminated decimal integer argument (GET / PUT in the
/// text protocols).
fn read_line_int(slot: usize) -> Result<i64, PyError> {
    let s = read_line(slot)?;
    s.trim()
        .parse::<i64>()
        .map_err(|_| PyError::value_error("invalid int literal"))
}

/// Dispatch to `self.find_class(module, name)` through the instance, so a
/// Python subclass override (the standard security hook) is honoured.
/// `call_find_class` for two fresh module/name strings: allocate and pin the
/// module string before allocating the name string, so the second constructor
/// cannot reclaim the first before both are rooted.
fn call_find_class_names(slot: usize, module: &str, name: &str) -> Result<PyObjectRef, PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let w_module = pyre_object::w_str_new_managed(module);
    let _ = pyre_object::gc_roots::pin_root(w_module);
    let module_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let w_name = pyre_object::w_str_new_managed(name);
    call_find_class(
        slot,
        pyre_object::gc_roots::shadow_stack_get(module_slot),
        w_name,
    )
}

fn call_find_class(
    slot: usize,
    w_module: PyObjectRef,
    w_name: PyObjectRef,
) -> Result<PyObjectRef, PyError> {
    // Resolving the bound `find_class` allocates, which can move the nursery;
    // pin the arguments (and re-read `self`) across the lookup.
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_module);
    let module_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(w_name);
    let name_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let method = pyre_interpreter::baseobjspace::getattr_str(
        pyre_object::gc_roots::shadow_stack_get(slot),
        "find_class",
    )?;
    call_fn(
        method,
        &[
            pyre_object::gc_roots::shadow_stack_get(module_slot),
            pyre_object::gc_roots::shadow_stack_get(name_slot),
        ],
    )
}

/// Emit the `pickle.find_class` audit event. `interp_pickle.py` calls
/// `space.audit(...)` and lets a blocking audit hook's error propagate.
fn audit_find_class(module: &str, name: &str) -> Result<(), PyError> {
    if let Ok(sys) = import_module("sys")
        && let Ok(audit) = pyre_interpreter::baseobjspace::getattr_str(sys, "audit")
    {
        let _roots = pyre_object::gc_roots::push_roots();
        let audit = _roots.pin_root(audit);
        let w_event = _roots.pin_root(pyre_object::w_str_new("pickle.find_class"));
        let w_module = _roots.pin_root(pyre_object::w_str_new_managed(module));
        let w_name = _roots.pin_root(pyre_object::w_str_new_managed(name));
        call_fn(audit, &[w_event, w_module, w_name])?;
    }
    Ok(())
}

fn audit_find_class_objects(w_module: PyObjectRef, w_name: PyObjectRef) -> Result<(), PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let base = pyre_object::gc_roots::pin_roots(&[w_module, w_name]);
    let module_slot = base;
    let name_slot = base + 1;
    if let Ok(sys) = import_module("sys")
        && let Ok(audit) = pyre_interpreter::baseobjspace::getattr_str(sys, "audit")
    {
        call_fn(
            audit,
            &[
                pyre_object::w_str_new("pickle.find_class"),
                pyre_object::gc_roots::shadow_stack_get(module_slot),
                pyre_object::gc_roots::shadow_stack_get(name_slot),
            ],
        )?;
    }
    Ok(())
}

/// `get_extension` (EXT1 / EXT2 / EXT4) — resolve a `copyreg` extension code
/// to its registered global via `State.w_extension_cache` /
/// `State.w_inverted_registry`.
fn get_extension(slot: usize, code: i64) -> Result<(), PyError> {
    let Some(state) = super::pickle_state() else {
        if code <= 0 {
            // Corrupt or hostile pickle (0 is forbidden by add_extension).
            return Err(unpickling_error("EXT specifies code <= 0"));
        }
        return Err(PyError::value_error(format!(
            "unregistered extension code {code}"
        )));
    };
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(pyre_object::w_int_new(code));
    let code_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let w_cache = unsafe { std::ptr::addr_of!((*state).w_extension_cache).read() };
    if let Some(obj) = pyre_interpreter::baseobjspace::finditem(
        w_cache,
        pyre_object::gc_roots::shadow_stack_get(code_slot),
    )? && !unsafe { pyre_object::is_none(obj) }
    {
        push(slot, obj)?;
        return Ok(());
    }
    let w_inverted = unsafe { std::ptr::addr_of!((*state).w_inverted_registry).read() };
    let w_key = match pyre_interpreter::baseobjspace::finditem(
        w_inverted,
        pyre_object::gc_roots::shadow_stack_get(code_slot),
    )? {
        Some(k) if !unsafe { pyre_object::is_none(k) } => k,
        _ => {
            if code <= 0 {
                // Corrupt or hostile pickle (0 is forbidden by add_extension).
                return Err(unpickling_error("EXT specifies code <= 0"));
            }
            return Err(PyError::value_error(format!(
                "unregistered extension code {code}"
            )));
        }
    };
    // `w_key` is the `(module, name)` pair registered for this code
    // (`get_extension` `w_module_name, w_name = space.listview(w_key)`).
    let _ = pyre_object::gc_roots::pin_root(w_key);
    let key_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let items = pyre_interpreter::baseobjspace::listview(
        pyre_object::gc_roots::shadow_stack_get(key_slot),
        -1,
    )?;
    if items.len() != 2 {
        // [3.15-spec] load_extension raises ValueError "_inverted_registry[%ld] isn't a 2-tuple of strings"; W_Unpickler.get_extension unpacks space.listview with no length check.
        return Err(PyError::value_error(format!(
            "_inverted_registry[{code}] isn't a 2-tuple of strings"
        )));
    }
    let pair_base = pyre_object::gc_roots::pin_roots(&[items[0], items[1]]);
    let obj = call_find_class(
        slot,
        pyre_object::gc_roots::shadow_stack_get(pair_base),
        pyre_object::gc_roots::shadow_stack_get(pair_base + 1),
    )?;
    let _ = pyre_object::gc_roots::pin_root(obj);
    let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let w_cache = unsafe { std::ptr::addr_of!((*state).w_extension_cache).read() };
    pyre_interpreter::baseobjspace::setitem(
        w_cache,
        pyre_object::gc_roots::shadow_stack_get(code_slot),
        pyre_object::gc_roots::shadow_stack_get(obj_slot),
    )?;
    push(slot, pyre_object::gc_roots::shadow_stack_get(obj_slot))?;
    Ok(())
}

/// `_decode_string` — turn the raw bytes of a STRING / BINSTRING /
/// SHORT_BINSTRING into the object the unpickler pushes: the raw `bytes` when
/// `encoding == "bytes"`, otherwise `bytes.decode(encoding, errors)`.
fn decode_string(slot: usize, data: &[u8]) -> Result<PyObjectRef, PyError> {
    let (encoding, errors, as_bytes) = {
        let me = cur(slot);
        (
            me.encoding.clone(),
            me.errors.clone(),
            me.encoding == "bytes",
        )
    };
    if as_bytes {
        return Ok(pyre_object::w_bytes_from_bytes(data));
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let w_bytes = pyre_object::w_bytes_from_bytes(data);
    let _ = pyre_object::gc_roots::pin_root(w_bytes);
    let b = pyre_object::gc_roots::shadow_stack_len() - 1;
    let w_encoding = pyre_object::w_str_new_managed(&encoding);
    let _ = pyre_object::gc_roots::pin_root(w_encoding);
    let e = pyre_object::gc_roots::shadow_stack_len() - 1;
    let w_errors = pyre_object::w_str_new_managed(&errors);
    let _ = pyre_object::gc_roots::pin_root(w_errors);
    let err_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    call_meth(
        pyre_object::gc_roots::shadow_stack_get(b),
        "decode",
        &[
            pyre_object::gc_roots::shadow_stack_get(e),
            pyre_object::gc_roots::shadow_stack_get(err_slot),
        ],
    )
}

/// Strip the matching outer quotes from a protocol-0 STRING argument.
fn strip_string_quotes(line: &[u8]) -> Result<Vec<u8>, PyError> {
    if line.len() >= 2 && line[0] == line[line.len() - 1] && (line[0] == b'"' || line[0] == b'\'') {
        Ok(line[1..line.len() - 1].to_vec())
    } else {
        Err(unpickling_error(
            "the STRING opcode argument must be quoted",
        ))
    }
}

/// `codecs.escape_decode` over a byte string — decode the Python bytes-literal
/// escapes (`PyBytes_DecodeEscape` semantics, `strict`). Unrecognised escapes
/// keep the backslash verbatim.
fn escape_decode(data: &[u8]) -> Result<Vec<u8>, PyError> {
    let mut out = Vec::with_capacity(data.len());
    let mut i = 0;
    while i < data.len() {
        let c = data[i];
        if c != b'\\' {
            out.push(c);
            i += 1;
            continue;
        }
        i += 1;
        if i >= data.len() {
            return Err(PyError::value_error("Trailing \\ in string"));
        }
        let e = data[i];
        i += 1;
        match e {
            b'\n' => {} // line continuation
            b'\\' => out.push(b'\\'),
            b'\'' => out.push(b'\''),
            b'"' => out.push(b'"'),
            b'a' => out.push(0x07),
            b'b' => out.push(0x08),
            b'f' => out.push(0x0c),
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b't' => out.push(b'\t'),
            b'v' => out.push(0x0b),
            b'0'..=b'7' => {
                // up to three octal digits (the first already consumed).
                let mut val = (e - b'0') as u32;
                let mut k = 0;
                while k < 2 && i < data.len() && (b'0'..=b'7').contains(&data[i]) {
                    val = val * 8 + (data[i] - b'0') as u32;
                    i += 1;
                    k += 1;
                }
                out.push(val as u8);
            }
            b'x' => {
                let hi = data.get(i).and_then(|&b| (b as char).to_digit(16));
                let lo = data.get(i + 1).and_then(|&b| (b as char).to_digit(16));
                match (hi, lo) {
                    (Some(h), Some(l)) => {
                        out.push((h * 16 + l) as u8);
                        i += 2;
                    }
                    _ => return Err(PyError::value_error("invalid \\x escape in STRING")),
                }
            }
            other => {
                // Unrecognised escape: keep the backslash and the character.
                out.push(b'\\');
                out.push(other);
            }
        }
    }
    Ok(out)
}

/// Call the hook `load` read with a pid (PERSID / BINPERSID).
fn persistent_load(slot: usize, w_pid: PyObjectRef) -> Result<PyObjectRef, PyError> {
    call_fn(cur(slot).w_pers_load_func, &[w_pid])
}

/// `_instantiate` — build an old-style INST / OBJ instance. With args, or a
/// non-type class, or a `__getinitargs__`, call the class; otherwise build
/// via `__new__` without invoking `__init__`.
fn instantiate(
    mut w_cls: PyObjectRef,
    mut items: PyObjectRef,
    start: usize,
) -> Result<PyObjectRef, PyError> {
    let n = unsafe { rlist::ll_length(items as *mut RList) } - start;
    let has_getinitargs = pyre_object::with_roots!(items, w_cls => pyre_interpreter::baseobjspace::findattr_result(w_cls, "__getinitargs__"))?.is_some();
    let is_type = unsafe { pyre_object::typeobject::is_type(w_cls) };
    if n > 0 || !is_type || has_getinitargs {
        let args = unsafe { rlist::ll_items_to_vec(items as *mut RList) };
        call_fn(w_cls, &args[start..])
    } else {
        new_instance(w_cls, &[])
    }
}

/// `cls.__new__(cls, *args)`.
fn new_instance(w_cls: PyObjectRef, args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
    if !unsafe { pyre_object::typeobject::is_type(w_cls) } {
        let message = format!(
            "NEWOBJ class argument must be a type, not {}",
            pyre_interpreter::type_methods::arg_type_name(w_cls),
        );
        return Err(unpickling_error(&message));
    }
    let nargs = args.len();
    let mut live = Vec::with_capacity(nargs + 1);
    live.push(w_cls);
    live.extend_from_slice(args);
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&live);
    let w_new = pyre_interpreter::baseobjspace::getattr_str_impl(roots.get(base), "__new__", false)
        .map_err(|mut err| {
            err.enrich_attribute_error_str(roots.get(base), "__new__");
            err
        })?;
    let w_cls = roots.get(base);
    let mut reloaded_args = vec![pyre_object::PY_NULL; nargs];
    pyre_object::gc_roots::shadow_stack_copy_range(base + 1, &mut reloaded_args);
    drop(roots);
    let mut call_args = vec![w_cls];
    call_args.extend_from_slice(&reloaded_args);
    call_fn(w_new, &call_args)
}

/// `load_newobj` / `load_newobj_ex`: validate the three wire operands, resolve
/// `cls.__new__`, then build `Arguments([cls], w_stararg=args,
/// w_starstararg=kwargs)`.  The operand shapes are checked here because they
/// are stream errors — a malformed pickle must not reach the callable and
/// surface argument expansion's own TypeError instead.
fn new_instance_star(
    w_cls: PyObjectRef,
    w_args: PyObjectRef,
    w_kwargs: Option<PyObjectRef>,
) -> Result<PyObjectRef, PyError> {
    let opname = if w_kwargs.is_some() {
        "NEWOBJ_EX"
    } else {
        "NEWOBJ"
    };
    if !unsafe { pyre_object::typeobject::is_type(w_cls) } {
        return Err(unpickling_error(&format!(
            "{opname} class argument must be a type, not {}",
            pyre_interpreter::type_methods::arg_type_name(w_cls),
        )));
    }
    if !unsafe { pyre_object::is_tuple(w_args) } {
        return Err(unpickling_error(&format!(
            "{opname} args argument must be a tuple, not {}",
            pyre_interpreter::type_methods::arg_type_name(w_args),
        )));
    }
    if let Some(w_kwargs) = w_kwargs
        && !unsafe { pyre_object::is_dict(w_kwargs) }
    {
        return Err(unpickling_error(&format!(
            "{opname} kwargs argument must be a dict, not {}",
            pyre_interpreter::type_methods::arg_type_name(w_kwargs),
        )));
    }
    // One bracket for the live operands. `getattr_str` opens its own, so
    // pin here and call `getattr_str_impl` into this stack — `load_newobj`
    // then `space.getattr` / `space.call_args` with Arguments livevars.
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_cls);
    let cls_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(w_args);
    let star_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let kwargs_slot = w_kwargs.map(|kwargs| {
        let _ = pyre_object::gc_roots::pin_root(kwargs);
        pyre_object::gc_roots::shadow_stack_len() - 1
    });
    let w_new = pyre_interpreter::baseobjspace::getattr_str_impl(
        pyre_object::gc_roots::shadow_stack_get(cls_slot),
        "__new__",
        false,
    )
    .map_err(|mut err| {
        err.enrich_attribute_error_str(
            pyre_object::gc_roots::shadow_stack_get(cls_slot),
            "__new__",
        );
        err
    })?;
    let _ = pyre_object::gc_roots::pin_root(w_new);
    let new_slot = pyre_object::gc_roots::shadow_stack_len() - 1;

    // interp_pickle.py `load_newobj`: an empty star-argument
    // container is not iterated.  This is observable for a custom object whose
    // `__len__` returns zero while `__iter__` has effects or yields values.
    if kwargs_slot.is_none()
        && pyre_interpreter::baseobjspace::len_w(pyre_object::gc_roots::shadow_stack_get(
            star_slot,
        ))? == 0
    {
        let w_new = pyre_object::gc_roots::shadow_stack_get(new_slot);
        let w_cls = pyre_object::gc_roots::shadow_stack_get(cls_slot);
        drop(_roots);
        return call_fn(w_new, &[w_cls]);
    }

    let args_arr = pyre_interpreter::argument::combine_starargs_wrapped(
        pyre_object::object_array::prebuilt_empty_object_array(),
        pyre_object::gc_roots::shadow_stack_get(star_slot),
        pyre_object::gc_roots::shadow_stack_get(new_slot),
    )?;
    let _ = pyre_object::gc_roots::pin_root(args_arr as PyObjectRef);
    let pos_slot = pyre_object::gc_roots::shadow_stack_len() - 1;

    let mut names_arr: *mut pyre_object::FixedObjectArray = std::ptr::null_mut();
    let mut values_arr: *mut pyre_object::FixedObjectArray = std::ptr::null_mut();
    if let Some(kwargs_slot) = kwargs_slot {
        (names_arr, values_arr) = pyre_interpreter::argument::combine_starstarargs_wrapped(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            pyre_object::gc_roots::shadow_stack_get(kwargs_slot),
            pyre_object::gc_roots::shadow_stack_get(new_slot),
        )?;
        let kw_base = pyre_object::gc_roots::publish_roots(&[
            names_arr as PyObjectRef,
            values_arr as PyObjectRef,
        ]);
        pyre_object::gc_roots::normalize_roots(kw_base, 2);
        names_arr =
            pyre_object::gc_roots::shadow_stack_get(kw_base) as *mut pyre_object::FixedObjectArray;
        values_arr = pyre_object::gc_roots::shadow_stack_get(kw_base + 1)
            as *mut pyre_object::FixedObjectArray;
    }

    let args_arr =
        pyre_object::gc_roots::shadow_stack_get(pos_slot) as *mut pyre_object::FixedObjectArray;
    let n_pos = unsafe { (*args_arr).len() };
    let mut call_args = Vec::with_capacity(1 + n_pos);
    call_args.push(pyre_object::gc_roots::shadow_stack_get(cls_slot));
    call_args.extend_from_slice(unsafe { (*args_arr).as_slice() });
    let w_new = pyre_object::gc_roots::shadow_stack_get(new_slot);
    let nkw = if names_arr.is_null() {
        0
    } else {
        unsafe { (*names_arr).len() }
    };
    if nkw == 0 {
        drop(_roots);
        return call_fn(w_new, &call_args);
    }
    let mut kwargs = Vec::with_capacity(nkw);
    for index in 0..nkw {
        let name = unsafe { (*names_arr).as_slice()[index] };
        let value = unsafe { (*values_arr).as_slice()[index] };
        kwargs.push((
            unsafe { pyre_object::unicodeobject::w_str_get_wtf8(name) }.to_owned(),
            value,
        ));
    }
    drop(_roots);
    let ec = pyre_interpreter::call::getexecutioncontext();
    if ec.is_null() {
        return Err(unpickling_error("no execution context for NEWOBJ_EX"));
    }
    let frame = unsafe { (*ec).gettopframe() };
    if frame.is_null() {
        return Err(unpickling_error("no frame for NEWOBJ_EX with kwargs"));
    }
    pyre_interpreter::call::call_with_kwargs(unsafe { &mut *frame }, w_new, &call_args, &kwargs)
}

/// `load_build` — apply pickled state to a freshly created instance.
fn build_instance(w_inst: PyObjectRef, w_state: PyObjectRef) -> Result<(), PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_inst);
    let inst_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(w_state);
    let state_slot = pyre_object::gc_roots::shadow_stack_len() - 1;

    // __setstate__ takes precedence.
    if let Some(setstate) = pyre_interpreter::baseobjspace::findattr_result(
        pyre_object::gc_roots::shadow_stack_get(inst_slot),
        "__setstate__",
    )? {
        // `_pickle.c:load_build` only distinguishes present from absent, so an
        // attribute explicitly set to `None` is still called — and reports the
        // ordinary "'NoneType' object is not callable".  Only a missing hook
        // falls through to state restoration.
        let _ = pyre_object::gc_roots::pin_root(setstate);
        let setstate_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        call_fn(
            pyre_object::gc_roots::shadow_stack_get(setstate_slot),
            &[pyre_object::gc_roots::shadow_stack_get(state_slot)],
        )?;
        return Ok(());
    }

    // state may be a (dict-state, slot-state) pair.
    let current_state = pyre_object::gc_roots::shadow_stack_get(state_slot);
    let (w_dict_state, w_slot_state) = if unsafe {
        pyre_object::is_tuple(current_state)
            && pyre_object::tupleobject::w_tuple_len(current_state) == 2
    } {
        (
            unsafe { pyre_object::tupleobject::w_tuple_getitem(current_state, 0).unwrap() },
            unsafe { pyre_object::tupleobject::w_tuple_getitem(current_state, 1).unwrap() },
        )
    } else {
        (current_state, pyre_object::w_none())
    };
    let _ = pyre_object::gc_roots::pin_root(w_dict_state);
    let dict_state_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(w_slot_state);
    let slot_state_slot = pyre_object::gc_roots::shadow_stack_len() - 1;

    if !unsafe { pyre_object::is_none(pyre_object::gc_roots::shadow_stack_get(dict_state_slot)) } {
        // `_pickle.c:load_build` requires a real dict and writes through the
        // instance `__dict__` mapping.
        if !unsafe {
            pyre_object::is_dict(pyre_object::gc_roots::shadow_stack_get(dict_state_slot))
        } {
            return Err(unpickling_error("state is not a dictionary"));
        }
        let w_inst_dict = pyre_interpreter::baseobjspace::getattr_str(
            pyre_object::gc_roots::shadow_stack_get(inst_slot),
            "__dict__",
        )?;
        let _ = pyre_object::gc_roots::pin_root(w_inst_dict);
        let inst_dict_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let items = unsafe {
            pyre_object::dictmultiobject::w_dict_items(pyre_object::gc_roots::shadow_stack_get(
                dict_state_slot,
            ))
        };
        for (key, value) in items {
            let _item_roots = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(key);
            let key_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let _ = pyre_object::gc_roots::pin_root(value);
            let value_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            // CPython 3.14 Modules/_pickle.c:6837-6843: exact `str`
            // instance-attribute keys pass through the interpreter intern
            // table before PyObject_SetItem.
            let key = pyre_object::gc_roots::shadow_stack_get(key_slot);
            let key = if unsafe { pyre_object::is_exact_type(key, &pyre_object::STR_TYPE) } {
                unsafe { pyre_object::unicodeobject::intern_exact_str(key) }
            } else {
                key
            };
            pyre_interpreter::baseobjspace::setitem(
                pyre_object::gc_roots::shadow_stack_get(inst_dict_slot),
                key,
                pyre_object::gc_roots::shadow_stack_get(value_slot),
            )?;
        }
    }
    if !unsafe { pyre_object::is_none(pyre_object::gc_roots::shadow_stack_get(slot_state_slot)) } {
        if !unsafe {
            pyre_object::is_dict(pyre_object::gc_roots::shadow_stack_get(slot_state_slot))
        } {
            return Err(unpickling_error("slot state is not a dictionary"));
        }
        let items = unsafe {
            pyre_object::dictmultiobject::w_dict_items(pyre_object::gc_roots::shadow_stack_get(
                slot_state_slot,
            ))
        };
        for (key, value) in items {
            let _item_roots = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(key);
            let key_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let _ = pyre_object::gc_roots::pin_root(value);
            let value_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            if !unsafe { pyre_object::is_str(pyre_object::gc_roots::shadow_stack_get(key_slot)) } {
                return Err(PyError::type_error(format!(
                    "attribute name must be string, not '{}'",
                    pyre_interpreter::type_methods::arg_type_name(
                        pyre_object::gc_roots::shadow_stack_get(key_slot)
                    ),
                )));
            }
            pyre_interpreter::baseobjspace::setattr(
                pyre_object::gc_roots::shadow_stack_get(inst_slot),
                pyre_object::gc_roots::shadow_stack_get(key_slot),
                pyre_object::gc_roots::shadow_stack_get(value_slot),
            )?;
        }
    }
    Ok(())
}
