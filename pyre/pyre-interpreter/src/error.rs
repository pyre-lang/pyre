use pyre_object::PyObjectRef;
use pyre_object::interp_exceptions::{
    ExcKind, exc_kind_name, w_exception_new, w_exception_new_wtf8,
};
use ruff_text_size::Ranged;
use rustpython_compiler::{ast, parser};
use rustpython_wtf8::{Wtf8, Wtf8Buf};
use std::collections::HashSet;
use std::io::Write;

/// Short-lived normalizer for the three-argument generator `throw` surface.
///
/// This is not an interpreter exception carrier: it only converts the legacy
/// `(type, value, traceback)` input spelling into one application exception
/// before evaluation resumes.  Live exception propagation uses
/// [`OperationError`] below.
#[derive(Debug, Clone)]
pub struct ExceptionNormalization {
    pub w_type: PyObjectRef,
    pub w_value: PyObjectRef,
    pub _application_traceback: PyObjectRef,
    /// Set by `raise`, whose `_PyErr_SetObject` adds a note to the error of a
    /// constructor that fails here. `gen.throw` adds none.
    pub note_failure: bool,
}

/// Test whether a live exception object is an instance of StopIteration.
/// The class cache is populated only after registry lookup succeeds, so a
/// call before exception-class initialisation returns false without caching
/// absence forever.
#[majit_macros::dont_look_inside]
pub fn exception_object_matches_stop_iteration(exc_object: PyObjectRef) -> bool {
    if is_pyerror_object(exc_object) {
        return PyError::from_raw(exc_object).matches_stop_iteration();
    }
    static STOP_ITERATION_CLASS: pyre_object::gc_roots::RootedOnceRef =
        pyre_object::gc_roots::RootedOnceRef::new();
    let stop_iteration = match STOP_ITERATION_CLASS.get() {
        Some(class) => class,
        None => {
            let Some(class) = crate::builtins::lookup_exc_class("StopIteration") else {
                return false;
            };
            STOP_ITERATION_CLASS.set(class);
            class
        }
    };
    crate::eval::check_exc_match_against(exc_object, stop_iteration)
}

/// Test whether a live exception object is an instance of StopAsyncIteration.
/// Deliberately a separate function rather than a shared parameterised lookup:
/// `exception_object_matches_stop_iteration` is recognised by its body shape in
/// `majit-translate front::result_exc` and addressed by its symbol path in
/// `jit_fnaddr`, both of which a refactor would break silently.
#[majit_macros::dont_look_inside]
pub fn exception_object_matches_stop_async_iteration(exc_object: PyObjectRef) -> bool {
    static STOP_ASYNC_ITERATION_CLASS: pyre_object::gc_roots::RootedOnceRef =
        pyre_object::gc_roots::RootedOnceRef::new();
    let stop_async_iteration = match STOP_ASYNC_ITERATION_CLASS.get() {
        Some(class) => class,
        None => {
            let Some(class) = crate::builtins::lookup_exc_class("StopAsyncIteration") else {
                return false;
            };
            STOP_ASYNC_ITERATION_CLASS.set(class);
            class
        }
    };
    crate::eval::check_exc_match_against(exc_object, stop_async_iteration)
}

impl ExceptionNormalization {
    pub fn new(w_type: PyObjectRef, w_value: PyObjectRef) -> Self {
        Self {
            w_type,
            w_value,
            _application_traceback: pyre_object::PY_NULL,
            note_failure: false,
        }
    }

    pub fn get_w_value(&self, _space: PyObjectRef) -> PyObjectRef {
        let _ = _space;
        self.w_value
    }

    /// pypy/interpreter/error.py `normalize_exception`.
    ///
    /// ```python
    /// def normalize_exception(self, space):
    ///     w_type = self.w_type
    ///     w_value = self.get_w_value(space)
    ///     if space.exception_is_valid_obj_as_class_w(w_type):
    ///         if space.is_w(w_value, space.w_None):
    ///             w_value = space.call_function(w_type)
    ///             w_type = self._exception_getclass(space, w_value)
    ///         else:
    ///             w_valuetype = space.exception_getclass(w_value)
    ///             if space.abstract_issubclass_w(w_valuetype, w_type, allow_override=True):
    ///                 w_type = w_valuetype
    ///             else:
    ///                 if space.isinstance_w(w_value, space.w_tuple):
    ///                     w_value = space.call(w_type, w_value)
    ///                 else:
    ///                     w_value = space.call_function(w_type, w_value)
    ///                 w_type = self._exception_getclass(space, w_value)
    ///         if self._application_traceback:
    ///             from pypy.interpreter.pytraceback import PyTraceback
    ///             from pypy.module.exceptions.interp_exceptions import W_BaseException
    ///             tb = self._application_traceback
    ///             if (isinstance(w_value, W_BaseException) and
    ///                 isinstance(tb, PyTraceback)):
    ///                 # traceback hasn't escaped yet
    ///                 w_value.w_traceback = tb
    ///             else:
    ///                 # traceback has escaped
    ///                 space.setattr(w_value, space.newtext("__traceback__"),
    ///                               self.get_w_traceback(space))
    ///     else:
    ///         w_inst = w_type
    ///         w_instclass = self._exception_getclass(space, w_inst)
    ///         if not space.is_w(w_value, space.w_None):
    ///             raise oefmt(space.w_TypeError, ...)
    ///         w_value = w_inst
    ///         w_type = w_instclass
    ///     self.w_type = w_type
    ///     self._w_value = w_value
    ///     return w_value
    /// ```
    ///
    /// Mutates `self` to install the normalized `(w_type, w_value)` and
    /// returns the new `w_value`.
    ///
    /// `pypy/interpreter/error.py normalize_exception` traceback
    /// attach: the W_BaseException-typed fast path writes
    /// `w_value.w_traceback = tb` directly; the generic fallback is
    /// `space.setattr(w_value, "__traceback__", tb)`.  Pyre's
    /// W_BaseException grew the typed `w_traceback` slot, so the
    /// fast path is now reachable — `w_exception_set_traceback` is
    /// invoked when `w_value` is an exception instance, falling back
    /// to the generic setattr for anything else.
    #[majit_macros::unroll_safe]
    pub fn normalize_exception(&mut self, space: PyObjectRef) -> Result<PyObjectRef, PyError> {
        let mut w_type = self.w_type;
        let mut w_value = self.get_w_value(space);
        // `self` is a stack value: application code below can move the
        // traceback, so the live word is this local.
        let mut w_traceback = self._application_traceback;
        unsafe {
            if crate::baseobjspace::exception_is_valid_obj_as_class_w(w_type) {
                if w_value.is_null() || w_value == pyre_object::w_none() {
                    // error.py:208-210 (Class, None): instantiate Class()
                    // `error.py OperationError.normalize_exception` reads
                    // `w_type` again after each application-level constructor
                    // call.  The RPython GC transform restores that livevar;
                    // native Rust must perform the same pop-roots writeback.
                    w_value = pyre_object::with_roots!(w_type, w_traceback =>
                        crate::baseobjspace::call_function(w_type, &[])
                    );
                    if w_value.is_null() {
                        return Err(crate::call::take_call_error()
                            .unwrap_or_else(|| PyError::type_error("constructor failed")));
                    }
                    w_type = pyre_object::with_roots!(w_value, w_traceback =>
                        self._exception_getclass_from_call(w_type, w_value)
                    )?;
                } else {
                    // `w_valuetype = space.exception_getclass(w_value)`, then
                    // `abstract_issubclass_w(.., allow_override=True)`: the
                    // metaclass `__subclasscheck__` runs.
                    //
                    // [3.15-spec] Upstream asks for any value. `_PyErr_SetObject`
                    // and `PyErr_NormalizeException` ask only when the value is
                    // an exception instance (`Python/errors.c`, v3.15.0), so
                    // `gen.throw(E, "x")` does not run the hook.
                    let mut w_valuetype = pyre_object::PY_NULL;
                    let is_subclass = if pyre_object::is_exception(w_value) {
                        w_valuetype = crate::baseobjspace::exception_getclass(w_value);
                        pyre_object::with_roots!(w_type, w_value, w_valuetype, w_traceback =>
                            crate::baseobjspace::issubclass(w_valuetype, w_type)
                        )?
                    } else {
                        false
                    };
                    if is_subclass {
                        // error.py:213-215 (Class, inst): use inst's exact class
                        w_type = w_valuetype;
                    } else {
                        // error.py:217 if space.isinstance_w(w_value, space.w_tuple):
                        let w_tuple_cls =
                            crate::typedef::gettypeobject(&pyre_object::pyobject::TUPLE_TYPE);
                        let mut w_inst = if !w_tuple_cls.is_null()
                            && crate::baseobjspace::isinstance_w(w_value, w_tuple_cls)
                        {
                            // error.py:218-220 (Class, tuple): Class(*tuple)
                            let items = pyre_object::w_tuple_items_copy_as_vec(w_value);
                            // The snapshot is a plain `Vec` and roots nothing:
                            // on a specialised tuple its elements are freshly
                            // re-boxed, and `call_function` runs application
                            // code.  Publish them and read the live words back
                            // at the call.
                            let item_roots = pyre_object::gc_roots::push_roots();
                            let item_base = item_roots.publish(&items);
                            item_roots.normalize(item_base, items.len());
                            let items: Vec<pyre_object::PyObjectRef> = (0..items.len())
                                .map(|i| item_roots.get(item_base + i))
                                .collect();
                            pyre_object::with_roots!(w_type, w_value, w_traceback =>
                                crate::baseobjspace::call_function(w_type, &items)
                            )
                        } else {
                            // error.py:221-223 (Class, x): Class(x)
                            pyre_object::with_roots!(w_type, w_value, w_traceback =>
                                crate::baseobjspace::call_function(w_type, &[w_value])
                            )
                        };
                        let w_insttype = if w_inst.is_null() {
                            Err(crate::call::take_call_error()
                                .unwrap_or_else(|| PyError::type_error("constructor failed")))
                        } else {
                            pyre_object::with_roots!(w_type, w_value, w_inst, w_traceback =>
                                self._exception_getclass_from_call(w_type, w_inst)
                            )
                        };
                        match w_insttype {
                            Ok(w_insttype) => {
                                w_type = w_insttype;
                                w_value = w_inst;
                            }
                            Err(mut err) => {
                                if self.note_failure {
                                    add_normalization_failure_note(&mut err, w_type, w_value);
                                }
                                return Err(err);
                            }
                        }
                    }
                }
                // error.py:225-236 traceback attach — fast path writes
                // `w_value.w_traceback = tb` when `w_value` is a
                // `W_BaseException`, otherwise falls through to the
                // generic `space.setattr(w_value, "__traceback__", tb)`.
                if !w_traceback.is_null() {
                    if pyre_object::is_exception(w_value)
                        && crate::pytraceback::is_pytraceback(w_traceback)
                    {
                        pyre_object::interp_exceptions::w_exception_set_traceback(
                            w_value,
                            w_traceback,
                        );
                    } else {
                        pyre_object::with_roots!(w_type, w_value, w_traceback =>
                            crate::baseobjspace::setattr_str(
                                w_value,
                                "__traceback__",
                                w_traceback,
                            )
                        )?;
                    }
                }
            } else {
                // error.py (inst, None) — `raise inst`
                let w_inst = w_type;
                let w_instclass = self._exception_getclass(w_inst)?;
                if !w_value.is_null() && w_value != pyre_object::w_none() {
                    return Err(PyError::type_error(
                        "instance exception may not have a separate value",
                    ));
                }
                w_value = w_inst;
                w_type = w_instclass;
            }
        }
        self.w_type = w_type;
        self.w_value = w_value;
        self._application_traceback = w_traceback;
        Ok(w_value)
    }

    /// pypy/interpreter/error.py `_exception_getclass(space, w_inst, what="exceptions")`.
    ///
    /// ```python
    /// def _exception_getclass(self, space, w_inst, what="exceptions"):
    ///     w_type = space.exception_getclass(w_inst)
    ///     if not space.exception_is_valid_class_w(w_type):
    ///         raise oefmt(space.w_TypeError, ...)
    ///     return w_type
    /// ```
    fn _exception_getclass(&self, w_inst: PyObjectRef) -> Result<PyObjectRef, PyError> {
        let w_type = crate::baseobjspace::exception_getclass(w_inst);
        if w_type.is_null() || !unsafe { crate::baseobjspace::exception_is_valid_class_w(w_type) } {
            return Err(PyError::type_error(
                "exceptions must derive from BaseException",
            ));
        }
        Ok(w_type)
    }

    /// Python 3.14 exception normalization diagnostic for a class call whose
    /// `__new__` returned a non-exception.  This is the class-construction
    /// counterpart of `_exception_getclass`; direct `raise non_exception`
    /// retains the ordinary "exceptions must derive" wording.
    fn _exception_getclass_from_call(
        &self,
        w_constructor: PyObjectRef,
        w_inst: PyObjectRef,
    ) -> Result<PyObjectRef, PyError> {
        let w_type = crate::baseobjspace::exception_getclass(w_inst);
        if w_type.is_null() || !unsafe { crate::baseobjspace::exception_is_valid_class_w(w_type) } {
            return Err(exception_from_call_type_error(w_constructor, w_inst));
        }
        Ok(w_type)
    }
}

/// `_PyErr_SetObject` when `cls(value)` fails: `get_normalization_failure_note`
/// builds "Normalization failed: type=T args=R" and `_PyException_AddNote`
/// attaches it. An error of `repr` reads `<unknown>`; an error of the attach is
/// dropped.
///
/// [3.15-spec] `OperationError.normalize_exception` adds no note.
#[majit_macros::dont_look_inside]
fn add_normalization_failure_note(err: &mut PyError, w_type: PyObjectRef, w_value: PyObjectRef) {
    let roots = pyre_object::gc_roots::push_roots();
    let err_slot = err.pin(&roots);
    let type_slot = roots.pin_roots(&[w_type, w_value]);
    let args = unsafe { crate::display::py_repr_wtf8(roots.get(type_slot + 1)) }
        .unwrap_or_else(|_| Wtf8Buf::from_string("<unknown>".to_string()));
    let mut text = Wtf8Buf::from_string(format!("Normalization failed: type={} args=", unsafe {
        pyre_object::typeobject::w_type_get_name(roots.get(type_slot))
    }));
    text.push_wtf8(&args);
    err.reload(&roots, err_slot);
    let w_exc = err.to_exc_object();
    let exc_slot = roots.pin_roots(&[w_exc]);
    let w_note = pyre_object::w_str_from_wtf8_managed(text);
    let _ = crate::baseobjspace::base_exception_add_note(roots.get(exc_slot), w_note);
    err.reload(&roots, err_slot);
    err.set_exc_object(roots.get(exc_slot));
}

/// The TypeError raised when instantiating a raised exception class yields
/// something that is not a `BaseException` instance:
/// "calling C should have returned an instance of BaseException, not T".
/// A direct `raise non_exception`, which never calls a constructor, keeps
/// the ordinary "exceptions must derive from BaseException" wording.
pub fn exception_from_call_type_error(w_constructor: PyObjectRef, w_inst: PyObjectRef) -> PyError {
    // Read the class off `w_inst` before anything allocates: `py_repr_wtf8`
    // runs Python and can drive a collection, and `w_inst` is whatever the
    // constructor answered — a list moves.  `w_type` and `w_constructor` are
    // type objects, which do not.
    let mut w_type = crate::baseobjspace::exception_getclass(w_inst);
    let constructor =
        pyre_object::with_roots!(w_type => unsafe { crate::display::py_repr_wtf8(w_constructor) })
            .unwrap_or_else(|_| Wtf8Buf::from_string("<exception class>".to_string()));
    let unknown = || Wtf8Buf::from_string("<unknown type>".to_string());
    let returned_type = if w_type.is_null() {
        unknown()
    } else {
        unsafe { crate::display::py_repr_wtf8(w_type) }.unwrap_or_else(|_| unknown())
    };
    PyError::type_error(crate::display::wtf8_format!(
        "calling ",
        constructor,
        " should have returned an instance of BaseException, not ",
        returned_type
    ))
}

/// `pypy/interpreter/error.py _break_context_cycle` parity —
/// Floyd cycle-detection over the `__context__` chain, breaking the
/// loop by writing `None` into the offending link before the new
/// `w_context` is attached.
///
/// `#[inline(never)]` so this loop is its own graph. `look_inside_graph`
/// residualises it (`policy.py contains_loop`); `chain_exceptions` /
/// [`chain_context`] stay the loop-free prefix and Call this on the
/// store path, the `sys_exc_info` / `_get_topmost_exception` split.
#[inline(never)]
pub fn _break_context_cycle(w_value: PyObjectRef, w_context: PyObjectRef) -> Result<(), PyError> {
    let mut w_rabbit = w_context;
    let mut w_tortoise = w_context;
    let mut update_tortoise_toggle = false;
    loop {
        if !unsafe { pyre_object::is_exception(w_rabbit) } {
            return Err(PyError::new(
                crate::PyErrorKind::SystemError,
                format!("not an instance of Exception: {}", type_name_str(w_rabbit)),
            ));
        }
        let w_next = unsafe { pyre_object::interp_exceptions::w_exception_get_context(w_rabbit) };
        if w_next.is_null() || unsafe { pyre_object::is_none(w_next) } {
            break;
        }
        if std::ptr::eq(w_next, w_value) {
            // `:497-498` — `w_rabbit.descr_setcontext(space, space.w_None)`
            // (a real None, mirroring PyPy's "internal None" → user-
            // visible None via the typed slot).
            unsafe {
                pyre_object::interp_exceptions::w_exception_set_context(
                    w_rabbit,
                    pyre_object::w_none(),
                )
            };
            break;
        }
        w_rabbit = w_next;
        if std::ptr::eq(w_rabbit, w_tortoise) {
            // `:502-503` — pre-existing cycle; don't set anything to None.
            break;
        }
        if update_tortoise_toggle {
            if !unsafe { pyre_object::is_exception(w_tortoise) } {
                return Err(PyError::new(
                    crate::PyErrorKind::SystemError,
                    format!(
                        "not an instance of Exception: {}",
                        type_name_str(w_tortoise)
                    ),
                ));
            }
            w_tortoise =
                unsafe { pyre_object::interp_exceptions::w_exception_get_context(w_tortoise) };
        }
        update_tortoise_toggle = !update_tortoise_toggle;
    }
    Ok(())
}

/// `_PyErr_FormatFromCause`: a `SystemError` carrying `cause` as both its
/// `__context__` and its `__cause__`.
///
/// A callee that reported success while leaving an exception set has already
/// lost the raise site, so the exception it left behind is the only
/// description of what went wrong and is chained onto the report rather than
/// discarded.  `_Py_CheckFunctionResult` raises through here, and so does the
/// C-API shim's own success-with-exception check.
pub(crate) fn system_error_from_cause(message: String, mut cause: PyError) -> PyError {
    let roots = pyre_object::gc_roots::push_roots();
    let cause_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(cause.to_exc_object());
    let mut error = PyError::new(PyErrorKind::SystemError, message);
    let error_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(error.to_exc_object());
    let w_cause = pyre_object::gc_roots::shadow_stack_get(cause_slot);
    let w_error = pyre_object::gc_roots::shadow_stack_get(error_slot);
    unsafe {
        pyre_object::interp_exceptions::w_exception_set_context(w_error, w_cause);
        pyre_object::interp_exceptions::w_exception_set_cause(w_error, w_cause);
        pyre_object::interp_exceptions::w_exception_set_suppress_context(w_error, true);
    }
    unsafe { PyError::from_exc_object(w_error) }
}

/// Whether [`chain_context`] would write `exc.__context__`.
///
/// Inlined into [`chain_context`] so a walked `chain_context` records these
/// tests as getfield + guard (`error.py chain_exceptions` `space.is_w` /
/// `w_value.w_context is None`).
#[majit_macros::always_inline]
#[inline(always)]
pub fn chain_context_would_write(exc: PyObjectRef, active: PyObjectRef) -> bool {
    if exc.is_null()
        || active.is_null()
        || std::ptr::eq(exc, active)
        || unsafe { pyre_object::is_none(active) }
        || !unsafe { pyre_object::is_exception(exc) }
        || !unsafe { pyre_object::is_exception(active) }
    {
        return false;
    }
    unsafe { pyre_object::interp_exceptions::w_exception_get_context(exc) }.is_null()
}

/// Record `active` as `exc.__context__` when `exc` is raised while `active`
/// is the exception currently being handled — the shared primitive for both
/// explicit (`raise`) and implicit (builtin/operator) raises.  Only writes
/// when no `__context__` is already stamped (so an exception that already
/// carries one — e.g. an explicit `raise ... from` or a re-raise — is left
/// untouched) and skips self-context; any cycle through the context chain is
/// broken first via `_break_context_cycle`.
pub fn chain_context(exc: PyObjectRef, active: PyObjectRef) {
    if !chain_context_would_write(exc, active) {
        return;
    }
    let _ = _break_context_cycle(exc, active);
    unsafe { pyre_object::interp_exceptions::w_exception_set_context(exc, active) };
}

/// Residual arm of `executioncontext.py sys_exc_info`: the generator-chain
/// walk is `ExecutionContext._get_topmost_exception` (a loop).
/// `#[inline(never)]` so `look_inside_graph` residualises this graph
/// (`policy.py contains_loop`) and [`record_context_on_exception`] stays
/// the loop-free prefix, the `sys_exc_info` / `_get_topmost_exception` split.
///
/// Pub so a walked `record_context_on_exception` residualises this loop
/// when `current_gen_or_coroutine` is live (`executioncontext.py sys_exc_info`).
#[inline(never)]
pub fn sys_exc_info_from_generator_chain(ec: *const crate::PyExecutionContext) -> PyObjectRef {
    if ec.is_null() {
        return pyre_object::PY_NULL;
    }
    unsafe { (*ec)._get_topmost_exception() }
}

/// `error.py OperationError.record_context` on a JIT exception-cell word:
/// honour `_context_recorded`, then `last = ec.sys_exc_info()` and
/// `chain_exceptions`.
///
/// ```python
/// def record_context(self, space, ec):
///     if self._context_recorded:
///         return
///     last = ec.sys_exc_info()
///     try:
///         if last is not None:
///             self.chain_exceptions(space, last)
///     finally:
///         self._context_recorded = True
/// ```
///
/// The latch lives on the cell carrier ([`exc_cell_context_recorded`] /
/// [`set_exc_cell_context_recorded`]). A carrier already recorded returns
/// without chaining. Every later exit — including no active exception and
/// a non-exception cell word — stores the latch (`finally`).
/// `exc_cell_w_value` / `to_exc_object` can collect, so the carrier is
/// rooted across those calls and reloaded before the latch store
/// (`shadowcolor.py expand_pop_roots`).
///
/// Called by [`crate::eval::handle_bytecode_except_operation_error`], which
/// the portal runs and the JIT inlines on every exception edge. The
/// `sys_exc_info`
/// prefix is inlined so a null `sys_exc_operror` records `GETFIELD_GC`
/// plus `GUARD_ISNULL` rather than a residual TLS read; the generator
/// chain is [`sys_exc_info_from_generator_chain`] (a loop, residual).
///
/// `#[inline(never)]` so the walker can resolve this graph by path.
#[inline(never)]
pub fn record_context_on_exception(exc: PyObjectRef, ec: *const crate::PyExecutionContext) {
    if exc.is_null() || ec.is_null() {
        return;
    }
    if exc_cell_context_recorded(exc) {
        return;
    }
    let mut carrier = exc;
    // `error.py OperationError.record_context` / `chain_exceptions` write
    // `__context__` on `get_w_value`, not on the JIT cell word
    // (`pyjitpl.py MetaInterp.last_exc_value`). `exc_cell_w_value` is
    // that read (`error.py OperationError.get_w_value`).
    let mut w_value = pyre_object::with_roots!(carrier => exc_cell_w_value(carrier));
    if unsafe { pyre_object::is_exception(w_value) } {
        // `executioncontext.py sys_exc_info`:
        //   operr = self.sys_exc_operror
        //   if operr is not None: return operr
        //   if self.current_gen_or_coroutine:
        //       return self._get_topmost_exception()
        //   return None
        let mut last = unsafe {
            let operr = (*ec).current_exception();
            if !operr.is_null() {
                operr
            } else if !(*ec).current_gen_or_coroutine().is_null() {
                pyre_object::with_roots!(
                    carrier,
                    w_value => sys_exc_info_from_generator_chain(ec)
                )
            } else {
                pyre_object::PY_NULL
            }
        };
        if !last.is_null() {
            // `error.py OperationError.chain_exceptions` / `get_w_value`.
            // `exc_cell_w_value` on a carrier calls `to_exc_object` and can
            // collect; `shadowcolor.py expand_pop_roots` reloads the live
            // exception after that call. The bracket is the `RootBracketPlan`
            // shape the codewriter erases from this looked-inside body.
            last = pyre_object::with_roots!(carrier, w_value => exc_cell_w_value(last));
            pyre_object::with_roots!(carrier, w_value => chain_context(w_value, last));
        }
    }
    set_exc_cell_context_recorded(carrier, true);
}

#[derive(Debug, Clone)]
pub struct ClearedOpErr;

#[derive(Debug, Clone)]
pub struct OpErrFmtNoArgs;

/// Result type for Python operations.
pub type PyResult = Result<PyObjectRef, PyError>;

/// Rust-side display text for [`PyError`].
///
/// A dedicated enum, not `Option<Wtf8Buf>`: a bare `Option` shares
/// `Some.__pos_0` with every other `Option` instantiation and unions
/// the string payload with unrelated types. `FromExcObject` is a unit
/// variant so `from_exc_object` does not construct a `Wtf8Buf`.
///
/// The JIT banks this as nullable rstr `STR` (null = `FromExcObject`).
/// Residual `make_pyerror` rebuilds the enum from that word with the
/// TypeDecl variant names and [`wtf8buf_from_residual_str`];
/// `residual_word_to_value` cannot `ptr::read` a 32-byte `Wtf8Buf` enum
/// from that one-word STR.
#[derive(Debug, Clone)]
pub enum DisplayMessage {
    FromExcObject,
    Text(Wtf8Buf),
}

/// Same TypeDecl shape as [`DisplayMessage`] under a different name:
/// one fieldless variant and one string-family payload. Pins the
/// nullable-STR predicate off the type ident.
#[derive(Debug, Clone)]
pub enum AltStrMessage {
    Empty,
    Body(Wtf8Buf),
}

/// Two string-family payloads: not a nullable STR word.
#[derive(Debug, Clone)]
pub enum TwoPayloadStr {
    Left(Wtf8Buf),
    Right(Wtf8Buf),
}

/// The class of an `argument.py ArgErr`, for the `except` clauses that test
/// it: `except ArgErrUnknownKwds` and `except ArgErr` in
/// `Arguments.parse_obj`, `except ArgErr` in `Arguments.parse_into_scope`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgErrClass {
    /// Any other error.
    NotArgErr,
    Missing,
    TooMany,
    TooManyMethod,
    MultipleValues,
    UnknownKwds,
    PosonlyAsKwds,
}

/// `OperationError` (`pypy/interpreter/error.py`) as a GC object.
///
/// The class word is [`PYERROR_TYPE`]. `message` is a nullable rstr `STR`:
/// null is [`DisplayMessage::FromExcObject`]; otherwise the pointer holds the
/// WTF-8 bytes. The accessor [`PyError::display_message`] rebuilds the enum.
#[repr(C)]
pub struct PyErrorObject {
    pub ob_header: pyre_object::PyObject,
    pub kind: PyErrorKind,
    /// Exception class. `error.py OperationError.w_type`.
    ///
    /// Null only before the exception classes are registered (bootstrap);
    /// [`kind`](Self::kind) is then the fallback tag
    /// [`PyError::matches_stop_iteration`] still reads.
    pub w_type: pyre_object::PyObjectRef,
    /// Nullable rstr `STR`. Null means the display text comes from
    /// `exc_object` ([`DisplayMessage::FromExcObject`]) or from a deferred
    /// `OpErrFmt` payload (`fmt_x0`, `fmt_xstring0/1`, `fmt_code`) that
    /// [`PyError::ensure_deferred_computed`] has not yet computed. Otherwise
    /// the pointer holds the WTF-8 bytes. The object does not own a `Wtf8Buf`.
    pub message: pyre_object::gc_hook::GCREF,
    /// `error.py OperationError._w_value`: the exception value, a message
    /// object, or null until [`PyError::get_w_value`] /
    /// [`PyError::normalize_exception`] instantiate `w_type(w_value)` and
    /// cache the instance here.
    pub exc_object: pyre_object::PyObjectRef,
    /// `error.py OperationError._application_traceback`: the in-flight
    /// application traceback, kept on the interpreter error carrier until
    /// `OperationError.normalize_exception` copies it onto `_w_value`.
    pub application_traceback: pyre_object::PyObjectRef,
    /// `pypy/interpreter/pyopcode.py handle_operation_error(..., attach_tb=True)`
    /// parity.  RERAISE opcode (`pyopcode.py RERAISE`)
    /// surfaces the operror as `RaiseWithExplicitTraceback` which
    /// PyPy's bytecode dispatcher routes through
    /// `handle_operation_error(attach_tb=False)` to avoid stamping a
    /// spurious traceback frame on the cleanup path.  Pyre routes the
    /// same intent through this field: the `reraise` opcode
    /// (`eval.rs::reraise`) clears `attach_tb` so the
    /// re-fired `handle_exception` skips
    /// `record_application_traceback`.  Default `true` for any
    /// normally-constructed PyError; reraise flips it off.
    pub attach_tb: bool,
    /// `pypy/interpreter/error.py record_context` parity — the
    /// once-only latch for implicit `__context__` chaining:
    ///
    /// ```python
    /// def record_context(self, space, ec):
    ///     if self._context_recorded:
    ///         return
    ///     last = ec.sys_exc_info()
    ///     try:
    ///         if last is not None:
    ///             self.chain_exceptions(space, last)
    ///     finally:
    ///         self._context_recorded = True
    /// ```
    ///
    /// The latch is load-bearing whenever the recorded answer was "no
    /// context": a null `__context__` cannot distinguish an error that
    /// recorded none from one not yet recorded, so without it an outer
    /// frame handling something of its own would hand that to an error
    /// merely unwinding through.  Set on the first dispatch regardless of
    /// whether an active exception was found, mirroring the `finally`.
    pub context_recorded: bool,
    /// Which `argument.py ArgErr` class the error is.  Upstream raises
    /// `ArgErr` and `OperationError` by class and `parse_obj` /
    /// `parse_into_scope` catch by class; here both are `PYERROR_TYPE`, so
    /// the `except` clauses test this field.  While it names a class,
    /// `message` is `getmsg()` without the function name.
    pub arg_err: ArgErrClass,
    /// `pypy/interpreter/pyopcode.py handle_operation_error(..., reraise_lasti=-1)`
    /// parity.  RERAISE N reads the original raise-site lasti from the
    /// value stack and carries it through `RaiseWithExplicitTraceback`
    /// so the next exception-table dispatch can push the original
    /// raise-site offset (not the RERAISE instruction itself) as the
    /// `lasti` value, and so the no-handler propagation path can
    /// restore `last_instr` for correct `f_lineno`.  `-1` means "no
    /// reraise lasti carried" (default for primary raises).
    pub reraise_lasti: i32,
    /// The `name` context attribute for a freshly raised NameError or
    /// AttributeError (Python 3.10+): the undefined name (NameError) or
    /// the failed attribute name (AttributeError).  Exception
    /// materialisation is deferred to `to_exc_object`, so the raise site
    /// records the context here (`PY_NULL` = unset) and `to_exc_object`
    /// stamps it onto the built instance — the lazy equivalent of
    /// setting `exc.name` right after the raise
    /// (`_PyEval_FormatExcCheckArg` / `set_attribute_error_context`).
    pub w_name_context: pyre_object::PyObjectRef,
    /// The `obj` context attribute for a freshly raised AttributeError
    /// (Python 3.10+): the object whose attribute lookup failed.
    /// Carried and applied alongside `w_name_context`; `PY_NULL` = unset.
    pub w_obj_context: pyre_object::PyObjectRef,
    /// `OpErrFmt.x0`, the single deferred operand: a W_Root for `%T` and
    /// `%R`, an rstr `STR` for `%s` (`error.py get_operrcls2.OpErrFmt.__init__`
    /// stores it unconverted). Kept after `_compute_value`, like the two
    /// `xstrings`.
    pub fmt_x0: pyre_object::gc_hook::GCREF,
    /// `OpErrFmt.xstrings`: the literal parts `decompose_valuefmt` leaves on
    /// each side of the one conversion, as prebuilt rstr `STR`s.
    pub fmt_xstring0: pyre_object::gc_hook::GCREF,
    pub fmt_xstring1: pyre_object::gc_hook::GCREF,
    /// The one entry of `get_operrcls2`'s `formats`: `b's'`, `b'T'`, `b'N'` or
    /// `b'R'`.
    /// 0 means the carrier is not a one-operand `OpErrFmt`. A nonzero code is
    /// pending only while `message` is null ([`PyError::has_deferred_fmt`]).
    pub fmt_code: u8,
    /// Whether the carrier is an `error.py OpErrFmtWithNameError`: its
    /// `get_w_value` also passes `x0` to the `NameError` constructor as
    /// `name`. Set only with a `%s` operand.
    pub fmt_withname: bool,
}

/// RPython `Exception` (`HOST_ENV` / `standardexceptions`). Distinct from
/// the Python `Exception` vtable (`interp_exceptions::EXC_EXCEPTION_TYPE`).
/// [`PYERROR_TYPE`] (`OperationError`) subclasses this so catch-all
/// `Exception` and typed `OperationError` both match, and `OverflowError`
/// does not.
pub static HOST_EXCEPTION_TYPE: pyre_object::PyType =
    pyre_object::pyobject::new_pytype("Exception");

/// Class word of [`PyErrorObject`]. Subclasses [`HOST_EXCEPTION_TYPE`].
pub static PYERROR_TYPE: pyre_object::PyType = pyre_object::pyobject::new_pytype("OperationError");

/// Whether `obj` is a [`PyErrorObject`] carrier.
pub fn is_pyerror_object(obj: pyre_object::PyObjectRef) -> bool {
    !obj.is_null() && std::ptr::eq(unsafe { (*obj).ob_type }, &PYERROR_TYPE)
}

/// `exceptiondata.py get_standard_ll_exc_instance` / `compile.py memory_error`: a reusable low-level exception
/// instance that is raised as itself and converted to an OperationError only by the catching code.
/// Residual: the prebuilt instances live in process-global `OnceLock` cells (`get_standard_ll_exc_instance` is a
/// translation-time constant upstream), which the annotator cannot read.
#[majit_macros::dont_look_inside]
pub fn is_reusable_ll_exc_instance(word: PyObjectRef) -> bool {
    pyre_object::interp_exceptions::memory_error_singleton_prebuilt() == Some(word)
        || pyre_object::interp_exceptions::standard_exc_instance_kind_prebuilt(word).is_some()
}

/// The application-level exception object of a JIT exception-cell word.
/// A carrier yields its memoised `get_w_value` (`error.py OperationError.get_w_value`);
/// any other word is already that object.
pub fn exc_cell_w_value(word: PyObjectRef) -> PyObjectRef {
    // Keep the test in this generated jitcode's own body.  Besides matching
    // `is_pyerror_object`, this lets the look-inside handler landing trace the
    // class-word branch and its Ref result without an extra helper boundary.
    // `to_exc_object` is `error.py OperationError.normalize_exception`'s
    // tail for a memoised `_w_value`: it copies `_application_traceback`
    // onto the value before returning it.
    if is_pyerror_object(word) {
        PyError::from_raw(word).to_exc_object()
    } else {
        word
    }
}

/// `error.py OperationError._application_traceback` for a mixed-stage JIT
/// exception-cell word.  Carrier words use the interpreter field; legacy
/// writers that still publish a `W_BaseException` use its application slot.
pub fn exc_cell_application_traceback(word: PyObjectRef) -> PyObjectRef {
    if is_pyerror_object(word) {
        PyError::from_raw(word).application_traceback()
    } else if !word.is_null() && unsafe { pyre_object::is_exception(word) } {
        unsafe { pyre_object::interp_exceptions::w_exception_get_traceback(word) }
    } else {
        pyre_object::PY_NULL
    }
}

/// Store the mixed-stage spelling of
/// `error.py OperationError._application_traceback`.
pub fn set_exc_cell_application_traceback(word: PyObjectRef, traceback: PyObjectRef) {
    if is_pyerror_object(word) {
        PyError::from_raw(word).set_traceback(traceback);
    } else if !word.is_null() && unsafe { pyre_object::is_exception(word) } {
        // Tracebacks live on OperationError (`pytraceback.py record_application_traceback`).
        if is_reusable_ll_exc_instance(word) {
            return;
        }
        unsafe { pyre_object::interp_exceptions::w_exception_set_traceback(word, traceback) };
    }
}

/// Read `error.py OperationError._context_recorded` on a carrier word.
/// A [`PyErrorObject`] carrier yields its latch; anything else is unrecorded.
///
/// Inlined into [`record_context_on_exception`] so a walked catch preamble
/// records the GETFIELD + guard of `context_recorded`.
#[majit_macros::always_inline]
#[inline(always)]
pub fn exc_cell_context_recorded(word: PyObjectRef) -> bool {
    if is_pyerror_object(word) {
        PyError::from_raw(word).context_recorded
    } else {
        false
    }
}

/// Set `error.py OperationError._context_recorded` on a carrier word.
///
/// Inlined into [`record_context_on_exception`] so a walked catch preamble
/// records the SETFIELD of `context_recorded`.
#[majit_macros::always_inline]
#[inline(always)]
pub fn set_exc_cell_context_recorded(word: PyObjectRef, recorded: bool) {
    if is_pyerror_object(word) {
        PyError::from_raw(word).set_context_recorded(recorded);
    }
}

/// Native-call ABI for the generated [`exc_cell_w_value`] jitcode.
pub extern "C" fn exc_cell_w_value_jit_abi(word: PyObjectRef) -> PyObjectRef {
    majit_ir::icf_identity!("error::exc_cell_w_value_jit_abi");
    exc_cell_w_value(word)
}

/// Runtime GC tid. `build_gc` stamps this after the module classes so no
/// earlier id moves.
pub static PYERROR_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::auto();

pub const PYERROR_OBJECT_SIZE: usize = std::mem::size_of::<PyErrorObject>();
pub const PYERROR_W_TYPE_OFFSET: usize = std::mem::offset_of!(PyErrorObject, w_type);
pub const PYERROR_MESSAGE_OFFSET: usize = std::mem::offset_of!(PyErrorObject, message);
pub const PYERROR_EXC_OBJECT_OFFSET: usize = std::mem::offset_of!(PyErrorObject, exc_object);
pub const PYERROR_APPLICATION_TRACEBACK_OFFSET: usize =
    std::mem::offset_of!(PyErrorObject, application_traceback);
pub const PYERROR_W_NAME_CONTEXT_OFFSET: usize =
    std::mem::offset_of!(PyErrorObject, w_name_context);
pub const PYERROR_W_OBJ_CONTEXT_OFFSET: usize = std::mem::offset_of!(PyErrorObject, w_obj_context);
pub const PYERROR_FMT_X0_OFFSET: usize = std::mem::offset_of!(PyErrorObject, fmt_x0);
pub const PYERROR_FMT_XSTRING0_OFFSET: usize = std::mem::offset_of!(PyErrorObject, fmt_xstring0);
pub const PYERROR_FMT_XSTRING1_OFFSET: usize = std::mem::offset_of!(PyErrorObject, fmt_xstring1);

/// GC type id of [`HOST_EXCEPTION_TYPE`]: one past the module classes.
pub fn host_exception_gc_type_id() -> u32 {
    crate::MODULE_FIRST_TYPE_ID + crate::module_gc_types().len() as u32
}

/// GC type id of [`PyErrorObject`]: one past [`HOST_EXCEPTION_TYPE`].
///
/// `build_gc` registers this id and stores it in [`PYERROR_GC_TYPE_ID_CELL`].
/// Allocation and the subclass-range tables both use this expression, so a
/// raise before the cell is stamped still names the id the driver will
/// register.
pub fn pyerror_gc_type_id() -> u32 {
    host_exception_gc_type_id() + 1
}

impl pyre_object::lltype::GcType for PyErrorObject {
    #[inline]
    fn type_id() -> u32 {
        let id = PYERROR_GC_TYPE_ID_CELL.get();
        if id == pyre_object::lltype::TypeIdCell::UNASSIGNED {
            pyerror_gc_type_id()
        } else {
            id
        }
    }
    const SIZE: usize = PYERROR_OBJECT_SIZE;
}

/// One row of the minted RPython exception-class table.
///
/// `parent` indexes an earlier row. `None` is a hierarchy base, whose
/// RPython parent is [`HOST_EXCEPTION_TYPE`]. `size` is the instance
/// payload in bytes. `gc_ptr_offsets` are the payload GC-pointer fields
/// at those bytes. The object root's `w_class` edge is not repeated.
/// `destructor` frees that class's raw-owned attribute boxes. `None`
/// means the class owns none. `alloc_with_del` is `support.py`
/// `build_ll_0_alloc_with_del` for that STRUCT when the destructor is
/// present, and `None` when the class owns no raw-owned attr.
///
/// The generated table lives in `pyre-jit-trace`. This struct is the
/// element type the subclass-range census can name.
pub struct MintedExceptionClass {
    pub name: &'static str,
    pub pytype: &'static pyre_object::PyType,
    pub parent: Option<usize>,
    pub size: usize,
    pub gc_ptr_offsets: &'static [usize],
    pub destructor: Option<majit_gc::trace::DestructorFn>,
    pub alloc_with_del: Option<unsafe extern "C" fn() -> i64>,
}

/// Link-time registry of the minted exception-class table.
///
/// `pyre-jit-trace` appends one element: the whole generated
/// `&'static [MintedExceptionClass]`, parent before child. This crate
/// cannot name that generated static. `distributed_slice` rejects
/// `wasm32`, which carries the same element in
/// [`WASM_MINTED_EXCEPTION_CLASS_TABLES`]. An empty table (placeholder
/// extraction, or no marker) is an empty slice and adds no census row.
/// A binary that does not link the table has no element.
#[cfg(not(target_arch = "wasm32"))]
#[::linkme::distributed_slice]
pub static MINTED_EXCEPTION_CLASS_TABLES: [&'static [MintedExceptionClass]] = [..];

/// The same registry on wasm32, populated at constructor time.
///
/// `linkme` has no wasm32 arm: a static with a custom `link_section`
/// must be a plain list of bytes there, with no relocation for a
/// pointer field. A constructor runs before any exported function, so
/// the table is present before `init_subclass_ranges`.
#[cfg(target_arch = "wasm32")]
pub static WASM_MINTED_EXCEPTION_CLASS_TABLES: std::sync::Mutex<
    Vec<&'static [MintedExceptionClass]>,
> = std::sync::Mutex::new(Vec::new());

/// Append the generated minted-exception table to
/// [`WASM_MINTED_EXCEPTION_CLASS_TABLES`].
///
/// Called only from the constructor beside that table.
#[cfg(target_arch = "wasm32")]
pub fn register_minted_exception_class_table(table: &'static [MintedExceptionClass]) {
    WASM_MINTED_EXCEPTION_CLASS_TABLES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(table);
}

/// The one generated minted-exception table, or an empty slice when
/// none is linked or the linked table has no rows.
pub fn minted_exception_classes() -> &'static [MintedExceptionClass] {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut found: Option<&'static [MintedExceptionClass]> = None;
        for table in MINTED_EXCEPTION_CLASS_TABLES {
            assert!(
                found.is_none(),
                "minted exception classes register one table"
            );
            found = Some(table);
        }
        found.unwrap_or(&[])
    }
    #[cfg(target_arch = "wasm32")]
    {
        let tables = WASM_MINTED_EXCEPTION_CLASS_TABLES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(
            tables.len() <= 1,
            "minted exception classes register one table, found {}",
            tables.len()
        );
        tables.first().copied().unwrap_or(&[])
    }
}

/// One-word handle to [`PyErrorObject`]. `Clone` aliases the pointer, which is
/// `OperationError` semantics. `NonNull` so `Option<PyError>` is rustc's
/// pointer niche (`None` = null): `rclass.py` `InstanceRepr.convert_const(None)`
/// is `null_instance`, `rnone.py` `rtype_is_None` is `ptr_iszero`.
#[repr(transparent)]
pub struct PyError(pub(crate) std::ptr::NonNull<pyre_object::PyObject>);
// SAFETY: every constructor wraps a live, non-null handle.

const _: () = assert!(std::mem::size_of::<Option<PyError>>() == std::mem::size_of::<*mut u8>());

impl Clone for PyError {
    fn clone(&self) -> Self {
        PyError(self.0)
    }
}

impl std::ops::Deref for PyError {
    type Target = PyErrorObject;
    fn deref(&self) -> &PyErrorObject {
        unsafe { &*(self.0.as_ptr() as *mut PyErrorObject) }
    }
}

impl std::fmt::Debug for PyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PyError")
            .field("kind", &self.kind)
            .field("w_type", &self.w_type)
            .field("message", &self.display_message())
            .finish()
    }
}

/// `space.newtext(name)` for [`PyError::enrich_attribute_error_str`], which
/// wraps the attribute name only once an un-enriched AttributeError escapes.
/// The `&str -> W_UnicodeObject` construction is host plumbing, as in
/// [`pyre_object::w_str_new`]; the result is a collectable `str`.
#[majit_macros::dont_look_inside]
fn attribute_error_name_new(name: &str) -> PyObjectRef {
    pyre_object::w_str_new_managed(name)
}

/// The STR allocation and the byte copy are host plumbing. Callers keep
/// the pointer result; the body is not a flow graph.
#[majit_macros::dont_look_inside]
fn message_str_from_wtf8(text: &rustpython_wtf8::Wtf8) -> pyre_object::gc_hook::GCREF {
    use pyre_object::lowlevel_string::{
        LOWLEVEL_STR_BASE_SIZE, LOWLEVEL_STRING_CHARS_OFFSET, bh_alloc_lowlevel_string,
    };
    let bytes = text.as_bytes();
    let raw = bh_alloc_lowlevel_string(bytes.len(), LOWLEVEL_STR_BASE_SIZE, 1);
    if raw == 0 {
        return std::ptr::null_mut();
    }
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            (raw as *mut u8).add(LOWLEVEL_STRING_CHARS_OFFSET),
            bytes.len(),
        );
    }
    raw as pyre_object::gc_hook::GCREF
}

/// Inverse of [`message_str_from_wtf8`]. `Wtf8::from_bytes` is not a
/// translated operation; the bytes were written from a `Wtf8`.
#[majit_macros::dont_look_inside]
fn wtf8_from_message_str(ptr: pyre_object::gc_hook::GCREF) -> rustpython_wtf8::Wtf8Buf {
    use pyre_object::lowlevel_string::{LOWLEVEL_STRING_CHARS_OFFSET, bh_lowlevel_string_len};
    if ptr.is_null() {
        return rustpython_wtf8::Wtf8Buf::new();
    }
    let len = bh_lowlevel_string_len(ptr as i64);
    let bytes = unsafe {
        std::slice::from_raw_parts((ptr as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET), len)
    };
    rustpython_wtf8::Wtf8::from_bytes(bytes)
        .expect("message STR bytes were written from a Wtf8")
        .to_owned()
}

/// Rebuild an owned `Wtf8Buf` from one residual-call STR word.
///
/// A nullable-STR enum banks as one address (`tyref_to_value_type_with`).
/// `residual_word_to_value` would `ptr::read` the native enum from that
/// STR, and `Drop` of a reconstructed `Wtf8Buf` would free a non-malloc
/// pointer. Copy the STR bytes the same way [`fused_raise_message`] reads
/// a fused helper's `Ptr(STR)` argument. The shim wraps this buffer in
/// the payload variant it reads from the TypeDecl.
///
/// # Safety
/// `word` is 0 or a live rstr `STR` payload.
pub unsafe fn wtf8buf_from_residual_str(word: i64) -> Wtf8Buf {
    wtf8_from_message_str(word as usize as pyre_object::gc_hook::GCREF)
}

/// The text and the exception-object forms are separate entries so the
/// message parameter is always a string (no string/null merge at the
/// parameter).
#[majit_macros::dont_look_inside(word_enums(PyErrorKind))]
fn make_pyerror(
    kind: PyErrorKind,
    message: &rustpython_wtf8::Wtf8,
    exc_object: pyre_object::PyObjectRef,
    attach_tb: bool,
    context_recorded: bool,
    reraise_lasti: i32,
    w_name_context: pyre_object::PyObjectRef,
    w_obj_context: pyre_object::PyObjectRef,
    w_type: pyre_object::PyObjectRef,
) -> pyre_object::PyObjectRef {
    // The residual adapter passes `message` as a view of a STR payload a
    // collection can move, so it is copied before the first allocation.
    // The copy is a malloc'd Wtf8Buf; malloc never collects.
    let message = message.to_owned();
    // Resolve a missing class here, not in [`alloc_pyerror_object`]: that
    // malloc is looked inside (`pyerror_from_exc_object`), and
    // `lookup_exc_class_for_kind`'s atomic `usize` load would be stored
    // into the Ptr `w_type` field (`operation_error_setup`).
    let w_type = if w_type.is_null() {
        pyre_object::interp_exceptions::lookup_exc_class_for_kind(kind_to_exc_kind(kind))
    } else {
        w_type
    };
    let mut err = alloc_pyerror_object(
        kind,
        exc_object,
        std::ptr::null_mut(),
        attach_tb,
        context_recorded,
        reraise_lasti,
        w_name_context,
        w_obj_context,
        w_type,
    );
    let roots = pyre_object::gc_roots::push_roots();
    let slot = err.pin(&roots);
    let message_str = message_str_from_wtf8(&message);
    err.reload(&roots, slot);
    err.set_message_ptr(message_str);
    err.0.as_ptr()
}

/// The [`DisplayMessage::FromExcObject`] form.
#[majit_macros::dont_look_inside(word_enums(PyErrorKind))]
fn make_pyerror_from_exc_object(
    kind: PyErrorKind,
    exc_object: pyre_object::PyObjectRef,
    application_traceback: pyre_object::PyObjectRef,
    attach_tb: bool,
    context_recorded: bool,
    reraise_lasti: i32,
    w_name_context: pyre_object::PyObjectRef,
    w_obj_context: pyre_object::PyObjectRef,
    w_type: pyre_object::PyObjectRef,
) -> pyre_object::PyObjectRef {
    // Same split as [`make_pyerror`]: this residual may pass a null class
    // at bootstrap; the looked-inside malloc must see a Ptr parameter.
    let w_type = if w_type.is_null() {
        pyre_object::interp_exceptions::lookup_exc_class_for_kind(kind_to_exc_kind(kind))
    } else {
        w_type
    };
    alloc_pyerror_object(
        kind,
        exc_object,
        application_traceback,
        attach_tb,
        context_recorded,
        reraise_lasti,
        w_name_context,
        w_obj_context,
        w_type,
    )
    .0
    .as_ptr()
}

/// `error.py OperationError.setup` / `make_pyerror_deferred_t` split:
/// `#[inline(never)]` so `fuse_boxing_alloc` sees a constant type word
/// and lowers to `new_with_vtable` (`jtransform.py rewrite_op_malloc`).
/// `w_type` is a Ptr parameter so `lower_struct_ptr_writes` stores a
/// pointer; looking up the class inside this body (now walked from
/// `pyerror_from_exc_object`) leaves `lookup_exc_class_for_kind`'s
/// atomic `usize` load as an Int in `w_type`.
#[inline(never)]
fn alloc_pyerror_object(
    kind: PyErrorKind,
    exc_object: pyre_object::PyObjectRef,
    application_traceback: pyre_object::PyObjectRef,
    attach_tb: bool,
    context_recorded: bool,
    reraise_lasti: i32,
    w_name_context: pyre_object::PyObjectRef,
    w_obj_context: pyre_object::PyObjectRef,
    w_type: pyre_object::PyObjectRef,
) -> PyError {
    let obj = pyre_object::lltype::malloc_typed_managed(PyErrorObject {
        ob_header: pyre_object::PyObject {
            ob_type: &PYERROR_TYPE,
            w_class: pyre_object::pyobject::get_instantiate(&PYERROR_TYPE),
        },
        kind,
        w_type,
        message: std::ptr::null_mut(),
        exc_object,
        application_traceback,
        attach_tb,
        context_recorded,
        arg_err: ArgErrClass::NotArgErr,
        reraise_lasti,
        w_name_context,
        w_obj_context,
        fmt_x0: std::ptr::null_mut(),
        fmt_xstring0: std::ptr::null_mut(),
        fmt_xstring1: std::ptr::null_mut(),
        fmt_code: 0,
        fmt_withname: false,
    });
    PyError(unsafe { std::ptr::NonNull::new_unchecked(obj as pyre_object::PyObjectRef) })
}

/// `error.py get_operrcls2.OpErrFmt.__init__` for a single operand (`%T`,
/// `%s` or `%R`): store `xstrings`, `x0` and `w_type`. Does not call
/// `_compute_value`.
///
/// `#[inline(never)]` is load-bearing: rustc otherwise folds this body into
/// `oefmt` / `make_pyerror` and the walker never records `new_with_vtable` +
/// setfield. Same split as `w_list_make_empty` vs `w_list_new`. Not
/// `dont_look_inside`: a swallowed TypeError must stay virtual so its
/// object argument does not escape.
///
/// No `push_roots` here: `OpErrFmt.__init__` is the malloc and the field
/// stores, and an unused `RootScope` would residualise as a symbolic
/// `gc_roots::push_roots` the descent scan treats as a helper.
#[inline(never)]
pub(crate) fn make_pyerror_deferred_t(
    kind: PyErrorKind,
    w_type: pyre_object::PyObjectRef,
    fmt_x0: pyre_object::gc_hook::GCREF,
    fmt_code: u8,
    fmt_xstring0: pyre_object::gc_hook::GCREF,
    fmt_xstring1: pyre_object::gc_hook::GCREF,
    fmt_withname: bool,
) -> PyError {
    let obj = pyre_object::lltype::malloc_typed_managed(PyErrorObject {
        ob_header: pyre_object::PyObject {
            ob_type: &PYERROR_TYPE,
            w_class: pyre_object::pyobject::get_instantiate(&PYERROR_TYPE),
        },
        kind,
        w_type,
        message: std::ptr::null_mut(),
        exc_object: std::ptr::null_mut(),
        application_traceback: std::ptr::null_mut(),
        attach_tb: true,
        context_recorded: false,
        arg_err: ArgErrClass::NotArgErr,
        reraise_lasti: -1,
        w_name_context: std::ptr::null_mut(),
        w_obj_context: std::ptr::null_mut(),
        fmt_x0,
        fmt_xstring0,
        fmt_xstring1,
        fmt_code,
        fmt_withname,
    });
    PyError(unsafe { std::ptr::NonNull::new_unchecked(obj as pyre_object::PyObjectRef) })
}

/// `error.py OpErrFmtNoArgs.__init__`: `self._value = value;
/// self.setup(w_type)`. `value` is the literal's prebuilt `STR`, stored in
/// `message` as it is, so `_compute_value` has nothing left to compute.
///
/// `#[inline(never)]` for the reason [`make_pyerror_deferred_t`] gives: the
/// walker records `new_with_vtable` + setfield for this body.
#[inline(never)]
fn make_pyerror_noargs(
    kind: PyErrorKind,
    w_type: pyre_object::PyObjectRef,
    value: pyre_object::gc_hook::GCREF,
) -> PyError {
    let _roots = pyre_object::gc_roots::push_roots();
    let obj = pyre_object::lltype::malloc_typed_managed(PyErrorObject {
        ob_header: pyre_object::PyObject {
            ob_type: &PYERROR_TYPE,
            w_class: pyre_object::pyobject::get_instantiate(&PYERROR_TYPE),
        },
        kind,
        w_type,
        message: value,
        exc_object: std::ptr::null_mut(),
        application_traceback: std::ptr::null_mut(),
        attach_tb: true,
        context_recorded: false,
        arg_err: ArgErrClass::NotArgErr,
        reraise_lasti: -1,
        w_name_context: std::ptr::null_mut(),
        w_obj_context: std::ptr::null_mut(),
        fmt_x0: std::ptr::null_mut(),
        fmt_xstring0: std::ptr::null_mut(),
        fmt_xstring1: std::ptr::null_mut(),
        fmt_code: 0,
        fmt_withname: false,
    });
    PyError(unsafe { std::ptr::NonNull::new_unchecked(obj as pyre_object::PyObjectRef) })
}

impl PyError {
    /// The display text. Null storage is [`DisplayMessage::FromExcObject`].
    ///
    /// `Wtf8::from_bytes` is not a translated operation. Callers that only
    /// need the enum keep this residual.
    #[majit_macros::dont_look_inside]
    pub fn display_message(&self) -> DisplayMessage {
        // The deferred computation can collect, so the reads go through the
        // reloaded handle. A refused allocation stays published: this reader
        // has no error channel and answers `FromExcObject`.
        let this = self.deferred_computed();
        if this.message.is_null() {
            DisplayMessage::FromExcObject
        } else {
            DisplayMessage::Text(wtf8_from_message_str(this.message))
        }
    }

    fn raw(&self) -> *mut PyErrorObject {
        self.0.as_ptr() as *mut PyErrorObject
    }

    pub fn set_kind(&mut self, kind: PyErrorKind) {
        unsafe { (*self.raw()).kind = kind };
    }

    /// The barrier is spelled beside the store: `rewrite.py
    /// handle_write_barrier_setfield` owns the barrier of a traced
    /// `setfield_gc`, and the codewriter drops this call only when it
    /// sees the store next to it. Every GC-field setter uses this shape.
    pub fn set_w_type(&mut self, w_type: pyre_object::PyObjectRef) {
        let raw = self.raw();
        unsafe { (*raw).w_type = w_type };
        pyre_object::gc_hook::try_gc_write_barrier(raw as pyre_object::gc_hook::GCREF);
    }

    pub fn set_message_ptr(&mut self, message: pyre_object::gc_hook::GCREF) {
        let raw = self.raw();
        unsafe { (*raw).message = message };
        pyre_object::gc_hook::try_gc_write_barrier(raw as pyre_object::gc_hook::GCREF);
    }

    pub fn set_display_message(&mut self, message: DisplayMessage) {
        let ptr = match message {
            DisplayMessage::FromExcObject => std::ptr::null_mut(),
            DisplayMessage::Text(text) => {
                let roots = pyre_object::gc_roots::push_roots();
                let slot = self.pin(&roots);
                let ptr = message_str_from_wtf8(&text);
                self.reload(&roots, slot);
                ptr
            }
        };
        self.set_message_ptr(ptr);
    }

    pub fn set_exc_object(&mut self, exc_object: pyre_object::PyObjectRef) {
        let raw = self.raw();
        unsafe { (*raw).exc_object = exc_object };
        pyre_object::gc_hook::try_gc_write_barrier(raw as pyre_object::gc_hook::GCREF);
    }

    pub fn set_application_traceback(&mut self, application_traceback: PyObjectRef) {
        let raw = self.raw();
        unsafe { (*raw).application_traceback = application_traceback };
        pyre_object::gc_hook::try_gc_write_barrier(raw as pyre_object::gc_hook::GCREF);
    }

    pub fn set_attach_tb(&mut self, attach_tb: bool) {
        unsafe { (*self.raw()).attach_tb = attach_tb };
    }

    pub fn set_context_recorded(&mut self, context_recorded: bool) {
        unsafe { (*self.raw()).context_recorded = context_recorded };
    }

    pub fn set_arg_err(&mut self, arg_err: ArgErrClass) {
        unsafe { (*self.raw()).arg_err = arg_err };
    }

    pub fn set_reraise_lasti(&mut self, reraise_lasti: i32) {
        unsafe { (*self.raw()).reraise_lasti = reraise_lasti };
    }

    pub fn set_w_name_context(&mut self, w_name_context: pyre_object::PyObjectRef) {
        let raw = self.raw();
        unsafe { (*raw).w_name_context = w_name_context };
        pyre_object::gc_hook::try_gc_write_barrier(raw as pyre_object::gc_hook::GCREF);
    }

    pub fn set_w_obj_context(&mut self, w_obj_context: pyre_object::PyObjectRef) {
        let raw = self.raw();
        unsafe { (*raw).w_obj_context = w_obj_context };
        pyre_object::gc_hook::try_gc_write_barrier(raw as pyre_object::gc_hook::GCREF);
    }

    pub fn set_fmt_x0(&mut self, fmt_x0: pyre_object::gc_hook::GCREF) {
        let raw = self.raw();
        unsafe { (*raw).fmt_x0 = fmt_x0 };
        pyre_object::gc_hook::try_gc_write_barrier(raw as pyre_object::gc_hook::GCREF);
    }

    pub fn as_raw(&self) -> *mut PyErrorObject {
        self.raw()
    }

    /// Rebuild a handle from a `pin_root` word or an exception-cell Ref.
    pub fn from_raw(raw: pyre_object::PyObjectRef) -> Self {
        PyError(unsafe { std::ptr::NonNull::new_unchecked(raw) })
    }

    /// Pin this handle on `roots` and return that slot.
    ///
    /// `pin_root` is a safepoint, so the word written back is the one it
    /// returns. A later collecting call forwards the slot only;
    /// [`Self::reload`] stores it, as `shadowstack.py expand_pop_roots`
    /// writes every live variable after `pop_roots`.
    #[inline(always)]
    #[majit_macros::always_inline]
    pub fn pin(&mut self, roots: &pyre_object::gc_roots::RootScope) -> usize {
        let slot = pyre_object::gc_roots::shadow_stack_len();
        self.0 = unsafe { std::ptr::NonNull::new_unchecked(roots.pin_root(self.0.as_ptr())) };
        slot
    }

    /// GC word this handle names. [`Self::pin`] appends; a slot reserved
    /// before a nested bracket is filled with `RootScope::set` and this
    /// word so that bracket's `pop_roots` cannot discard it.
    #[inline(always)]
    #[majit_macros::always_inline]
    pub fn as_gc_ref(&self) -> pyre_object::PyObjectRef {
        self.0.as_ptr()
    }

    /// Slot-only pin for residual portal graphs. The caller holds the
    /// `RootScope` for liveness; this residual does not borrow the
    /// save-point word.
    pub fn pin_slot(&mut self) -> usize {
        let slot = pyre_object::gc_roots::shadow_stack_len();
        self.0 = unsafe {
            std::ptr::NonNull::new_unchecked(pyre_object::gc_roots::pin_root(self.0.as_ptr()))
        };
        slot
    }

    /// Write the forwarded handle out of `slot`.
    ///
    /// `shadowstack.py gc_restore_root` / `expand_pop_roots`: the local read
    /// after the call is the slot, not the word from before the call.
    #[inline(always)]
    #[majit_macros::always_inline]
    pub fn reload(&mut self, roots: &pyre_object::gc_roots::RootScope, slot: usize) {
        self.0 = unsafe { std::ptr::NonNull::new_unchecked(roots.get(slot)) };
    }

    /// Slot-only restore for residual portal graphs.
    ///
    /// `&RootScope` is the save-point word (`history.py` `getkind` of a raw
    /// `Ptr`); a residual must not take that word as an address. The caller
    /// holds the `RootScope` for liveness.
    pub fn reload_slot(&mut self, slot: usize) {
        self.0 = unsafe {
            std::ptr::NonNull::new_unchecked(pyre_object::gc_roots::shadow_stack_get(slot))
        };
    }

    /// `error.py OperationError.w_type`, resolving from [`kind`] when the
    /// class was not stored (bootstrap, before exception-class registration).
    fn resolved_w_type(&self) -> pyre_object::PyObjectRef {
        if !self.w_type.is_null() {
            return self.w_type;
        }
        pyre_object::interp_exceptions::lookup_exc_class_for_kind(kind_to_exc_kind(self.kind))
    }

    /// True when `_w_value` is already a `BaseException` instance.
    fn has_exception_instance(&self) -> bool {
        !self.exc_object.is_null() && unsafe { pyre_object::is_exception(self.exc_object) }
    }
}

/// The one interpreter-level exception carrier, corresponding to
/// `pypy.interpreter.error.OperationError`.
///
/// `PyError` remains the Rust-facing compatibility name used by existing
/// `Result<T, PyError>` signatures and by the source translator; both names
/// denote this same value and therefore cannot diverge in type, value,
/// traceback, or context state.
pub type OperationError = PyError;

/// Whether `co_filename` names one of the modules
/// [`PyError::remove_traceback_module_frames`] was asked to drop.
///
/// A name matches outright, as upstream's `co_filename not in module_names`
/// does, and also matches as a trailing path component: upstream's callers
/// name frozen modules, whose `co_filename` is the fixed `<frozen ...>`
/// pseudo-name, while the same module read from disk carries an
/// installation-dependent absolute path that no fixed string can spell.
fn traceback_frame_names_module(co_filename: &str, module_names: &[&str]) -> bool {
    let normalized = co_filename.replace('\\', "/");
    module_names.iter().any(|name| {
        normalized == *name
            || (normalized.len() > name.len()
                && normalized.ends_with(name)
                && normalized.as_bytes()[normalized.len() - name.len() - 1] == b'/')
    })
}

/// [`PyError::to_exc_object`] behind the residual-call ABI:
/// one pointer in, one pointer out.
///
/// The lowered raise path emits this spelling instead of the method
/// (`front/result_exc.rs`'s callee rule). Residual ABI: the argument is
/// the `PyError` GCREF (`PyErrorObject *`), the same ref-banked word
/// `error_carrier_edges` `lower_carrier_raises` passes and `jtransform`
/// retypes onto the parameter. Reconstruct the handle; the word is not a
/// pointer to a handle.
///
/// Looked inside for the un-normalized carrier (`error.py
/// OperationError.setup` with `_w_value is None`):
/// `error.py OperationError.normalize_exception` (`@jit.unroll_safe`)
/// does `w_value = space.call_function(w_type)` then the
/// BaseException-instance check. Fused `pyerror_*_to_exc_object`
/// constructors stay `dont_look_inside`. The pointer spellings are
/// load-bearing: the call-target trampoline reads word-sized arguments
/// and cannot see through a reference or the `PyObjectRef` alias. The
/// word *is* the `PyError` instance (`GcPtr`), matching
/// `InstanceRepr.rtype_method("to_exc_object")` and
/// `error.py OperationError.get_w_value(self)`.
///
/// # Safety
/// `err` must be a live `PyErrorObject` (the [`PyError`] handle word).
#[majit_macros::getfunctionptr]
pub unsafe fn pyerror_to_exc_object(err: *mut PyErrorObject) -> *mut pyre_object::PyObject {
    unsafe {
        // Raw field reads, the `pyerror_from_exc_object` shape. A
        // `PyError` method receiver is `&mut NonNull` (pointer to the
        // handle slot), which `look_inside_graph` does not treat as the
        // GCREF; the residual ABI word *is* the instance.
        let exc_object = (*err).exc_object;
        if !exc_object.is_null() && pyre_object::is_exception(exc_object) {
            // `error.py OperationError.normalize_exception` tail for a
            // memoised `_w_value`: publish `_application_traceback` on the
            // value. An interpreter-owned `PyTraceback` is the direct
            // `W_BaseException.w_traceback` store; any other traceback goes
            // through `space.setattr` in the materialize body.
            let tb = (*err).application_traceback;
            if tb.is_null() {
                return exc_object;
            }
            if crate::pytraceback::is_pytraceback(tb) {
                pyre_object::interp_exceptions::w_exception_set_traceback(exc_object, tb);
                return exc_object;
            }
            return pyerror_to_exc_object_materialize(err);
        }
        // Un-normalized carrier: `error.py OperationError.setup(w_type)`
        // with `_w_value is None`. `OperationError.normalize_exception`
        // does `space.call_function(w_type)` then the BaseException-instance
        // check. Deferred `name` / `obj` (`enrich_attribute_error`) ride
        // the same call; `PyError::normalize_exception` stamps them after
        // the constructor returns. A null `message` is a carrier with no
        // stored text: either none at all, or an `OpErrFmt` whose
        // `_compute_value` runs in `get_w_value` below.
        if exc_object.is_null() && (*err).message.is_null() && !(*err).w_type.is_null() {
            // `err` is a young `PyErrorObject`. `normalize_exception` calls
            // the class (`objspace.py allocate_instance` inside
            // `descr_new_base_exception`) and can collect; the handle word
            // sits on the shadow stack (`gc_roots.rs pin_root` /
            // `shadowstack.py expand_pop_roots` / `shadowcolor.py
            // expand_one_pop_roots`). The bracket is the
            // `RootBracketPlan` shape the codewriter erases from a
            // looked-inside body. The GCREF-ABI helper is
            // `pyerror_to_exc_object` itself: a method receiver is
            // `&mut NonNull` and `look_inside_graph` does not treat that
            // as the instance.
            //
            // `error.py OperationError.normalize_exception` calls
            // `space.call_function(w_type)` once and propagates that
            // failure (`pyopcode.py RAISE_VARARGS`). Materialising the
            // original carrier would run the constructor again. The Err
            // carrier is the constructor's exception, and that word is what
            // materialise sees. Bootstrap (`w_type` null) never enters
            // this arm.
            let roots = pyre_object::gc_roots::push_roots();
            let err_slot = pyre_object::gc_roots::shadow_stack_len();
            let err = roots.pin_root(err as pyre_object::PyObjectRef);
            // `w_value = self.get_w_value(space)`: MemoryError raised by
            // `_compute_value` is not a failure of the constructor. It stays
            // published, `_w_value` is still NULL, and [`materialized_w_value`]
            // answers that NULL as the raise.
            let computed = PyError::from_raw(err).compute_w_value();
            let err = roots.get(err_slot) as *mut PyErrorObject;
            if !computed {
                return materialized_w_value((*err).exc_object);
            }
            match pyerror_normalize_exception(err, pyre_object::PY_NULL) {
                // `error.py OperationError.normalize_exception` leaves a wrapped `_w_value`.
                Ok(w_value) => return materialized_w_value(w_value),
                // Nothing collects between the constructor's return and the
                // materialiser, which roots its own argument.
                Err(error) => {
                    return pyerror_to_exc_object_materialize(
                        error.as_gc_ref() as *mut PyErrorObject
                    );
                }
            }
        }
        pyerror_to_exc_object_materialize(err)
    }
}

/// The wrapped exception a materialisation produced. A pending allocation
/// failure is the `exceptiontransform.py` MemoryError edge: the low-level
/// result is NULL and the caller tests the flag. The annotator folds
/// `gc_alloc_failed_pending` to False (`gc_alloc_failed_pending_const`), so
/// it sees only the `ll_assert_not_none` arm.
fn materialized_w_value(w_value: PyObjectRef) -> PyObjectRef {
    if pyre_object::gc_hook::gc_alloc_failed_pending() {
        return pyre_object::PY_NULL;
    }
    majit_rlib::debug::ll_assert_not_none(w_value)
}

/// Message / already-a-value materialisation. Separate from
/// [`PyError::normalize_exception`] so `look_inside_graph` can accept the
/// un-normalized raise without this body's `w_exception_new_empty` residual.
#[inline(never)]
fn pyerror_to_exc_object_materialize(err: *mut PyErrorObject) -> *mut pyre_object::PyObject {
    // `error.py OperationError.get_w_value` returns a wrapped object.
    materialized_w_value(PyError::from_raw(err as PyObjectRef).to_exc_object_materialize())
}

/// `error.py OperationError.normalize_exception` at the residual ABI:
/// the carrier word is the GCREF, matching [`pyerror_to_exc_object`].
/// Instantiates `w_type()` when `_w_value is None`
/// (`space.call_function(w_type)`), then the BaseException-instance check.
///
/// `#[inline(never)]` so rustc does not fold this into
/// [`pyerror_to_exc_object`]; `look_inside_graph` records the `(Class, None)`
/// arm as a call plus the looked-inside constructor
/// (`interp_exceptions.py descr_new_base_exception`), the
/// `make_pyerror_deferred_t` split.
///
/// `getfunctionptr` is `lltype.getfunctionptr` / `blackhole.py
/// bhimpl_inline_call_*`: the blackhole remaining-body treats a callable
/// `fnaddr` as a native effectful leaf. Without it the looked-inside
/// body is interpreted and the remaining-body scan follows
/// `space.call_function` into `call_function_impl`.
#[majit_macros::getfunctionptr]
#[majit_macros::unroll_safe]
#[inline(never)]
pub unsafe fn pyerror_normalize_exception(
    err: *mut PyErrorObject,
    space: PyObjectRef,
) -> Result<PyObjectRef, PyError> {
    let mut this = PyError::from_raw(err as PyObjectRef);
    if this.has_exception_instance() {
        this.copy_application_traceback_to_w()?;
        return Ok(this.exc_object);
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let handle_slot = this.pin(&_roots);
    let mut w_type = this.resolved_w_type();
    if w_type.is_null() {
        // Bootstrap: exception classes are not registered yet, so
        // `w_type` stays null and `kind` names the class. The instance
        // is built by [`PyError::to_exc_object`]'s kind path.
        this.reload(&_roots, handle_slot);
        return Err(PyError::type_error("exception class not initialised"));
    }
    let type_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_type);
    let space_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(space);
    this.reload(&_roots, handle_slot);
    let w_value = this.get_w_value(pyre_object::gc_roots::shadow_stack_get(space_slot))?;
    w_type = pyre_object::gc_roots::shadow_stack_get(type_slot);
    // The traceback is attached once, after the constructor ran, by
    // `copy_application_traceback_to_w` below: it reads the carrier's
    // field, which the GC relocates, rather than a copy taken before
    // the constructor could collect.
    let mut norm = ExceptionNormalization::new(w_type, w_value);
    let w_value = pyre_object::with_roots!(w_type => {
        norm.normalize_exception(pyre_object::gc_roots::shadow_stack_get(space_slot))
    })?;
    let value_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_value);
    this.reload(&_roots, handle_slot);
    let w_value = pyre_object::gc_roots::shadow_stack_get(value_slot);
    this.set_w_type(norm.w_type);
    this.set_exc_object(w_value);
    this.copy_application_traceback_to_w()?;
    if !this.w_name_context.is_null() {
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_name(w_value, this.w_name_context)
        };
    }
    if !this.w_obj_context.is_null() {
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_attr_obj(w_value, this.w_obj_context)
        };
    }
    Ok(w_value)
}

/// The slow half of [`operation_error_normalize_exception`]: the same body
/// as [`pyerror_to_exc_object`], opaque because `PyError::to_exc_object`
/// allocates under a root bracket.
///
/// # Safety
/// `err` must be a live `PyErrorObject` (the [`PyError`] handle word).
#[majit_macros::dont_look_inside]
pub unsafe fn pyerror_slow_to_exc_object(err: *mut PyErrorObject) -> *mut pyre_object::PyObject {
    unsafe { pyerror_to_exc_object(err) }
}

/// `error.py OperationError.normalize_exception` as
/// `pyopcode.py PyFrame.handle_operation_error` calls it before
/// `pushvalue`: an error whose value is already an exception instance
/// answers that instance after publishing the carrier's traceback on it
/// (`w_value.w_traceback = tb`), one field read + one store.
///
/// # Safety
/// `err` must be a live `PyErrorObject`.
#[inline(never)]
#[majit_macros::getfunctionptr]
pub unsafe fn operation_error_normalize_exception(
    err: *mut PyErrorObject,
) -> *mut pyre_object::PyObject {
    unsafe {
        let w_value = (*err).exc_object;
        if !w_value.is_null() && pyre_object::is_exception(w_value) {
            let tb = (*err).application_traceback;
            if tb.is_null() {
                return w_value;
            }
            if crate::pytraceback::is_pytraceback(tb) {
                pyre_object::interp_exceptions::w_exception_set_traceback(w_value, tb);
                return w_value;
            }
        }
        pyerror_slow_to_exc_object(err)
    }
}

/// [`PyError::from_exc_object`] behind the residual-call ABI:
/// one pointer in, one pointer out.
///
/// `error_carrier_edges` `land_from_exc_object` rebuilds the carrier from
/// `last_exc_value`. `pyopcode.py handle_bytecode` `except OperationError`
/// wrap; `except MemoryError` is [`pyerror_from_rpyexc_value_cell`]. `pyopcode.py
/// FOR_ITER` `e.match` inlines this body and must not inherit
/// `take_owed_memory_error`. Looked inside: `w_exception_get_kind` is a
/// getfield, `exception_getclass` is `error.py OperationError._exception_getclass`
/// / `baseobjspace.py exception_getclass` (`StdObjSpace.type`:
/// `jit.promote(w_obj.__class__)` then `getclass`), and `alloc_pyerror_object`
/// is `malloc_typed_managed`, so a same-trace raise→catch reads the virtual
/// exception back (`optimizeopt/virtualize`). A raw `instance_getclass` skips
/// that promote; the looked-inside body then `Call`s `mapdict_access.getclass`
/// through a red field word (FOR_ITER `__next__` AttributeError jumped
/// to `0x149`). The display string is derived lazily from `exc_object`
/// (`message_text`), never here.
/// The pointer spellings are load-bearing: the call-target trampoline
/// reads word-sized arguments and cannot see through a reference or the
/// `PyObjectRef` alias.
///
/// # Safety
/// `obj` must point to a live `PyErrorObject` or `W_BaseException`.
pub unsafe fn pyerror_from_exc_object(obj: *mut pyre_object::PyObject) -> *mut PyErrorObject {
    if is_pyerror_object(obj) {
        return obj as *mut PyErrorObject;
    }
    unsafe {
        let roots = pyre_object::gc_roots::push_roots();
        let obj_slot = roots.pin_roots(&[obj, std::ptr::null_mut()]);
        let tb_slot = obj_slot + 1;
        roots.set(
            tb_slot,
            pyre_object::interp_exceptions::w_exception_get_traceback(roots.get(obj_slot)),
        );
        let obj = roots.get(obj_slot);
        let kind = pyre_object::interp_exceptions::w_exception_get_kind(obj);
        let type_slot = pyre_object::gc_roots::shadow_stack_len();
        // `error.py OperationError._exception_getclass` /
        // `baseobjspace.py exception_getclass`: `space.type(w_obj)`,
        // not a raw `instance_getclass`. `StdObjSpace.type` promotes
        // `ob_type` before `getclass` (`rclass.py getclsfield`).
        let _w_class = roots.pin_root(crate::baseobjspace::exception_getclass(obj));
        alloc_pyerror_object(
            PyError::kind_from_exc(kind),
            roots.get(obj_slot),
            roots.get(tb_slot),
            true,
            false,
            -1,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            roots.get(type_slot),
        )
        .raw()
    }
}

/// `pyopcode.py handle_bytecode` `except MemoryError` then
/// `handle_asynchronous_error(ec, space.w_MemoryError)`, else the
/// `except OperationError` wrap ([`pyerror_from_exc_object`]).
///
/// Word form of [`crate::runtime_ops::pyerror_from_rpyexc_value`]. The
/// portal except landing inlines this (`error_carrier_edges` catch of
/// `last_exc_value`); `FOR_ITER` `e.match` inlines [`pyerror_from_exc_object`]
/// and must not take the owed breaker.
///
/// # Safety
/// `obj` must point to a live `PyErrorObject` or `W_BaseException`, or be
/// the low-level MemoryError cell (`compile.py memory_error`).
pub unsafe fn pyerror_from_rpyexc_value_cell(
    obj: *mut pyre_object::PyObject,
) -> *mut PyErrorObject {
    if crate::runtime_ops::rpyexc_fetched_is_memory_error_singleton(obj) {
        return crate::runtime_ops::asynchronous_memory_error().raw();
    }
    unsafe { pyerror_from_exc_object(obj) }
}

/// Word-ABI trampoline for [`pyerror_from_exc_object`]. Twin of
/// [`__majit_call_target_pyerror_to_exc_object`] (emitted by
/// `#[majit_macros::getfunctionptr]` on [`pyerror_to_exc_object`];
/// `from_exc_object` has no such attribute).
///
/// `dont_look_inside` used to emit this (`rlib/jit.py dont_look_inside`
/// plus `lltype.getfunctionptr`). The conversion is looked inside
/// (`error_carrier_edges` `land_from_exc_object`); the residual ABI still
/// needs a published fnaddr (`bhimpl_inline_call_*`).
#[doc(hidden)]
pub extern "C" fn __majit_call_target_pyerror_from_exc_object(__majit_arg_0: i64) -> i64 {
    majit_ir::icf_identity!("error::__majit_call_target_pyerror_from_exc_object");
    unsafe { pyerror_from_exc_object(__majit_arg_0 as *mut pyre_object::PyObject) as i64 }
}

/// Word-ABI trampoline for [`pyerror_from_rpyexc_value_cell`].
#[doc(hidden)]
pub extern "C" fn __majit_call_target_pyerror_from_rpyexc_value_cell(__majit_arg_0: i64) -> i64 {
    majit_ir::icf_identity!("error::__majit_call_target_pyerror_from_rpyexc_value_cell");
    unsafe { pyerror_from_rpyexc_value_cell(__majit_arg_0 as *mut pyre_object::PyObject) as i64 }
}

/// [`PyError::type_error`] and [`PyError::to_exc_object`] fused into one
/// residual call, so a raise site carries neither body.
///
/// The two-call form leaves `PyError::new` in the caller's JitCode as a
/// transparent constructor with no host symbol, and every descent that
/// reaches it is refused. Fusing them removes the constructor from the
/// caller entirely: the front rule
/// (`front/result_exc.rs::fuse_kind_ctor_raise`) rewrites the
/// `PyError::type_error` call to this one and drops the successor's
/// `pyerror_to_exc_object`.
///
/// Message word of a fused `PyError::<kind>(msg)` raise
/// (`front/result_exc.rs` `fuse_kind_ctor_raise`).
///
/// The front rule fires only where the message resolves to a string literal,
/// and a literal's one-word `r` constant is `Ptr(STR)`
/// (`rstr.py StringRepr.convert_const`) -- the payload `oefmt` takes before
/// `space.newtext(msg)`, never a `W_UnicodeObject`.
fn fused_raise_message(msg: *mut pyre_object::PyObject) -> Wtf8Buf {
    unsafe {
        debug_assert!(
            !msg.is_null() && !pyre_object::is_str(msg),
            "fused raise message must be a STR payload, not a W_UnicodeObject"
        );
        pyre_object::unicodeobject::utf8_payload_wtf8(
            msg as *mut pyre_object::unicodeobject::UnicodeValueStorage,
        )
        .to_owned()
    }
}

/// `w_msg` is the message word, not a `&str`: `&str` is a two-word aggregate
/// with no one-word residual-call ABI -- the reason `stack_underflow_error`
/// stays unpublished (`jit_fnaddr.rs`).
///
/// # Safety
/// `w_msg` is a live rstr `STR` payload.
#[majit_macros::dont_look_inside]
pub unsafe fn pyerror_type_error_to_exc_object(
    w_msg: *mut pyre_object::PyObject,
) -> *mut pyre_object::PyObject {
    PyError::type_error(fused_raise_message(w_msg)).to_exc_object()
}

/// The zero-division twin of [`pyerror_type_error_to_exc_object`].
///
/// `int_floordiv` and `int_mod` both raise `PyError::zero_division` with the
/// literal `ZERO_DIVISION_MSG`.  Fusing that constructor with exception
/// materialisation keeps the non-RPython Rust `PyError` aggregate out of the
/// generated operator JitCode, so the orthodox descent carries the same
/// `W_BaseException` value that PyPy's `OperationError` path exposes.
///
/// # Safety
/// `w_msg` is a live rstr `STR` payload.
#[majit_macros::dont_look_inside]
pub unsafe fn pyerror_zero_division_to_exc_object(
    w_msg: *mut pyre_object::PyObject,
) -> *mut pyre_object::PyObject {
    PyError::zero_division(fused_raise_message(w_msg)).to_exc_object()
}

/// Literal-message `ValueError` twin of [`pyerror_zero_division_to_exc_object`].
///
/// `long_lshift` / `long_rshift` (`descr_lshift` / `descr_rshift`) raise
/// `PyError::value_error("negative shift count")` before `rbigint.lshift` /
/// `rbigint.rshift`. Fusing that constructor keeps the `PyError` aggregate,
/// whose `Wtf8Buf` is not a one-word `STR`, out of the operator JitCode.
///
/// # Safety
/// `w_msg` is a live rstr `STR` payload.
#[majit_macros::dont_look_inside]
pub unsafe fn pyerror_value_error_to_exc_object(
    w_msg: *mut pyre_object::PyObject,
) -> *mut pyre_object::PyObject {
    PyError::value_error(fused_raise_message(w_msg)).to_exc_object()
}

/// Literal-message `IndexError` twin of [`pyerror_value_error_to_exc_object`].
///
/// `getitem_str` (`descr_getitem` after `getindex_w`) raises
/// `PyError::index_error("string index out of range")` when `_getitem_result`
/// finds no code point. Fusing that constructor keeps the `PyError` aggregate,
/// whose `Wtf8Buf` is not a one-word `STR`, out of the subscript JitCode.
///
/// # Safety
/// `w_msg` is a live rstr `STR` payload.
#[majit_macros::dont_look_inside]
pub unsafe fn pyerror_index_error_to_exc_object(
    w_msg: *mut pyre_object::PyObject,
) -> *mut pyre_object::PyObject {
    PyError::index_error(fused_raise_message(w_msg)).to_exc_object()
}

/// `space.newtext(value, lgt)` around an existing rstr; the payload is shared.
fn wrap_storage_str(storage: *mut pyre_object::unicodeobject::UnicodeValueStorage) -> PyObjectRef {
    let lgt = if storage.is_null() {
        0
    } else {
        let wtf8 = unsafe { pyre_object::unicodeobject::utf8_payload_wtf8(storage) };
        pyre_object::rutf8::codepoints_in_utf8(wtf8, 0, wtf8.len())
    };
    pyre_object::unicodeobject::w_str_from_storage_and_length(storage, lgt)
}

impl PyError {
    /// Visit this handle by address so a moved [`PyErrorObject`] is relocated
    /// in place. The collector traces `w_type`, `message`, `exc_object`,
    /// `application_traceback`, `w_name_context`, `w_obj_context`, `fmt_x0`
    /// and `fmt_xstring0/1` through the registered offsets.
    /// `walk_raw_exception_roots` stays: those offsets do not cover the
    /// off-GC `malloc_typed` children of the W exception.
    pub fn walk_gc_refs(&mut self, visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
        // SAFETY: `NonNull<T>` is `repr(transparent)` over `*mut T`, so
        // `&mut self.0` is the handle word. The visitor may rewrite it in
        // place when the collector moves the object.
        unsafe {
            visitor(
                &mut *(&mut self.0 as *mut std::ptr::NonNull<pyre_object::PyObject>
                    as *mut majit_ir::GcRef),
            );
        }
        // `exc_object` is read through the handle the visitor just forwarded.
        let exc = self.exc_object;
        if !exc.is_null() && unsafe { pyre_object::is_exception(exc) } {
            unsafe { crate::eval::walk_raw_exception_roots(exc, visitor) };
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, majit_macros::FieldlessEnumArg)]
pub enum PyErrorKind {
    TypeError,
    ValueError,
    ZeroDivisionError,
    NameError,
    UnboundLocalError,
    IndexError,
    KeyError,
    AttributeError,
    RuntimeError,
    StopIteration,
    StopAsyncIteration,
    OverflowError,
    ArithmeticError,
    ImportError,
    /// Subclass of ImportError raised when a module cannot be found.
    ModuleNotFoundError,
    NotImplementedError,
    AssertionError,
    /// Raised by `_weakref` when a proxy is dereferenced after the
    /// referent has been collected.
    /// pypy/module/_weakref/interp__weakref.py
    /// `oefmt(space.w_ReferenceError, "weakly referenced object no longer exists")`.
    ReferenceError,
    /// BaseException subclass — raised inside generators by gen.close().
    /// Not a subclass of Exception, so `except Exception` does not catch it.
    GeneratorExit,
    RecursionError,
    /// Internal parity marker for pypy/interpreter/pycode.py BytecodeCorruption
    /// `BytecodeCorruption`. This should not be raised as a user-level
    /// Python exception; it signals malformed bytecode in the interpreter.
    BytecodeCorruption,
    /// Base class for all operating-system errors.
    /// pypy/module/exceptions/interp_exceptions.py W_OSError.
    OSError,
    /// Subclass of OSError raised when a file or directory is not found.
    FileNotFoundError,
    /// pypy/interpreter/baseobjspace.py DescrMismatch.
    ///
    /// ```python
    /// class DescrMismatch(Exception):
    ///     pass
    /// ```
    ///
    /// Internal control-flow exception raised by `space.descr_self_interp_w`
    /// when a descriptor's typecheck wrapper sees an instance of the wrong
    /// class. Caught by `GetSetProperty.descr_property_get/set/del` which
    /// then re-raises a user-visible TypeError via `descr_call_mismatch`.
    DescrMismatch,
    /// Raised by sys.exit(). Not a subclass of Exception.
    SystemExit,
    /// rpython/jit/metainterp/compile.py `memory_error = MemoryError()`
    /// — raised by `PropagateExceptionDescr.handle_fail` when a JIT
    /// malloc helper returns NULL (true OOM).  Not raised by user code
    /// in pyre; the runtime allocator never returns NULL except on
    /// genuine system OOM.
    MemoryError,
    /// `pypy/module/exceptions/interp_exceptions.py W_SystemError` —
    /// PyPy uses this for interpreter-internal invariant violations
    /// (e.g. `chain_exceptions` rejecting non-BaseException context
    /// at `error.py:429`).
    SystemError,
    /// Internal JIT trace-abort signal. This is not a Python exception
    /// class and must be intercepted before user-visible error handling.
    TraceAbort,
    /// `pypy/module/exceptions/interp_exceptions.py W_LookupError`
    /// — intermediate parent of IndexError / KeyError.  Distinct
    /// PyErrorKind variant so `from_exc_object(LookupError)` /
    /// `to_exc_object()` / `render_exception` round-trip preserves
    /// the exact class rather than collapsing it onto IndexError or
    /// Exception.
    LookupError,
    /// `pypy/module/exceptions/interp_exceptions.py W_UnicodeError`
    /// — intermediate parent of UnicodeDecodeError / UnicodeEncodeError,
    /// itself a subclass of ValueError.
    UnicodeError,
    UnicodeDecodeError,
    UnicodeEncodeError,
    /// `pypy/module/exceptions/interp_exceptions.py W_UnicodeTranslateError
    /// W_UnicodeTranslateError` — subclass of UnicodeError.
    /// Identity-only port: dedicated PyErrorKind / ExcKind / PyType
    /// so render_exception preserves the class.  W_UnicodeTranslateError's
    /// 5-arg `(object, start, end, reason)` `__init__` and custom
    /// `__str__` are TODO.
    UnicodeTranslateError,
    /// `pypy/module/exceptions/interp_exceptions.py W_SyntaxError` —
    /// raised by `compile`/`exec`/`eval`/`ast.parse` on malformed source.
    /// Its location and message fields live in the flattened
    /// `W_BaseException` layout and mirror `W_SyntaxError`'s `w_*` slots.
    SyntaxError,
    /// Raised when a buffer-related operation cannot proceed, e.g.
    /// `PyByteArray_Resize` resizing a `bytearray` whose storage backs a
    /// live `memoryview` ("Existing exports of data: object cannot be
    /// re-sized").  Direct subclass of Exception.
    BufferError,
    /// Direct Exception subclass raised when a stream ends before a complete
    /// value is available.
    EOFError,
}

impl PyError {
    pub fn new(kind: PyErrorKind, message: impl Into<Wtf8Buf>) -> Self {
        let text = message.into();
        PyError(unsafe {
            std::ptr::NonNull::new_unchecked(make_pyerror(
                kind,
                &text,
                std::ptr::null_mut(),
                true,
                false,
                -1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ))
        })
    }

    /// `error.py OperationError(w_type, w_value)`.
    ///
    /// `w_value` is the message object, `space.w_None`, or null. The
    /// exception instance is built later by [`Self::normalize_exception`] /
    /// [`Self::get_w_value`], which cache it in `exc_object` (`_w_value`).
    pub fn from_type_and_value(
        w_type: pyre_object::PyObjectRef,
        w_value: pyre_object::PyObjectRef,
    ) -> Self {
        let kind = pyre_object::interp_exceptions::kind_of_canonical_exc_class(w_type)
            .map(Self::kind_from_exc)
            .unwrap_or(PyErrorKind::RuntimeError);
        let w_value = if w_value.is_null() || unsafe { pyre_object::is_none(w_value) } {
            pyre_object::PY_NULL
        } else {
            w_value
        };
        // The class and the value outlive the carrier malloc only as roots:
        // a collection rewrites the slot, not this frame's copy of the
        // pointer. `w_None` is dropped above so `_w_value is None` matches
        // `OperationError.setup(w_type)` with no value.
        let _roots = pyre_object::gc_roots::push_roots();
        let type_slot = pyre_object::gc_roots::shadow_stack_len();
        if !w_type.is_null() {
            let _ = pyre_object::gc_roots::pin_root(w_type);
        }
        let value_slot = pyre_object::gc_roots::shadow_stack_len();
        if !w_value.is_null() {
            let _ = pyre_object::gc_roots::pin_root(w_value);
        }
        let w_type = if w_type.is_null() {
            w_type
        } else {
            pyre_object::gc_roots::shadow_stack_get(type_slot)
        };
        let w_value = if w_value.is_null() {
            w_value
        } else {
            pyre_object::gc_roots::shadow_stack_get(value_slot)
        };
        PyError(unsafe {
            std::ptr::NonNull::new_unchecked(make_pyerror_from_exc_object(
                kind,
                w_value,
                std::ptr::null_mut(),
                true,
                false,
                -1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                w_type,
            ))
        })
    }

    /// Bool view of the display text. A pending deferred `%T` / `%s` / `%R`
    /// formats first, so a non-empty computed message reads as true
    /// (`OpErrFmt._compute_value`). Empty rstr is false, matching
    /// `DisplayMessage::Text` with an empty buffer. A failed computation
    /// leaves its MemoryError published and reads as false.
    #[majit_macros::dont_look_inside]
    fn has_display_message(&self) -> bool {
        self.deferred_computed().has_stored_message()
    }

    /// Read the stored text after `error.py OpErrFmtNoArgs` construction or
    /// `OpErrFmt._compute_value`, without entering the formatter.
    fn has_stored_message(&self) -> bool {
        if self.message.is_null() {
            return false;
        }
        unsafe {
            !pyre_object::unicodeobject::utf8_payload_bytes(
                self.message as *const pyre_object::unicodeobject::UnicodeValueStorage,
            )
            .is_empty()
        }
    }

    /// `error.py OperationError.get_w_value`: `space.newtext(value, lgt)`.
    /// Wrap the existing message rstr; do not copy the payload.
    fn wrap_display_message_str(&self) -> PyObjectRef {
        wrap_storage_str(self.message as *mut pyre_object::unicodeobject::UnicodeValueStorage)
    }

    /// A one-operand `OpErrFmt` whose `_compute_value` has not stored its
    /// result yet. The operands outlive the computation, so `fmt_code` alone
    /// does not say it.
    fn has_deferred_fmt(&self) -> bool {
        self.fmt_code != 0 && self.message.is_null()
    }

    /// `error.py OpErrFmt._compute_value` for a single `%T`, `%N`, `%s`, or
    /// `%R`: `space.type(value).name`, `value.getname(space)`, the stored
    /// text, or `space.repr(value)`, joined between the two `xstrings`. First read fills `message`; later
    /// readers use the rstr. `x0` and `xstrings` stay on the carrier.
    ///
    /// Answers false when an allocation was refused: MemoryError is published
    /// and the carrier is unchanged, so the format is still pending. A caller
    /// that returns `Result` raises it with
    /// [`crate::runtime_ops::fetch_memory_error`]; a caller with no error
    /// channel leaves it published.
    ///
    /// The conversion and the join can collect, so a caller that reads the
    /// handle afterwards pins it across this call and reloads it
    /// (`shadowstack.py` restores roots in the caller after a collecting
    /// call).
    fn ensure_deferred_computed(&self) -> bool {
        if !self.has_deferred_fmt() {
            return true;
        }
        let mut err = PyError(self.0);
        let _roots = pyre_object::gc_roots::push_roots();
        let handle_slot = err.pin(&_roots);
        let x0_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = _roots.pin_root(err.fmt_x0 as PyObjectRef);
        // `pin_root` is a safepoint, so the handle and `x0` are read back from
        // their slots before the conversion.
        err.reload(&_roots, handle_slot);
        let x0 = _roots.get(x0_slot);
        let value = match err.fmt_code {
            b'T' => type_name_storage(x0),
            b'N' => {
                let name = type_qualified_name_storage(x0);
                // A null payload has MemoryError pending.
                if name.is_null() {
                    return false;
                }
                name
            }
            b's' => x0 as *mut pyre_object::unicodeobject::UnicodeValueStorage,
            b'R' => {
                let source_repr = deferred_repr_storage(x0);
                // A null payload has MemoryError pending
                // (`gc_alloc_failed_pending`).
                if source_repr.is_null() {
                    return false;
                }
                source_repr
            }
            _ => panic!("deferred OpErrFmt fills one %T, %N, %s or %R operand"),
        };
        err.reload(&_roots, handle_slot);
        // `''.join(lst)`. `ll_join_strs` roots its items across the
        // allocation; the handle is reloaded after it.
        let message = pyre_object::lowlevel_string::ll_join_strs(&[
            err.fmt_xstring0 as PyObjectRef,
            value as PyObjectRef,
            err.fmt_xstring1 as PyObjectRef,
        ]);
        if message.is_null() {
            return false;
        }
        err.reload(&_roots, handle_slot);
        err.set_message_ptr(message as pyre_object::gc_hook::GCREF);
        true
    }

    /// The handle after [`Self::ensure_deferred_computed`], reloaded from its
    /// pinned slot. No error channel: a refused allocation stays published
    /// and the returned handle is still pending.
    fn deferred_computed(&self) -> PyError {
        let mut this = PyError(self.0);
        let roots = pyre_object::gc_roots::push_roots();
        let slot = this.pin(&roots);
        let _ = this.ensure_deferred_computed();
        this.reload(&roots, slot);
        this
    }

    /// Owned copy of the display text. `Wtf8Buf::new` is host plumbing.
    #[majit_macros::dont_look_inside]
    fn display_message_buf(&self) -> Wtf8Buf {
        match self.display_message() {
            DisplayMessage::Text(m) => m,
            DisplayMessage::FromExcObject => Wtf8Buf::new(),
        }
    }

    /// `pypy/interpreter/pyopcode.py FOR_ITER` tests iterator exhaustion with
    /// a Python-level MRO match. A flat `PyErrorKind` tag cannot express
    /// multiple inheritance, so only exact-tagged errors use the free fast
    /// path. An internally built error has no cached exception object and can
    /// only name a builtin, making its tag authoritative without materialising
    /// an object. The slow-path class cache is populated only after registry
    /// lookup succeeds, so a call before exception-class initialisation
    /// returns false without caching absence forever. A caller that keeps the
    /// handle uses [`Self::matches_stop_iteration_keep`]: `framework.py
    /// pop_roots` reloads every live variable, and this bool-only entry does
    /// not.
    pub fn matches_stop_iteration(&self) -> bool {
        PyError(self.0).matches_stop_kind()
    }

    /// The StopAsyncIteration twin of [`matches_stop_iteration`], with the same
    /// tag fast path and object slow path.
    ///
    /// [`matches_stop_iteration`]: Self::matches_stop_iteration
    pub fn matches_stop_async_iteration(&self) -> bool {
        PyError(self.0).matches_stop_async_kind()
    }

    /// Tag fast path, then a pinned slow path. The class match can collect,
    /// so the handle is on the shadow stack for that call and is not live
    /// again afterwards.
    fn matches_stop_kind(self) -> bool {
        if self.kind == PyErrorKind::StopIteration {
            return true;
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let handle = pyre_object::gc_roots::pin_root(self.0.as_ptr());
        let exc = unsafe { (*(handle as *mut PyErrorObject)).exc_object };
        if exc.is_null() || unsafe { !pyre_object::is_exception(exc) } {
            return false;
        }
        exception_object_matches_stop_iteration(exc)
    }

    fn matches_stop_async_kind(self) -> bool {
        if self.kind == PyErrorKind::StopAsyncIteration {
            return true;
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let handle = pyre_object::gc_roots::pin_root(self.0.as_ptr());
        let exc = unsafe { (*(handle as *mut PyErrorObject)).exc_object };
        if exc.is_null() || unsafe { !pyre_object::is_exception(exc) } {
            return false;
        }
        exception_object_matches_stop_async_iteration(exc)
    }

    /// Same answer as [`matches_stop_iteration`], plus the handle reloaded
    /// from the shadow stack so the caller can keep using it.
    pub fn matches_stop_iteration_keep(self) -> (bool, Self) {
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = pyre_object::gc_roots::shadow_stack_len();
        let handle = pyre_object::gc_roots::pin_root(self.0.as_ptr());
        let tagged =
            unsafe { (*(handle as *mut PyErrorObject)).kind } == PyErrorKind::StopIteration;
        let exc = unsafe { (*(handle as *mut PyErrorObject)).exc_object };
        let stop = if tagged {
            true
        } else if exc.is_null() || unsafe { !pyre_object::is_exception(exc) } {
            false
        } else {
            exception_object_matches_stop_iteration(exc)
        };
        (
            stop,
            PyError(unsafe {
                std::ptr::NonNull::new_unchecked(pyre_object::gc_roots::shadow_stack_get(slot))
            }),
        )
    }

    /// Same answer as [`matches_stop_async_iteration`], plus the handle
    /// reloaded from the shadow stack.
    ///
    /// [`matches_stop_async_iteration`]: Self::matches_stop_async_iteration
    pub fn matches_stop_async_iteration_keep(self) -> (bool, Self) {
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = pyre_object::gc_roots::shadow_stack_len();
        let handle = pyre_object::gc_roots::pin_root(self.0.as_ptr());
        let tagged =
            unsafe { (*(handle as *mut PyErrorObject)).kind } == PyErrorKind::StopAsyncIteration;
        let exc = unsafe { (*(handle as *mut PyErrorObject)).exc_object };
        let stop = if tagged {
            true
        } else if exc.is_null() || unsafe { !pyre_object::is_exception(exc) } {
            false
        } else {
            exception_object_matches_stop_async_iteration(exc)
        };
        (
            stop,
            PyError(unsafe {
                std::ptr::NonNull::new_unchecked(pyre_object::gc_roots::shadow_stack_get(slot))
            }),
        )
    }

    pub fn type_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::TypeError, msg)
    }

    pub fn attribute_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::AttributeError, msg)
    }

    /// `set_attribute_error_context` parity — an AttributeError raised by
    /// a failed attribute lookup, carrying the failed attribute `name`
    /// and the `obj` it was looked up on so `e.name` / `e.obj` read back
    /// once the instance is materialised (Python 3.10+).
    pub fn attribute_error_with_context(
        msg: impl Into<Wtf8Buf>,
        w_obj: PyObjectRef,
        name: &str,
    ) -> Self {
        let mut err = Self::new(PyErrorKind::AttributeError, msg);
        // `w_obj` lives only in this Rust argument. `w_str_new_managed`
        // collects under stress, and the precise walker does not see the
        // local, so pin it and store the slot's word — a young receiver
        // that moved would otherwise be written into `w_obj_context` as
        // the vacated address.
        let _roots = pyre_object::gc_roots::push_roots();
        let obj_slot = pyre_object::gc_roots::shadow_stack_len();
        if !w_obj.is_null() {
            let _ = pyre_object::gc_roots::pin_root(w_obj);
        }
        let err_slot = err.pin(&_roots);
        let w_name = pyre_object::w_str_new_managed(name);
        err.reload(&_roots, err_slot);
        err.set_w_name_context(w_name);
        err.set_w_obj_context(if w_obj.is_null() {
            w_obj
        } else {
            pyre_object::gc_roots::shadow_stack_get(obj_slot)
        });
        err
    }

    /// PyPy `error.py enrich_attribute_error` / CPython 3.14
    /// `_PyObject_SetAttributeErrorContext`: an `AttributeError` escaping a
    /// public attribute lookup gets the receiver and requested name when (and
    /// only when) neither slot was already supplied by an inner lookup or by
    /// the exception constructor.  In particular, an explicit `name=None` or
    /// `obj=None` is a populated slot in CPython and must not be overwritten.
    pub fn enrich_attribute_error(&mut self, w_obj: PyObjectRef, w_name: PyObjectRef) {
        if self.kind != PyErrorKind::AttributeError || w_obj.is_null() || w_name.is_null() {
            return;
        }
        if !self.has_exception_instance() {
            if self.w_name_context.is_null() && self.w_obj_context.is_null() {
                self.set_w_name_context(w_name);
                self.set_w_obj_context(w_obj);
            }
            return;
        }
        unsafe {
            let current_name =
                pyre_object::interp_exceptions::w_exception_get_name(self.exc_object);
            let current_obj =
                pyre_object::interp_exceptions::w_exception_get_attr_obj(self.exc_object);
            if current_name.is_null() && current_obj.is_null() {
                pyre_object::interp_exceptions::w_exception_set_name(self.exc_object, w_name);
                pyre_object::interp_exceptions::w_exception_set_attr_obj(self.exc_object, w_obj);
            }
        }
    }

    /// String-taking companion for pyre's optimized `getattr_str` path. PyPy
    /// already carries a wrapped `w_name`; pyre delays that allocation until
    /// an un-enriched AttributeError actually escapes. Root the receiver and
    /// error payload while constructing it because the precise collector does
    /// not scan this Rust `PyError` local.
    pub fn enrich_attribute_error_str(&mut self, w_obj: PyObjectRef, name: &str) {
        if self.kind != PyErrorKind::AttributeError || w_obj.is_null() {
            return;
        }
        let missing = if !self.has_exception_instance() {
            self.w_name_context.is_null() && self.w_obj_context.is_null()
        } else {
            unsafe {
                pyre_object::interp_exceptions::w_exception_get_name(self.exc_object).is_null()
                    && pyre_object::interp_exceptions::w_exception_get_attr_obj(self.exc_object)
                        .is_null()
            }
        };
        if !missing {
            return;
        }

        let _roots = pyre_object::gc_roots::push_roots();
        let handle_slot = self.pin(&_roots);
        let exc_slot = if !self.has_exception_instance() {
            None
        } else {
            let slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(self.exc_object);
            Some(slot)
        };
        let obj_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_obj);
        let w_name = attribute_error_name_new(name);
        self.reload(&_roots, handle_slot);
        if let Some(slot) = exc_slot {
            self.set_exc_object(pyre_object::gc_roots::shadow_stack_get(slot));
        }
        let w_obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        self.enrich_attribute_error(w_obj, w_name);
    }

    pub fn value_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::ValueError, msg)
    }

    /// Retag the materialised exception to a subclass that shares its
    /// layout, the way `os_error_family_new` picks the errno subclass:
    /// the `ExcKind` (and so the storage) stays put and only `w_class`
    /// moves.  Used for `IndentationError` / `TabError`, which are
    /// `SyntaxError` subclasses with no storage of their own.
    pub fn retag_exception_class(&mut self, class_name: &str) {
        let Some(w_target) = crate::builtins::lookup_exc_class(class_name) else {
            return;
        };
        // `set_w_type` write-barriers the handle (`llop.gc_writebarrier`).
        // Pin the handle and the class across it the way
        // `enrich_attribute_error_str` pins across `w_str_new_managed`.
        let _roots = pyre_object::gc_roots::push_roots();
        let handle_slot = self.pin(&_roots);
        let target_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = _roots.pin_root(w_target);
        self.set_w_type(_roots.get(target_slot));
        self.reload(&_roots, handle_slot);
        if !self.has_exception_instance() {
            return;
        }
        // Fresh instance: no recorded `w_class?` read can name it yet.
        let w_target = _roots.get(target_slot);
        unsafe {
            (*(self.exc_object as *mut pyre_object::PyObject)).w_class = w_target;
        }
    }

    pub fn syntax_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::SyntaxError, msg)
    }

    /// Build a compile-time SyntaxError carrying the parser location so
    /// `e.msg` / `e.filename` / `e.lineno` / `e.offset` / `e.text` /
    /// `e.end_lineno` / `e.end_offset` read back once the instance is
    /// materialised.  `args` becomes `(msg, (filename, lineno, offset,
    /// text, end_lineno, end_offset))`, the shape
    /// `interp_exceptions.py W_SyntaxError.descr_init` stores and
    /// the dedicated `W_SyntaxError` slots and `args_w` both receive. `text` is the
    /// offending source line (`None` → `text` reads back as `None`).
    #[allow(clippy::too_many_arguments)]
    pub fn syntax_error_located(
        msg: impl Into<Wtf8Buf>,
        filename: &rustpython_wtf8::Wtf8,
        lineno: i64,
        offset: i64,
        end_lineno: i64,
        end_offset: i64,
        text: Option<&str>,
    ) -> Self {
        let message = msg.into();
        // Root the fresh exception across the args/details allocations: `exc`
        // lives only in this Rust local while `w_str_new` / `w_int_new` /
        // `w_tuple_new` / `w_list_new` run, so a collection there could sweep
        // the unrooted exception before `w_exception_set_args` writes it.
        let _roots = pyre_object::gc_roots::push_roots();
        let exc = w_exception_new_wtf8(ExcKind::SyntaxError, &message);
        let exc_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(exc);
        // Build the `(filename, lineno, offset, text, end_lineno, end_offset)`
        // details tuple element by element. Each is pinned as it is created and
        // reloaded before the tuple is assembled: an int / str allocation for a
        // later element can trigger a minor collection that relocates an earlier
        // young element (the filename or text string, or an uncached line/col
        // int), leaving its raw local pointing at the old address.
        let filename_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(pyre_object::w_str_from_wtf8_managed(
            filename.to_wtf8_buf(),
        ));
        let lineno_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(pyre_object::w_int_new(lineno));
        let offset_slot = pyre_object::gc_roots::shadow_stack_len();
        // CPython 3.14 keeps the start offset numeric even for the tokenizer's
        // two sentinel values: 0 for an encoding-cookie range beginning
        // before the first character, and -1 for a location-less codec
        // failure.  Only absent *end* positions use `None` below.
        let _ = pyre_object::gc_roots::pin_root(pyre_object::w_int_new(offset));
        let text_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(match text {
            Some(t) => pyre_object::w_str_new_managed(t),
            None => pyre_object::w_none(),
        });
        let end_lineno_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(wrap_pos(end_lineno));
        let end_offset_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(wrap_pos(end_offset));
        let rooted_exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_syntax_filename(
                rooted_exc,
                pyre_object::gc_roots::shadow_stack_get(filename_slot),
            );
            pyre_object::interp_exceptions::w_exception_set_syntax_lineno(
                rooted_exc,
                pyre_object::gc_roots::shadow_stack_get(lineno_slot),
            );
            pyre_object::interp_exceptions::w_exception_set_syntax_offset(
                rooted_exc,
                pyre_object::gc_roots::shadow_stack_get(offset_slot),
            );
            pyre_object::interp_exceptions::w_exception_set_syntax_text(
                rooted_exc,
                pyre_object::gc_roots::shadow_stack_get(text_slot),
            );
            pyre_object::interp_exceptions::w_exception_set_syntax_end_lineno(
                rooted_exc,
                pyre_object::gc_roots::shadow_stack_get(end_lineno_slot),
            );
            pyre_object::interp_exceptions::w_exception_set_syntax_end_offset(
                rooted_exc,
                pyre_object::gc_roots::shadow_stack_get(end_offset_slot),
            );
        }
        let details = pyre_object::w_tuple_new(vec![
            pyre_object::gc_roots::shadow_stack_get(filename_slot),
            pyre_object::gc_roots::shadow_stack_get(lineno_slot),
            pyre_object::gc_roots::shadow_stack_get(offset_slot),
            pyre_object::gc_roots::shadow_stack_get(text_slot),
            pyre_object::gc_roots::shadow_stack_get(end_lineno_slot),
            pyre_object::gc_roots::shadow_stack_get(end_offset_slot),
        ]);
        // Root the details tuple across the message allocation below before it
        // becomes `args[1]`.
        let details_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(details);
        let w_msg = pyre_object::w_str_from_wtf8_managed(message.clone());
        let msg_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_msg);
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_syntax_msg(
                pyre_object::gc_roots::shadow_stack_get(exc_slot),
                pyre_object::gc_roots::shadow_stack_get(msg_slot),
            );
        }
        let args_list = pyre_object::interp_exceptions::w_exception_args_new(vec![
            pyre_object::gc_roots::shadow_stack_get(msg_slot),
            pyre_object::gc_roots::shadow_stack_get(details_slot),
        ]);
        let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
        unsafe { pyre_object::interp_exceptions::w_exception_set_args(exc, args_list) };
        // Leave the display message empty so `message_text` derives it from
        // `exc_object` via the SyntaxError `descr_str`, which appends the
        // `(filename, line N)` suffix.
        PyError(unsafe {
            std::ptr::NonNull::new_unchecked(make_pyerror_from_exc_object(
                PyErrorKind::SyntaxError,
                exc,
                std::ptr::null_mut(),
                true,
                false,
                -1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ))
        })
    }

    /// Replace the filename in a located `SyntaxError` with an already-built
    /// Python string.
    ///
    /// RustPython's compiler currently accepts `&str` paths, while PyPy's
    /// `space.fsdecode_w()` can preserve surrogateescaped filesystem bytes.
    /// Callers may therefore compile with a lossy Rust path but restore the
    /// authoritative Python filename object in the exception details tuple.
    /// Rebuild the immutable tuple through shadow-stack slots so every child
    /// remains valid if either allocation triggers a moving collection.
    pub fn replace_syntax_error_filename(&mut self, w_filename: PyObjectRef) {
        if self.kind != PyErrorKind::SyntaxError
            || self.exc_object.is_null()
            || w_filename.is_null()
        {
            return;
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let self_slot = self.pin(&_roots);
        let base = pyre_object::gc_roots::pin_roots(&[self.exc_object, w_filename]);
        let storage = unsafe {
            pyre_object::interp_exceptions::w_exception_get_args_storage(
                pyre_object::gc_roots::shadow_stack_get(base),
            )
        };
        if storage.is_null() || unsafe { pyre_object::interp_exceptions::rlist_len(storage) } < 2 {
            return;
        }
        let w_msg = unsafe { pyre_object::interp_exceptions::rlist_getitem(storage, 0) };
        if w_msg.is_null() {
            return;
        }
        let details = unsafe { pyre_object::interp_exceptions::rlist_getitem(storage, 1) };
        if details.is_null() {
            return;
        }
        if unsafe { !pyre_object::is_tuple(details) || pyre_object::w_tuple_len(details) < 6 } {
            return;
        }
        let _ = pyre_object::gc_roots::pin_root(w_msg);
        for index in 1..6 {
            let Some(item) = (unsafe { pyre_object::w_tuple_getitem(details, index) }) else {
                return;
            };
            let _ = pyre_object::gc_roots::pin_root(item);
        }
        let rebuilt_details = pyre_object::w_tuple_new(vec![
            pyre_object::gc_roots::shadow_stack_get(base + 1),
            pyre_object::gc_roots::shadow_stack_get(base + 3),
            pyre_object::gc_roots::shadow_stack_get(base + 4),
            pyre_object::gc_roots::shadow_stack_get(base + 5),
            pyre_object::gc_roots::shadow_stack_get(base + 6),
            pyre_object::gc_roots::shadow_stack_get(base + 7),
        ]);
        let _ = pyre_object::gc_roots::pin_root(rebuilt_details);
        let rebuilt_args = pyre_object::interp_exceptions::w_exception_args_new(vec![
            pyre_object::gc_roots::shadow_stack_get(base + 2),
            pyre_object::gc_roots::shadow_stack_get(base + 8),
        ]);
        self.reload(&_roots, self_slot);
        self.set_exc_object(pyre_object::gc_roots::shadow_stack_get(base));
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_args(self.exc_object, rebuilt_args);
            pyre_object::interp_exceptions::w_exception_set_syntax_filename(
                self.exc_object,
                pyre_object::gc_roots::shadow_stack_get(base + 1),
            );
        };
    }

    pub fn zero_division(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::ZeroDivisionError, msg)
    }

    pub fn overflow_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::OverflowError, msg)
    }

    pub fn runtime_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::RuntimeError, msg)
    }

    pub fn not_implemented(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::NotImplementedError, msg)
    }

    pub fn system_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::SystemError, msg)
    }

    /// [`Self::oefmt_name_error`] for a name the caller holds as text, which
    /// is how the eval loop reports an undefined one
    /// (`_PyEval_FormatExcCheckArg` parity).
    pub fn oefmt_name_error_text(msg: impl Into<Wtf8Buf>, name: &str) -> Self {
        Self::oefmt_name_error(msg, pyre_object::w_str_new_managed(name))
    }

    /// `error.py oefmt_name_error` — a NameError carrying the undefined name so
    /// `e.name` reads back once the instance is materialised (Python 3.10+);
    /// `pyopcode.py _load_global_failed` passes `w_varname` the same way.
    pub fn oefmt_name_error(msg: impl Into<Wtf8Buf>, w_name: pyre_object::PyObjectRef) -> Self {
        let mut err = Self::new(PyErrorKind::NameError, msg);
        err.set_w_name_context(w_name);
        err
    }

    /// UnboundLocalError(NameError) for an unbound local.  The undefined name
    /// rides only in the message: `format_exc_check_arg` stamps the `name`
    /// slot when the raised class is exactly `NameError`, so an
    /// `UnboundLocalError` reaches Python with `name` still `None`.
    pub fn unbound_local_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::UnboundLocalError, msg)
    }

    /// A ModuleNotFoundError carrying the unresolved module `name` so
    /// `e.name` reads back once the instance is materialised — the import
    /// machinery raises `ModuleNotFoundError(msg, name=fullname)`.  The
    /// `name` rides the shared `w_n` slot (ImportError / NameError /
    /// AttributeError), stamped by `to_exc_object`.
    pub fn module_not_found_with_name(msg: impl Into<Wtf8Buf>, name: &str) -> Self {
        Self::module_not_found_with_name_obj(msg, pyre_object::w_str_new_managed(name))
    }

    /// `module_not_found_with_name` for a name with no `&str` spelling, so the
    /// caller supplies the name object itself.
    pub fn module_not_found_with_name_obj(
        msg: impl Into<Wtf8Buf>,
        w_name: pyre_object::PyObjectRef,
    ) -> Self {
        let mut err = Self::new(PyErrorKind::ModuleNotFoundError, msg);
        err.set_w_name_context(w_name);
        err
    }

    pub fn internal_trace_abort(reason: impl Into<Wtf8Buf>) -> Self {
        let mut err = Self::new(PyErrorKind::TraceAbort, reason);
        err.set_attach_tb(false);
        err
    }

    pub fn key_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::KeyError, msg)
    }

    /// `baseobjspace.py raise_key_error(w_key)` — `KeyError(w_key)`, so
    /// `e.args[0]` is the key object. `key_error_str` does
    /// `space.repr(args_w[0])` when the exception is displayed, not when it
    /// is raised. An eager repr here walks `module_repr_string` → `is_true`
    /// → `space.index` → `warn_deprecation` → `_warnings.do_warn` →
    /// `setup_context`, and `setup_context` calls `jit_force_virtualizable`
    /// (`rvirtualizable.py hook_access_field` on `last_instr`).
    /// `W_LibObject._get_attr_elidable` is only `dict_w[attr]`
    /// (`ll_dict_getitem` raises a bare `KeyError`), so this helper must not
    /// force a virtualizable.
    pub fn key_error_with_key(key: PyObjectRef) -> Self {
        if key.is_null() {
            return Self::new(PyErrorKind::KeyError, "<null>");
        }
        // Same lazy shell as `unicode_encode_error`: pin the key across the
        // exception and args allocations, then `from_exc_object` so
        // `message_text` runs `key_error_str` at display time.
        let mut fields = pyre_object::gc_roots::RootedItems::new();
        fields.push(key);
        fields.push(pyre_object::interp_exceptions::w_exception_new_empty(
            pyre_object::interp_exceptions::ExcKind::KeyError,
        ));
        let args_list = pyre_object::interp_exceptions::w_exception_args_new(vec![fields.get(0)]);
        fields.push(args_list);
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_args(fields.get(1), fields.get(2));
            Self::from_exc_object(fields.get(1))
        }
    }

    pub fn index_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::IndexError, msg)
    }

    pub fn lookup_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::LookupError, msg)
    }

    pub fn os_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::OSError, msg)
    }

    /// Rust's OS-error `Display` is `"{strerror} (os error {errno})"`;
    /// recover the bare strerror the way `rposix.strerror` reports it.
    pub fn clean_strerror(errno: i32) -> String {
        // `from_raw_os_error` reads its argument as a Win32 code on Windows,
        // where these errnos are the POSIX ones `io_error_posix_errno`
        // translated to, so it would describe an unrelated system error (17 is
        // EEXIST but also ERROR_NOT_SAME_DEVICE).  The C runtime keeps the
        // errno-keyed table `strerror` reports from.
        #[cfg(all(windows, feature = "host_env"))]
        if let Some(msg) = rustpython_host_env::errno::strerror_string(errno) {
            return msg;
        }
        #[cfg(all(windows, not(feature = "host_env")))]
        {
            let msg = unsafe { libc::strerror(errno) };
            if !msg.is_null() {
                return unsafe { std::ffi::CStr::from_ptr(msg) }
                    .to_string_lossy()
                    .into_owned();
            }
        }
        // wasm32 has no error table behind `from_raw_os_error`, which answers
        // every code with the same placeholder.
        #[cfg(target_arch = "wasm32")]
        return match crate::builtins::wasm_errno::strerror(errno) {
            Some(msg) => msg.to_string(),
            None => format!("Unknown error: {errno}"),
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let full = std::io::Error::from_raw_os_error(errno).to_string();
            match full.rfind(" (os error ") {
                Some(idx) => full[..idx].to_string(),
                None => full,
            }
        }
    }

    /// The `errno` and `strerror` a failed `std::io` call reports as, the pair
    /// `pymain_run_file_obj` names an unopenable script with.  The error's own
    /// `Display` gives the Win32 failure in the language the OS is localised
    /// to; `strerror` answers from the C runtime's table instead, so the text
    /// is the same on every host.
    pub fn io_errno_strerror(e: &std::io::Error) -> (i32, String) {
        let errno = crate::builtins::io_error_posix_errno(e, 0);
        (errno, Self::clean_strerror(errno))
    }

    /// `error.py:_wrap_oserror2` — build the OSError a failed syscall raises:
    /// `args = (errno, strerror)`, the errno-specific subclass (`ERRNO_MAP`),
    /// the clean strerror, and the `.errno` / `.strerror` / `.filename` slots.
    /// `w_filename` is the affected path, or `PY_NULL` for none.
    pub fn os_error_syscall(errno: i32, w_filename: PyObjectRef) -> Self {
        Self::os_error_syscall2(errno, w_filename, pyre_object::PY_NULL)
    }

    /// `os_error_syscall` for the two-path syscalls (`rename`, `replace`,
    /// `link`, `symlink`): `w_filename2` becomes the `.filename2` slot, which
    /// `str(e)` renders as the `" -> 'dest'"` suffix.
    pub fn os_error_syscall2(
        errno: i32,
        w_filename: PyObjectRef,
        w_filename2: PyObjectRef,
    ) -> Self {
        Self::os_error_from_parts(
            None,
            errno,
            None,
            Self::clean_strerror(errno),
            w_filename,
            w_filename2,
        )
    }

    /// `os_error_syscall2` for a failure reported by a Win32 API: the code is a
    /// Win32 error, not an errno.  It is kept in `.winerror`, `.strerror` is the
    /// system's own message for it, and `.errno` — with the subclass picked from
    /// it — comes from the errmap, so `str(e)` reads `[WinError 183] ...: 'path'`
    /// (`PyErr_SetExcFromWindowsErrWithFilenameObjects`).
    #[cfg(windows)]
    pub fn os_error_win32_syscall2(
        winerror: i32,
        w_filename: PyObjectRef,
        w_filename2: PyObjectRef,
    ) -> Self {
        Self::os_error_win32_from_parts(None, winerror, w_filename, w_filename2)
    }

    /// `PyErr_SetExcFromWindowsErr(exc, winerror)` for an `exc` the caller
    /// names, which keeps that class instead of the one the errno would pick.
    #[cfg(windows)]
    pub fn os_error_win32_with_class(class_name: &'static str, winerror: i32) -> Self {
        Self::os_error_win32_from_parts(
            Some(class_name),
            winerror,
            pyre_object::PY_NULL,
            pyre_object::PY_NULL,
        )
    }

    #[cfg(windows)]
    fn os_error_win32_from_parts(
        class_name: Option<&'static str>,
        winerror: i32,
        w_filename: PyObjectRef,
        w_filename2: PyObjectRef,
    ) -> Self {
        let errno = crate::builtins::winerror_to_errno(winerror as i64) as i32;
        let strerror = Self::win32_strerror(winerror);
        Self::os_error_from_parts(
            class_name,
            errno,
            Some(winerror),
            strerror,
            w_filename,
            w_filename2,
        )
    }

    /// The message a Win32 error code names, with the trailing newline and
    /// full stop `FormatMessageW` appends removed.  Reporting the bare code is
    /// the answer for a code the system cannot describe.
    ///
    /// [3.14-spec] `rwin32.FormatErrorW` and `_wrap_oserror2_impl` spell that
    /// fallback `'Windows Error %d'`; `errors.c
    /// PyErr_SetExcFromWindowsErrWithFilenameObjects` at v3.14.6 spells it
    /// `"Windows Error 0x%x"`, and also tests the length before trimming, so a
    /// message of only blanks and dots stays empty there.  Windows only;
    /// evidence is the C source at the tag.
    #[cfg(windows)]
    pub fn win32_strerror(winerror: i32) -> String {
        #[cfg(feature = "host_env")]
        if let Some(message) =
            rustpython_host_env::windows::format_error_message(Some(winerror as u32))
        {
            return message
                .trim_end_matches(|c: char| c <= ' ' || c == '.')
                .to_string();
        }
        format!("Windows Error 0x{winerror:x}")
    }

    /// The body both syscall constructors share.  `winerror` is `None` off
    /// Windows, where no code but the errno exists.  `class_name` is an
    /// OSError subclass the caller raises explicitly; `None` picks the class
    /// from the errno, as constructing plain `OSError` does.
    fn os_error_from_parts(
        class_name: Option<&'static str>,
        errno: i32,
        winerror: Option<i32>,
        strerror: String,
        w_filename: PyObjectRef,
        w_filename2: PyObjectRef,
    ) -> Self {
        let subclass =
            class_name.or_else(|| crate::builtins::os_error_errno_subclass(errno as i64));
        // The dedicated FileNotFoundError kind carries its own str/repr; the
        // other errno subclasses share OSError's and differ only by class.
        let (kind, exc_kind) = if matches!(subclass, Some("FileNotFoundError")) {
            (PyErrorKind::FileNotFoundError, ExcKind::FileNotFoundError)
        } else {
            (PyErrorKind::OSError, ExcKind::OSError)
        };
        let message = match winerror {
            Some(code) => format!("[WinError {code}] {strerror}"),
            None => format!("[Errno {errno}] {strerror}"),
        };
        // Root the caller's filename and the fresh exception across the
        // exception and args allocations below: they live only in Rust locals,
        // which the precise collector does not scan, so a collection inside
        // `w_exception_new` / `w_list_new` could sweep them before the setters
        // stamp them onto `exc`.
        let _roots = pyre_object::gc_roots::push_roots();
        let pin = |obj: PyObjectRef| -> Option<usize> {
            if obj.is_null() {
                return None;
            }
            let slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(obj);
            Some(slot)
        };
        let filename_slot = pin(w_filename);
        let filename2_slot = pin(w_filename2);
        // The exception is read back out of its slot at every use below rather
        // than out of a Rust local: each setter is preceded by an allocation,
        // and the pin keeps the object alive without keeping it in place.
        let exc_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_exception_new(exc_kind, &message));
        let exc = || pyre_object::gc_roots::shadow_stack_get(exc_slot);
        // Retag to the errno subclass through `w_class`, like
        // `os_error_family_new`: the subclasses share OSError's layout, so
        // the ExcKind stays OSError and only the class differs.
        if let Some(w_target) = subclass.and_then(crate::builtins::lookup_exc_class) {
            // Fresh instance: no recorded `w_class?` read can name it yet.
            unsafe {
                (*(exc() as *mut pyre_object::PyObject)).w_class = w_target;
            }
        }
        // `PyErr_SetExcFromWindowsErrWithFilenameObjects` builds the exception
        // from `(errno, strerror, filename, winerror, filename2)`, and
        // `oserror_init` trims that back to the leading pair only once there is
        // a filename to carry the rest.  A Win32 failure naming no file keeps
        // all five, which is what lets `.winerror` survive the round trip
        // through `args` that a pickle or a re-raise makes.
        //
        // Each element is pinned as it is built and read back only once the
        // last one exists: they are young objects held in a Rust local, so
        // allocating the next one can relocate the ones already in hand.
        let mut arg_slots = Vec::with_capacity(5);
        {
            let mut push = |obj: PyObjectRef| {
                let slot = pyre_object::gc_roots::shadow_stack_len();
                let _ = pyre_object::gc_roots::pin_root(obj);
                arg_slots.push(slot);
            };
            push(pyre_object::w_int_new(errno as i64));
            push(pyre_object::w_str_new_managed(&strerror));
            if let Some(code) = winerror.filter(|_| filename_slot.is_none()) {
                push(pyre_object::w_none());
                push(pyre_object::w_int_new(code as i64));
                push(pyre_object::w_none());
            }
        }
        let args_list = pyre_object::interp_exceptions::w_exception_args_new(
            arg_slots
                .iter()
                .map(|&slot| pyre_object::gc_roots::shadow_stack_get(slot))
                .collect(),
        );
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_args(exc(), args_list);
            // Each value is built before the setter runs, so the exception the
            // setter is handed is the one that exists after that allocation
            // rather than the one that existed before it.
            let w_errno = pyre_object::w_int_new(errno as i64);
            pyre_object::interp_exceptions::w_exception_set_errno(exc(), w_errno);
            let w_strerror = pyre_object::w_str_new_managed(&strerror);
            pyre_object::interp_exceptions::w_exception_set_strerror(exc(), w_strerror);
            #[cfg(windows)]
            if let Some(code) = winerror {
                let w_winerror = pyre_object::w_int_new(code as i64);
                pyre_object::interp_exceptions::w_exception_set_winerror(exc(), w_winerror);
            }
            // Reload the paths after the args allocations: the pins keep them
            // alive, but a minor collection may have relocated the young
            // strings, leaving the raw locals pointing at the old addresses.
            if let Some(slot) = filename_slot {
                let w_filename = pyre_object::gc_roots::shadow_stack_get(slot);
                pyre_object::interp_exceptions::w_exception_set_filename(exc(), w_filename);
            }
            if let Some(slot) = filename2_slot {
                let w_filename2 = pyre_object::gc_roots::shadow_stack_get(slot);
                pyre_object::interp_exceptions::w_exception_set_filename2(exc(), w_filename2);
            }
        }
        // Leave the display message empty so `message_text` derives it from
        // `exc_object` via `W_OSError.descr_str`, which appends the
        // `: 'filename'` suffix; the bare "[Errno N] strerror" would bypass
        // it and the uncaught-traceback header would drop the filename.
        PyError(unsafe {
            std::ptr::NonNull::new_unchecked(make_pyerror_from_exc_object(
                kind,
                exc(),
                std::ptr::null_mut(),
                true,
                false,
                -1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ))
        })
    }

    /// Raise the structured OSError for `errno` (no filename). The caller's
    /// platform message is superseded by the errno-derived strerror.
    pub fn os_error_with_errno(errno: i32, _msg: impl Into<Wtf8Buf>) -> Self {
        Self::os_error_syscall(errno, pyre_object::PY_NULL)
    }

    /// `PyErr_SetFromErrno(exc)` for an exception class outside the OSError
    /// family: `args` becomes the same `(errno, strerror)` pair, but with no
    /// `__str__` override to fold it into `"[Errno N] strerror"` the message
    /// is the args tuple's own repr — `OverflowError: (34, 'Result too
    /// large')`.  A libm `ERANGE` out of `float.__pow__` is reported this way;
    /// `floatobject.py:941` instead raises a plain `"float power"` message,
    /// which 3.14 does not produce.
    pub fn errno_pair(kind: PyErrorKind, exc_kind: ExcKind, errno: i32) -> Self {
        let strerror = Self::clean_strerror(errno);
        // Root the fresh exception across the args allocations: `exc` lives
        // only in this Rust local while `w_int_new` / `w_str_new` /
        // `w_list_new` run, so a collection there could sweep the unrooted
        // exception before `w_exception_set_args` writes through it.
        let _roots = pyre_object::gc_roots::push_roots();
        let exc_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_exception_new(exc_kind, &strerror));
        // Everything below is read back out of its slot: `w_list_new_object`
        // takes elements its caller has already pinned, and each pin keeps its
        // object alive without keeping it in place.
        let exc = || pyre_object::gc_roots::shadow_stack_get(exc_slot);
        let errno_slot = exc_slot + 1;
        let _ = pyre_object::gc_roots::pin_root(pyre_object::w_int_new(errno as i64));
        let strerror_slot = errno_slot + 1;
        let _ = pyre_object::gc_roots::pin_root(pyre_object::w_str_new_managed(&strerror));
        let args_list = pyre_object::interp_exceptions::w_exception_args_new(vec![
            pyre_object::gc_roots::shadow_stack_get(errno_slot),
            pyre_object::gc_roots::shadow_stack_get(strerror_slot),
        ]);
        unsafe { pyre_object::interp_exceptions::w_exception_set_args(exc(), args_list) };
        // Leave the display message empty so `message_text` derives it
        // from `exc_object`, whose `descr_str` renders the two-element
        // `args` as a tuple repr rather than as a bare string.
        PyError(unsafe {
            std::ptr::NonNull::new_unchecked(make_pyerror_from_exc_object(
                kind,
                exc(),
                std::ptr::null_mut(),
                true,
                false,
                -1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ))
        })
    }

    /// Raise an OSError carrying the C-level `(errno, strerror)` pair,
    /// matching `OSError.__init__`'s 2-argument form: `args` becomes
    /// `(errno, strerror)`, `str(e)` is `"[Errno N] strerror"`, and
    /// `e.errno` / `e.strerror` read back the two values.  Like
    /// `OSError(errno, strerror)`, every errno in CPython's/PyPy's errno map
    /// selects its concrete subclass (EAGAIN → BlockingIOError, etc.).
    pub fn os_error_errno_strerror(errno: i32, strerror: impl Into<Wtf8Buf>) -> Self {
        let strerror = strerror.into();
        let subclass = crate::builtins::os_error_errno_subclass(errno as i64);
        let kind = if matches!(subclass, Some("FileNotFoundError")) {
            PyErrorKind::FileNotFoundError
        } else {
            PyErrorKind::OSError
        };
        let exc_kind = if matches!(subclass, Some("FileNotFoundError")) {
            ExcKind::FileNotFoundError
        } else {
            ExcKind::OSError
        };
        // `strerror` reaches Python as `e.strerror` and as `args[1]`, so it is
        // WTF-8 and the assembled `[Errno N] ...` line has to be too.
        let mut message = Wtf8Buf::from_string(format!("[Errno {errno}] "));
        message.push_wtf8(&strerror);
        // Root the fresh exception across the args allocation below: `exc`
        // lives only in this Rust local while `w_int_new` / `w_str_new` /
        // `w_list_new` run, so a collection there could sweep the unrooted
        // exception before `w_exception_set_args` writes through it.
        let _roots = pyre_object::gc_roots::push_roots();
        let exc_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_exception_new_wtf8(exc_kind, &message));
        // Everything below is read back out of its slot: `w_list_new_object`
        // takes elements its caller has already pinned, and each pin keeps its
        // object alive without keeping it in place.
        let exc = || pyre_object::gc_roots::shadow_stack_get(exc_slot);
        if let Some(w_target) = subclass.and_then(crate::builtins::lookup_exc_class) {
            // Fresh instance: no recorded `w_class?` read can name it yet.
            unsafe {
                (*(exc() as *mut pyre_object::PyObject)).w_class = w_target;
            }
        }
        let errno_slot = exc_slot + 1;
        let _ = pyre_object::gc_roots::pin_root(pyre_object::w_int_new(errno as i64));
        let strerror_slot = errno_slot + 1;
        let _ =
            pyre_object::gc_roots::pin_root(pyre_object::w_str_from_wtf8_managed(strerror.clone()));
        let args_list = pyre_object::interp_exceptions::w_exception_args_new(vec![
            pyre_object::gc_roots::shadow_stack_get(errno_slot),
            pyre_object::gc_roots::shadow_stack_get(strerror_slot),
        ]);
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_args(exc(), args_list);
            let w_errno = pyre_object::w_int_new(errno as i64);
            pyre_object::interp_exceptions::w_exception_set_errno(exc(), w_errno);
            let w_strerror = pyre_object::w_str_from_wtf8_managed(strerror.clone());
            pyre_object::interp_exceptions::w_exception_set_strerror(exc(), w_strerror);
        }
        let text = message;
        PyError(unsafe {
            std::ptr::NonNull::new_unchecked(make_pyerror(
                kind,
                &text,
                exc(),
                true,
                false,
                -1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ))
        })
    }

    /// `error.py:new_import_error` — `ImportError(msg, name=name, path=path)`.
    /// A failed `from X import Y` (pyopcode.py import_from) raises through
    /// this so `.name` (the package) and `.path` (its file) are readable,
    /// which `PyError::new(ImportError, msg)` cannot carry.
    pub fn new_import_error(
        msg: impl Into<Wtf8Buf>,
        w_name: PyObjectRef,
        w_path: PyObjectRef,
    ) -> Self {
        Self::new_import_error_name_from(msg, w_name, w_path, pyre_object::PY_NULL)
    }

    /// `_PyErr_SetImportErrorWithNameFrom` — the same error carrying the name
    /// the `from` list asked for.  `traceback.py`
    /// `TracebackException.__init__` gates its spelling
    /// suggestion on `.name_from` being other than `None`, so only a raise that
    /// stamps it can offer one.
    pub fn new_import_error_name_from(
        msg: impl Into<Wtf8Buf>,
        w_name: PyObjectRef,
        w_path: PyObjectRef,
        w_name_from: PyObjectRef,
    ) -> Self {
        let message = msg.into();
        // Root the caller's name/path and the fresh exception across the
        // exception and message allocations below: they live only in Rust
        // locals, which the precise collector does not scan, so a collection
        // inside `w_exception_new` / `w_str_new` could sweep them before the
        // setters stamp them onto `exc`.
        let _roots = pyre_object::gc_roots::push_roots();
        let name_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_name);
        let path_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_path);
        let name_from_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_name_from);
        let exc_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ =
            pyre_object::gc_roots::pin_root(w_exception_new_wtf8(ExcKind::ImportError, &message));
        // The exception is read back out of its slot at every use: the pin
        // keeps it alive without keeping it in place, and the message
        // allocation below can relocate it.
        let exc = || pyre_object::gc_roots::shadow_stack_get(exc_slot);
        // `ImportError.__init__` mirrors args[0] into the dedicated `msg`
        // slot; the prebuilt-instance path bypasses it, so stamp it here.
        let w_msg = if message.is_empty() {
            pyre_object::w_none()
        } else {
            pyre_object::w_str_from_wtf8_managed(message.clone())
        };
        // Reload name/path after the message allocation: the pins keep them
        // alive, but a minor collection may have relocated the young objects,
        // leaving these raw locals stale.
        let w_name = pyre_object::gc_roots::shadow_stack_get(name_slot);
        let w_path = pyre_object::gc_roots::shadow_stack_get(path_slot);
        let w_name_from = pyre_object::gc_roots::shadow_stack_get(name_from_slot);
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_import_msg(exc(), w_msg);
            pyre_object::interp_exceptions::w_exception_set_name(exc(), w_name);
            pyre_object::interp_exceptions::w_exception_set_import_path(exc(), w_path);
            pyre_object::interp_exceptions::w_exception_set_import_name_from(exc(), w_name_from);
        }
        let text = message;
        PyError(unsafe {
            std::ptr::NonNull::new_unchecked(make_pyerror(
                PyErrorKind::ImportError,
                &text,
                exc(),
                true,
                false,
                -1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ))
        })
    }

    /// pypy/module/_weakref/interp__weakref.py — raised by `force()`
    /// when the referent of a proxy is no longer alive.
    pub fn reference_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::ReferenceError, msg)
    }

    pub fn recursion_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::RecursionError, msg)
    }

    /// rpython/jit/metainterp/compile.py `memory_error = MemoryError()`
    /// — module-level singleton instance the JIT raises through
    /// `PropagateExceptionDescr.handle_fail` when a malloc helper
    /// returns NULL.
    pub fn memory_error(msg: impl Into<Wtf8Buf>) -> Self {
        Self::new(PyErrorKind::MemoryError, msg)
    }

    /// `OperationError(space.w_StopIteration, space.w_None)`: the carrier
    /// has a class and no value, so no message string is built.
    pub fn stop_iteration() -> Self {
        PyError(unsafe {
            std::ptr::NonNull::new_unchecked(make_pyerror_from_exc_object(
                PyErrorKind::StopIteration,
                pyre_object::PY_NULL,
                pyre_object::PY_NULL,
                true,
                false,
                -1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ))
        })
    }

    pub fn stop_async_iteration() -> Self {
        Self::new(PyErrorKind::StopAsyncIteration, String::new())
    }

    /// `error.py OperationError.get_w_value`.
    ///
    /// Returns `_w_value`, computing a text object from the display
    /// message when the field is still null (`space.newtext`). Does not
    /// instantiate `w_type`; that is [`Self::normalize_exception`].
    ///
    /// A MemoryError of `_compute_value` or `space.newtext` propagates and
    /// `_w_value` stays unset. An error with neither a value nor a message
    /// answers `None`.
    pub fn get_w_value(&mut self, _space: PyObjectRef) -> Result<PyObjectRef, PyError> {
        let _ = _space;
        if !self.compute_w_value() {
            return Err(crate::runtime_ops::fetch_memory_error());
        }
        if self.exc_object.is_null() {
            return Ok(pyre_object::w_none());
        }
        Ok(self.exc_object)
    }

    /// The store of `error.py OperationError.get_w_value`: `_compute_value`
    /// then `space.newtext`, when `_w_value` is still null. An error with
    /// neither a value nor a message keeps it null.
    ///
    /// Answers false when an allocation was refused: MemoryError stays
    /// published and `_w_value` stays unset.
    fn compute_w_value(&mut self) -> bool {
        if !self.exc_object.is_null() {
            return true;
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let handle_slot = self.pin(&_roots);
        let computed = self.ensure_deferred_computed();
        self.reload(&_roots, handle_slot);
        if !computed {
            return false;
        }
        if !self.has_stored_message() {
            return true;
        }
        if self.fmt_withname {
            let w_value = self.withname_w_value();
            self.reload(&_roots, handle_slot);
            return !w_value.is_null();
        }
        let w_value = self.wrap_display_message_str();
        self.reload(&_roots, handle_slot);
        if w_value.is_null() {
            return false;
        }
        self.set_exc_object(w_value);
        true
    }

    /// Convert to a W_BaseException for pushing onto the value stack.
    /// Reuses the cached object from from_exc_object() if available, otherwise
    /// materialises it once and memoises it into `self.exc_object` so repeat
    /// calls return the same instance (`get_w_value` write-once, error.py:349).
    ///
    /// `#[inline(never)]` is load-bearing: rustc otherwise folds this into
    /// `pyerror_to_exc_object` and the un-normalized
    /// `normalize_exception` arm is lost in the materialise graph. Twin of
    /// `make_pyerror_deferred_t`.
    ///
    /// Mirrors `pypy/interpreter/error.py:OperationError.get_w_value`'s
    /// upgrade-to-exception-instance path: when the OperationError
    /// carries a raw message (the `oefmt` shape), the materialised
    /// exception instance gets `args = (msg,)` per
    /// `pypy/module/exceptions/interp_exceptions.py
    /// W_BaseException.descr_init` — `self.args_w = args_w`.  Pyre
    /// stores `args_w` as the fixed-size item array (`ll_fixed_newlist`),
    /// so a raw message stamps that one-element array and `str(e)`,
    /// `repr(e)`, and `e.args == (msg,)` follow `descr_str` /
    /// `descr_getargs`.
    #[inline(never)]
    pub fn to_exc_object(&mut self) -> PyObjectRef {
        // Residual ABI + walkable body live on [`pyerror_to_exc_object`]:
        // a method receiver is `&mut NonNull`, not the GCREF word
        // `error_carrier_edges` `lower_carrier_raises` passes.
        // `pin_root` is a safepoint (`shadowstack.py expand_pop_roots`);
        // reload the handle so the GCREF word the body reads is the
        // forwarded carrier.
        let roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin(&roots);
        let result = unsafe { pyerror_to_exc_object(self.raw()) };
        self.reload(&roots, slot);
        result
    }

    /// Message / already-a-value materialisation. Separate from
    /// [`Self::normalize_exception`] so `look_inside_graph` can accept the
    /// un-normalized raise without this body's `w_exception_new_empty`
    /// residual.
    #[inline(never)]
    fn to_exc_object_materialize(&mut self) -> PyObjectRef {
        if self.has_exception_instance() {
            // `to_exc_object` has no error channel; a failing
            // `__traceback__` setter on a non-`W_BaseException` value is
            // dropped here and propagated by `normalize_exception`.
            let _ = self.copy_application_traceback_to_w();
            return self.exc_object;
        }
        if self.has_deferred_fmt() {
            let roots = pyre_object::gc_roots::push_roots();
            let slot = self.pin(&roots);
            let computed = self.ensure_deferred_computed();
            self.reload(&roots, slot);
            // `_compute_value` raised MemoryError: it stays published and the
            // NULL result is the raise ([`materialized_w_value`]).
            if !computed {
                return pyre_object::PY_NULL;
            }
        }
        if self.fmt_withname && self.exc_object.is_null() {
            let roots = pyre_object::gc_roots::push_roots();
            let slot = self.pin(&roots);
            let w_value = self.withname_w_value();
            self.reload(&roots, slot);
            if w_value.is_null() {
                return pyre_object::PY_NULL;
            }
            // No error channel here; see the memoised arm above.
            let _ = self.copy_application_traceback_to_w();
            return self.exc_object;
        }
        // `error.py OpErrFmtNoArgs` normalizes through the registered class.
        // Fieldless builtin subclasses use `typedef.py _getusercls`, with
        // their Python class stored in the mapdict terminator.
        let kind = self.to_exc_kind();
        if self.exc_object.is_null()
            && self.has_stored_message()
            && self.w_name_context.is_null()
            && self.w_obj_context.is_null()
            && !self.w_type.is_null()
            && !pyre_object::interp_exceptions::exc_kind_uses_extended_layout(kind)
            && self.w_type == pyre_object::interp_exceptions::lookup_exc_class_for_kind(kind)
            && pyre_object::interp_exceptions::exc_instance_is_user_layout(kind, self.w_type)
            && !unsafe { pyre_object::typeobject::w_type_get_terminator(self.w_type) }.is_null()
            && !unsafe { pyre_object::typeobject::w_type_get_hasuserdel(self.w_type) }
        {
            return self.to_exc_object_builtin_noargs();
        }
        // `from_type_and_value` / `oefmt`: `_w_value` is the message object
        // and the instance is `w_type(w_value)`. `PyError::new` still carries
        // a display-message rstr and uses the kind path below, which does
        // not run application-level constructors.
        if !self.w_type.is_null()
            && !self.has_stored_message()
            && let Ok(w_value) = self.normalize_exception(pyre_object::PY_NULL)
            && !w_value.is_null()
            && unsafe { pyre_object::is_exception(w_value) }
        {
            return w_value;
        }
        // Root the deferred name/obj context references across the exception
        // allocation below: they live only in this Rust `PyError`, which the
        // precise collector does not scan, so a collection inside
        // `w_exception_new` could sweep them before they are stamped onto `exc`
        // at the `set_name` / `set_attr_obj` calls.
        let _roots = pyre_object::gc_roots::push_roots();
        let handle_slot = self.pin(&_roots);
        let name_ctx_slot = pyre_object::gc_roots::shadow_stack_len();
        if !self.w_name_context.is_null() {
            let _ = pyre_object::gc_roots::pin_root(self.w_name_context);
        }
        let obj_ctx_slot = pyre_object::gc_roots::shadow_stack_len();
        if !self.w_obj_context.is_null() {
            let _ = pyre_object::gc_roots::pin_root(self.w_obj_context);
        }
        // `w_exception_new_empty`, not `w_exception_new`: the message block
        // below builds `args_w` itself (it must keep the message object in a
        // shadow-stack slot for the `ImportError` `msg` stamp), so letting the
        // message helper build a first string + list here only to overwrite
        // both allocated two W_Str/W_List pairs per raise and threw one away.
        let exc_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(
            pyre_object::interp_exceptions::w_exception_new_empty(self.to_exc_kind()),
        );
        // The exception is a nursery object (`alloc_exception_nursery` →
        // `collect_and_reserve`). `pin_root` keeps it alive without keeping
        // the local in place: `w_exception_args_new` collects, so every use
        // below re-reads the slot.
        let exc = || pyre_object::gc_roots::shadow_stack_get(exc_slot);
        self.reload(&_roots, handle_slot);
        if self.has_stored_message() {
            let msg_slot = pyre_object::gc_roots::shadow_stack_len();
            let msg = self.wrap_display_message_str();
            let _ = pyre_object::gc_roots::pin_root(msg);
            let msg = pyre_object::gc_roots::shadow_stack_get(msg_slot);
            let args_list = pyre_object::interp_exceptions::w_exception_args_new(vec![msg]);
            unsafe { pyre_object::interp_exceptions::w_exception_set_args(exc(), args_list) };
            self.reload(&_roots, handle_slot);
            // `ImportError` / `ModuleNotFoundError` expose the message through a
            // dedicated `msg` slot (`ImportError.__init__` stores `args[0]`
            // there). The raw-message raise path bypasses `__init__`, so stamp
            // `msg` here too — otherwise `e.msg` reads back `None`.
            if matches!(
                self.kind,
                PyErrorKind::ImportError | PyErrorKind::ModuleNotFoundError
            ) {
                // Reload `msg` after the args allocation: the pin keeps it
                // alive, but `w_exception_args_new` may have relocated the young string,
                // leaving this raw local pointing at the old address.
                let msg = pyre_object::gc_roots::shadow_stack_get(msg_slot);
                unsafe { pyre_object::interp_exceptions::w_exception_set_import_msg(exc(), msg) };
            }
            // `W_SyntaxError.descr_init` likewise stores `args_w[0]` in its
            // dedicated `w_msg` field.  Internal parser/codegen errors use
            // this raw-message path, so mirror that store here.
            if self.kind == PyErrorKind::SyntaxError {
                let msg = pyre_object::gc_roots::shadow_stack_get(msg_slot);
                unsafe { pyre_object::interp_exceptions::w_exception_set_syntax_msg(exc(), msg) };
            }
            // `W_SystemExit.descr_init`: a single constructor argument is `code`.
            if self.kind == PyErrorKind::SystemExit {
                let msg = pyre_object::gc_roots::shadow_stack_get(msg_slot);
                unsafe { pyre_object::interp_exceptions::w_exception_set_code(exc(), msg) };
            }
        }
        // Stamp the deferred `name` / `obj` context onto the freshly
        // materialised NameError / AttributeError instance, the lazy
        // equivalent of `_PyEval_FormatExcCheckArg` /
        // `set_attribute_error_context` (Python 3.10+).
        // Reload the deferred context refs after the exception / args
        // allocations: the pins keep them alive, but a minor collection may
        // have relocated the young objects, leaving the stored fields stale.
        // Store each reloaded address back on the error as well. The pins
        // above pop when this scope ends, and `walk_gc_refs` keeps forwarding
        // both fields afterwards, so leaving the pre-move address here would
        // hand the collector a moved-from slot.
        self.reload(&_roots, handle_slot);
        if !self.w_name_context.is_null() {
            let w_name_context = pyre_object::gc_roots::shadow_stack_get(name_ctx_slot);
            self.set_w_name_context(w_name_context);
            unsafe { pyre_object::interp_exceptions::w_exception_set_name(exc(), w_name_context) };
        }
        if !self.w_obj_context.is_null() {
            let w_obj_context = pyre_object::gc_roots::shadow_stack_get(obj_ctx_slot);
            self.set_w_obj_context(w_obj_context);
            unsafe {
                pyre_object::interp_exceptions::w_exception_set_attr_obj(exc(), w_obj_context)
            };
        }
        // Write-once memo (`get_w_value` self.w_value): cache the materialised
        // instance so a second call returns the same object (identity `e1 is e2`)
        // instead of a fresh allocation.
        self.set_exc_object(exc());
        // No error channel here; see the memoised arm above.
        let _ = self.copy_application_traceback_to_w();
        self.exc_object
    }

    /// `error.py OpErrFmtWithNameError.get_w_value` once `_compute_value` has
    /// stored the message: a `W_NameError` whose `descr_init` gets the message
    /// and `self.x0` as `name`, stored in `_w_value`. A NULL answer has
    /// MemoryError published and leaves `_w_value` unset.
    fn withname_w_value(&mut self) -> PyObjectRef {
        let roots = pyre_object::gc_roots::push_roots();
        let handle_slot = self.pin(&roots);
        let msg = self.wrap_display_message_str();
        let msg_slot = roots.pin_roots(&[msg]);
        self.reload(&roots, handle_slot);
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return pyre_object::PY_NULL;
        }
        let w_name =
            wrap_storage_str(self.fmt_x0 as *mut pyre_object::unicodeobject::UnicodeValueStorage);
        let name_slot = roots.pin_roots(&[w_name]);
        self.reload(&roots, handle_slot);
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return pyre_object::PY_NULL;
        }
        let exc = pyre_object::interp_exceptions::w_exception_new_empty(self.to_exc_kind());
        let exc_slot = roots.pin_roots(&[exc]);
        self.reload(&roots, handle_slot);
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return pyre_object::PY_NULL;
        }
        let args = pyre_object::interp_exceptions::w_exception_args_new1(roots.get(msg_slot));
        let args_slot = roots.pin_roots(&[args]);
        self.reload(&roots, handle_slot);
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return pyre_object::PY_NULL;
        }
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_args(
                roots.get(exc_slot),
                roots.get(args_slot),
            );
            pyre_object::interp_exceptions::w_exception_set_name(
                roots.get(exc_slot),
                roots.get(name_slot),
            );
        }
        self.set_exc_object(roots.get(exc_slot));
        self.exc_object
    }

    /// `error.py OperationError.normalize_exception` for a stored message
    /// and a registered fieldless builtin class without `__del__`.
    fn to_exc_object_builtin_noargs(&mut self) -> PyObjectRef {
        let roots = pyre_object::gc_roots::push_roots();
        let handle_slot = self.pin(&roots);
        let msg = self.wrap_display_message_str();
        let msg_slot = roots.pin_roots(&[msg]);
        self.reload(&roots, handle_slot);
        // `exceptiontransform.py` inserts the NULL-malloc
        // `rpyexc_occurred` test only after the codewriter, so each
        // allocation below fails through the MemoryError flag
        // (`gc_alloc_failed_pending_const` annotates the query as False).
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return pyre_object::PY_NULL;
        }
        let exc = pyre_object::interp_exceptions::w_exception_new_empty_builtin_user(
            self.to_exc_kind(),
            self.w_type,
        );
        let exc_slot = roots.pin_roots(&[exc]);
        self.reload(&roots, handle_slot);
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return pyre_object::PY_NULL;
        }
        let args = pyre_object::interp_exceptions::w_exception_args_new1(roots.get(msg_slot));
        let args_slot = roots.pin_roots(&[args]);
        self.reload(&roots, handle_slot);
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return pyre_object::PY_NULL;
        }
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_args(
                roots.get(exc_slot),
                roots.get(args_slot),
            );
        }
        self.set_exc_object(roots.get(exc_slot));
        // `error.py OperationError.normalize_exception` copies
        // `_application_traceback` onto `_w_value` after the constructor.
        // `to_exc_object_materialize` has the same tail; this arm is the
        // fieldless stored-message replacement and must copy as well.
        let _ = self.copy_application_traceback_to_w();
        self.exc_object
    }

    /// `error.py OperationError.normalize_exception` is `@jit.unroll_safe`.
    /// Instantiates `w_type(w_value)` on first need and caches the instance
    /// in `exc_object` (`_w_value`). The GCREF-ABI body is
    /// [`pyerror_normalize_exception`].
    pub fn normalize_exception(&mut self, space: PyObjectRef) -> Result<PyObjectRef, PyError> {
        // The GCREF-ABI body reconstructs a separate handle and pins that
        // copy. `shadowcolor.py expand_one_pop_roots` restores every live
        // reference after the call, so this wrapper pins the caller's
        // `self` around it and reloads the forwarded word
        // (`shadowstack.py expand_pop_roots`).
        let roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin(&roots);
        let result =
            unsafe { pyerror_normalize_exception(self.raw() as *mut PyErrorObject, space) };
        self.reload(&roots, slot);
        result
    }

    /// `error.py` — `OperationError.get_traceback`:
    ///
    /// ```python
    /// def get_traceback(self):
    ///     tb = self._application_traceback
    ///     if tb is not None and isinstance(tb, PyTraceback):
    ///         tb.frame.mark_as_escaped()
    ///     return tb
    /// ```
    ///
    /// The chain head is the carrier field matching
    /// `error.py OperationError._application_traceback`; it is available
    /// before `_w_value` is materialised.
    ///
    /// Reading marks the head frame escaped, upstream's documented side
    /// effect — see [`crate::pytraceback::mark_traceback_escaped`] for which
    /// single-frame case that covers.
    pub fn get_traceback(&self) -> PyObjectRef {
        let tb = self.application_traceback();
        unsafe { crate::pytraceback::mark_traceback_escaped(tb) };
        tb
    }

    /// The `_application_traceback` field read itself, without
    /// [`get_traceback`](Self::get_traceback)'s escape mark.  Upstream reads
    /// the field directly wherever the chain must not escape, and goes through
    /// `get_traceback` everywhere else.
    pub fn application_traceback(&self) -> PyObjectRef {
        self.application_traceback
    }

    /// `error.py` — `OperationError.has_any_traceback`:
    ///
    /// ```python
    /// def has_any_traceback(self):
    ///     return self._application_traceback is not None
    /// ```
    ///
    /// The plain field test, so it neither materialises nor marks anything
    /// escaped; [`get_traceback`](Self::get_traceback) is the reading form.
    pub fn has_any_traceback(&self) -> bool {
        !self.application_traceback().is_null()
    }

    /// `error.py` — `OperationError.got_any_traceback`, upstream's second
    /// spelling of the same test, kept so both call sites port across.
    pub fn got_any_traceback(&self) -> bool {
        self.has_any_traceback()
    }

    /// `error.py` — `OperationError.get_w_traceback`:
    ///
    /// ```python
    /// def get_w_traceback(self, space):
    ///     """Return a traceback or w_None. """
    ///     tb = self.get_traceback()
    ///     if tb is None:
    ///         return space.w_None
    ///     return tb
    /// ```
    pub fn get_w_traceback(&self, _space: PyObjectRef) -> PyObjectRef {
        let tb = self.get_traceback();
        if tb.is_null() {
            return pyre_object::w_none();
        }
        tb
    }

    /// `error.py` — `OperationError.set_traceback`:
    ///
    /// ```python
    /// def set_traceback(self, traceback):
    ///     """Set the current traceback."""
    ///     self._application_traceback = traceback
    /// ```
    ///
    pub fn set_traceback(&mut self, w_traceback: PyObjectRef) {
        self.set_application_traceback(w_traceback);
    }

    /// `error.py OperationError.normalize_exception`: publish the carrier's
    /// traceback on the application value.  A still-interpreter-owned
    /// `PyTraceback` uses the direct `W_BaseException.w_traceback` store; the
    /// escaped fallback goes through `__traceback__`.
    fn copy_application_traceback_to_w(&mut self) -> Result<(), PyError> {
        let tb = self.application_traceback;
        let w_value = self.exc_object;
        if tb.is_null() || w_value.is_null() {
            return Ok(());
        }
        unsafe {
            if pyre_object::is_exception(w_value) && crate::pytraceback::is_pytraceback(tb) {
                pyre_object::interp_exceptions::w_exception_set_traceback(w_value, tb);
                return Ok(());
            }
        }
        // `error.py OperationError.normalize_exception` sends any other
        // traceback through `space.setattr`, and its error propagates.
        let roots = pyre_object::gc_roots::push_roots();
        let handle_slot = self.pin(&roots);
        let values = roots.pin_roots(&[w_value, tb]);
        let result = crate::setattr_str(roots.get(values), "__traceback__", roots.get(values + 1));
        self.reload(&roots, handle_slot);
        result.map(|_| ())
    }

    /// `error.py` — `OperationError.remove_traceback_module_frames`:
    ///
    /// ```python
    /// def remove_traceback_module_frames(self, *module_names):
    ///     tb = self._application_traceback
    ///     while tb is not None and isinstance(tb, PyTraceback):
    ///         if tb.frame.pycode.co_filename not in module_names:
    ///             break
    ///         tb = tb.next
    ///     self._application_traceback = tb
    /// ```
    ///
    /// Drops the leading, outermost run of traceback entries raised from one
    /// of `module_names`, so machinery a module implements in Python does not
    /// surface in an error it re-raises; the first entry from anywhere else
    /// stops the walk and the rest of the chain is kept intact.
    ///
    /// [`traceback_frame_names_module`] is the membership test, which widens
    /// upstream's `not in module_names` by one case pyre needs.
    pub fn remove_traceback_module_frames(&mut self, module_names: &[&str]) {
        unsafe {
            use pyre_object::gc_roots::{
                pin_root, push_roots, shadow_stack_get, shadow_stack_len, shadow_stack_set,
            };

            // `co_filename` is realised by `code_get_field`, which allocates
            // and can therefore collect.  A traceback node emitted by compiled
            // code is nursery-resident, so a collection moves it and a raw
            // cursor carried across the call would name reclaimed memory —
            // both when the walk steps to `w_next` and when the survivor is
            // republished below.  Keep the cursor in a root slot and re-read it
            // after every call that can allocate, the discipline
            // `write_traceback_chain` already follows for its own walk.
            let _roots = push_roots();
            let handle_slot = self.pin(&_roots);
            self.reload(&_roots, handle_slot);
            let tb_slot = shadow_stack_len();
            let _ = pin_root(self.application_traceback);
            let code_slot = shadow_stack_len();
            let _ = pin_root(pyre_object::PY_NULL);
            loop {
                // `while tb is not None and isinstance(tb, PyTraceback)`.
                let tb = shadow_stack_get(tb_slot);
                if tb.is_null()
                    || pyre_object::is_none(tb)
                    || !crate::pytraceback::is_pytraceback(tb)
                {
                    break;
                }
                let w_code = crate::pytraceback::w_pytraceback_frame_pycode(tb);
                if w_code.is_null() {
                    break;
                }
                shadow_stack_set(code_slot, w_code);
                let names_a_module =
                    crate::pycode::code_get_field(shadow_stack_get(code_slot), "co_filename")
                        .ok()
                        .filter(|f| pyre_object::is_str(*f))
                        // A module imported from a path with no UTF-8 spelling
                        // carries a surrogate escape in `co_filename`; it is
                        // not one of the named modules either way.
                        .and_then(|f| pyre_object::w_str_get_value_opt(f))
                        .is_some_and(|f| traceback_frame_names_module(f, module_names));
                if !names_a_module {
                    break;
                }
                let tb = shadow_stack_get(tb_slot);
                shadow_stack_set(tb_slot, crate::pytraceback::w_pytraceback_get_w_next(tb));
            }
            // `self._application_traceback = tb`. `code_get_field` allocated
            // during the walk; reload the carrier before using it.
            self.reload(&_roots, handle_slot);
            self.set_traceback(shadow_stack_get(tb_slot));
        }
    }

    /// pypy/interpreter/error.py `OperationError.match`.
    ///
    /// ```python
    /// def match(self, space, w_check_class):
    ///     "Check if this application-level exception matches 'w_check_class'."
    ///     return space.exception_match(self.w_type, w_check_class)
    /// ```
    ///
    /// Upstream reads `self.w_type` and calls `space.exception_match`.
    /// The instance is not materialised.
    pub fn match_(&mut self, _space: PyObjectRef, mut w_check_class: PyObjectRef) -> bool {
        let _ = _space;
        let _roots = pyre_object::gc_roots::push_roots();
        let handle_slot = self.pin(&_roots);
        let check_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_check_class);
        self.reload(&_roots, handle_slot);
        let w_type = self.resolved_w_type();
        if w_type.is_null() {
            return false;
        }
        let type_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_type);
        let matched = crate::baseobjspace::exception_match(
            pyre_object::gc_roots::shadow_stack_get(type_slot),
            pyre_object::gc_roots::shadow_stack_get(check_slot),
        );
        self.reload(&_roots, handle_slot);
        matched
    }

    /// pypy/interpreter/error.py `OperationError.async`.
    ///
    /// ```python
    /// def async(self, space):
    ///     "Check if this is an exception that should better not be caught."
    ///     return (self.match(space, space.w_SystemExit) or
    ///             self.match(space, space.w_KeyboardInterrupt))
    ///     # note: an extra case is added in OpErrFmtNoArgs
    /// ```
    ///
    /// Named `r#async` because `async` is a Rust keyword, the same escape
    /// `typedef::r#type` uses for `space.type`.
    ///
    /// The guard sites all read the same way: an error is about to be
    /// swallowed and turned into a fallback answer, and this says which
    /// errors must not be. The two named classes are the ones a program has
    /// no business converting into `None` or `NotImplemented` — an exit
    /// request and a Ctrl-C.
    ///
    /// `KeyboardInterrupt` has no `ExcKind`. When `w_type` is set, `match`
    /// answers from the class without materialising. When `w_type` is still
    /// null (bootstrap), `kind` is the fallback: nothing unmaterialised is
    /// a `KeyboardInterrupt`.
    pub fn r#async(&mut self, space: PyObjectRef) -> bool {
        if !self.resolved_w_type().is_null() {
            return ["SystemExit", "KeyboardInterrupt"].iter().any(|name| {
                crate::builtins::lookup_exc_class(name)
                    .is_some_and(|w_class| self.match_(space, w_class))
            });
        }
        self.kind == PyErrorKind::SystemExit
    }

    /// pypy/interpreter/error.py `chain_exceptions`.
    ///
    /// ```python
    /// def chain_exceptions(self, space, context):
    ///     w_value = self.normalize_exception(space)
    ///     w_context = context.normalize_exception(space)
    ///     if not space.is_w(w_value, w_context):
    ///         if not isinstance(w_value, W_BaseException):
    ///             raise oefmt(space.w_SystemError,
    ///                         "not an instance of Exception: %T", w_value)
    ///         if w_value.w_context is None:
    ///             _break_context_cycle(space, w_value, w_context)
    ///             w_value.descr_setcontext(space, w_context)
    /// ```
    ///
    /// The `w_context is None` test, the cycle break and the write are the
    /// three steps [`chain_context`] already performs on a pair of normalized
    /// exceptions, so they are taken there rather than spelled twice; what
    /// stays here is the part that reports instead of skipping.
    pub fn chain_exceptions(
        &mut self,
        mut space: PyObjectRef,
        context: &mut OperationError,
    ) -> Result<(), PyError> {
        let mut w_value = pyre_object::with_roots!(space => self.normalize_exception(space))?;
        let w_context = pyre_object::with_roots!(w_value => context.normalize_exception(space))?;
        if std::ptr::eq(w_value, w_context) {
            return Ok(());
        }
        if !unsafe { pyre_object::is_exception(w_value) } {
            return Err(PyError::new(
                crate::PyErrorKind::SystemError,
                "not an instance of Exception".to_string(),
            ));
        }
        chain_context(w_value, w_context);
        Ok(())
    }

    /// `error.py OperationError.record_context`: chain whatever exception is
    /// currently being handled as this one's `__context__`, once.
    ///
    /// ```python
    /// def record_context(self, space, ec):
    ///     if self._context_recorded:
    ///         return
    ///     last = ec.sys_exc_info()
    ///     try:
    ///         if last is not None:
    ///             self.chain_exceptions(space, last)
    ///     finally:
    ///         self._context_recorded = True
    /// ```
    ///
    /// Upstream reads `ec.sys_exc_info()` itself.  The source is a parameter
    /// here because an exception thrown *into* a resumed generator asks the
    /// same question of the flat slot instead — see [`ContextSource`].  The
    /// mark is set whether or not anything was found, which is the `finally`:
    /// a null `__context__` cannot say whether it was recorded as absent or
    /// never recorded at all.
    pub fn record_context(&mut self, source: crate::eval::ContextSource) {
        if self.context_recorded {
            return;
        }
        let last = match source {
            crate::eval::ContextSource::GeneratorChain => crate::eval::get_sys_exception(),
            crate::eval::ContextSource::ResumedFrameOnly => crate::eval::get_current_exception(),
        };
        if !last.is_null() {
            let roots = pyre_object::gc_roots::push_roots();
            let handle_slot = self.pin(&roots);
            let last_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(last);
            self.reload(&roots, handle_slot);
            let w_value = self.to_exc_object();
            self.reload(&roots, handle_slot);
            // `error.py OperationError.chain_exceptions` takes
            // `last.get_w_value` (`exc_cell_w_value` for a cell word).
            // `to_exc_object` on a carrier can collect; `shadowstack.py`
            // `ShadowStackFrameworkGCTransformer.push_roots` already holds
            // the carrier and `last`, and `shadowcolor.py expand_pop_roots`
            // reloads every live GC reference after that call, including
            // this `w_value`.
            let w_value_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(w_value);
            self.reload(&roots, handle_slot);
            let last_value = exc_cell_w_value(roots.get(last_slot));
            chain_context(roots.get(w_value_slot), last_value);
            self.reload(&roots, handle_slot);
        }
        self.set_context_recorded(true);
    }

    /// `error.py OperationError.set_cause`.
    ///
    /// ```python
    /// def set_cause(self, space, w_cause):
    ///     if w_cause is None:
    ///         return
    ///     if space.is_none(w_cause):
    ///         pass
    ///     else:
    ///         self._exception_getclass(space, w_cause, "exception causes")
    ///     w_value = self.get_w_value(space)
    ///     space.setattr(w_value, space.newtext("__cause__"), w_cause)
    /// ```
    ///
    /// The `setattr` lands on `descr_setcause`, which stamps
    /// `suppress_context` beside the slot; both writes are spelled out
    /// because the slot is reached directly.
    pub fn set_cause(
        &mut self,
        space: PyObjectRef,
        mut w_cause: PyObjectRef,
    ) -> Result<(), PyError> {
        if w_cause.is_null() {
            return Ok(());
        }
        let roots = pyre_object::gc_roots::push_roots();
        let cause_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_cause);
        let handle_slot = self.pin(&roots);
        let w_cause = pyre_object::gc_roots::shadow_stack_get(cause_slot);
        if !unsafe { pyre_object::is_none(w_cause) } {
            let w_cause_type =
                crate::typedef::r#type(w_cause).map_or(pyre_object::PY_NULL, |p| p.as_ptr());
            if w_cause_type.is_null()
                || !unsafe { crate::baseobjspace::exception_is_valid_class_w(w_cause_type) }
            {
                return Err(PyError::type_error(
                    "exception causes must derive from BaseException",
                ));
            }
        }
        self.reload(&roots, handle_slot);
        let w_value = self.normalize_exception(space)?;
        let w_cause = pyre_object::gc_roots::shadow_stack_get(cause_slot);
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_cause(w_value, w_cause);
            pyre_object::interp_exceptions::w_exception_set_suppress_context(w_value, true);
        }
        Ok(())
    }

    /// `error.py OperationError.chain_exceptions_from_cause`.
    ///
    /// ```python
    /// def chain_exceptions_from_cause(self, space, exception):
    ///     self.chain_exceptions(space, exception)
    ///     self.set_cause(space, exception.get_w_value(space))
    ///     self.record_context(space, space.getexecutioncontext())
    /// ```
    ///
    /// `getexecutioncontext` is the `sys_exc_info` source, so the recording
    /// asks [`ContextSource::GeneratorChain`].
    pub fn chain_exceptions_from_cause(
        &mut self,
        mut space: PyObjectRef,
        exception: &mut OperationError,
    ) -> Result<(), PyError> {
        let roots = pyre_object::gc_roots::push_roots();
        let self_slot = self.pin(&roots);
        let exception_slot = exception.pin(&roots);
        let chained = pyre_object::with_roots!(space => self.chain_exceptions(space, exception));
        self.reload(&roots, self_slot);
        exception.reload(&roots, exception_slot);
        chained?;
        let w_cause = pyre_object::with_roots!(space => exception.normalize_exception(space));
        self.reload(&roots, self_slot);
        let w_cause = w_cause?;
        self.set_cause(space, w_cause)?;
        self.record_context(crate::eval::ContextSource::GeneratorChain);
        Ok(())
    }

    /// pypy/interpreter/error.py `write_unraisable`, with the
    /// `with_traceback=False` first-line shape.
    pub fn write_unraisable(
        &mut self,
        space: PyObjectRef,
        where_desc: &rustpython_wtf8::Wtf8,
        w_object: PyObjectRef,
    ) {
        self.write_unraisable_with_traceback(
            space,
            where_desc,
            w_object,
            false,
            rustpython_wtf8::Wtf8::new(""),
        );
    }

    /// `error.py OperationError.write_unraisable`, including the
    /// `with_traceback` spelling selected by callers such as
    /// `interp_magic.write_unraisable`.
    pub fn write_unraisable_with_traceback(
        &mut self,
        space: PyObjectRef,
        where_desc: &rustpython_wtf8::Wtf8,
        w_object: PyObjectRef,
        with_traceback: bool,
        extra_line: &rustpython_wtf8::Wtf8,
    ) {
        // The description names an object — a thread's callable, a ctypes
        // callback — so it may hold a lone surrogate and is carried as WTF-8.
        let first_line = if where_desc.is_empty() {
            None
        } else if with_traceback {
            Some(crate::display::wtf8_format!(
                "Exception ignored ",
                where_desc
            ))
        } else {
            Some(crate::display::wtf8_format!(
                "Exception ignored in: ",
                where_desc
            ))
        };
        self.write_unraisable_first_line(space, first_line, w_object, extra_line);
    }

    /// The rest of `error.py OperationError.write_unraisable` once
    /// `first_line` is formed. `format_unraisable_v` (the C-API
    /// `PyErr_FormatUnraisable`) enters here with its formatted message as
    /// `first_line`, an empty one included; `None` is the `err_msg=None` of
    /// `PyErr_WriteUnraisable`.
    pub fn write_unraisable_first_line(
        &mut self,
        mut space: PyObjectRef,
        mut first_line: Option<Wtf8Buf>,
        mut w_object: PyObjectRef,
        extra_line: &rustpython_wtf8::Wtf8,
    ) {
        let roots = pyre_object::gc_roots::push_roots();
        let self_slot = self.pin(&roots);
        let mut w_value = pyre_object::with_roots!(space, w_object => {
            self.reload(&roots, self_slot);
            self.normalize_exception(space)
        })
        .unwrap_or_else(|_| {
            self.reload(&roots, self_slot);
            self.to_exc_object()
        });
        let mut w_type = crate::baseobjspace::exception_getclass(w_value);
        if w_type.is_null() {
            w_type = pyre_object::w_none();
        }
        // `error.py` — `w_tb = self.get_w_traceback(space)`, the slot
        // read with its escape mark.
        let mut w_tb = if !w_value.is_null() && unsafe { pyre_object::is_exception(w_value) } {
            unsafe { pyre_object::interp_exceptions::w_exception_get_traceback(w_value) }
        } else {
            pyre_object::PY_NULL
        };
        unsafe { crate::pytraceback::mark_traceback_escaped(w_tb) };
        if w_tb.is_null() {
            w_tb = pyre_object::w_none();
        }
        let mut w_object = if w_object.is_null() {
            pyre_object::w_none()
        } else {
            w_object
        };
        let mut hook_fields = pyre_object::gc_roots::RootedItems::new();
        hook_fields.push(w_type);
        hook_fields.push(w_value);
        hook_fields.push(w_tb);
        // Pin the object before the managed first-line mint; the structseq
        // field order is type, value, traceback, line, object.
        hook_fields.push(w_object);
        let w_first_line = match &first_line {
            None => pyre_object::w_none(),
            Some(first_line) => pyre_object::with_roots!(space =>
                pyre_object::w_str_from_wtf8_managed(first_line.clone())
            ),
        };
        hook_fields.push(w_first_line);
        // `error.py OperationError.write_unraisable` `info_w` sixth value:
        // `vm.py UnraisableHookArgs.extra_line`.
        let w_extra_line = pyre_object::with_roots!(space =>
            pyre_object::w_str_from_wtf8_managed(extra_line.to_wtf8_buf())
        );
        hook_fields.push(w_extra_line);
        // The str mints above allocate; the locals read back their pinned,
        // possibly relocated, values before anything else uses them.
        let live = hook_fields.take();
        w_type = live[0];
        w_value = live[1];
        w_tb = live[2];
        w_object = live[3];
        let mut w_first_line = live[4];
        let mut w_extra_line_obj = live[5];
        // `error.py OperationError.write_unraisable` fetches
        // `app_hookargs.wget(space, "UnraisableHookArgs")` before its `try`.
        // An uncaught wget raises out of `write_unraisable`; this signature
        // is `()`, so that raise is a panic. Instance construction and hook
        // lookup stay inside the try below.
        let mut w_hook_class = pyre_object::with_roots!(
            space, w_object, w_tb, w_type, w_value, w_first_line, w_extra_line_obj
            => crate::module::sys::vm::unraisable_hook_args_type()
        )
        .unwrap_or_else(|e| panic!("UnraisableHookArgs: {e:?}"));
        // `error.py OperationError.write_unraisable`:
        // `space.call_function(w_hook_class, space.newtuple(info_w))` then
        // `space.sys.getdictvalue(space, "unraisablehook")`. Either
        // `OperationError` sets
        // `first_line = "Exception ignored on building sys.unraisablehook arguments"`.
        let hook_args_result = pyre_object::with_roots!(
            space, w_object, w_tb, w_type, w_value, w_first_line, w_extra_line_obj,
            w_hook_class => {
                let seq = pyre_object::w_tuple_new(vec![
                    w_type, w_value, w_tb, w_first_line, w_object, w_extra_line_obj,
                ]);
                crate::call::call_function_impl_result(w_hook_class, &[seq])
            }
        );
        let hook_prep = match hook_args_result {
            Err(err) => Err(err),
            Ok(mut hook_args) => {
                // `error.py write_unraisable`: `space.sys.getdictvalue(space,
                // "unraisablehook")` is inside the same `try` as the
                // instance construction. A miss is `None`, not an
                // `OperationError`.
                let w_hook = if let Some(sys_mod) = crate::importing::get_interpreter_sys_module() {
                    pyre_object::with_roots!(
                        hook_args, space, w_object, w_tb, w_type, w_value =>
                        crate::baseobjspace::getdictvalue_native(sys_mod, "unraisablehook")
                            .unwrap_or_else(pyre_object::w_none)
                    )
                } else {
                    pyre_object::w_none()
                };
                Ok((hook_args, w_hook))
            }
        };
        match hook_prep {
            Err(_) => {
                first_line = Some(Wtf8Buf::from_string(
                    "Exception ignored on building sys.unraisablehook arguments".to_string(),
                ));
            }
            Ok((mut hook_args, mut w_hook))
                if !w_hook.is_null() && !unsafe { pyre_object::is_none(w_hook) } =>
            {
                // `space.audit("sys.unraisablehook", [w_hook, w_hook_args])`
                // runs inside the same handler as the hook call.
                let audited = pyre_object::with_roots!(space, w_hook, hook_args =>
                    crate::module::sys::vm::audit("sys.unraisablehook", &[w_hook, hook_args])
                );
                let hook_result = match audited {
                    Ok(()) => pyre_object::with_roots!(space, w_hook =>
                        crate::call::call_function_impl_result(w_hook, &[hook_args])
                    ),
                    Err(err) => Err(err),
                };
                match hook_result {
                    Ok(_) => return,
                    Err(mut hook_err) => {
                        first_line = Some(Wtf8Buf::from_string(
                            "Exception ignored in sys.unraisablehook".to_string(),
                        ));
                        w_object = w_hook;
                        let hook_roots = pyre_object::gc_roots::push_roots();
                        let hook_err_slot = hook_err.pin(&hook_roots);
                        let hook_value = pyre_object::with_roots!(space, w_object => {
                            hook_err.reload(&hook_roots, hook_err_slot);
                            hook_err.normalize_exception(space)
                        })
                        .unwrap_or_else(|_| {
                            hook_err.reload(&hook_roots, hook_err_slot);
                            hook_err.to_exc_object()
                        });
                        w_type = crate::baseobjspace::exception_getclass(hook_value);
                        if w_type.is_null() {
                            w_type = pyre_object::w_none();
                        }
                        // `error.py` — same `get_w_traceback` read
                        // for the exception the hook itself raised.
                        w_tb = if !hook_value.is_null()
                            && unsafe { pyre_object::is_exception(hook_value) }
                        {
                            unsafe {
                                pyre_object::interp_exceptions::w_exception_get_traceback(
                                    hook_value,
                                )
                            }
                        } else {
                            pyre_object::PY_NULL
                        };
                        unsafe { crate::pytraceback::mark_traceback_escaped(w_tb) };
                        if w_tb.is_null() {
                            w_tb = pyre_object::w_none();
                        }
                        Self::write_unraisable_default(
                            space,
                            w_type,
                            hook_value,
                            w_tb,
                            first_line.as_deref(),
                            w_object,
                            extra_line,
                        );
                        return;
                    }
                }
            }
            Ok(_) => {}
        }
        Self::write_unraisable_default(
            space,
            w_type,
            w_value,
            w_tb,
            first_line.as_deref(),
            w_object,
            extra_line,
        );
    }

    /// `PySys_WriteStderr` -- one line of a report, on `sys.stderr` when there
    /// is one and on the host's stream when there is not.
    ///
    /// The one caller is in `cpyext`, which the same condition builds.
    #[cfg(all(
        feature = "cpyext",
        not(feature = "sandbox"),
        any(target_os = "macos", target_os = "linux")
    ))]
    pub(crate) fn write_report_line(buf: &[u8]) {
        if !Self::write_to_sys_stderr(buf) {
            emit_report_to_host_stderr(buf);
        }
    }

    /// Write WTF-8 `buf` through `file.write` after minting a managed `str`.
    /// False when the stream is unusable or the write raises; that error is
    /// cleared. This is the conversion `write_to_sys_stderr` spends.
    fn write_bytes_to_file(file: PyObjectRef, buf: &[u8]) -> bool {
        // Every writer into the buffer emits WTF-8, filenames included.  A
        // decode failure would mean a byte none of them put there; read it the
        // way a filesystem name is read so it keeps its escape instead of
        // folding to U+FFFD, and so this sink and the fd sink agree.
        let _roots = pyre_object::gc_roots::push_roots();
        let stream_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(file);
        let w_text = match rustpython_wtf8::Wtf8::from_bytes(buf) {
            Some(text) => pyre_object::w_str_from_wtf8_managed(text.to_wtf8_buf()),
            None => {
                pyre_object::w_str_from_wtf8_managed(crate::gateway::fsdecode_filename_wtf8(buf))
            }
        };
        let _ = pyre_object::gc_roots::pin_root(w_text);
        let text_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let result = crate::baseobjspace::call_method(
            pyre_object::gc_roots::shadow_stack_get(stream_slot),
            "write",
            &[pyre_object::gc_roots::shadow_stack_get(text_slot)],
        );
        if result.is_null() {
            let _ = crate::call::take_call_error();
            return false;
        }
        true
    }

    /// Write WTF-8 `buf` through the live `sys.stderr`, so the text spends that
    /// stream's codec and error handler. False for a stream that is missing,
    /// `None` or refuses the write, leaving the caller its own descriptor sink.
    fn write_to_sys_stderr(buf: &[u8]) -> bool {
        let Some(sys_mod) = crate::importing::get_interpreter_sys_module() else {
            return false;
        };
        let stderr = match crate::baseobjspace::getattr_str(sys_mod, "stderr") {
            Ok(w) if !w.is_null() && !unsafe { pyre_object::is_none(w) } => w,
            _ => return false,
        };
        Self::write_bytes_to_file(stderr, buf)
    }

    /// `error.py write_unraisable_default`, with the `errors.c
    /// write_unraisable_exc_file` sink: only the live `sys.stderr`. A missing
    /// `sys` module, a missing `stderr` attribute, or a `None` stream prints
    /// nothing. `repr` is evaluated before any write (`error.py
    /// write_unraisable_default`); the header punctuation follows
    /// `write_unraisable_exc_file`. The exception is rendered by
    /// `traceback._print_exception_bltin` and, if that import or call fails, by
    /// `write_exception_from_parts` with the supplied traceback on the same
    /// stream.
    pub fn write_unraisable_default(
        space: PyObjectRef,
        w_type: PyObjectRef,
        mut w_value: PyObjectRef,
        w_tb: PyObjectRef,
        first_line: Option<&rustpython_wtf8::Wtf8>,
        w_object: PyObjectRef,
        extra_line: &rustpython_wtf8::Wtf8,
    ) {
        let _ = (space, w_type);
        let _roots = pyre_object::gc_roots::push_roots();
        let value_slot = _roots.base();
        let _ = _roots.pin_root(w_value);
        let tb_slot = value_slot + 1;
        let _ = _roots.pin_root(w_tb);
        let object_slot = value_slot + 2;
        let _ = _roots.pin_root(w_object);

        // `error.py write_unraisable_default` evaluates `repr(w_object)`
        // first; its app-level body reads `sys.stderr` afterwards.
        let w_object = _roots.get(object_slot);
        let has_object = !w_object.is_null() && !unsafe { pyre_object::is_none(w_object) };
        let objrepr = if has_object {
            unsafe { crate::display::py_repr_wtf8(_roots.get(object_slot)) }
                .unwrap_or_else(|_| Wtf8Buf::from_string("<object repr() failed>".to_string()))
        } else {
            Wtf8Buf::new()
        };

        let Some(sys_mod) = crate::importing::get_interpreter_sys_module() else {
            return;
        };
        let file = match crate::baseobjspace::getattr_str(sys_mod, "stderr") {
            Ok(w) if !w.is_null() && !unsafe { pyre_object::is_none(w) } => w,
            _ => return,
        };
        let file_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = _roots.pin_root(file);

        // [3.15-spec] `write_unraisable_exc_file` joins a message and the
        // repr with ": " (`test_sys.py` `test_custom_unraisablehook_fail`),
        // where `write_unraisable_default` joins them with a space; no
        // message plus object is "Exception ignored in: "
        // (`test_original_unraisablehook`). A message with no object ends
        // with ":"; a `with_traceback` message that its caller already ended
        // with ":" (`ccallback.py print_error`) is written as is, as
        // `write_unraisable_default` writes every `first_line`. [3.15-spec] No
        // message, no object and no `extra_line` prints no header
        // (`test_sys.py` asserts the traceback is the first line); with an
        // `extra_line` the header is "Exception ignored in:".
        // `extra_line` is the PyPy field and takes the place of the final
        // newline.
        let mut extra_suffix = Wtf8Buf::new();
        if !extra_line.is_empty() {
            extra_suffix.push_wtf8(extra_line);
            extra_suffix.push_str(":");
        }
        extra_suffix.push_str("\n");
        let mut header = Wtf8Buf::new();
        let write_header = if has_object {
            match first_line {
                None => header.push_str("Exception ignored in: "),
                Some(first_line) => {
                    header.push_wtf8(first_line);
                    header.push_str(": ");
                }
            }
            header.push_wtf8(&objrepr);
            true
        } else if let Some(first_line) = first_line {
            header.push_wtf8(first_line);
            if !first_line.as_bytes().ends_with(b":") {
                header.push_str(":");
            }
            true
        } else if !extra_line.is_empty() {
            header.push_str("Exception ignored in:");
            true
        } else {
            false
        };
        if write_header
            && (!Self::write_bytes_to_file(_roots.get(file_slot), header.as_bytes())
                || !Self::write_bytes_to_file(_roots.get(file_slot), extra_suffix.as_bytes()))
        {
            return;
        }

        w_value = _roots.get(value_slot);
        if !w_value.is_null() && unsafe { pyre_object::is_exception(w_value) } {
            // [3.15-spec] `write_unraisable_exc_file` calls
            // `traceback._print_exception_bltin(exc_value, file)`, which reads
            // the traceback resident on the exception; `error.py
            // write_unraisable_default` calls `traceback.print_exception(t, v,
            // tb)`. The callers standing for `format_unraisable_v` install
            // their traceback before reaching here; the default hook does not.
            if display_through_traceback_module(
                _roots.get(value_slot),
                pyre_object::PY_NULL,
                _roots.get(file_slot),
            ) {
                return;
            }
            let mut buf = Vec::new();
            let _ =
                write_exception_from_parts(&mut buf, _roots.get(value_slot), _roots.get(tb_slot));
            let _ = Self::write_bytes_to_file(_roots.get(file_slot), &buf);
        }
    }

    fn to_exc_kind(&self) -> ExcKind {
        kind_to_exc_kind(self.kind)
    }
}

fn kind_to_exc_kind(kind: PyErrorKind) -> ExcKind {
    match kind {
        PyErrorKind::TypeError => ExcKind::TypeError,
        PyErrorKind::ValueError => ExcKind::ValueError,
        PyErrorKind::ZeroDivisionError => ExcKind::ZeroDivisionError,
        PyErrorKind::NameError => ExcKind::NameError,
        PyErrorKind::UnboundLocalError => ExcKind::UnboundLocalError,
        PyErrorKind::IndexError => ExcKind::IndexError,
        PyErrorKind::KeyError => ExcKind::KeyError,
        PyErrorKind::AttributeError => ExcKind::AttributeError,
        PyErrorKind::RuntimeError => ExcKind::RuntimeError,
        PyErrorKind::StopIteration => ExcKind::StopIteration,
        PyErrorKind::StopAsyncIteration => ExcKind::StopAsyncIteration,
        PyErrorKind::OverflowError => ExcKind::OverflowError,
        PyErrorKind::ArithmeticError => ExcKind::ArithmeticError,
        PyErrorKind::ImportError => ExcKind::ImportError,
        PyErrorKind::ModuleNotFoundError => ExcKind::ModuleNotFoundError,
        PyErrorKind::NotImplementedError => ExcKind::NotImplementedError,
        PyErrorKind::AssertionError => ExcKind::AssertionError,
        PyErrorKind::ReferenceError => ExcKind::ReferenceError,
        PyErrorKind::GeneratorExit => ExcKind::GeneratorExit,
        PyErrorKind::RecursionError => ExcKind::RecursionError,
        // Internal-only marker. If it escapes to object-space conversion,
        // degrade to RuntimeError rather than inventing a new exception type.
        PyErrorKind::BytecodeCorruption => ExcKind::RuntimeError,
        PyErrorKind::OSError => ExcKind::OSError,
        PyErrorKind::FileNotFoundError => ExcKind::FileNotFoundError,
        // DescrMismatch is a control-flow exception caught by
        // GetSetProperty.descr_property_get/set/del. If it ever escapes
        // to user code without being converted to TypeError it surfaces
        // as a TypeError, matching PyPy's eventual descr_call_mismatch.
        PyErrorKind::DescrMismatch => ExcKind::TypeError,
        PyErrorKind::SystemExit => ExcKind::SystemExit,
        PyErrorKind::MemoryError => ExcKind::MemoryError,
        PyErrorKind::SystemError => ExcKind::SystemError,
        PyErrorKind::TraceAbort => ExcKind::RuntimeError,
        PyErrorKind::LookupError => ExcKind::LookupError,
        PyErrorKind::UnicodeError => ExcKind::UnicodeError,
        PyErrorKind::UnicodeDecodeError => ExcKind::UnicodeDecodeError,
        PyErrorKind::UnicodeEncodeError => ExcKind::UnicodeEncodeError,
        PyErrorKind::UnicodeTranslateError => ExcKind::UnicodeTranslateError,
        PyErrorKind::SyntaxError => ExcKind::SyntaxError,
        PyErrorKind::BufferError => ExcKind::BufferError,
        PyErrorKind::EOFError => ExcKind::EOFError,
    }
}

impl PyError {
    /// Build a JIT exception-cell word as a carrier.
    ///
    /// Ordinary [`PyErrorObject`] words keep their carrier. A low-level
    /// exception (`exceptiondata.py get_standard_ll_exc_instance`) is wrapped
    /// into `error.py OperationError` when the catching code converts it.
    ///
    /// # Safety
    /// `value` must name either a live `PyErrorObject` or `W_BaseException`.
    #[inline]
    pub unsafe fn from_exc_cell(value: pyre_object::PyObjectRef) -> PyError {
        if is_pyerror_object(value) {
            PyError::from_raw(value)
        } else {
            unsafe { PyError::from_exc_object(value) }
        }
    }

    /// Create a PyError from a W_BaseException.
    ///
    /// The conversion body is [`pyerror_from_exc_object`]: catching
    /// `OperationError` rebuilds the carrier from `last_exc_value`
    /// (`error_carrier_edges` `land_from_exc_object`), and that helper
    /// is the residual the blackhole native-calls.
    ///
    /// # Safety
    /// `obj` must point to a valid `W_BaseException`.
    pub unsafe fn from_exc_object(obj: PyObjectRef) -> Self {
        unsafe {
            PyError(std::ptr::NonNull::new_unchecked(
                pyerror_from_exc_object(obj) as PyObjectRef,
            ))
        }
    }
}

/// One-word residual-call ABI for [`PyError::from_exc_object`].
///
/// Distinct from [`pyerror_from_exc_object`]'s trampoline: each jitcode's
/// fnaddr is its own function (`bhimpl_inline_call_*` →
/// `cpu.bh_call_*(jitcode.fnaddr)`). [`majit_ir::icf_identity`] keeps
/// MergeFunctions from folding this bridge onto that trampoline.
pub extern "C" fn from_exc_object_method_jit_abi(obj: i64) -> i64 {
    majit_ir::icf_identity!("error::from_exc_object_method_jit_abi");
    unsafe { PyError::from_exc_object(obj as PyObjectRef).raw() as i64 }
}

/// One-word residual-call ABI for [`PyError::key_error_with_key`].
///
/// `bhimpl_inline_call_*` calls `cpu.bh_call_*(jitcode.fnaddr)`; without a
/// bound address the blackhole would interpret the body and reach its
/// `dont_look_inside` allocators, whose addresses are unbound.
pub extern "C" fn key_error_with_key_jit_abi(key: i64) -> i64 {
    majit_ir::icf_identity!("error::key_error_with_key_jit_abi");
    PyError::key_error_with_key(key as PyObjectRef).raw() as i64
}

impl PyError {
    pub fn kind_from_exc(kind: ExcKind) -> PyErrorKind {
        match kind {
            ExcKind::TypeError => PyErrorKind::TypeError,
            ExcKind::ValueError => PyErrorKind::ValueError,
            ExcKind::ZeroDivisionError => PyErrorKind::ZeroDivisionError,
            ExcKind::NameError => PyErrorKind::NameError,
            ExcKind::UnboundLocalError => PyErrorKind::UnboundLocalError,
            ExcKind::IndexError => PyErrorKind::IndexError,
            ExcKind::KeyError => PyErrorKind::KeyError,
            ExcKind::AttributeError => PyErrorKind::AttributeError,
            ExcKind::RuntimeError => PyErrorKind::RuntimeError,
            ExcKind::StopIteration => PyErrorKind::StopIteration,
            ExcKind::StopAsyncIteration => PyErrorKind::StopAsyncIteration,
            ExcKind::OverflowError => PyErrorKind::OverflowError,
            ExcKind::ArithmeticError => PyErrorKind::ArithmeticError,
            ExcKind::ImportError => PyErrorKind::ImportError,
            ExcKind::ModuleNotFoundError => PyErrorKind::ModuleNotFoundError,
            ExcKind::NotImplementedError => PyErrorKind::NotImplementedError,
            ExcKind::AssertionError => PyErrorKind::AssertionError,
            ExcKind::ReferenceError => PyErrorKind::ReferenceError,
            ExcKind::GeneratorExit => PyErrorKind::GeneratorExit,
            ExcKind::RecursionError => PyErrorKind::RecursionError,
            ExcKind::BaseException | ExcKind::Exception => PyErrorKind::RuntimeError,
            ExcKind::OSError => PyErrorKind::OSError,
            ExcKind::FileNotFoundError => PyErrorKind::FileNotFoundError,
            // `pypy/module/exceptions/interp_exceptions.py:418`
            // W_UnicodeError = _new_exception('UnicodeError',
            // W_ValueError, ...).  Each Unicode subclass round-trips
            // through its own PyErrorKind variant so render_exception
            // preserves the exact class.
            ExcKind::UnicodeError => PyErrorKind::UnicodeError,
            ExcKind::UnicodeDecodeError => PyErrorKind::UnicodeDecodeError,
            ExcKind::UnicodeEncodeError => PyErrorKind::UnicodeEncodeError,
            // `pypy/module/exceptions/interp_exceptions.py W_UnicodeTranslateError`
            // W_UnicodeTranslateError — subclass of UnicodeError.
            ExcKind::UnicodeTranslateError => PyErrorKind::UnicodeTranslateError,
            ExcKind::SystemExit => PyErrorKind::SystemExit,
            ExcKind::MemoryError => PyErrorKind::MemoryError,
            ExcKind::SystemError => PyErrorKind::SystemError,
            // `pypy/module/exceptions/interp_exceptions.py:474`
            // W_LookupError = _new_exception('LookupError', W_Exception,
            // ...) — intermediate parent of IndexError / KeyError.
            ExcKind::LookupError => PyErrorKind::LookupError,
            ExcKind::SyntaxError => PyErrorKind::SyntaxError,
            ExcKind::BufferError => PyErrorKind::BufferError,
            ExcKind::EOFError => PyErrorKind::EOFError,
        }
    }

    /// The exception text without the class name.  Rust-constructed
    /// errors carry it in `message`; object-backed errors
    /// (`from_exc_object`) derive it from `exc_object` on demand —
    /// `W_BaseException.descr_str` formats `args_w`, so the args'
    /// `__str__` runs at display time, not at raise time.
    pub fn message_text(&self) -> String {
        let mut this = self.deferred_computed();
        // `has_display_message` is residual and can collect (`display_message`
        // → `%R` → `py_repr_wtf8`); reload the handle before the next read.
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = this.pin(&_roots);
        let has = this.has_display_message();
        this.reload(&_roots, slot);
        if has || this.exc_object.is_null() {
            // Display-side only: `message` is WTF-8 and may hold a lone
            // surrogate, so spend the escape the stream would spend rather
            // than folding it to U+FFFD.  A caller that needs the value
            // itself wants [`message_wtf8`].
            return crate::display::wtf8_display_string(
                this.display_message_buf(),
                "<unprintable>",
            );
        }
        // Infallible Display-side context: a raising `__str__` degrades to
        // the placeholder rather than propagating, and a lone surrogate is
        // backslash-escaped rather than panicking.
        let mut exc = this.exc_object;
        pyre_object::with_roots!(exc => unsafe { crate::display::py_str_display(exc) })
    }

    /// [`message_text`] without the display encode — the text as a value.
    ///
    /// The exception's own `args[0]` is minted from this, so an unpaired
    /// surrogate in a message that names a user string has to survive here;
    /// `message_text` is for the diagnostic streams only.
    pub fn message_wtf8(&self) -> Wtf8Buf {
        let mut this = self.deferred_computed();
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = this.pin(&_roots);
        let has = this.has_display_message();
        this.reload(&_roots, slot);
        if has || this.exc_object.is_null() {
            return this.display_message_buf();
        }
        let mut exc = this.exc_object;
        pyre_object::with_roots!(exc => unsafe { crate::display::py_str_wtf8(exc) })
            .unwrap_or_else(|_| Wtf8Buf::from_string("<unprintable>".to_string()))
    }

    pub fn render_exception(&self) -> String {
        crate::display::wtf8_display_string(self.render_exception_wtf8(), "<unprintable>")
    }

    /// [`render_exception`](Self::render_exception) as the report's own WTF-8,
    /// for a writer assembling a buffer whose sink spends the encode.
    pub(crate) fn render_exception_wtf8(&self) -> Wtf8Buf {
        let name = exc_object_class_name(self.exc_object)
            .or_else(|| {
                if self.w_type.is_null() || unsafe { pyre_object::is_none(self.w_type) } {
                    None
                } else {
                    Some(unsafe { pyre_object::w_type_get_name(self.w_type) }.to_string())
                }
            })
            .unwrap_or_else(|| exc_kind_name(self.to_exc_kind()).to_string());
        let message = self.message_wtf8();
        if message.is_empty() {
            return Wtf8Buf::from_string(name);
        }
        crate::display::wtf8_format!(name, ": ", message)
    }
}

/// `error.py wrap_pos` — a zero position means "unknown" and reads back as
/// `None`; every other value keeps its integer.  `lineno` deliberately skips
/// this: a location-less parser error still reports line 0.
fn wrap_pos(num: i64) -> PyObjectRef {
    if num == 0 {
        pyre_object::w_none()
    } else {
        pyre_object::w_int_new(num)
    }
}

/// Resolve an exception instance's actual Python class name for display.
///
/// `crate::typedef::type` trusts the instance's `w_class`, which the
/// `__new__` wrapper sets to the exact class that was raised — including
/// user subclasses (`class MyErr(ValueError)`) and class-only builtins
/// such as `KeyboardInterrupt` whose `ExcKind` tag degrades to
/// `BaseException`.  Reading the class name here makes the printed header
/// match `type(e).__name__` instead of the coarse kind tag.  Returns
/// `None` for a null pointer or non-exception object so callers fall back
/// to the kind-based name.
fn exc_object_class_name(exc: PyObjectRef) -> Option<String> {
    if exc.is_null() || !unsafe { pyre_object::is_exception(exc) } {
        return None;
    }
    crate::typedef::r#type(exc).map(|tp| unsafe {
        let w_type = tp.as_ptr();
        if !pyre_object::w_type_is_cpython_heaptype(w_type) {
            return pyre_object::w_type_get_name(w_type).to_string();
        }
        let qualname = pyre_object::w_type_get_qualname(w_type).to_string();
        let module = crate::baseobjspace::lookup_in_type(w_type, "__module__")
            .filter(|value| pyre_object::is_str(*value))
            .and_then(|value| {
                crate::baseobjspace::str_utf8_w(value)
                    .ok()
                    .map(str::to_string)
            });
        match module.as_deref() {
            Some(module) if module != "builtins" && module != "__main__" => {
                format!("{module}.{qualname}")
            }
            _ => qualname,
        }
    })
}

impl std::fmt::Display for PyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.render_exception())
    }
}

pub fn write_exception<W: Write>(
    writer: &mut W,
    err: &PyError,
    include_traceback: bool,
) -> std::io::Result<()> {
    if !include_traceback {
        writer.write_all(err.render_exception_wtf8().as_bytes())?;
        return writer.write_all(b"\n");
    }
    if !err.exc_object.is_null() && unsafe { pyre_object::is_exception(err.exc_object) } {
        // The instance carries the whole report: the cause/context chain, the
        // group tree, the notes and the suggestion suffix all hang off it, so
        // render it through the same structured walk `_PyErr_Display` uses
        // rather than re-deriving a flat header here.
        let _roots = pyre_object::gc_roots::push_roots();
        let exc_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(err.exc_object);
        let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
        // `error.py print_app_tb_only` walks the carrier's
        // `_application_traceback`; the structured walk reads the instance,
        // so publish the carrier's interpreter-owned chain there first, as
        // `normalize_exception` does.
        let tb = err.application_traceback();
        if !tb.is_null() && unsafe { crate::pytraceback::is_pytraceback(tb) } {
            unsafe { pyre_object::interp_exceptions::w_exception_set_traceback(exc, tb) };
        }
        let mut context = ExceptionPrintContext::new(exc);
        return write_exception_object_recursive(writer, exc, &mut context);
    }
    // A Rust-side error that never materialised an instance carries no chain,
    // no group and no frame list — only the header.
    writeln!(writer, "Traceback (most recent call last):")?;
    write_traceback_chain(writer, err)?;
    writer.write_all(err.render_exception_wtf8().as_bytes())?;
    writer.write_all(b"\n")
}

/// `pythonrun.c _PyErr_Display`'s first attempt, which runs before the printer
/// [`write_exception_from_parts`] is.  The stdlib renderer is where a report
/// gains what only Python-level code produces: `_find_keyword_typos` rewrites a
/// bare `invalid syntax` into one naming the keyword the author meant, reading
/// the `_metadata` the parser hangs on the exception, and nothing in this file
/// offers that.
///
/// `false` says the module was not reachable, the attribute was absent or not
/// callable, or the call raised -- upstream's `fallback:` label, where the
/// pending failure is dropped and the caller prints the exception itself.  A
/// shutdown that has already taken `traceback` apart arrives as that same
/// `false`, which is what keeps a late report printable at all.
///
/// The traceback is installed on the exception first because that is the only
/// place the stdlib renderer looks for it; [`write_exception_from_parts`]
/// performs the same install, and doing it twice writes the slot once.
///
/// A null `file` is the one-argument call of `_PyErr_Display`; a stream is
/// passed on as the second argument, as `errors.c write_unraisable_exc_file`
/// does with the `sys.stderr` it already wrote the header to.
pub fn display_through_traceback_module(
    exc_value: PyObjectRef,
    exc_tb: PyObjectRef,
    file: PyObjectRef,
) -> bool {
    if exc_value.is_null() || !unsafe { pyre_object::is_exception(exc_value) } {
        return false;
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let exc_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(exc_value);
    let file_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(file);
    if !exc_tb.is_null()
        && !unsafe { pyre_object::is_none(exc_tb) }
        && unsafe { crate::pytraceback::is_pytraceback(exc_tb) }
        && unsafe {
            pyre_object::interp_exceptions::w_exception_get_traceback(
                pyre_object::gc_roots::shadow_stack_get(exc_slot),
            )
            .is_null()
        }
    {
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_traceback(
                pyre_object::gc_roots::shadow_stack_get(exc_slot),
                exc_tb,
            );
        }
    }
    let ec = crate::call::getexecutioncontext();
    let Ok(module) = crate::importing::importhook(
        rustpython_wtf8::Wtf8::new("traceback"),
        pyre_object::PY_NULL,
        pyre_object::PY_NULL,
        0,
        ec,
    ) else {
        return false;
    };
    let module_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(module);
    let Ok(printer) = crate::baseobjspace::getattr_str(
        pyre_object::gc_roots::shadow_stack_get(module_slot),
        "_print_exception_bltin",
    ) else {
        return false;
    };
    if printer.is_null() || !crate::baseobjspace::callable_w(printer) {
        return false;
    }
    let printer_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(printer);
    let exc_value = pyre_object::gc_roots::shadow_stack_get(exc_slot);
    let file = pyre_object::gc_roots::shadow_stack_get(file_slot);
    let args: &[PyObjectRef] = if file.is_null() {
        &[exc_value]
    } else {
        &[exc_value, file]
    };
    let result = crate::baseobjspace::call_function(
        pyre_object::gc_roots::shadow_stack_get(printer_slot),
        args,
    );
    if result.is_null() {
        let _ = crate::call::take_call_error();
        return false;
    }
    true
}

/// CPython 3.14 `_PyErr_Display(file, exc_type, exc_value, exc_tb)` shape used
/// by `_thread._excepthook`.
///
/// `Python/pythonrun.c:_PyErr_Display` installs a supplied traceback only when
/// the exception has none, then displays the traceback resident on the
/// exception.  An existing traceback therefore wins and the one-time
/// installation remains observable through `exc_value.__traceback__`.
pub fn write_exception_from_parts<W: Write>(
    writer: &mut W,
    exc_value: PyObjectRef,
    exc_tb: PyObjectRef,
) -> std::io::Result<()> {
    let _roots = pyre_object::gc_roots::push_roots();
    let exc_value_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(exc_value);
    let exc_tb_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(exc_tb);
    let exc_value = pyre_object::gc_roots::shadow_stack_get(exc_value_slot);
    if exc_value.is_null() || !unsafe { pyre_object::is_exception(exc_value) } {
        if !exc_value.is_null() && unsafe { pyre_object::is_none(exc_value) } {
            return writeln!(writer, "NoneType: None");
        }
        let value_type = crate::typedef::r#type(exc_value)
            .map(|tp| unsafe { pyre_object::w_type_get_name(tp.as_ptr()).to_string() })
            .unwrap_or_else(|| "NULL".to_string());
        return writeln!(
            writer,
            "TypeError: print_exception(): Exception expected for value, {value_type} found"
        );
    }

    let exc_tb = pyre_object::gc_roots::shadow_stack_get(exc_tb_slot);
    if !exc_tb.is_null()
        && !unsafe { pyre_object::is_none(exc_tb) }
        && unsafe { crate::pytraceback::is_pytraceback(exc_tb) }
        && unsafe { pyre_object::interp_exceptions::w_exception_get_traceback(exc_value).is_null() }
    {
        unsafe {
            pyre_object::interp_exceptions::w_exception_set_traceback(exc_value, exc_tb);
        }
    }

    // `lib-python/3/traceback.py TracebackException.__init__`
    // records every visited exception before following cause/context edges.
    // Keep the same set for the complete structured render so cycles terminate
    // and ExceptionGroup leaves share the chain census.
    let exc_value = pyre_object::gc_roots::shadow_stack_get(exc_value_slot);
    let mut context = ExceptionPrintContext::new(exc_value);
    write_exception_object_recursive(writer, exc_value, &mut context)
}

/// Render an uncaught compile-time SyntaxError as the top-level banner
/// (`print_error_text`): the `File "…", line N` header, the offending
/// source line, a caret under the offending column span, and
/// `<Class>: <msg>` (the raw `msg`, not `str(e)`'s `(file, line N)`
/// suffix — the header already carries the location).  There is no
/// traceback frame chain: a malformed source never began executing.
/// Falls back to the plain header when the instance lacks structured
/// location (a location-less codegen error).
pub fn write_syntax_error<W: Write>(writer: &mut W, err: &PyError) -> std::io::Result<()> {
    let exc = err.exc_object;
    if exc.is_null() || !unsafe { pyre_object::is_exception(exc) } {
        writer.write_all(err.render_exception_wtf8().as_bytes())?;
        return writer.write_all(b"\n");
    }
    write_syntax_error_object(writer, exc)
}

fn write_syntax_error_object<W: Write>(writer: &mut W, exc: PyObjectRef) -> std::io::Result<()> {
    let _roots = pyre_object::gc_roots::push_roots();
    let exc_slot = pyre_object::gc_roots::shadow_stack_len();
    let exc = pyre_object::gc_roots::pin_root(exc);
    let attr = |name: &str| {
        let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
        crate::baseobjspace::syntax_error_attr(exc, name)
    };
    // `filename` is the compiled file's own name, so it carries whatever
    // surrogate escapes the filesystem encoding produced, and `msg` may quote
    // it.  Both go out as the report's own WTF-8; the sink spends the
    // `backslashreplace` encode.
    let wtf8_of = |w: PyObjectRef| -> Option<Wtf8Buf> {
        (!w.is_null() && unsafe { pyre_object::is_str(w) })
            .then(|| unsafe { pyre_object::w_str_get_wtf8(w) }.to_owned())
    };
    // Code points in a WTF-8 byte run: every byte that is not a continuation
    // byte starts one, and a lone surrogate is a single three-byte run, so it
    // counts as the one column the caret arithmetic treats it as.
    let code_point_len = |bytes: &[u8]| bytes.iter().filter(|b| (*b & 0xC0) != 0x80).count();
    let int_of = |w: PyObjectRef| -> Option<i64> {
        (!w.is_null() && unsafe { pyre_object::is_int(w) })
            .then(|| unsafe { pyre_object::intobject::w_int_get_value(w) })
    };
    // `traceback.py _format_syntax_error`: the header goes out whenever the
    // instance carries a line number, with the filename rendered through
    // `str()` -- a `bytes` filename shows as `b'…'` -- and `<string>` standing
    // in for one that is falsy. Without a line number there is no header and
    // the filename becomes a ` (…)` suffix on the message line instead.
    //
    // Each read below takes the attribute off the pinned exception again
    // rather than holding one reference across a call that re-enters Python.
    let filename_is_set = {
        let w = attr("filename");
        !w.is_null() && !unsafe { pyre_object::is_none(w) }
    };
    let filename_is_truthy =
        filename_is_set && crate::baseobjspace::is_true(attr("filename")).unwrap_or(true);
    let filename_text = filename_is_set.then(|| {
        unsafe { crate::py_str_wtf8(attr("filename")) }
            .unwrap_or_else(|_| Wtf8Buf::from_string(String::new()))
    });
    let lineno = int_of(attr("lineno"));
    let mut filename_suffix = None;
    if let Some(lineno) = lineno {
        let shown = match (&filename_text, filename_is_truthy) {
            (Some(text), true) => text.as_bytes(),
            _ => b"<string>".as_slice(),
        };
        writer.write_all(b"  File \"")?;
        writer.write_all(shown)?;
        writeln!(writer, "\", line {lineno}")?;
    } else {
        filename_suffix = filename_text;
    }
    if let Some(text) = wtf8_of(attr("text")) {
        // A constructor-supplied `text` is any str, so it may hold a lone
        // surrogate even though a compiled line cannot.  It goes out as the
        // report's own WTF-8 like the filename above; the trims below cut only
        // ASCII, which leaves the run well-formed.
        let bytes = text.as_bytes();
        let end = bytes.len()
            - bytes
                .iter()
                .rev()
                .take_while(|b| **b == b'\n' || **b == b'\r')
                .count();
        let raw = &bytes[..end];
        let lead_bytes = raw.iter().take_while(|b| b.is_ascii_whitespace()).count();
        let shown = &raw[lead_bytes..];
        let lead = code_point_len(&raw[..lead_bytes]);
        writer.write_all(b"    ")?;
        writer.write_all(shown)?;
        writer.write_all(b"\n")?;
        if let Some(offset) = int_of(attr("offset")).filter(|&offset| offset > 0) {
            // Traceback formatting treats the stored columns as display
            // columns and clamps malformed constructor-supplied offsets to
            // the displayed line.  Offsets at or below zero suppress the
            // marker entirely.
            let displayed_len = code_point_len(raw);
            let display_col = |offset: i64| ((offset as usize) - 1).min(displayed_len);
            let start_col = display_col(offset);
            let end_col = int_of(attr("end_offset"))
                .filter(|&e| e >= offset)
                .map_or(start_col, display_col);
            let caret_start = start_col.saturating_sub(lead);
            let caret_len = end_col.saturating_sub(start_col).max(1);
            let mut caret = String::from("    ");
            caret.push_str(&" ".repeat(caret_start));
            caret.push_str(&"^".repeat(caret_len));
            writeln!(writer, "{caret}")?;
        }
    }
    let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
    let name = exc_object_class_name(exc).unwrap_or_else(|| "SyntaxError".to_string());
    match wtf8_of(attr("msg")) {
        Some(msg) if !msg.is_empty() => {
            write!(writer, "{name}: ")?;
            writer.write_all(msg.as_bytes())?;
        }
        _ => write!(writer, "{name}")?,
    }
    if let Some(suffix) = filename_suffix {
        writer.write_all(b" (")?;
        writer.write_all(suffix.as_bytes())?;
        writer.write_all(b")")?;
    }
    writer.write_all(b"\n")
}

/// Emit `write_syntax_error` through the mediated stderr seam, mirroring
/// `eprint_exception`.
pub fn eprint_syntax_error(err: &PyError) {
    let mut buf: Vec<u8> = Vec::new();
    let _ = write_syntax_error(&mut buf, err);
    emit_report_to_host_stderr(&buf);
}

/// `lib-python/3/traceback.py _ExceptionPrintContext` and
/// `:1468-1565 TracebackException.format` state.  CPython shares one visited
/// set across the complete cause/context/ExceptionGroup tree.
struct ExceptionPrintContext {
    seen: HashSet<usize>,
    exception_group_depth: usize,
    need_close: bool,
}

impl ExceptionPrintContext {
    fn new(exc: PyObjectRef) -> Self {
        let mut seen = HashSet::new();
        seen.insert(pyre_object::gc_hook::gc_id(exc as usize));
        Self {
            seen,
            exception_group_depth: 0,
            need_close: false,
        }
    }
}

fn write_exception_object_recursive<W: Write>(
    writer: &mut W,
    exc: PyObjectRef,
    context: &mut ExceptionPrintContext,
) -> std::io::Result<()> {
    // `TracebackException.__init__` uses an explicit queue for chain capture.
    // Keep the same non-recursive shape so an application-created chain cannot
    // consume the native Rust stack.  Store shadow-stack slot indices, not raw
    // GC pointers: formatting calls arbitrary `__str__` / attribute code.
    let _roots = pyre_object::gc_roots::push_roots();
    let first_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(exc);
    let mut chain: Vec<(usize, Option<&'static str>)> = Vec::new();
    let mut current_slot = first_slot;
    loop {
        let current = pyre_object::gc_roots::shadow_stack_get(current_slot);
        let cause = unsafe { pyre_object::interp_exceptions::w_exception_get_cause(current) };
        let cause_slot = pin_unseen_exception(cause, context);
        let (older_slot, banner) = if let Some(cause_slot) = cause_slot {
            (
                Some(cause_slot),
                Some("\nThe above exception was the direct cause of the following exception:\n\n"),
            )
        } else {
            let current = pyre_object::gc_roots::shadow_stack_get(current_slot);
            let suppress = unsafe {
                pyre_object::interp_exceptions::w_exception_get_suppress_context(current)
            };
            let previous =
                unsafe { pyre_object::interp_exceptions::w_exception_get_context(current) };
            if !suppress {
                if let Some(previous_slot) = pin_unseen_exception(previous, context) {
                    (
                        Some(previous_slot),
                        Some(
                            "\nDuring handling of the above exception, another exception occurred:\n\n",
                        ),
                    )
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            }
        };
        chain.push((current_slot, banner));
        match older_slot {
            Some(slot) => current_slot = slot,
            None => break,
        }
    }

    for (slot, banner) in chain.into_iter().rev() {
        if let Some(banner) = banner {
            emit_exception_text(writer, banner.as_bytes(), context, b'|')?;
        }
        if let Some(exceptions) = exception_group_item_slots(slot) {
            write_exception_group(writer, slot, exceptions, context)?;
        } else {
            write_plain_exception_object(writer, slot, context)?;
        }
    }
    Ok(())
}

fn pin_unseen_exception(
    candidate: PyObjectRef,
    context: &mut ExceptionPrintContext,
) -> Option<usize> {
    if candidate.is_null() || unsafe { pyre_object::is_none(candidate) } {
        return None;
    }
    let slot = pyre_object::gc_roots::shadow_stack_len();
    let candidate = pyre_object::gc_roots::pin_root(candidate);
    let identity = pyre_object::gc_hook::gc_id(candidate as usize);
    context.seen.insert(identity).then_some(slot)
}

fn write_plain_exception_object<W: Write>(
    writer: &mut W,
    exc_slot: usize,
    context: &ExceptionPrintContext,
) -> std::io::Result<()> {
    let mut rendered = Vec::new();
    let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
    let tb = unsafe { pyre_object::interp_exceptions::w_exception_get_traceback(exc) };
    if !tb.is_null() {
        writeln!(rendered, "Traceback (most recent call last):")?;
        write_traceback_chain_from_tb(&mut rendered, tb)?;
    }
    let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
    if unsafe { pyre_object::interp_exceptions::w_exception_get_kind(exc) } == ExcKind::SyntaxError
    {
        write_syntax_error_object(&mut rendered, exc)?;
    } else {
        rendered.write_all(render_rooted_exc_object_wtf8(exc_slot).as_bytes())?;
        rendered.write_all(b"\n")?;
    }
    let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
    write_exception_notes(&mut rendered, exc)?;
    emit_exception_text(writer, &rendered, context, b'|')
}

fn exception_group_item_slots(exc_slot: usize) -> Option<Vec<usize>> {
    let base_group = crate::builtins::lookup_exc_class("BaseExceptionGroup")?;
    let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
    if !crate::baseobjspace::isinstance(exc, base_group).ok()? {
        return None;
    }
    let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
    let exceptions = crate::baseobjspace::getattr_str(exc, "exceptions").ok()?;
    let tuple_slot = pyre_object::gc_roots::shadow_stack_len();
    let exceptions = pyre_object::gc_roots::pin_root(exceptions);
    if !unsafe { pyre_object::is_tuple(exceptions) } {
        return None;
    }
    let len = unsafe { pyre_object::w_tuple_len(exceptions) };
    let mut slots = Vec::with_capacity(len);
    for index in 0..len {
        let exceptions = pyre_object::gc_roots::shadow_stack_get(tuple_slot);
        let child = unsafe { pyre_object::w_tuple_getitem(exceptions, index as i64) }?;
        let child_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(child);
        slots.push(child_slot);
    }
    Some(slots)
}

fn write_exception_group<W: Write>(
    writer: &mut W,
    exc_slot: usize,
    exceptions: Vec<usize>,
    context: &mut ExceptionPrintContext,
) -> std::io::Result<()> {
    const MAX_GROUP_WIDTH: usize = 15;
    const MAX_GROUP_DEPTH: usize = 10;

    if context.exception_group_depth > MAX_GROUP_DEPTH {
        return emit_exception_text(writer, b"... (max_group_depth is 10)\n", context, b'|');
    }
    let is_toplevel = context.exception_group_depth == 0;
    if is_toplevel {
        context.exception_group_depth += 1;
    }

    let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
    let tb = unsafe { pyre_object::interp_exceptions::w_exception_get_traceback(exc) };
    if !tb.is_null() {
        emit_exception_text(
            writer,
            b"Exception Group Traceback (most recent call last):\n",
            context,
            if is_toplevel { b'+' } else { b'|' },
        )?;
        let mut traceback = Vec::new();
        write_traceback_chain_from_tb(&mut traceback, tb)?;
        emit_exception_text(writer, &traceback, context, b'|')?;
    }

    let mut header = Vec::new();
    header.write_all(render_rooted_exc_object_wtf8(exc_slot).as_bytes())?;
    header.write_all(b"\n")?;
    let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
    write_exception_notes(&mut header, exc)?;
    emit_exception_text(writer, &header, context, b'|')?;

    let shown = exceptions.len().min(MAX_GROUP_WIDTH);
    let count = if exceptions.len() > MAX_GROUP_WIDTH {
        shown + 1
    } else {
        shown
    };
    for child_slot in exceptions.iter().take(shown) {
        let child = pyre_object::gc_roots::shadow_stack_get(*child_slot);
        context
            .seen
            .insert(pyre_object::gc_hook::gc_id(child as usize));
    }
    context.need_close = false;
    for index in 0..count {
        let last = index + 1 == count;
        if last {
            context.need_close = true;
        }
        let truncated = index >= MAX_GROUP_WIDTH;
        let title = if truncated {
            "...".to_string()
        } else {
            (index + 1).to_string()
        };
        writeln!(
            writer,
            "{}{}+---------------- {title} ----------------",
            " ".repeat(2 * context.exception_group_depth),
            if index == 0 { "+-" } else { "  " },
        )?;
        context.exception_group_depth += 1;
        if truncated {
            let remaining = exceptions.len() - MAX_GROUP_WIDTH;
            let suffix = if remaining == 1 { "" } else { "s" };
            emit_exception_text(
                writer,
                format!("and {remaining} more exception{suffix}\n").as_bytes(),
                context,
                b'|',
            )?;
        } else {
            let child = pyre_object::gc_roots::shadow_stack_get(exceptions[index]);
            write_exception_object_recursive(writer, child, context)?;
        }
        if last && context.need_close {
            writeln!(
                writer,
                "{}+------------------------------------",
                " ".repeat(2 * context.exception_group_depth)
            )?;
            context.need_close = false;
        }
        context.exception_group_depth -= 1;
    }

    if is_toplevel {
        debug_assert_eq!(context.exception_group_depth, 1);
        context.exception_group_depth = 0;
    }
    Ok(())
}

fn emit_exception_text<W: Write>(
    writer: &mut W,
    bytes: &[u8],
    context: &ExceptionPrintContext,
    margin: u8,
) -> std::io::Result<()> {
    let mut prefix = vec![b' '; 2 * context.exception_group_depth];
    if context.exception_group_depth != 0 {
        prefix.extend_from_slice(&[margin, b' ']);
    }
    for line in bytes.split_inclusive(|byte| *byte == b'\n') {
        writer.write_all(&prefix)?;
        writer.write_all(line)?;
    }
    Ok(())
}

/// `Lib/traceback.py:_format_final_exc_line` notes block — each entry of
/// `e.__notes__` is printed on its own line after the exception
/// header.  Notes are stored in the exception's instance dict as a
/// list of strings by `BaseException.add_note` (PEP 678).
fn write_exception_notes<W: Write>(writer: &mut W, exc: PyObjectRef) -> std::io::Result<()> {
    if exc.is_null() || !unsafe { pyre_object::is_exception(exc) } {
        return Ok(());
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let exc_slot = pyre_object::gc_roots::shadow_stack_len();
    let exc = pyre_object::gc_roots::pin_root(exc);
    let notes = match crate::baseobjspace::getattr_str(exc, "__notes__") {
        Ok(v) if !v.is_null() => v,
        Ok(_) => return Ok(()),
        Err(err) if err.kind == PyErrorKind::AttributeError => return Ok(()),
        Err(mut err) => {
            // `traceback.py TracebackException.__init__` preserves
            // failures raised by a custom `__notes__` descriptor as a
            // synthetic note instead of silently discarding the diagnostic.
            let err_obj = err.to_exc_object();
            let _ = pyre_object::gc_roots::pin_root(err_obj);
            let err_obj = pyre_object::gc_roots::shadow_stack_get(
                pyre_object::gc_roots::shadow_stack_len() - 1,
            );
            let rendered = unsafe { crate::display::py_repr_wtf8(err_obj) }
                .unwrap_or_else(|_| Wtf8Buf::from_string("<exception repr() failed>".to_string()));
            writer.write_all(b"Ignored error getting __notes__: ")?;
            writer.write_all(rendered.as_bytes())?;
            return writer.write_all(b"\n");
        }
    };
    let notes_slot = pyre_object::gc_roots::shadow_stack_len();
    let notes = pyre_object::gc_roots::pin_root(notes);
    let is_list = unsafe { crate::baseobjspace::isinstance_list_w(notes) };
    let is_tuple = unsafe {
        pyre_object::is_tuple(notes)
            || crate::typedef::gettypefor(&pyre_object::TUPLE_TYPE).is_some_and(|tuple_type| {
                crate::baseobjspace::isinstance_w(notes, tuple_type.as_ptr())
            })
    };
    let is_sequence = is_list || is_tuple || notes_is_abc_sequence(notes_slot);
    if is_sequence
        && !unsafe { crate::baseobjspace::isinstance_str_w(notes) }
        && !unsafe { crate::baseobjspace::isinstance_bytes_w(notes) }
    {
        let mut item_slots = Vec::new();
        if is_list || is_tuple {
            let len = if is_list {
                unsafe { pyre_object::w_list_len(notes) }
            } else {
                unsafe { pyre_object::w_tuple_len(notes) }
            } as i64;
            for i in 0..len {
                let notes = pyre_object::gc_roots::shadow_stack_get(notes_slot);
                let item = if is_list {
                    unsafe { pyre_object::w_list_getitem(notes, i) }
                } else {
                    unsafe { pyre_object::w_tuple_getitem(notes, i) }
                }
                .unwrap_or(pyre_object::PY_NULL);
                if !item.is_null() {
                    let item_slot = pyre_object::gc_roots::shadow_stack_len();
                    let _ = pyre_object::gc_roots::pin_root(item);
                    item_slots.push(item_slot);
                }
            }
        } else {
            let notes = pyre_object::gc_roots::shadow_stack_get(notes_slot);
            if let Ok(items) = crate::builtins::collect_iterable(notes) {
                for item in items {
                    let item_slot = pyre_object::gc_roots::shadow_stack_len();
                    let _ = pyre_object::gc_roots::pin_root(item);
                    item_slots.push(item_slot);
                }
            }
        }
        for item_slot in item_slots {
            let item = pyre_object::gc_roots::shadow_stack_get(item_slot);
            let s = unsafe { crate::display::py_str_wtf8(item) }
                .unwrap_or_else(|_| Wtf8Buf::from_string("<unprintable note>".to_string()));
            for line in s.as_bytes().split(|byte| *byte == b'\n') {
                writer.write_all(line)?;
                writer.write_all(b"\n")?;
            }
        }
        return Ok(());
    }
    let notes = pyre_object::gc_roots::shadow_stack_get(notes_slot);
    let rendered = unsafe { crate::display::py_repr_wtf8(notes) }
        .unwrap_or_else(|_| Wtf8Buf::from_string("<exception repr() failed>".to_string()));
    writer.write_all(rendered.as_bytes())?;
    writer.write_all(b"\n")
}

fn notes_is_abc_sequence(notes_slot: usize) -> bool {
    let module = crate::importing::get_sys_module("collections.abc").or_else(|| {
        crate::importing::importhook(
            rustpython_wtf8::Wtf8::new("collections.abc"),
            pyre_object::w_none(),
            pyre_object::w_none(),
            0,
            crate::call::take_last_exec_ctx(),
        )
        .ok()?;
        crate::importing::get_sys_module("collections.abc")
    });
    let Some(module) = module else {
        return false;
    };
    let Ok(sequence) = crate::baseobjspace::getattr_str(module, "Sequence") else {
        return false;
    };
    let sequence_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(sequence);
    let notes = pyre_object::gc_roots::shadow_stack_get(notes_slot);
    let sequence = pyre_object::gc_roots::shadow_stack_get(sequence_slot);
    crate::baseobjspace::isinstance(notes, sequence).unwrap_or(false)
}

fn render_rooted_exc_object_wtf8(exc_slot: usize) -> Wtf8Buf {
    let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
    if exc.is_null() || !unsafe { pyre_object::is_exception(exc) } {
        return Wtf8Buf::from_string("<no exception>".to_string());
    }
    let name = exc_object_class_name(exc).unwrap_or_else(|| {
        let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
        let kind = unsafe { pyre_object::interp_exceptions::w_exception_get_kind(exc) };
        exc_kind_name(kind).to_string()
    });
    let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
    let msg = unsafe {
        crate::display::py_str_wtf8(exc)
            .unwrap_or_else(|_| Wtf8Buf::from_string("<exception str() failed>".to_string()))
    };
    let mut rendered = Wtf8Buf::from_string(name);
    if !msg.as_bytes().is_empty() {
        rendered.push_str(": ");
        rendered.push_wtf8(&msg);
    }
    if let Some(suffix) = exception_suggestion(exc_slot) {
        rendered.push_str(&suffix);
    }
    rendered
}

pub const MAX_SUGGESTION_CANDIDATES: usize = 750;
const MAX_SUGGESTION_STRING_SIZE: usize = 40;
const SUGGESTION_MOVE_COST: usize = 2;
const SUGGESTION_CASE_COST: usize = 1;

fn dict_string_keys(dict: PyObjectRef, names: &mut Vec<String>) {
    if dict.is_null() || !unsafe { pyre_object::is_dict(dict) } {
        return;
    }
    for (key, _) in unsafe { pyre_object::w_dict_items(dict) } {
        if unsafe { pyre_object::is_str(key) } {
            // A name carrying a lone surrogate has no `&str` view, and the
            // distance below is computed over `char`s.  Drop it from the
            // candidate set rather than reading it as UTF-8.
            if let Some(name) = unsafe { pyre_object::w_str_get_value_opt(key) } {
                names.push(name.to_string());
            }
        }
    }
}

fn suggestion_distance(a: &str, b: &str, max_cost: usize) -> usize {
    // `levenshtein_distance` reads each name through `PyUnicode_AsUTF8AndSize`
    // and indexes the buffer it gets, so every length and every position here
    // is a UTF-8 byte.  Measuring code points instead moves the ratio cutoff
    // and the distance itself for any name outside ASCII, which is a different
    // ranking rather than the same one in other units.
    let mut a: &[u8] = a.as_bytes();
    let mut b: &[u8] = b.as_bytes();
    if a == b {
        return 0;
    }
    // Trim away common affixes.
    while a.first() == b.first() && !a.is_empty() {
        a = &a[1..];
        b = &b[1..];
    }
    while a.last() == b.last() && !a.is_empty() {
        a = &a[..a.len() - 1];
        b = &b[..b.len() - 1];
    }
    if a.is_empty() || b.is_empty() {
        return SUGGESTION_MOVE_COST * (a.len() + b.len());
    }
    if a.len() > MAX_SUGGESTION_STRING_SIZE || b.len() > MAX_SUGGESTION_STRING_SIZE {
        return max_cost + 1;
    }
    if b.len() < a.len() {
        std::mem::swap(&mut a, &mut b);
    }
    if (b.len() - a.len()) * SUGGESTION_MOVE_COST > max_cost {
        return max_cost + 1;
    }
    let mut row: Vec<usize> = (1..=a.len())
        .map(|index| index * SUGGESTION_MOVE_COST)
        .collect();
    let mut result = 0;
    for (bindex, bbyte) in b.iter().enumerate() {
        let mut distance = bindex * SUGGESTION_MOVE_COST;
        result = distance;
        let mut minimum = usize::MAX;
        for (index, abyte) in a.iter().enumerate() {
            // `_substitution_cost` folds case over ASCII alone, so a pair that
            // differs only outside that range costs a full move.
            let case_equal = abyte.eq_ignore_ascii_case(bbyte);
            let substitute = distance
                + if abyte == bbyte {
                    0
                } else if case_equal {
                    SUGGESTION_CASE_COST
                } else {
                    SUGGESTION_MOVE_COST
                };
            distance = row[index];
            result = (result.min(distance) + SUGGESTION_MOVE_COST).min(substitute);
            row[index] = result;
            minimum = minimum.min(result);
        }
        if minimum > max_cost {
            return max_cost + 1;
        }
    }
    result
}

pub fn best_suggestion(candidates: &[String], wrong_name: &str) -> Option<String> {
    if candidates.len() >= MAX_SUGGESTION_CANDIDATES {
        return None;
    }
    // The ratio cutoff below is `_Py_CalculateSuggestions`', which sizes each
    // name by the UTF-8 buffer `PyUnicode_AsUTF8AndSize` returned for it.
    let wrong_len = wrong_name.len();
    // No candidate has been measured yet, so nothing caps the first one but
    // its own ratio test below.  A name longer than `MAX_SUGGESTION_STRING_SIZE`
    // is not rejected here: `suggestion_distance` applies that limit to what is
    // left after the common affixes are trimmed, so a long name still matches a
    // candidate it mostly shares.
    let mut best_distance = usize::MAX;
    let mut suggestion = None;
    for candidate in candidates {
        if candidate == wrong_name {
            continue;
        }
        let candidate_len = candidate.len();
        // No more than 1/3 of the involved characters should need changed.
        let mut max_distance = (candidate_len + wrong_len + 3) * SUGGESTION_MOVE_COST / 6;
        // Don't take matches we've already beaten.
        max_distance = max_distance.min(best_distance.saturating_sub(1));
        let distance = suggestion_distance(wrong_name, candidate, max_distance);
        if distance > max_distance {
            continue;
        }
        if suggestion.is_none() || distance < best_distance {
            suggestion = Some(candidate.clone());
            best_distance = distance;
        }
    }
    suggestion
}

fn traceback_last_frame(tb: PyObjectRef) -> Option<*mut crate::pyframe::PyFrame> {
    if tb.is_null() {
        return None;
    }
    let tb_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(tb);
    let mut current = pyre_object::gc_roots::shadow_stack_get(tb_slot);
    let mut last = pyre_object::PY_NULL;
    while !current.is_null() && unsafe { crate::pytraceback::is_pytraceback(current) } {
        last = current;
        current = unsafe { crate::pytraceback::w_pytraceback_get_w_next(current) };
    }
    if last.is_null() {
        return None;
    }
    let frame = unsafe { crate::pytraceback::w_pytraceback_get_frame(last) };
    (!frame.is_null()).then_some(frame)
}

fn traceback_self_is(tb: PyObjectRef, obj: PyObjectRef) -> bool {
    if obj.is_null() {
        return false;
    }
    let obj_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(obj);
    let Some(frame) = traceback_last_frame(tb) else {
        return false;
    };
    let anchor = crate::eval::FrameAnchor::new(unsafe { &mut *frame });
    let Ok(locals) = unsafe { &mut *anchor.live() }.getdictscope() else {
        return false;
    };
    let locals_slot = pyre_object::gc_roots::shadow_stack_len();
    let locals = pyre_object::gc_roots::pin_root(locals);
    let Some(self_obj) = (unsafe { pyre_object::w_dict_getitem_str(locals, "self") }) else {
        return false;
    };
    let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
    std::ptr::eq(self_obj, obj)
}

fn object_dir_strings(obj: PyObjectRef) -> Option<Vec<String>> {
    if obj.is_null() || unsafe { pyre_object::is_none(obj) } {
        return None;
    }
    let slot = pyre_object::gc_roots::shadow_stack_len();
    let obj = pyre_object::gc_roots::pin_root(obj);
    let names = crate::builtins::builtin_dir(&[obj]).ok()?;
    let names_slot = pyre_object::gc_roots::shadow_stack_len();
    let names = pyre_object::gc_roots::pin_root(names);
    let items = crate::builtins::collect_iterable(names).ok()?;
    Some(
        items
            .into_iter()
            .filter(|item| unsafe { pyre_object::is_str(*item) })
            .filter_map(|item| {
                unsafe { pyre_object::w_str_get_wtf8(item).as_str() }
                    .ok()
                    .map(str::to_owned)
            })
            .collect(),
    )
}

fn stdlib_module_name(name: &str) -> bool {
    let Some(sys) = crate::importing::get_interpreter_sys_module() else {
        return false;
    };
    let Ok(names) = crate::baseobjspace::getattr_str(sys, "stdlib_module_names") else {
        return false;
    };
    if !unsafe { pyre_object::is_set_or_frozenset(names) } {
        return false;
    }
    let names_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(names);
    let name = pyre_object::w_str_new_managed(name);
    let name_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(name);
    let names = pyre_object::gc_roots::shadow_stack_get(names_slot);
    let name = pyre_object::gc_roots::shadow_stack_get(name_slot);
    crate::baseobjspace::contains(names, name).unwrap_or(false)
}

/// `traceback.py:1096-1114,1601-1684` enhanced error messages.
fn exception_suggestion(exc_slot: usize) -> Option<String> {
    let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
    let kind = unsafe { pyre_object::interp_exceptions::w_exception_get_kind(exc) };
    let wrong = match kind {
        ExcKind::ImportError => unsafe {
            pyre_object::interp_exceptions::w_exception_get_import_name_from(exc)
        },
        ExcKind::NameError | ExcKind::AttributeError => unsafe {
            pyre_object::interp_exceptions::w_exception_get_name(exc)
        },
        _ => return None,
    };
    if wrong.is_null()
        || unsafe { pyre_object::is_none(wrong) }
        || !unsafe { pyre_object::is_str(wrong) }
    {
        return None;
    }
    // The distance below is computed over `char`s, so a name carrying a lone
    // surrogate has nothing to compare; answer no suggestion instead of
    // reading it as UTF-8.
    let wrong_name = unsafe { pyre_object::w_str_get_value_opt(wrong) }?.to_string();
    let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
    let tb = unsafe { pyre_object::interp_exceptions::w_exception_get_traceback(exc) };
    let tb_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(tb);
    let suggestion = match kind {
        ExcKind::AttributeError => {
            let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
            let obj = unsafe { pyre_object::interp_exceptions::w_exception_get_attr_obj(exc) };
            let obj_slot = pyre_object::gc_roots::shadow_stack_len();
            let obj = pyre_object::gc_roots::pin_root(obj);
            object_dir_strings(obj).and_then(|mut names| {
                let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
                let tb = pyre_object::gc_roots::shadow_stack_get(tb_slot);
                if !wrong_name.starts_with('_') && !traceback_self_is(tb, obj) {
                    names.retain(|name| !name.starts_with('_'));
                }
                best_suggestion(&names, &wrong_name)
            })
        }
        ExcKind::ImportError => {
            let exc = pyre_object::gc_roots::shadow_stack_get(exc_slot);
            let module_name = unsafe { pyre_object::interp_exceptions::w_exception_get_name(exc) };
            let module_name =
                if module_name.is_null() || !unsafe { pyre_object::is_str(module_name) } {
                    None
                } else {
                    unsafe { pyre_object::w_str_get_value_opt(module_name) }
                };
            match module_name {
                None => None,
                Some(module_name) => {
                    let module_name = module_name.to_string();
                    crate::importing::get_sys_module(&module_name)
                        .or_else(|| {
                            crate::importing::importhook(
                                rustpython_wtf8::Wtf8::new(module_name.as_str()),
                                pyre_object::w_none(),
                                pyre_object::w_none(),
                                0,
                                crate::call::take_last_exec_ctx(),
                            )
                            .ok()
                        })
                        .and_then(object_dir_strings)
                        .and_then(|mut names| {
                            if !wrong_name.starts_with('_') {
                                names.retain(|name| !name.starts_with('_'));
                            }
                            best_suggestion(&names, &wrong_name)
                        })
                }
            }
        }
        ExcKind::NameError => {
            let frame = traceback_last_frame(pyre_object::gc_roots::shadow_stack_get(tb_slot))?;
            let anchor = crate::eval::FrameAnchor::new(unsafe { &mut *frame });
            let mut names = Vec::new();
            if let Ok(locals) = unsafe { &mut *anchor.live() }.getdictscope() {
                let locals_slot = pyre_object::gc_roots::shadow_stack_len();
                let locals = pyre_object::gc_roots::pin_root(locals);
                dict_string_keys(locals, &mut names);
                if let Some(self_obj) = unsafe { pyre_object::w_dict_getitem_str(locals, "self") } {
                    let self_slot = pyre_object::gc_roots::shadow_stack_len();
                    let self_obj = pyre_object::gc_roots::pin_root(self_obj);
                    if crate::baseobjspace::getattr_str(self_obj, &wrong_name).is_ok() {
                        return Some(format!(". Did you mean: 'self.{wrong_name}'?"));
                    }
                }
            }
            let frame = unsafe { &*anchor.live() };
            dict_string_keys(frame.get_w_globals(), &mut names);
            let frame = unsafe { &*anchor.live() };
            dict_string_keys(frame.fget_f_builtins(), &mut names);
            best_suggestion(&names, &wrong_name)
        }
        _ => None,
    };
    let mut suffix = suggestion.map(|value| format!(". Did you mean: '{value}'?"));
    if kind == ExcKind::NameError && stdlib_module_name(&wrong_name) {
        let import = format!("Did you forget to import '{wrong_name}'?");
        match suffix.as_mut() {
            Some(text) => text.push_str(&format!(" Or {import}")),
            None => suffix = Some(format!(". {import}")),
        }
    }
    suffix
}

/// `pypy/interpreter/error.py print_app_tb_only` parity —
/// walk the chained `PyTraceback` head→tail (outermost → innermost)
/// and print each frame as `File "<path>", line N, in <name>` plus the
/// source line.  Silently no-ops when `err.exc_object` is null, the
/// traceback slot is empty, or the source file can't be read.
fn write_traceback_chain<W: Write>(writer: &mut W, err: &PyError) -> std::io::Result<()> {
    let tb = err.application_traceback();
    if !tb.is_null() {
        return write_traceback_chain_from_tb(writer, tb);
    }
    if err.exc_object.is_null() {
        return Ok(());
    }
    write_traceback_chain_from_exc(writer, err.exc_object)
}

fn write_traceback_chain_from_exc<W: Write>(
    writer: &mut W,
    exc: PyObjectRef,
) -> std::io::Result<()> {
    if exc.is_null() || !unsafe { pyre_object::is_exception(exc) } {
        return Ok(());
    }
    let tb = unsafe { pyre_object::interp_exceptions::w_exception_get_traceback(exc) };
    write_traceback_chain_from_tb(writer, tb)
}

/// `traceback.py:_RECURSIVE_CUTOFF` — a frame repeating the same
/// `(filename, lineno, name)` is printed at most this many times before the
/// rest collapse into a single `[Previous line repeated N more times]`.
const RECURSIVE_CUTOFF: usize = 3;

/// `traceback.py:StackSummary.format` collapse line, emitted when a run of
/// identical frames just ended (or the walk finished on one).  A run at or
/// below the cutoff was printed in full and needs no marker.
fn write_repeated_frames<W: Write>(writer: &mut W, count: usize) -> std::io::Result<()> {
    if count <= RECURSIVE_CUTOFF {
        return Ok(());
    }
    let count = count - RECURSIVE_CUTOFF;
    let plural = if count > 1 { "s" } else { "" };
    writeln!(
        writer,
        "  [Previous line repeated {count} more time{plural}]"
    )
}

fn write_traceback_chain_from_tb<W: Write>(
    writer: &mut W,
    mut tb: PyObjectRef,
) -> std::io::Result<()> {
    let _roots = pyre_object::gc_roots::push_roots();
    // `StackSummary.format` dedup state: the previous frame's identity and how
    // many consecutive frames have carried it.
    let mut last: Option<(Vec<u8>, Option<i64>, rustpython_wtf8::Wtf8Buf)> = None;
    let mut repeats: usize = 0;
    while !tb.is_null() {
        let tb_slot = pyre_object::gc_roots::shadow_stack_len();
        tb = pyre_object::gc_roots::pin_root(tb);
        let current_tb = pyre_object::gc_roots::shadow_stack_get(tb_slot);
        if !unsafe { crate::pytraceback::is_pytraceback(current_tb) } {
            break;
        }
        let w_code = unsafe { crate::pytraceback::w_pytraceback_frame_pycode(current_tb) };
        let code_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_code);
        let w_code = pyre_object::gc_roots::shadow_stack_get(code_slot);
        // `FrameSummary.lineno` is whatever `tb_lineno` answered, `None`
        // included: the node is still printed, with `None` where the line
        // would go and with no source line under it, because `_set_lines`
        // returns early for a summary that has no line to read.
        let lineno = unsafe { crate::pytraceback::w_pytraceback_get_lineno(current_tb) };
        let lasti = unsafe { crate::pytraceback::w_pytraceback_get_lasti(current_tb) };
        let unknown_name = || {
            let mut name = rustpython_wtf8::Wtf8Buf::new();
            name.push_str("<unknown>");
            name
        };
        let (filename, funcname, location) = if w_code.is_null() {
            (b"<unknown>".to_vec(), unknown_name(), None)
        } else {
            // `w_code` is `self.frame.pycode` (`pytraceback.py`); the inner
            // `CodeObject` lives as long as the frame — and therefore the
            // traceback — is reachable.
            let code_obj = unsafe { crate::w_code_get_ptr(w_code) };
            if code_obj.is_null() {
                (b"<unknown>".to_vec(), unknown_name(), None)
            } else {
                let code = unsafe { &*code_obj };
                // `lasti` is a byte offset; `locations` is indexed by
                // instruction. The `< 0` sentinel is not an offset.
                let location = if lasti < 0 {
                    None
                } else {
                    usize::try_from(lasti / 2)
                        .ok()
                        .and_then(|index| crate::pycode::code_locations(code).get(index))
                        .map(|(start, end)| {
                            (
                                start.line.get(),
                                end.line.get(),
                                start.character_offset.get().saturating_sub(1),
                                end.character_offset.get().saturating_sub(1),
                            )
                        })
                };
                let w_name = unsafe { crate::pycode::w_code_name_obj(w_code) };
                let mut funcname = rustpython_wtf8::Wtf8Buf::new();
                if w_name.is_null() {
                    funcname.push_str("<unknown>");
                } else {
                    funcname.push_wtf8(unsafe { pyre_object::w_str_get_wtf8(w_name) });
                }
                (
                    unsafe { crate::pycode::code_filename_bytes(w_code) },
                    funcname,
                    location,
                )
            }
        };
        let key = (filename, lineno, funcname);
        if last.as_ref() != Some(&key) {
            write_repeated_frames(writer, repeats)?;
            last = Some(key.clone());
            repeats = 0;
        }
        repeats += 1;
        if repeats > RECURSIVE_CUTOFF {
            let current_tb = pyre_object::gc_roots::shadow_stack_get(tb_slot);
            tb = unsafe { crate::pytraceback::w_pytraceback_get_w_next(current_tb) };
            continue;
        }
        let (filename, lineno, funcname) = key;
        let shown_lineno = lineno.map_or_else(|| String::from("None"), |line| line.to_string());
        // The name is *reported* as the text it decodes to, with the same error
        // handler that read it off the filesystem, so a byte with no UTF-8
        // spelling reaches the stream as its escape.  Writing the raw bytes
        // instead would leave the report a mix of those bytes and the WTF-8
        // around them, which no sink can encode as a whole.  Opening the source
        // still wants the bytes, which `filename` keeps.
        let shown_filename = crate::gateway::fsdecode_filename_wtf8(&filename);
        writer.write_all(b"  File \"")?;
        writer.write_all(shown_filename.as_bytes())?;
        writer.write_all(b"\", line ")?;
        writer.write_all(shown_lineno.as_bytes())?;
        writer.write_all(b", in ")?;
        writer.write_all(funcname.as_bytes())?;
        writer.write_all(b"\n")?;
        // `FrameSummary._set_lines` collects every line the failing
        // instruction spans, so a statement written across several lines (a
        // class body, a multi-line call) shows all of them, dedented by the
        // indentation they share.
        if let Some((start_line, end_line, _, _)) = location
            && lineno.and_then(|line| usize::try_from(line).ok()) == Some(start_line)
            && end_line > start_line
        {
            let span: Vec<String> = (start_line..=end_line)
                .map(|n| {
                    frame_source_line(tb_slot, &filename, n as i64)
                        .map_or(String::new(), |l| l.trim_end().to_string())
                })
                .collect();
            if !span.iter().all(|line| line.trim().is_empty()) {
                for line in dedent_lines(&span) {
                    writeln!(writer, "    {line}")?;
                }
            }
        } else if let Some(line) =
            lineno.and_then(|line| frame_source_line(tb_slot, &filename, line))
        {
            let raw_line = line.trim_end_matches(['\n', '\r']);
            let shown_line = raw_line.trim_start();
            writeln!(writer, "    {shown_line}")?;

            if let Some((start_line, end_line, start_col, end_col)) = location
                && lineno.and_then(|line| usize::try_from(line).ok()) == Some(start_line)
                && end_line == start_line
                && end_col > start_col
                && start_col <= raw_line.len()
                && end_col <= raw_line.len()
                && raw_line.is_char_boundary(start_col)
                && raw_line.is_char_boundary(end_col)
            {
                let lead = raw_line.len() - shown_line.len();
                let anchors = traceback_anchors(raw_line, start_col, end_col);
                // `traceback.py:_should_show_carets` — a plain caret span covering
                // the whole stripped line (nothing but whitespace before the start
                // or after the end, and no binary-op/subscript sub-anchor) carries
                // no information, so it is suppressed. A `<name> = <call>(…)` or
                // `return <call>(…)` whose call value exactly covers the span is
                // likewise suppressed even though it has a call sub-anchor.
                let before_ws_only = raw_line
                    .get(..start_col)
                    .unwrap_or("")
                    .trim_start()
                    .is_empty();
                let after_ws_only = raw_line.get(end_col..).unwrap_or("").trim_end().is_empty();
                let full_line_call = spawns_full_line_call(
                    shown_line,
                    start_col.saturating_sub(lead),
                    end_col.saturating_sub(lead),
                );
                if !full_line_call && (anchors.is_some() || !before_ws_only || !after_ws_only) {
                    let mut caret_line = String::from("    ");
                    caret_line.push_str(&" ".repeat(start_col.saturating_sub(lead)));
                    for col in start_col..end_col {
                        let marker = if let Some((lo, hi)) = anchors {
                            if (lo..hi).contains(&col) { '^' } else { '~' }
                        } else {
                            '^'
                        };
                        caret_line.push(marker);
                    }
                    writeln!(writer, "{caret_line}")?;
                }
            }
        }
        let current_tb = pyre_object::gc_roots::shadow_stack_get(tb_slot);
        tb = unsafe { crate::pytraceback::w_pytraceback_get_w_next(current_tb) };
    }
    write_repeated_frames(writer, repeats)
}

/// `textwrap.dedent` — drop the longest leading-whitespace prefix shared by
/// every non-blank line; whitespace-only lines normalise to empty.
fn dedent_lines(lines: &[String]) -> Vec<String> {
    let mut prefix: Option<&str> = None;
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let indent = &line[..line.len() - line.trim_start().len()];
        prefix = Some(match prefix {
            None => indent,
            Some(common) => {
                let shared = common
                    .bytes()
                    .zip(indent.bytes())
                    .take_while(|(a, b)| a == b)
                    .count();
                &common[..shared]
            }
        });
    }
    let prefix = prefix.unwrap_or("");
    lines
        .iter()
        .map(|line| {
            if line.trim().is_empty() {
                String::new()
            } else {
                line[prefix.len()..].to_string()
            }
        })
        .collect()
}

/// `traceback.py:_should_show_carets` special case: a `<name> = <call>(…)` or
/// `return <call>(…)` statement whose call value exactly spans the failing
/// instruction (byte offsets `seg_start..seg_end` into `line`, the already-
/// dedented source line). Such a caret would merely re-underline the whole
/// right-hand side, so it is suppressed.
fn spawns_full_line_call(line: &str, seg_start: usize, seg_end: usize) -> bool {
    let Ok(parsed) = parser::parse_module(line) else {
        return false;
    };
    let body = &parsed.syntax().body;
    let [stmt] = body.as_slice() else {
        return false;
    };
    let call = match stmt {
        ast::Stmt::Assign(assign) => {
            if assign.targets.len() != 1
                || !matches!(assign.targets.first(), Some(ast::Expr::Name(_)))
                || !matches!(assign.value.as_ref(), ast::Expr::Call(_))
            {
                return false;
            }
            assign.value.range()
        }
        ast::Stmt::Return(ret) => match ret.value.as_deref() {
            Some(ast::Expr::Call(call)) if matches!(call.func.as_ref(), ast::Expr::Name(_)) => {
                call.range()
            }
            _ => return false,
        },
        _ => return false,
    };
    call.start().to_usize() == seg_start && call.end().to_usize() == seg_end
}

/// Return the secondary-marker span used by `traceback.py` for an expression.
fn traceback_anchors(raw_line: &str, start_col: usize, end_col: usize) -> Option<(usize, usize)> {
    let segment = raw_line.get(start_col..end_col)?;
    let wrapped = format!("(\n{segment}\n)");
    let parsed = parser::parse_expression(&wrapped).ok()?;
    let expr = parsed.syntax().body.as_ref();

    let map_offset = |offset: usize| {
        offset
            .checked_sub(2)
            .and_then(|offset| offset.checked_add(start_col))
            .map(|offset| offset.clamp(start_col, end_col))
    };
    let map_range = |lo: usize, hi: usize| {
        let lo = map_offset(lo)?;
        let hi = map_offset(hi)?;
        (lo < hi).then_some((lo, hi))
    };

    match expr {
        ast::Expr::BinOp(bin_op) => {
            let left_end = bin_op.left.range().end().to_usize();
            let right_start = bin_op.right.range().start().to_usize();
            if left_end > right_start || right_start > wrapped.len() {
                return None;
            }
            let between = wrapped.as_bytes().get(left_end..right_start)?;
            let op_relative = between
                .iter()
                .position(|byte| !byte.is_ascii_whitespace() && *byte != b')')?;
            let op_start = left_end.checked_add(op_relative)?;
            let mut op_end = op_start;
            while op_end < right_start {
                let byte = *wrapped.as_bytes().get(op_end)?;
                if byte.is_ascii_whitespace()
                    || byte == b')'
                    || byte.is_ascii_alphanumeric()
                    || byte == b'_'
                {
                    break;
                }
                op_end = op_end.checked_add(1)?;
            }
            map_range(op_start, op_end)
        }
        ast::Expr::Subscript(subscript) => map_range(
            subscript.value.range().end().to_usize(),
            expr.range().end().to_usize(),
        ),
        ast::Expr::Call(call) => map_range(
            call.func.range().end().to_usize(),
            expr.range().end().to_usize(),
        ),
        _ => None,
    }
}

/// `FrameSummary._set_lines` — the filename-keyed `linecache.getline` first
/// and, for a synthetic `<…>` name, the code-keyed `_getline_from_code`
/// fallback that reaches a source published by `linecache._register_code`
/// (the `-c` command and the interactive prompt, neither of which has a file).
///
/// The code object is read back off the traceback rooted at `tb_slot` rather
/// than passed in: the filesystem lookup runs first and can collect, so a
/// pointer captured ahead of it would not survive.
fn frame_source_line(tb_slot: usize, filename: &[u8], lineno: i64) -> Option<String> {
    if let Some(line) = read_source_line(filename, lineno) {
        return Some(line);
    }
    if filename.first() != Some(&b'<') {
        return None;
    }
    let w_code = unsafe {
        crate::pytraceback::w_pytraceback_frame_pycode(pyre_object::gc_roots::shadow_stack_get(
            tb_slot,
        ))
    };
    if w_code.is_null() {
        return None;
    }
    read_registered_source_line(w_code, lineno)
}

/// `linecache._getline_from_code` — the `_interactive_cache` entry a
/// `_register_code` call published for this code object, or `None` when there
/// is none.  The entry carries its lines with the trailing newline, which both
/// callers already trim.
///
/// `sys.modules` is only consulted, never imported into: the cache is empty
/// unless something already imported `linecache` to register a source, so an
/// absent module is an empty cache — and rendering a traceback must not run an
/// import.
fn read_registered_source_line(w_code: PyObjectRef, lineno: i64) -> Option<String> {
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_code);
    let code_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let linecache = crate::importing::get_sys_module("linecache")?;
    let _ = pyre_object::gc_roots::pin_root(linecache);
    let linecache_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    // Each allocation can collect, so every operand is rooted before the next
    // one is built rather than left in a temporary.
    let _ = pyre_object::gc_roots::pin_root(pyre_object::w_int_new(lineno));
    let lineno_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let getline = crate::baseobjspace::getattr_str(
        pyre_object::gc_roots::shadow_stack_get(linecache_slot),
        "_getline_from_code",
    )
    .ok()?;
    let _ = pyre_object::gc_roots::pin_root(getline);
    let getline_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let line = crate::call::call_function_impl_result(
        pyre_object::gc_roots::shadow_stack_get(getline_slot),
        &[
            pyre_object::gc_roots::shadow_stack_get(code_slot),
            pyre_object::gc_roots::shadow_stack_get(lineno_slot),
        ],
    )
    .ok()?;
    let line = crate::baseobjspace::text_w(line).ok()?;
    (!line.is_empty()).then(|| line.to_string())
}

/// Open `filename` and return its `lineno`-th line (1-indexed).  Returns
/// `None` for synthetic / unreadable sources — matches PyPy's silent
/// `linecache.getline` fallback at `error.py`.
///
/// The name arrives as the filesystem bytes the code object carries, because
/// `linecache.getline` is handed `co_filename` itself: a path spelling a byte
/// with no UTF-8 form still has to open the file it names, which the lossy
/// spelling no longer does.
fn read_source_line(filename: &[u8], lineno: i64) -> Option<String> {
    if lineno <= 0 || filename.is_empty() || filename.first() == Some(&b'<') {
        return None;
    }
    #[cfg(all(feature = "host_env", unix))]
    let path = {
        use std::os::unix::ffi::OsStrExt;
        std::path::Path::new(std::ffi::OsStr::from_bytes(filename))
    };
    // Elsewhere the platform has no bytes spelling of a path, so a name that is
    // not valid UTF-8 simply does not resolve.
    #[cfg(all(feature = "host_env", not(unix)))]
    let lossy = String::from_utf8_lossy(filename);
    #[cfg(all(feature = "host_env", not(unix)))]
    let path = std::path::Path::new(lossy.as_ref());
    #[cfg(feature = "host_env")]
    {
        // Read through the import machinery's source provider, not std::fs:
        // under sandbox that routes the read through the seam to the controller
        // VFS, so a guest-controlled traceback path cannot leak a host file.
        // On wasm32 the provider is the embedder's — the host-FS bridge for the
        // native-host build, `NullSourceProvider` in a browser — so the same
        // call renders the offending line wherever one is actually reachable.
        let bytes = crate::importing::read_source_bytes(path).ok()?;
        // `linecache` opens with `tokenize.open`, so the BOM and the PEP 263
        // cookie decide the encoding; a plain UTF-8 read drops the whole line
        // for a file declaring anything else.  The name reaches the decode only
        // to report a failure this caller discards, so the lossy spelling of a
        // path with no UTF-8 form is enough there.
        let content = crate::compile::decode_source_bytes(
            &bytes,
            &crate::gateway::fsdecode_filename_wtf8(filename),
            false,
        )
        .ok()?;
        content
            .lines()
            .nth((lineno - 1) as usize)
            .map(|s| s.to_string())
    }
    #[cfg(not(feature = "host_env"))]
    {
        // Sandbox-intentional: PyPy's `error.py linecache.getline`
        // also returns silently when the source can't be read; with
        // host_env off the interpreter must not reach `std::fs`
        // directly, so we treat every source as unreadable and let the
        // traceback render `^^^` markers without the offending line.
        let _ = (filename, lineno);
        None
    }
}

/// Write a rendered report to the host's stderr, spending the encode the
/// stream object would have.
///
/// A report is assembled as WTF-8 throughout, which is what `sys.stderr.write`
/// takes: a lone surrogate reaches the stream as itself and its
/// `errors='backslashreplace'` decides how it is spelled, exactly as
/// `PyErr_Display` leaves that to the stream.  A raw fd has no codec behind it,
/// so a caller writing to one owes that encode itself -- putting the WTF-8
/// bytes straight on the stream would emit a sequence that is not valid UTF-8.
pub(crate) fn emit_report_to_host_stderr(buf: &[u8]) {
    match rustpython_wtf8::Wtf8::from_bytes(buf) {
        Some(report) => {
            let text = crate::display::wtf8_display_string(report.to_wtf8_buf(), "<unprintable>");
            crate::host_seam::emit_stderr(text.as_bytes());
        }
        // Every writer into the buffer emits WTF-8, so this is a byte none of
        // them put there.  Read it the way a filesystem name is read, then
        // spend the same encode the arm above does: the byte survives as its
        // escape, and this sink and the `sys.stderr` sink agree on the report.
        None => {
            let decoded = crate::gateway::fsdecode_filename_wtf8(buf);
            let text = crate::display::wtf8_display_string(decoded, "<unprintable>");
            crate::host_seam::emit_stderr(text.as_bytes());
        }
    }
}

/// `display_exception`'s `stderr = sys.stderr` — the banner lines its failure
/// arm prints go to the stream the application configured, not to the host seam
/// beneath it.  A stream set to `None` disables the report the way
/// `PyErr_Display` does; only a missing `sys` or a failing lookup falls through
/// to the seam, because treating the two alike leaks the write past a
/// configured sink.
pub(crate) fn emit_report_to_sys_stderr(buf: &[u8]) {
    let stream = crate::importing::get_interpreter_sys_module()
        .and_then(|sys| crate::baseobjspace::getattr_str(sys, "stderr").ok());
    let Some(stream) = stream else {
        emit_report_to_host_stderr(buf);
        return;
    };
    if stream.is_null() || unsafe { pyre_object::is_none(stream) } {
        return;
    }
    // The write runs Python, so the stream is published and read back from its
    // slot: a Rust local would still name the address it had before the
    // allocation below moved the object.
    let _roots = pyre_object::gc_roots::push_roots();
    let sp = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(stream);
    // Every caller passes a literal this file holds, so the bytes are
    // well-formed WTF-8; the lossy read is the last resort for a byte no writer
    // put there.
    let w_text = match rustpython_wtf8::Wtf8::from_bytes(buf) {
        Some(text) => pyre_object::w_str_from_wtf8_managed(text.to_wtf8_buf()),
        None => pyre_object::w_str_new_managed(&String::from_utf8_lossy(buf)),
    };
    let _ = pyre_object::gc_roots::pin_root(w_text);
    let text_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    // Read the stream and text back after that allocation, not before it.
    let result = crate::baseobjspace::call_method(
        pyre_object::gc_roots::shadow_stack_get(sp),
        "write",
        &[pyre_object::gc_roots::shadow_stack_get(text_slot)],
    );
    if result.is_null() {
        let _ = crate::call::take_call_error();
        emit_report_to_host_stderr(buf);
    }
}

/// `originalexcepthook` for an exception a Rust caller holds: `sys.excepthook`'s
/// default is the renderer that reaches the live `sys.stderr`, and
/// `display_exception` hands it each report its failure arm prints.  A hook that
/// cannot render leaves the host seam as the last sink, which is where a report
/// with nowhere else to go belongs.
fn report_through_default_excepthook(failure: &mut PyError) {
    let roots = pyre_object::gc_roots::push_roots();
    let failure_slot = failure.pin(&roots);
    let exc = failure.to_exc_object();
    failure.reload(&roots, failure_slot);
    if exc.is_null() {
        eprint_exception(failure, true);
        return;
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let sp = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(exc);
    let w_type =
        crate::baseobjspace::exception_getclass(pyre_object::gc_roots::shadow_stack_get(sp));
    let _ = pyre_object::gc_roots::pin_root(if w_type.is_null() {
        pyre_object::w_none()
    } else {
        w_type
    });
    let w_tb = unsafe {
        pyre_object::interp_exceptions::w_exception_get_traceback(
            pyre_object::gc_roots::shadow_stack_get(sp),
        )
    };
    unsafe { crate::pytraceback::mark_traceback_escaped(w_tb) };
    let _ = pyre_object::gc_roots::pin_root(if w_tb.is_null() {
        pyre_object::w_none()
    } else {
        w_tb
    });
    let reported = crate::builtins::sys_excepthook(&[
        pyre_object::gc_roots::shadow_stack_get(sp + 1),
        pyre_object::gc_roots::shadow_stack_get(sp),
        pyre_object::gc_roots::shadow_stack_get(sp + 2),
    ]);
    failure.reload(&roots, failure_slot);
    if reported.is_err() {
        eprint_exception(failure, true);
    }
}

/// `pythonrun.c _PyErr_Print` for a caller holding the exception rather than
/// the thread's indicator: every top-level run reports through `sys.excepthook`,
/// so an application's own hook is what reports the failure it was installed
/// for, and the default hook is what carries the report to the stdlib renderer
/// -- which is where a `SyntaxError` gains the misspelled-keyword suggestion
/// that no printer in this file produces.
///
/// `false` says there was no hook to reach, which is `_PyErr_PrintEx`'s
/// `sys.excepthook is missing` arm, and the caller prints the exception itself.
/// A hook that runs and fails is reported here instead: the failure and the
/// original both go through the default hook, which is `display_exception`'s
/// `originalexcepthook`, so this answers `true` and the caller prints nothing.
pub fn print_exception_via_excepthook(err: &mut PyError) -> bool {
    let Some(sys) = crate::importing::get_interpreter_sys_module() else {
        return false;
    };
    let _roots = pyre_object::gc_roots::push_roots();
    let err_slot = err.pin(&_roots);
    let sys_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(sys);
    // Materialising the instance is what gives the hook something to report.
    // `pin_root` is a safepoint; `expand_pop_roots` reloads the carrier
    // before it is read again. Each of the three arguments is pinned as it
    // is taken.
    err.reload(&_roots, err_slot);
    let exc = err.to_exc_object();
    if exc.is_null() {
        return false;
    }
    let exc_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(exc);
    let w_type =
        crate::baseobjspace::exception_getclass(pyre_object::gc_roots::shadow_stack_get(exc_slot));
    let type_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(if w_type.is_null() {
        pyre_object::w_none()
    } else {
        w_type
    });
    let w_tb = unsafe {
        pyre_object::interp_exceptions::w_exception_get_traceback(
            pyre_object::gc_roots::shadow_stack_get(exc_slot),
        )
    };
    unsafe { crate::pytraceback::mark_traceback_escaped(w_tb) };
    let tb_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(if w_tb.is_null() {
        pyre_object::w_none()
    } else {
        w_tb
    });
    // `app_main.py display_exception` sets the sys.last_xxx attributes before
    // it resolves the hook, so a hook that inspects them -- a post-mortem
    // debugger is the reason they exist -- finds the exception it was handed.
    // `last_exc` names the exception itself and the three beside it are the
    // triple that predates it, as `PyErr_PrintEx` stores them.  A store that
    // fails leaves that one name alone.
    for (name, slot) in [
        ("last_exc", exc_slot),
        ("last_type", type_slot),
        ("last_value", exc_slot),
        ("last_traceback", tb_slot),
    ] {
        let stored = crate::baseobjspace::setattr_str(
            pyre_object::gc_roots::shadow_stack_get(sys_slot),
            name,
            pyre_object::gc_roots::shadow_stack_get(slot),
        );
        drop(stored);
    }
    // `display_exception` resolves the hook only once those stores are in
    // place, so a `sys` whose attribute lookup runs Python -- a module class
    // with its own `__getattribute__` -- reads the names already written.
    // A missing name is a hook that is not there; `None` is a hook that is,
    // and calling it is what reports it.
    let Ok(hook) = crate::baseobjspace::getattr_str(
        pyre_object::gc_roots::shadow_stack_get(sys_slot),
        "excepthook",
    ) else {
        return false;
    };
    if hook.is_null() {
        return false;
    }
    let hook_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(hook);
    let arguments = [
        pyre_object::gc_roots::shadow_stack_get(type_slot),
        pyre_object::gc_roots::shadow_stack_get(exc_slot),
        pyre_object::gc_roots::shadow_stack_get(tb_slot),
    ];
    let reported = crate::call::call_function_impl_result(
        pyre_object::gc_roots::shadow_stack_get(hook_slot),
        &arguments,
    );
    if let Err(mut failure) = reported {
        // `display_exception`'s `except BaseException` arm: the hook is named
        // as the thing that failed and its own report follows, both on the live
        // `sys.stderr` the arm reads -- an application that replaced the stream
        // is where its diagnostics belong, and the host seam beneath it would
        // miss a capture buffer entirely.
        let failure_slot = failure.pin(&_roots);
        emit_report_to_sys_stderr(b"Error calling sys.excepthook:\n");
        failure.reload(&_roots, failure_slot);
        report_through_default_excepthook(&mut failure);
        emit_report_to_sys_stderr(b"\nOriginal exception was:\n");
        // The arm falls out of the `try` into `originalexcepthook(etype,
        // evalue, etraceback)`, so the original is reported from here onto that
        // same stream.  Leaving it to the caller would split one report across
        // two sinks, because the caller's printer writes to the seam.
        if crate::builtins::sys_excepthook(&[
            pyre_object::gc_roots::shadow_stack_get(type_slot),
            pyre_object::gc_roots::shadow_stack_get(exc_slot),
            pyre_object::gc_roots::shadow_stack_get(tb_slot),
        ])
        .is_err()
        {
            err.reload(&_roots, err_slot);
            eprint_exception(err, true);
        }
        return true;
    }
    true
}

pub fn eprint_exception(err: &PyError, include_traceback: bool) {
    // Buffer then emit through the host_seam so the traceback rides the same
    // mediated stderr as sys.stderr under sandbox (raw fd 2 would bypass the
    // controller / corrupt nothing but escape the seam).
    let mut buf: Vec<u8> = Vec::new();
    let _ = write_exception(&mut buf, err, include_traceback);
    emit_report_to_host_stderr(&buf);
}

/// `app_main.py handle_sys_exit` — `exitcode = e.code`; `None` exits
/// 0; otherwise `int(exitcode)`, and a value `int()` rejects is printed to
/// stderr with exit status 1. `e.code` itself is `args[0]` for a 1-arg raise
/// and the whole args tuple otherwise (`interp_exceptions.py descr_init
/// W_SystemExit.descr_init`). A `SystemExit` with no object behind it has no
/// `code` attribute beyond the class default `None`, i.e. a success exit.
///
/// Lives here rather than in a launcher because pyre has two of them —
/// `pyrex` and the wasm `run_python` entry — and both terminate on the same
/// rule.
pub fn system_exit_code(err: &PyError) -> i32 {
    let exc = err.exc_object;
    if exc.is_null() {
        return 0;
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let exc_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(exc);
    let code_name = pyre_object::unicodeobject::intern_str_value("code");
    let pair = pyre_object::gc_roots::pin_roots(&[
        pyre_object::gc_roots::shadow_stack_get(exc_slot),
        code_name,
    ]);
    let mut code = match crate::getattr(
        pyre_object::gc_roots::shadow_stack_get(pair),
        pyre_object::gc_roots::shadow_stack_get(pair + 1),
    ) {
        Ok(c) => c,
        Err(_) => return 1,
    };
    if unsafe { pyre_object::is_none(code) } {
        return 0;
    }
    // `pylifecycle.c _Py_HandleSystemExit` tests `PyLong_Check(exc)` — there is
    // no `int()` coercion, so a float or any other non-integer code is printed
    // rather than converted.
    if unsafe { pyre_object::is_int_or_long(code) } {
        // `exitcode = (int)PyLong_AsLong(exc)`: a value too wide for a machine
        // word leaves the -1 `PyLong_AsLong` returns on overflow, and the
        // narrowing to `int` is a plain truncation. So `SystemExit(10**100)`
        // and `SystemExit(-1)` both exit 255.
        return crate::baseobjspace::int_w(code).unwrap_or(-1) as i32;
    }
    // `pylifecycle.c _Py_HandleSystemExit` writes the code object through
    // `sys.stderr`, so the message spends that stream's codec and its
    // `backslashreplace` handler: under `PYTHONIOENCODING=latin-1`,
    // `sys.exit("h\xe9")` reaches the descriptor as `h\xe9` rather than as the
    // utf-8 spelling of it.
    if let Ok(text) = pyre_object::with_roots!(code => unsafe { crate::py_str_wtf8(code) }) {
        let mut buf = text.as_bytes().to_vec();
        buf.push(b'\n');
        if pyre_object::with_roots!(code => PyError::write_to_sys_stderr(&buf)) {
            return 1;
        }
    }
    // The host's stderr has no codec behind it, so a stream that is missing or
    // refuses the write leaves the text to spend a `backslashreplace` encode
    // here instead.
    let text = unsafe { crate::display::py_str_display(code) };
    crate::host_seam::emit_stderr(format!("{text}\n").as_bytes());
    1
}

/// pypy/interpreter/error.py `ClearedOpErr`.
///
/// ```python
/// class ClearedOpErr:
///     def __init__(self, space):
///         self.operr = OperationError(space.w_None, space.w_None)
/// ```
///
/// Both halves are `space.w_None`, so the cleared carrier names no exception
/// at all — it is the value "nothing is being handled", not an error.  Here
/// that is `w_None` in the exception slot: `normalize_exception` refuses it, so
/// a sentinel that escaped cannot be reported as a raised exception.  The
/// `kind` tag has no "no exception" spelling and is never read while the slot
/// holds `w_None`.
pub fn get_cleared_operation_error(_space: PyObjectRef) -> OperationError {
    let _ = _space;
    let mut operr = PyError::from_type_and_value(pyre_object::w_none(), pyre_object::w_none());
    operr.set_w_type(pyre_object::w_none());
    operr.set_exc_object(pyre_object::w_none());
    operr.set_attach_tb(false);
    operr
}

/// pypy/interpreter/error.py `get_converted_unexpected_exception`.
///
/// ```python
/// except KeyboardInterrupt:
///     return OperationError(space.w_KeyboardInterrupt, space.w_None)
/// except MemoryError:
///     return OperationError(space.w_MemoryError, space.w_None)
/// except rstackovf.StackOverflow as e:
///     rstackovf.check_stack_overflow()
///     return oefmt(space.w_RecursionError, "maximum recursion depth exceeded")
/// except RuntimeError:   # not on top of py.py
///     return OperationError(space.w_RuntimeError, space.w_None)
/// except:
///     return OperationError(space.w_SystemError, space.newtext(
///         "unexpected internal exception (please report a bug): %r%s"
///         % (e, extra)))
/// ```
///
/// Sorts `e` by RPython exception class the way that `try`/`except` chain
/// does. An escaping `rffi.MemoryError` is `OperationError(w_MemoryError, w_None)`.
/// Under sandbox a `SandboxError` is that class (`rsandbox.reraise_error`):
/// `Memory`/`Runtime` become `OperationError(w_MemoryError/w_RuntimeError, w_None)`;
/// every other class falls through to the `except:` SystemError arm.
///
/// `@jit.dont_look_inside` (`error.py get_converted_unexpected_exception`).
#[majit_macros::dont_look_inside]
pub fn get_converted_unexpected_exception(
    _space: PyObjectRef,
    error: &(dyn std::error::Error + 'static),
) -> OperationError {
    let _ = _space;
    let none_value = |kind: PyErrorKind| {
        PyError::from_type_and_value(
            pyre_object::interp_exceptions::lookup_exc_class_for_kind(kind_to_exc_kind(kind)),
            pyre_object::w_none(),
        )
    };
    if error
        .downcast_ref::<majit_rlib::rffi::MemoryError>()
        .is_some()
    {
        return none_value(PyErrorKind::MemoryError);
    }
    #[cfg(all(unix, feature = "sandbox"))]
    if let Some(err) = error.downcast_ref::<majit_rlib::rsandbox::SandboxError>() {
        let kind = match err {
            majit_rlib::rsandbox::SandboxError::Memory => Some(PyErrorKind::MemoryError),
            majit_rlib::rsandbox::SandboxError::Runtime => Some(PyErrorKind::RuntimeError),
            _ => None,
        };
        if let Some(kind) = kind {
            return none_value(kind);
        }
    }
    let name = {
        if error
            .downcast_ref::<majit_rlib::rstruct::error::StructError>()
            .is_some()
        {
            "StructError"
        } else if error
            .downcast_ref::<majit_rlib::rstruct::error::StructOverflowError>()
            .is_some()
        {
            "StructOverflowError"
        } else {
            #[cfg(all(unix, feature = "sandbox"))]
            {
                error
                    .downcast_ref::<majit_rlib::rsandbox::SandboxError>()
                    .map(majit_rlib::rsandbox::SandboxError::rpython_exception_class_name)
                    .unwrap_or("Exception")
            }
            #[cfg(not(all(unix, feature = "sandbox")))]
            {
                "Exception"
            }
        }
    };
    let addr = error as *const dyn std::error::Error as *const () as usize;
    let repr = format!("<{name} object at 0x{addr:x}>");
    // `debug_print_traceback` / `pypy_debug_traceback_print`: dump the traceback
    // recorded at the raise (`debug_traceback.h` `PYPY_DEBUG_RECORD_TRACEBACK`
    // / `pypy_debug_tracebacks`) without interrupting the program. Take it so a
    // later error never reprints it; `force_capture` only if none was recorded.
    // `rsandbox` (and the process-global slot) is unix-only; other targets
    // have no recorded raise to take.
    let traceback = {
        #[cfg(unix)]
        {
            majit_rlib::rsandbox::take_recorded_traceback(name)
                .unwrap_or_else(std::backtrace::Backtrace::force_capture)
        }
        #[cfg(not(unix))]
        {
            std::backtrace::Backtrace::force_capture()
        }
    };
    let dump = format!("{traceback}\n");
    #[cfg(all(unix, feature = "sandbox"))]
    {
        let _ = majit_rlib::rsandbox::writeall_not_sandboxed(2, dump.as_bytes());
    }
    #[cfg(not(all(unix, feature = "sandbox")))]
    {
        let _ = std::io::Write::write_all(&mut std::io::stderr(), dump.as_bytes());
    }
    PyError::new(
        crate::PyErrorKind::SystemError,
        format!(
            "unexpected internal exception (please report a bug): {repr}; internal traceback was dumped to stderr"
        ),
    )
}

const INVALID_FORMAT_STRING: &str =
    "invalid format string (only %8, %N, %R, %S, %T, %d or %s supported)";

/// pypy/interpreter/error.py `decompose_valuefmt`.
///
/// Every format code has a literal part on each side, so a format string that
/// ends in one still contributes a trailing empty part. `_compute_value`
/// relies on that — it walks the parts and the formats in lockstep — and
/// `get_operrcls2` asserts the resulting relationship.
pub fn decompose_valuefmt(valuefmt: &str) -> (Vec<String>, Vec<String>) {
    const FMTS: &str = "8NRSTds";

    let mut strings = Vec::new();
    let mut formats = Vec::new();
    let mut current = String::new();

    let mut iter = valuefmt.chars();
    while let Some(ch) = iter.next() {
        if ch == '%' {
            match iter.next() {
                Some('%') => current.push('%'),
                Some(spec) if FMTS.contains(spec) => {
                    strings.push(std::mem::take(&mut current));
                    formats.push(spec.to_string());
                }
                // Upstream raises `ValueError` here, but `oefmt` is
                // `@specialize.arg(1)`: `valuefmt` is a constant per call site
                // and the class this feeds is built during translation, so the
                // raise aborts the build rather than a running program.  A
                // panic is that same "this call site is malformed" report at
                // the earliest point this port can make it.
                Some(_) | None => {
                    panic!("{INVALID_FORMAT_STRING}")
                }
            }
        } else {
            current.push(ch);
        }
    }

    // Unconditionally, so `"%s"`-terminated formats keep the empty tail part
    // that makes `strings` one longer than `formats`.
    strings.push(current);

    assert!(!formats.is_empty(), "unsupported: no % command found");
    (strings, formats)
}

pub fn get_operrcls2(valuefmt: &str) -> (PyObjectRef, Vec<String>) {
    let (strings, formats) = decompose_valuefmt(valuefmt);
    assert_eq!(strings.len(), formats.len() + 1);
    (std::ptr::null_mut(), strings)
}

pub fn get_operr_class(valuefmt: &str) -> (PyObjectRef, Vec<String>) {
    get_operrcls2(valuefmt)
}

/// `OperationError(w_type, w_error)` over the instance a class call produced.
///
/// A constructor that raised reports its own failure: upstream's
/// `space.call_function` propagates out of `exception_from_errno` and
/// `_wrap_oserror2_impl` rather than being replaced by the error they were
/// assembling.  Only a call that answered with something that is not an
/// exception has no instance to carry, and takes `fallback`.
fn operation_error_from_instance(
    w_type: PyObjectRef,
    called: Result<PyObjectRef, PyError>,
    fallback: impl FnOnce() -> OperationError,
) -> OperationError {
    match called {
        Ok(w_error) if !w_error.is_null() && unsafe { pyre_object::is_exception(w_error) } => {
            PyError::from_type_and_value(w_type, w_error)
        }
        Err(err) => err,
        Ok(_) => fallback(),
    }
}

/// [`oefmt_single_t`] for a `%s` over text. `OpErrFmt.__init__` keeps the
/// RPython str as `x0`; `_compute_value` converts it on first read.
///
/// Called through `majit_macros::split_valuefmt!`:
/// `split_valuefmt!(oefmt_single_s(w_type), "... %s ...", text)`.
pub fn oefmt_single_s(
    w_type: PyObjectRef,
    text: &str,
    fmt_code: u8,
    xstring0: &'static str,
    xstring1: &'static str,
) -> OperationError {
    assert!(fmt_code == b's', "a text operand is a %s operand");
    let payload = pyre_object::unicodeobject::alloc_utf8_payload(text.as_bytes(), true);
    if payload.is_null() {
        return crate::runtime_ops::fetch_memory_error();
    }
    oefmt_single_t(
        w_type,
        payload as pyre_object::gc_hook::GCREF,
        fmt_code,
        xstring0,
        xstring1,
    )
}

/// `error.py oefmt` at a `@specialize.arg(1)` site with one operand.
/// `get_operrcls2.OpErrFmt.__init__` stores `w_type`, `x0`, and the format
/// pieces; `_compute_value` joins them on first read.
///
/// `kind` is the carrier tag for `w_type` so this body does not call
/// `kind_of_canonical_exc_class`. `fmt_code` is the one entry of
/// `decompose_valuefmt`'s `formats`, and `xstring0` / `xstring1` are its two
/// `strings`. `majit_macros::split_valuefmt!` writes the three as literals at
/// the call site (`get_operr_class` is `@specialize.memo()`):
/// `prebuilt_str_storage` of a literal is the literal's own constant `STR`
/// (`BaseLLStringRepr.convert_const`), and it does not collect.
pub fn oefmt_one(
    kind: PyErrorKind,
    w_type: PyObjectRef,
    fmt_x0: pyre_object::gc_hook::GCREF,
    fmt_code: u8,
    xstring0: &'static str,
    xstring1: &'static str,
) -> OperationError {
    let fmt_xstring0 = pyre_object::unicodeobject::prebuilt_str_storage(xstring0);
    let fmt_xstring1 = pyre_object::unicodeobject::prebuilt_str_storage(xstring1);
    make_pyerror_deferred_t(
        kind,
        w_type,
        fmt_x0,
        fmt_code,
        fmt_xstring0 as pyre_object::gc_hook::GCREF,
        fmt_xstring1 as pyre_object::gc_hook::GCREF,
        false,
    )
}

/// `error.py oefmt_name_error` with the name as the one operand: a
/// `NameError` whose `name` is `fmt_x0`. As in [`oefmt_one`] nothing is
/// formatted or wrapped here; `OpErrFmtWithNameError.get_w_value` builds the
/// instance. `fmt_x0` is the name's `STR`, so the format is `%s`.
pub fn oefmt_name_error_one(
    w_type: PyObjectRef,
    fmt_x0: pyre_object::gc_hook::GCREF,
    fmt_code: u8,
    xstring0: &'static str,
    xstring1: &'static str,
) -> OperationError {
    let fmt_xstring0 = pyre_object::unicodeobject::prebuilt_str_storage(xstring0);
    let fmt_xstring1 = pyre_object::unicodeobject::prebuilt_str_storage(xstring1);
    make_pyerror_deferred_t(
        PyErrorKind::NameError,
        w_type,
        fmt_x0,
        fmt_code,
        fmt_xstring0 as pyre_object::gc_hook::GCREF,
        fmt_xstring1 as pyre_object::gc_hook::GCREF,
        true,
    )
}

/// `OpErrFmt.__init__` for one operand at a site that has only `w_type`: pin
/// `w_type` and `x0`, then the look-inside ctor. `kind_of_canonical_exc_class`
/// stays outside [`make_pyerror_deferred_t`] so that body is malloc +
/// setfield.
///
/// `fmt_code`, `xstring0` and `xstring1` are the split of the site's format
/// literal, as for [`oefmt_one`].
pub fn oefmt_single_t(
    w_type: PyObjectRef,
    fmt_x0: pyre_object::gc_hook::GCREF,
    fmt_code: u8,
    xstring0: &'static str,
    xstring1: &'static str,
) -> OperationError {
    let fmt_xstring0 = pyre_object::unicodeobject::prebuilt_str_storage(xstring0);
    let fmt_xstring1 = pyre_object::unicodeobject::prebuilt_str_storage(xstring1);
    let _roots = pyre_object::gc_roots::push_roots();
    let type_slot = pyre_object::gc_roots::shadow_stack_len();
    if !w_type.is_null() {
        let _ = _roots.pin_root(w_type);
    }
    let obj_slot = pyre_object::gc_roots::shadow_stack_len();
    if !fmt_x0.is_null() {
        let _ = _roots.pin_root(fmt_x0 as PyObjectRef);
    }
    let w_type_now = if w_type.is_null() {
        w_type
    } else {
        _roots.get(type_slot)
    };
    let kind = if w_type_now.is_null() {
        PyErrorKind::RuntimeError
    } else {
        pyre_object::interp_exceptions::kind_of_canonical_exc_class(w_type_now)
            .map(PyError::kind_from_exc)
            .unwrap_or(PyErrorKind::RuntimeError)
    };
    let w_type = if w_type.is_null() {
        pyre_object::interp_exceptions::lookup_exc_class_for_kind(kind_to_exc_kind(kind))
    } else {
        _roots.get(type_slot)
    };
    let fmt_x0 = if fmt_x0.is_null() {
        fmt_x0
    } else {
        _roots.get(obj_slot) as pyre_object::gc_hook::GCREF
    };
    make_pyerror_deferred_t(
        kind,
        w_type,
        fmt_x0,
        fmt_code,
        fmt_xstring0 as pyre_object::gc_hook::GCREF,
        fmt_xstring1 as pyre_object::gc_hook::GCREF,
        false,
    )
}

/// `OperationError(w_type, space.newtext(message))`. The instance is built
/// later by [`PyError::normalize_exception`].
///
/// A null class falls back to the message alone — a value cannot be reported
/// through a class that is not there.
fn operation_error_from_class(w_type: PyObjectRef, message: Wtf8Buf) -> OperationError {
    if w_type.is_null() {
        return PyError::runtime_error(message);
    }
    // `OpErrFmt` stores the formatted text on the carrier and builds the
    // application `str` in `get_w_value`. Minting `space.newtext` here
    // paid a Python string on every raise, including an `except TypeError`
    // that never reads `e`. The class still has to outlive the carrier
    // malloc, so it is pinned across it.
    let kind = pyre_object::interp_exceptions::kind_of_canonical_exc_class(w_type)
        .map(PyError::kind_from_exc)
        .unwrap_or(PyErrorKind::RuntimeError);
    let _roots = pyre_object::gc_roots::push_roots();
    let type_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = _roots.pin_root(w_type);
    let text = message;
    PyError(unsafe {
        std::ptr::NonNull::new_unchecked(make_pyerror(
            kind,
            &text,
            std::ptr::null_mut(),
            true,
            false,
            -1,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            _roots.get(type_slot),
        ))
    })
}

/// pypy/interpreter/error.py `oefmt`.
///
/// ```python
/// def oefmt(w_type, valuefmt, *args):
///     if not len(args):
///         return OpErrFmtNoArgs(w_type, valuefmt)
///     OpErrFmt, strings = get_operr_class(valuefmt)
///     return OpErrFmt(w_type, strings, *args)
/// ```
///
/// The two `OpErrFmt` classes exist so RPython can defer `%`-interleaving until
/// something reads the message. `get_operrcls2` cannot mint a class here; a
/// one-operand site stores the same payload on `PyErrorObject` (`fmt_x0`,
/// `fmt_xstring0/1`, `fmt_code`) through `majit_macros::split_valuefmt!` and
/// formats on first read. The conversions of [`oefmt`] itself run up front.
/// Both build the error **from `w_type`**.
///
/// Each format code keeps the operand kind that
/// `get_operrcls2.OpErrFmt._compute_value` expects, so conversion is selected
/// by the code rather than by one common display implementation.
#[derive(Clone, Copy)]
pub enum FmtArg<'a> {
    /// `%s`: text copied as-is.
    Text(&'a str),
    /// `%d`: an integer rendered in decimal.
    Int(i64),
    /// `%8`: raw bytes decoded as UTF-8 with replacement.
    Bytes(&'a [u8]),
    /// `%R`, `%S`, `%T`, and `%N`: a wrapped object.
    Obj(PyObjectRef),
}

impl FmtArg<'_> {
    fn kind_name(&self) -> &'static str {
        match self {
            Self::Text(_) => "Text",
            Self::Int(_) => "Int",
            Self::Bytes(_) => "Bytes",
            Self::Obj(_) => "Obj",
        }
    }
}

fn expected_fmt_arg(format: char) -> &'static str {
    match format {
        's' => "Text or Bytes",
        'd' => "Int",
        '8' => "Bytes",
        'R' | 'S' | 'T' | 'N' => "Obj",
        _ => unreachable!("decompose_valuefmt accepted an unknown format code"),
    }
}

/// The shared `%R` / `%S` conversion and rescue from
/// `get_operrcls2.OpErrFmt._compute_value`.
fn format_obj_as_utf8(obj: PyObjectRef, format: char) -> Wtf8Buf {
    let _roots = pyre_object::gc_roots::push_roots();
    let obj_slot = _roots.base();
    let _ = _roots.pin_root(obj);
    let obj = || _roots.get(obj_slot);

    let (rendered, fallback) = if format == 'R' {
        (
            unsafe { crate::display::py_repr_wtf8(obj()) },
            "<repr raised>",
        )
    } else {
        (
            unsafe { crate::display::py_str_wtf8(obj()) },
            "<str raised>",
        )
    };
    match rendered {
        // `space.utf8_w(w_s)` hands back the string's own buffer, which is what
        // `py_repr_wtf8` already returned, so only a repr or str that *raised*
        // takes the rescue below.  Reading it back through a `&str` view
        // instead would divert a lone surrogate — legal in that buffer — into
        // the rescue as well, reporting `<repr raised>` for a repr that
        // succeeded.  The buffer is carried on rather than converted, so the
        // surrogate reaches the message intact.
        Ok(rendered) => rendered,
        Err(mut error) => {
            error.write_unraisable(
                pyre_object::w_none(),
                rustpython_wtf8::Wtf8::new("exception formatting"),
                obj(),
            );
            Wtf8Buf::from_string(fallback.to_string())
        }
    }
}

/// `W_Root.getname`: read `__name__` and answer `?` when the lookup raises —
/// for any `OperationError`, not just the two an attribute miss produces.
///
/// The name is read off the string's own buffer for the reason
/// [`format_obj_as_utf8`] gives: a `&str` view would turn a lone surrogate in
/// `__name__` into a raise, and this function reports a raise as `?`.
fn format_obj_name(obj: PyObjectRef) -> Wtf8Buf {
    match crate::baseobjspace::getattr_str(obj, "__name__")
        .and_then(crate::baseobjspace::text_wtf8_w)
    {
        Ok(name) => name.to_owned(),
        Err(_) => Wtf8Buf::from_string("?".to_string()),
    }
}

/// `space.type(w_obj).name` — the `%T` spelling (`error.py`). rstr; no copy.
///
/// The Python-visible type, which is `w_class`; `ob_type` names the storage a
/// value is laid out as, and a class deriving from a builtin shares its
/// storage while presenting its own name.
pub fn type_name_str(w_obj: PyObjectRef) -> &'static str {
    // A tagged int immediate is an exact builtin int; skip the ob_type deref.
    if pyre_object::tagged_int::CAN_BE_TAGGED && pyre_object::tagged_int::is_tagged_int(w_obj) {
        return "int";
    }
    unsafe {
        match crate::typedef::r#type(w_obj) {
            Some(tp) => pyre_object::w_type_get_name(tp.as_ptr()),
            None => (*(*w_obj).ob_type).name,
        }
    }
}

/// The `%R` operand of `error.py OpErrFmt._compute_value` as an rstr `STR`:
/// `space.utf8_w(space.repr(value))`. Null when the allocation was refused.
///
/// `py_repr_wtf8` renders into a host `Wtf8Buf`, which is not a translated
/// value, so the conversion is one residual call.
#[majit_macros::dont_look_inside]
fn deferred_repr_storage(
    w_obj: PyObjectRef,
) -> *mut pyre_object::unicodeobject::UnicodeValueStorage {
    // `py_repr_wtf8` allocates and may run Python; `w_obj` is not read again
    // after it.
    let source_repr = unsafe { crate::display::py_repr_wtf8(w_obj) }
        .unwrap_or_else(|_| Wtf8Buf::from_string("<unprintable>".to_string()));
    // [3.15-spec] `%.200R` precision the int-literal message uses: upstream
    // `OpErrFmt` renders the full repr; CPython 3.15
    // `PyLong_FromUnicodeObject` / `_PyLong_FromBytes` format `%.200R`; the
    // only deferred `%R` user is the int-literal message.
    let mut end = 0;
    let mut points = 0;
    while points < 200 && end < source_repr.len() {
        end = pyre_object::rutf8::next_codepoint_pos(&source_repr, end);
        points += 1;
    }
    pyre_object::unicodeobject::alloc_utf8_payload(&source_repr.as_bytes()[..end], true)
}

/// [`type_name_str`] as the rstr `STR` itself: `W_TypeObject.name`, or the
/// prebuilt `STR` of a name that has no type object.
fn type_name_storage(w_obj: PyObjectRef) -> *mut pyre_object::unicodeobject::UnicodeValueStorage {
    if pyre_object::tagged_int::CAN_BE_TAGGED && pyre_object::tagged_int::is_tagged_int(w_obj) {
        return pyre_object::unicodeobject::prebuilt_str_storage("int");
    }
    unsafe {
        match crate::typedef::r#type(w_obj) {
            Some(tp) => (*(tp.as_ptr() as *const pyre_object::typeobject::W_TypeObject)).name,
            None => pyre_object::unicodeobject::prebuilt_str_storage((*(*w_obj).ob_type).name),
        }
    }
}

/// The `%N` operand of `error.py OpErrFmt._compute_value` for a type.
///
/// [3.15-spec] `W_TypeObject.getname` is the bare `name`; `type_call` formats
/// `tp_name`, which a heap type such as `sys.flags` spells with its module in
/// front (`test_sys.py test_sys_flags_no_instantiation`). This is
/// [`crate::baseobjspace::type_repr_qualified_name`] as an rstr `STR`. Null when
/// the allocation was refused.
fn type_qualified_name_storage(
    w_type: PyObjectRef,
) -> *mut pyre_object::unicodeobject::UnicodeValueStorage {
    use pyre_object::unicodeobject::w_str_storage;
    let name = unsafe { (*(w_type as *const pyre_object::typeobject::W_TypeObject)).name };
    if !unsafe { crate::baseobjspace::type_owner_is_in_dict(w_type) } {
        return name;
    }
    let Some(w_module) =
        (unsafe { crate::baseobjspace::lookup_in_type_where(w_type, "__module__") })
    else {
        return name;
    };
    if !unsafe { pyre_object::is_str(w_module) }
        || unsafe { pyre_object::w_str_get_wtf8(w_module) } == "builtins"
    {
        return name;
    }
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[w_type, w_module]);
    // `__qualname__` wraps its text on the first read, which can collect.
    let w_qualname = unsafe { pyre_object::w_type_get_qualname_obj(roots.get(base)) };
    if w_qualname.is_null() {
        return std::ptr::null_mut();
    }
    let qualname = unsafe { w_str_storage(w_qualname) };
    if qualname.is_null() {
        return std::ptr::null_mut();
    }
    let dot = pyre_object::unicodeobject::prebuilt_str_storage(".");
    pyre_object::lowlevel_string::ll_join_strs(&[
        unsafe { w_str_storage(roots.get(base + 1)) } as PyObjectRef,
        dot as PyObjectRef,
        qualname as PyObjectRef,
    ])
}

/// Owned copy of [`type_name_str`] for callers that format into a `String`.
pub fn type_name_of(w_obj: PyObjectRef) -> String {
    type_name_str(w_obj).to_string()
}

/// `oefmt(space.w_<kind>, valuefmt)` with no argument, for the builtin class
/// `kind` names: `OpErrFmtNoArgs(w_type, valuefmt)`. The class comes from
/// `lookup_exc_class_for_kind` and the message is the literal's prebuilt
/// `STR`, so a raise on a walked path records the ctor's malloc + setfield
/// and no residual call.
pub fn oefmt_noargs(kind: PyErrorKind, valuefmt: &'static str) -> OperationError {
    // `prebuilt_str_storage` is the immortal `CONST_STR_CACHE` STR
    // (`BaseLLStringRepr.convert_const`); it does not collect.
    let value = pyre_object::unicodeobject::prebuilt_str_storage(valuefmt);
    let w_type = pyre_object::interp_exceptions::lookup_exc_class_for_kind(kind_to_exc_kind(kind));
    make_pyerror_noargs(kind, w_type, value as pyre_object::gc_hook::GCREF)
}

/// `error.py oefmt` — build an exception whose message is `valuefmt` with each
/// format code filled from its own argument.
///
/// ```python
/// @specialize.arg(1)
/// def oefmt(w_type, valuefmt, *args):
///     """Equivalent to OperationError(w_type, space.newtext(valuefmt % args)).
///     More efficient in the (common) case where the value is not actually
///     needed."""
/// ```
///
/// This entry formats at the raise. A site whose format literal has one
/// conversion, `%T` over an object or `%s` over text, is deferred instead:
/// `majit_macros::split_valuefmt!` splits the literal at expansion and calls
/// [`oefmt_one`], [`oefmt_single_t`] or [`oefmt_single_s`]. `get_operrcls2`
/// mints `OpErrFmt`, whose `__init__` stores `xstrings` and `x0` and whose
/// `_compute_value` reads `space.type(value).name` or the stored text only
/// from `OperationError.get_w_value`. pyre cannot mint that class
/// (`get_operrcls2` already admits this), so the same payload sits on
/// `PyErrorObject` (`fmt_x0`, `fmt_xstring0/1`, `fmt_code`) next to
/// `w_name_context` / `w_obj_context`. That carrier holds one operand;
/// `_properror`'s `"property %R of '%s' object has no %s"` has no extra slots
/// and stays on this eager walk. The look-inside ctor is
/// [`make_pyerror_deferred_t`], split from [`make_pyerror`] the way
/// `w_list_make_empty` is split from `w_list_new`. `%T` / `%s` text have no
/// user-visible side effect, so a swallowed TypeError never loads the type
/// name.
///
/// [3.15-spec] eager %R/%S/%N/%d/%s-bytes/%8 conversion <-> PyPy deferred
/// (`OpErrFmt._compute_value`) — observable: a user `__repr__`/`__str__`
/// runs at the raise even when the error is swallowed; evidence:
/// `Python/errors.c _PyErr_FormatV` at v3.15.2 clears the exception and
/// calls `PyUnicode_FromFormatV` before the exception is named:
///
/// ```c
/// /* Issue #23571: PyUnicode_FromFormatV() must not be called with an
///    exception set, it calls arbitrary Python code like PyObject_Repr() */
/// _PyErr_Clear(tstate);
/// string = PyUnicode_FromFormatV(format, vargs);
/// ```
///
/// The same holds on the free-threaded build: the conversion runs under
/// the raising thread with no lock involved. `hasattr` /
/// `getattr(obj, name, default)` over a `property` whose `w_name` has a
/// logging `__repr__`: the repr runs once per raise even when the error is
/// swallowed.
pub fn oefmt(w_type: PyObjectRef, valuefmt: &'static str, args: &[FmtArg<'_>]) -> OperationError {
    // `OpErrFmtNoArgs(w_type, valuefmt)` — no argument, so the format string is
    // the message verbatim, `%` sequences and all.  The message is the
    // immortal `CONST_STR_CACHE` STR (`BaseLLStringRepr.convert_const`) and
    // does not collect. The class is pinned across `make_pyerror_noargs`.
    if args.is_empty() {
        if w_type.is_null() {
            // The format string is the message verbatim. `from_string(to_string())`
            // copied it into a `String` only to copy it again.
            let mut message = Wtf8Buf::new();
            message.push_str(valuefmt);
            return operation_error_from_class(w_type, message);
        }
        let kind = pyre_object::interp_exceptions::kind_of_canonical_exc_class(w_type)
            .map(PyError::kind_from_exc)
            .unwrap_or(PyErrorKind::RuntimeError);
        let _roots = pyre_object::gc_roots::push_roots();
        let type_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = _roots.pin_root(w_type);
        let value = pyre_object::unicodeobject::prebuilt_str_storage(valuefmt);
        return make_pyerror_noargs(
            kind,
            _roots.get(type_slot),
            value as pyre_object::gc_hook::GCREF,
        );
    }
    // `OpErrFmt, strings = get_operr_class(valuefmt)`, then the walk
    // `_compute_value` makes over them: a literal part, the argument
    // belonging to the format code that followed it, and so on to the
    // trailing part `decompose_valuefmt` guarantees.
    let (strings, formats) = decompose_valuefmt(valuefmt);
    assert_eq!(
        args.len(),
        formats.len(),
        "oefmt argument count mismatch: {} format codes but {} arguments",
        formats.len(),
        args.len()
    );

    // The class and every object operand form one livevar set, published in
    // one pass and normalized once.  `pin_root` per operand would instead
    // query the GC between publications, and that query is a safepoint: it
    // can wait through a foreign collection which moves the operands still
    // held only in `args`, which is not a root.  `publish_roots` states the
    // rule, and `DictOperationGuard::new` follows it for the same reason:
    // its `refs` is a caller-owned native slice no collection rewrites.
    let _roots = pyre_object::gc_roots::push_roots();
    let type_slot = _roots.publish(std::slice::from_ref(&w_type));
    let mut rooted_obj_count = 0;
    for arg in args {
        if let FmtArg::Obj(obj) = arg {
            _roots.publish(std::slice::from_ref(obj));
            rooted_obj_count += 1;
        }
    }
    _roots.normalize(type_slot, 1 + rooted_obj_count);
    // The class is read back out of its slot after the conversions, which is
    // why it is in the set at all: `%R`, `%S` and `%N` each run
    // application-level code between this point and the error below.
    let first_obj_slot = type_slot + 1;
    let mut next_obj_slot = first_obj_slot;
    // The message is a `Wtf8Buf` for the same reason `_compute_value`
    // joins `space.utf8_w` results: `%R`, `%S` and `%N` can each produce a
    // lone surrogate, which no `&str` can hold.
    let mut message = Wtf8Buf::new();
    for (i, part) in strings[..formats.len()].iter().enumerate() {
        message.push_str(part);
        let format = formats[i].chars().next().unwrap();
        let arg = &args[i];
        match (format, arg) {
            ('d', FmtArg::Int(value)) => message.push_str(&value.to_string()),
            ('s', FmtArg::Text(value)) => message.push_str(value),
            // `_compute_value`'s final `else` — `%s` over a byte string,
            // which it keeps verbatim after only checking the length — and
            // `%8`, which it decodes with `'replace'`.  Both run with
            // `allow_surrogates`, so a byte string that is already WTF-8
            // reaches the message unchanged, encoded surrogates included;
            // decoding it as UTF-8 would turn each into `U+FFFD`.
            //
            // Bytes that are not WTF-8 at all are where the two part company
            // upstream: `%8` replaces them, which this matches, while `%s`
            // keeps them and subtracts the bad run from the reported length
            // instead.  `[3.15-spec]` `%s` replaces them too <-> PyPy keeps
            // them — observable: U+FFFD in the message; evidence:
            // `Objects/unicodeobject.c unicode_fromformat_write_utf8` at
            // v3.15.2 decodes `%s` with `"replace"`
            // (`_PyUnicode_DecodeUTF8Writer(..., _Py_ERROR_REPLACE,
            // "replace", ...)`), and no `Wtf8Buf` can hold them.
            ('s', FmtArg::Bytes(value)) | ('8', FmtArg::Bytes(value)) => {
                match rustpython_wtf8::Wtf8::from_bytes(value) {
                    Some(value) => message.push_wtf8(value),
                    None => message.push_str(&String::from_utf8_lossy(value)),
                }
            }
            ('T', FmtArg::Obj(_)) => {
                let obj = _roots.get(next_obj_slot);
                next_obj_slot += 1;
                message.push_str(type_name_str(obj));
            }
            ('N', FmtArg::Obj(_)) => {
                let obj = _roots.get(next_obj_slot);
                next_obj_slot += 1;
                message.push_wtf8(&format_obj_name(obj));
            }
            ('R' | 'S', FmtArg::Obj(_)) => {
                let obj = _roots.get(next_obj_slot);
                next_obj_slot += 1;
                message.push_wtf8(&format_obj_as_utf8(obj, format));
            }
            _ => panic!(
                "oefmt format %{format} requires {} argument, got {}",
                expected_fmt_arg(format),
                arg.kind_name()
            ),
        }
    }
    debug_assert_eq!(next_obj_slot - first_obj_slot, rooted_obj_count);
    message.push_str(&strings[formats.len()]);
    operation_error_from_class(_roots.get(type_slot), message)
}

pub fn debug_print(text: &str, file: Option<&mut dyn Write>, _newline: bool) {
    if let Some(file) = file {
        let _ = file.write_all(text.as_bytes());
    }
}

/// pypy/interpreter/error.py `strerror`.
///
/// `os.strerror` bytes, decoded with `str_decode_locale_surrogateescape`.
/// `Err` is the `ValueError` `rposix.strerror` raises when the host returns
/// null.
/// The outer `Err` is the `MemoryError` that escapes `rposix.strerror`.
pub fn strerror(errno: i32) -> Result<Result<Wtf8Buf, ()>, crate::PyError> {
    let bytes = match strerror_bytes(errno)? {
        Ok(b) => b,
        Err(()) => return Ok(Err(())),
    };
    Ok(
        crate::module::_codecs::locale::str_decode_locale_surrogateescape(&bytes)
            .map(|(utf8, _lgt)| utf8),
    )
}

fn strerror_bytes(errno: i32) -> Result<Result<Vec<u8>, ()>, crate::PyError> {
    #[cfg(all(unix, feature = "host_env", not(feature = "sandbox")))]
    {
        match majit_rlib::rposix::strerror(errno) {
            Ok(inner) => Ok(inner),
            Err(e) => Err(crate::error::get_converted_unexpected_exception(
                pyre_object::PY_NULL,
                &e,
            )),
        }
    }
    #[cfg(not(all(unix, feature = "host_env", not(feature = "sandbox"))))]
    {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let p = unsafe { libc::strerror(errno) };
            if p.is_null() {
                Ok(Err(()))
            } else {
                Ok(Ok(unsafe { std::ffi::CStr::from_ptr(p) }
                    .to_bytes()
                    .to_vec()))
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(crate::builtins::wasm_errno::strerror(errno)
                .map(|s| s.as_bytes().to_vec())
                .ok_or(()))
        }
    }
}

/// pypy/interpreter/error.py `exception_from_errno`.
///
/// ```python
/// def exception_from_errno(space, w_type, errno):
///     msg, lgt = strerror(errno)
///     w_error = space.call_function(w_type, space.newint(errno),
///                                   space.newtext(msg, lgt))
///     return OperationError(w_type, w_error)
/// ```
pub fn exception_from_errno(
    _space: PyObjectRef,
    w_type: PyObjectRef,
    errno: i32,
) -> OperationError {
    let _ = _space;
    let msg = match strerror(errno) {
        Ok(Ok(msg)) => msg,
        Ok(Err(())) => Wtf8Buf::from_string(format!("error {errno}")),
        Err(err) => return err,
    };
    if w_type.is_null() {
        // No class to call: `OSError(errno, strerror)` is what the family's
        // own constructor would have produced.
        return PyError::os_error_errno_strerror(errno, msg);
    }
    // Each argument is read back out of its root slot after the last
    // allocation: pinning keeps the object alive, but a collection updates the
    // slot rather than this frame's copy of the pointer. `exception_from_errno`
    // then builds `OperationError(w_type, w_error)` after `space.call_function`,
    // so the class is re-read from its slot after that call too.
    let _roots = pyre_object::gc_roots::push_roots();
    let base = _roots.base();
    let w_type = _roots.pin_root(w_type);
    let w_errno = pyre_object::w_int_new(errno as i64);
    let w_errno = _roots.pin_root(w_errno);
    let w_msg = pyre_object::w_str_from_wtf8_managed(msg);
    let w_msg = _roots.pin_root(w_msg);
    let (w_type, w_errno, w_msg) = (_roots.get(base), _roots.get(base + 1), _roots.get(base + 2));
    let w_error = crate::call::call_function_impl_result(w_type, &[w_errno, w_msg]);
    let w_type = _roots.get(base);
    operation_error_from_instance(w_type, w_error, || PyError::os_error_with_errno(errno, ""))
}

/// pypy/interpreter/error.py `exception_from_saved_errno`.
///
/// ```python
/// def exception_from_saved_errno(space, w_type):
///     from rpython.rlib.rposix import get_saved_errno
///     errno = get_saved_errno()
///     return exception_from_errno(space, w_type, errno)
/// ```
pub fn exception_from_saved_errno(space: PyObjectRef, w_type: PyObjectRef) -> OperationError {
    let errno = majit_rlib::rposix::get_saved_errno();
    exception_from_errno(space, w_type, errno)
}

/// pypy/interpreter/error.py `new_exception_class`.
///
/// ```python
/// def new_exception_class(space, name, w_bases=None, w_dict=None):
///     if '.' in name:
///         module, name = name.rsplit('.', 1)
///     else:
///         module = None
///     if w_bases is None:
///         w_bases = space.newtuple([space.w_Exception])
///     elif not space.isinstance_w(w_bases, space.w_tuple):
///         w_bases = space.newtuple([w_bases])
///     if w_dict is None:
///         w_dict = space.newdict()
///     w_exc = space.call_function(
///         space.w_type, space.newtext(name), w_bases, w_dict)
///     if module:
///         space.setattr(w_exc, space.newtext("__module__"), space.newtext(module))
///     return w_exc
/// ```
pub fn new_exception_class(
    _space: PyObjectRef,
    name: &str,
    w_bases: Option<PyObjectRef>,
    w_dict: Option<PyObjectRef>,
) -> PyObjectRef {
    let _ = _space;
    let (module, name) = match name.rsplit_once('.') {
        Some((module, name)) => (Some(module), name),
        None => (None, name),
    };
    // Every argument below is pinned and then read back out of its slot: a
    // collection during a later allocation rewrites the root SLOT and leaves
    // this frame's copy of the pointer behind, the way `alloc_dict_object`
    // re-reads `dstorage` across its header malloc.
    let _roots = pyre_object::gc_roots::push_roots();
    let dict_in_slot = _roots.pin_roots(&[
        w_dict.unwrap_or(pyre_object::PY_NULL),
        w_bases.unwrap_or(pyre_object::PY_NULL),
    ]);
    let incoming_bases = _roots.get(dict_in_slot + 1);
    let w_bases = if incoming_bases.is_null() {
        pyre_object::w_tuple_new(vec![crate::typedef::gettypeobject(
            &pyre_object::interp_exceptions::EXC_EXCEPTION_TYPE,
        )])
    } else if unsafe { !pyre_object::is_tuple(incoming_bases) } {
        pyre_object::w_tuple_new(vec![_roots.get(dict_in_slot + 1)])
    } else {
        incoming_bases
    };
    let bases_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = _roots.pin_root(w_bases);
    let mut w_dict = _roots.get(dict_in_slot);
    if w_dict.is_null() {
        w_dict = pyre_object::w_dict_new();
    }
    let dict_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = _roots.pin_root(w_dict);
    let name_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = _roots.pin_root(pyre_object::w_str_new_managed(name));
    let args = [
        _roots.get(name_slot),
        _roots.get(bases_slot),
        _roots.get(dict_slot),
    ];
    // `space.call_function` propagates its failure; this signature answers with
    // NULL instead, so the error travels the bare-return convention's channel —
    // `set_call_error`, which `take_call_error` hands back — rather than being
    // dropped for a caller that then reads whatever an earlier call left.
    let w_exc = match crate::call::call_function_impl_result(crate::typedef::w_type(), &args) {
        Ok(w_exc) => w_exc,
        Err(err) => {
            crate::call::set_call_error(err);
            return std::ptr::null_mut();
        }
    };
    // `if module:` — a name like `".Name"` splits to an empty prefix, which is
    // falsy upstream, so the attribute is left alone rather than set to `""`.
    if let Some(module) = module.filter(|module| !module.is_empty()) {
        let exc_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = _roots.pin_root(w_exc);
        // Pinned like every other operand here: `setattr_str` allocates, and a
        // collection rewrites the root SLOT rather than this frame's copy.
        let module_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = _roots.pin_root(pyre_object::w_str_new_managed(module));
        // `space.setattr` propagates its failure through the same bare-return
        // channel as the class call above.
        if let Err(err) = crate::baseobjspace::setattr_str(
            _roots.get(exc_slot),
            "__module__",
            _roots.get(module_slot),
        ) {
            crate::call::set_call_error(err);
            return std::ptr::null_mut();
        }
        return _roots.get(exc_slot);
    }
    w_exc
}

/// pypy/interpreter/error.py `wrap_oserror2`, with the body
/// `_wrap_oserror2_impl` holds.
///
/// ```python
/// if w_exception_class is None:
///     w_exc = space.w_OSError
/// else:
///     w_exc = w_exception_class
/// ...
/// errno = e.errno
/// if errno == EINTR:
///     space.getexecutioncontext().checksignals()
/// msg, lgt = strerror(errno)
/// w_error = space.call_function(w_exc, w_errno, w_msg, w_filename,
///                               w_winerror, w_filename2)
/// operror = OperationError(space.type(w_error), w_error)
/// ```
///
/// The `eintr_retry` half of the double API has no caller here, so this is the
/// `eintr_retry=False` arm: EINTR still runs `checksignals`, and the error is
/// returned rather than raised.
///
/// The `rwin32.WIN32 and isinstance(e, WindowsError)` arm is a host error
/// that carries a raw OS code on Windows: that code is what `GetLastError`
/// reported, while a C runtime failure carries its errno as the payload and
/// leaves the code empty (`io_error_posix_errno`).  Such an error becomes
/// `WindowsError` whatever class the caller named, with `winerror` set, the
/// errno derived from it, and the system's message for it.
pub fn wrap_oserror2(
    space: PyObjectRef,
    error: &(dyn std::error::Error + 'static),
    w_filename: Option<PyObjectRef>,
    w_exception_class: Option<PyObjectRef>,
    w_filename2: Option<PyObjectRef>,
) -> OperationError {
    let _ = space;
    // `assert isinstance(e, OSError)` — a host error that is not an io error
    // carries no errno, so it reports as the generic failure it is.
    let Some(io_error) = error.downcast_ref::<std::io::Error>() else {
        return PyError::os_error(error.to_string());
    };
    #[cfg(windows)]
    if let Some(winerror) = io_error.raw_os_error() {
        // `w_exc = space.w_WindowsError`, called with `(None, msg, filename,
        // winerror, filename2)`: the constructor derives the errno and its
        // subclass from the code, which is what this builder does.
        return PyError::os_error_win32_syscall2(
            winerror,
            w_filename.unwrap_or(pyre_object::PY_NULL),
            w_filename2.unwrap_or(pyre_object::PY_NULL),
        );
    }
    let errno = crate::builtins::io_error_posix_errno(io_error, 0);
    // wasm32 has neither `libc::EINTR` nor the `signal` module
    // (`module/mod.rs` gates `pub mod signal` off), so there is no handler for
    // the retry to check for — the same gate `builtins::eintr_retry_with`
    // carries.
    #[cfg(not(target_arch = "wasm32"))]
    if errno == libc::EINTR
        && let Err(err) = crate::module::signal::interp_signal::checksignals_now()
    {
        return err;
    }
    let msg = PyError::clean_strerror(errno);
    let Some(w_exc) = w_exception_class else {
        // `space.w_OSError` with both names the caller kept.  The custom-class
        // arm below hands the constructor `w_filename2`, and the default class
        // takes it in the same position, so a two-path syscall keeps its
        // `.filename2` slot and the `" -> 'dest'"` suffix `str(e)` renders.
        return PyError::os_error_syscall2(
            errno,
            w_filename.unwrap_or(pyre_object::PY_NULL),
            w_filename2.unwrap_or(pyre_object::PY_NULL),
        );
    };
    // Pinned, then re-read from the slots: a collection during a later
    // allocation rewrites the root SLOT and not this frame's copy of the
    // pointer.
    let _roots = pyre_object::gc_roots::push_roots();
    let filename = w_filename.unwrap_or_else(pyre_object::w_none);
    let filename2 = w_filename2.unwrap_or_else(pyre_object::w_none);
    let live_base = _roots.pin_roots(&[w_exc, filename, filename2]);
    // `error.py _wrap_oserror2_impl` builds `w_errno` before `w_msg`.
    // Evaluating both allocators in one `pin_roots` leaves the int
    // unrooted across `w_str_new_managed`.
    let extra = _roots.pin_roots(&[pyre_object::w_int_new(errno as i64)]);
    let _ = _roots.pin_roots(&[pyre_object::w_str_new_managed(&msg)]);
    // The five the constructor takes, in `_wrap_oserror2_impl`'s order.  A
    // subclass reading `filename2` sees the argument it declares rather than a
    // short call.
    let args = [
        _roots.get(extra),
        _roots.get(extra + 1),
        _roots.get(live_base + 1),
        pyre_object::w_none(),
        _roots.get(live_base + 2),
    ];
    operation_error_from_instance(
        _roots.get(live_base),
        crate::call::call_function_impl_result(_roots.get(live_base), &args),
        || PyError::os_error_syscall(errno, pyre_object::PY_NULL),
    )
}

/// pypy/interpreter/error.py `wrap_oserror`.
///
/// ```python
/// w_filename = None
/// w_filename2 = None
/// if filename is not None:
///     w_filename = space.newfilename(filename)
///     if filename2 is not None:
///         w_filename2 = space.newfilename(filename2)
/// return wrap_oserror2(space, e, w_filename, w_exception_class,
///                      w_filename2, eintr_retry)
/// ```
///
/// The second name is wrapped only inside the first's arm, so a caller that
/// passes `filename2` alone reports neither — upstream's nesting, kept.
pub fn wrap_oserror(
    space: PyObjectRef,
    error: &(dyn std::error::Error + 'static),
    filename: Option<&str>,
    w_exception_class: Option<PyObjectRef>,
    filename2: Option<&str>,
) -> OperationError {
    let Some(filename) = filename else {
        return wrap_oserror2(space, error, None, w_exception_class, None);
    };
    // The first name is rooted across the second's allocation and read back
    // from its slot afterwards.
    let _roots = pyre_object::gc_roots::push_roots();
    let base = _roots.base();
    let _ = _roots.pin_root(pyre_object::w_str_new_managed(filename));
    let w_filename2 = filename2.map(|name| {
        let _ = _roots.pin_root(pyre_object::w_str_new_managed(name));
        _roots.get(base + 1)
    });
    wrap_oserror2(
        space,
        error,
        Some(_roots.get(base)),
        w_exception_class,
        w_filename2,
    )
}

#[cfg(test)]
mod tests {
    use super::{
        PyError, PyErrorKind, exc_cell_context_recorded, exc_cell_w_value,
        record_context_on_exception, write_exception,
    };

    #[test]
    fn from_exc_cell_preserves_carriers_and_wraps_exception_objects() {
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();

        let mut err = PyError::new(PyErrorKind::ValueError, "x");
        err.set_context_recorded(true);
        let carrier = unsafe { PyError::from_exc_cell(err.as_raw() as pyre_object::PyObjectRef) };
        assert_eq!(carrier.as_raw(), err.as_raw());
        assert!(carrier.context_recorded);

        let w_value = err.to_exc_object();
        let rebuilt = unsafe { PyError::from_exc_cell(w_value) };
        assert_ne!(rebuilt.as_raw(), err.as_raw());
        assert_eq!(rebuilt.exc_object, w_value);
    }

    #[test]
    fn record_context_on_exception_honours_context_recorded_latch() {
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();

        let mut ec = crate::PyExecutionContext::new();
        let roots = pyre_object::gc_roots::push_roots();

        // No active exception still stores the latch (`record_context` `finally`).
        let mut unmarked = PyError::new(PyErrorKind::ValueError, "x");
        assert!(!unmarked.context_recorded);
        let unmarked_slot = unmarked.pin(&roots);
        record_context_on_exception(roots.get(unmarked_slot), &ec);
        unmarked.reload(&roots, unmarked_slot);
        assert!(unmarked.context_recorded);
        assert!(exc_cell_context_recorded(roots.get(unmarked_slot)));

        // A carrier already recorded keeps `__context__` when a different
        // exception is active (`error.py OperationError.record_context`).
        let mut recorded = PyError::new(PyErrorKind::TypeError, "already");
        recorded.set_context_recorded(true);
        let recorded_slot = recorded.pin(&roots);
        let w_value = recorded.to_exc_object();
        recorded.reload(&roots, recorded_slot);
        let w_value_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_value);
        let original_ctx = unsafe {
            pyre_object::interp_exceptions::w_exception_get_context(roots.get(w_value_slot))
        };

        let mut active = PyError::new(PyErrorKind::RuntimeError, "active");
        let active_slot = active.pin(&roots);
        let active_value = active.to_exc_object();
        active.reload(&roots, active_slot);
        let active_value_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(active_value);
        ec.set_sys_exc_info(roots.get(active_value_slot));

        record_context_on_exception(roots.get(recorded_slot), &ec);
        recorded.reload(&roots, recorded_slot);
        let ctx_after = unsafe {
            pyre_object::interp_exceptions::w_exception_get_context(roots.get(w_value_slot))
        };
        assert_eq!(ctx_after, original_ctx);
        assert!(recorded.context_recorded);
    }

    #[test]
    fn exc_cell_w_value_copies_memoised_carriers_and_preserves_exception_objects() {
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();

        let err = PyError::new(PyErrorKind::ValueError, "x");
        let roots = pyre_object::gc_roots::push_roots();
        let carrier_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(err.as_raw() as pyre_object::PyObjectRef);
        let mut carrier = PyError::from_raw(roots.get(carrier_slot));
        let memoised = carrier.to_exc_object();
        let first = exc_cell_w_value(roots.get(carrier_slot));
        let second = exc_cell_w_value(roots.get(carrier_slot));
        assert_eq!(first, second);
        assert_eq!(first, memoised);

        let w_value = pyre_object::interp_exceptions::w_exception_new_empty(
            pyre_object::interp_exceptions::ExcKind::ValueError,
        );
        assert_eq!(exc_cell_w_value(w_value), w_value);
    }

    #[test]
    fn render_exception_omits_empty_message_separator() {
        let err = PyError::new(PyErrorKind::StopIteration, "");
        assert_eq!(err.render_exception(), "StopIteration");
    }

    #[test]
    fn to_exc_object_class_none_calls_the_class() {
        // `error.py OperationError.normalize_exception` for (Class, None):
        // `w_value = space.call_function(w_type)` then
        // `_exception_getclass`. `descr_new_base_exception` stores
        // `exc.args_w = []`; an empty shell would leave `args_w` null.
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let _ = crate::builtins::new_builtin_module_dict();
        let w_type = crate::builtins::lookup_exc_class("ValueError").expect("ValueError");
        let roots = pyre_object::gc_roots::push_roots();
        let type_slot = roots.pin_roots(&[w_type]);
        let mut err = PyError::from_type_and_value(roots.get(type_slot), pyre_object::w_none());
        let err_slot = err.pin(&roots);
        err.reload(&roots, err_slot);
        assert!(err.exc_object.is_null());
        assert!(err.message.is_null());
        let exc = err.to_exc_object();
        let exc_slot = roots.pin_roots(&[exc]);
        err.reload(&roots, err_slot);
        assert_eq!(err.exc_object, roots.get(exc_slot));
        assert_eq!(
            crate::baseobjspace::exception_getclass(roots.get(exc_slot)),
            roots.get(type_slot)
        );
        let args = unsafe {
            pyre_object::interp_exceptions::w_exception_get_args_storage(roots.get(exc_slot))
        };
        assert!(
            !args.is_null(),
            "descr_new_base_exception stores args_w = []"
        );
        assert_eq!(
            unsafe { pyre_object::interp_exceptions::rlist_len(args) },
            0
        );
        err.reload(&roots, err_slot);
        assert_eq!(err.to_exc_object(), roots.get(exc_slot));
    }

    #[test]
    fn to_exc_object_with_a_pending_allocation_failure_returns_null_without_panicking() {
        let _ctx = crate::PyExecutionContext::default();
        let _hook_lock = pyre_object::gc_hook::hook_test_guard();
        fn occurred() -> bool {
            majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|cell| cell.get() != 0)
        }
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                majit_gc::set_active_exception_occurred(None);
                majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|cell| cell.set(0));
            }
        }
        let _restore = Restore;
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let mut err = PyError::type_error("x");
        let singleton = pyre_object::interp_exceptions::memory_error_singleton();
        majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|cell| cell.set(singleton as i64));
        majit_gc::set_active_exception_occurred(Some(occurred));
        let result = err.to_exc_object();
        assert!(result.is_null());
        assert!(pyre_object::gc_hook::gc_alloc_failed_pending());
    }

    #[test]
    fn normalize_exception_class_none_reloads_the_caller_handle() {
        // `shadowcolor.py expand_one_pop_roots`: the caller's handle is the
        // live reference, so `PyError::normalize_exception` pins `self` and
        // reloads it. A second read of the memoised `_w_value` uses that
        // forwarded word (`error.py OperationError.normalize_exception`).
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let _ = crate::builtins::new_builtin_module_dict();
        let w_type = crate::builtins::lookup_exc_class("ValueError").expect("ValueError");
        let roots = pyre_object::gc_roots::push_roots();
        let type_slot = roots.pin_roots(&[w_type]);
        let mut err = PyError::from_type_and_value(roots.get(type_slot), pyre_object::w_none());
        let err_slot = err.pin(&roots);
        err.reload(&roots, err_slot);
        assert!(err.exc_object.is_null());
        let exc = err
            .normalize_exception(pyre_object::PY_NULL)
            .expect("normalize ValueError");
        let exc_slot = roots.pin_roots(&[exc]);
        err.reload(&roots, err_slot);
        assert_eq!(err.exc_object, roots.get(exc_slot));
        assert_eq!(
            crate::baseobjspace::exception_getclass(roots.get(exc_slot)),
            roots.get(type_slot)
        );
        err.reload(&roots, err_slot);
        assert_eq!(
            err.normalize_exception(pyre_object::PY_NULL)
                .expect("memoised normalize"),
            roots.get(exc_slot)
        );
    }

    #[test]
    fn to_exc_object_null_w_type_uses_the_kind_path() {
        // Bootstrap: the carrier's `w_type` field is null. `make_pyerror`
        // / `make_pyerror_from_exc_object` fill the class from the
        // registry once it is live, so this uses `alloc_pyerror_object`
        // to keep the field null. `pyerror_to_exc_object` does not enter
        // the un-normalized arm (`error.py
        // OperationError.normalize_exception` / `pyopcode.py
        // RAISE_VARARGS`); `to_exc_object_materialize` builds the
        // instance from `kind`. The TypeError sentinel from
        // `pyerror_normalize_exception` ("exception class not
        // initialised") is not reported as a constructor failure.
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let _ = crate::builtins::new_builtin_module_dict();
        let w_value_error = crate::builtins::lookup_exc_class("ValueError").expect("ValueError");
        let roots = pyre_object::gc_roots::push_roots();
        let type_slot = roots.pin_roots(&[w_value_error]);
        let mut err = super::alloc_pyerror_object(
            PyErrorKind::ValueError,
            pyre_object::PY_NULL,
            std::ptr::null_mut(),
            true,
            false,
            -1,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            pyre_object::PY_NULL,
        );
        let err_slot = err.pin(&roots);
        err.reload(&roots, err_slot);
        assert!(err.w_type.is_null());
        assert!(err.exc_object.is_null());
        let exc = err.to_exc_object();
        let exc_slot = roots.pin_roots(&[exc]);
        err.reload(&roots, err_slot);
        assert!(!roots.get(exc_slot).is_null());
        assert!(unsafe { pyre_object::is_exception(roots.get(exc_slot)) });
        assert_eq!(
            crate::baseobjspace::exception_getclass(roots.get(exc_slot)),
            roots.get(type_slot)
        );
    }

    #[test]
    fn pyerror_to_exc_object_residual_word_is_the_instance() {
        // The residual ABI word is the handle. Extra-indirection
        // (`*mut PyError` as a stack slot) reads `ob_type` as the handle.
        let err = PyError::new(PyErrorKind::ValueError, "x");
        let word = err.0.as_ptr() as *mut PyError;
        let extra = unsafe { (*word).0 };
        assert_ne!(
            extra.as_ptr() as usize,
            err.0.as_ptr() as usize,
            "ob_type must not round-trip as the handle"
        );
        let carrier = PyError(std::ptr::NonNull::new(word as pyre_object::PyObjectRef).unwrap());
        assert_eq!(carrier.kind, PyErrorKind::ValueError);
    }

    #[test]
    fn operation_error_match_stop_iteration_mro_jit_abi_takes_the_object_word() {
        // `handler_inline_call_r_i` / `bh_call_i` pass the `PyErrorObject*`
        // GC word.
        let err = PyError::new(PyErrorKind::TypeError, "x");
        let word = err.0.as_ptr() as i64;
        let matched = crate::baseobjspace::operation_error_match_stop_iteration_mro_jit_abi(word);
        assert_eq!(matched, 0);
    }

    #[test]
    fn decompose_valuefmt_parts_rejects_and_folds_percent() {
        // `error.py get_operrcls2` asserts `len(strings) == len(formats) + 1`
        // on what `decompose_valuefmt` hands back — including when a format
        // code sits at either end.
        for valuefmt in [
            "cannot do %s to %s",
            "%s leads",
            "trails %s",
            "%N takes %R and %T",
        ] {
            let (strings, formats) = super::decompose_valuefmt(valuefmt);
            assert_eq!(
                strings.len(),
                formats.len() + 1,
                "{valuefmt:?} -> {strings:?} / {formats:?}"
            );
        }
        for valuefmt in ["no format codes", ""] {
            let panic = std::panic::catch_unwind(|| super::decompose_valuefmt(valuefmt));
            assert!(panic.is_err(), "accepted {valuefmt:?}");
        }
        let panic = std::panic::catch_unwind(|| super::decompose_valuefmt("cannot use %q"));
        let payload = panic.expect_err("invalid %q must panic");
        let text = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(
            text.contains("invalid format string (only %8, %N, %R, %S, %T, %d or %s supported)"),
            "{text:?}"
        );
        let (strings, formats) = super::decompose_valuefmt("100%% of %s");
        assert_eq!(strings, vec!["100% of ".to_string(), String::new()]);
        assert_eq!(formats, vec!["s".to_string()]);
    }

    #[test]
    fn oefmt_renders_format_string_and_arguments() {
        let cases: &[(&str, &str, &[super::FmtArg], &str)] = &[
            (
                "verbatim",
                "dictionary is empty",
                &[],
                "RuntimeError: dictionary is empty",
            ),
            (
                "one_text",
                "cannot add %s",
                &[super::FmtArg::Text("int")],
                "RuntimeError: cannot add int",
            ),
            (
                "two_texts",
                "cannot add %s to %s",
                &[super::FmtArg::Text("int"), super::FmtArg::Text("str")],
                "RuntimeError: cannot add int to str",
            ),
            (
                "scalar",
                "%d %s",
                &[super::FmtArg::Int(-42), super::FmtArg::Text("items")],
                "RuntimeError: -42 items",
            ),
        ];
        for (name, fmt, args, want) in cases {
            let err = super::oefmt(std::ptr::null_mut(), fmt, args);
            assert_eq!(err.render_exception(), *want, "case {name}");
        }
    }

    #[test]
    fn oefmt_one_is_operrfmt_init_and_defers_until_message_read() {
        // `error.py get_operrcls2.OpErrFmt.__init__`: store w_type, x0, and
        // the `xstrings`. `_compute_value` runs on first read.
        let payload = pyre_object::unicodeobject::alloc_utf8_payload(b"-1.1", true);
        let err = super::oefmt_one(
            super::PyErrorKind::ValueError,
            std::ptr::null_mut(),
            payload as pyre_object::gc_hook::GCREF,
            b's',
            "expected a nonnegative input, got ",
            "",
        );
        assert!(
            err.has_deferred_fmt(),
            "OpErrFmt stores the %s operand until _compute_value"
        );
        assert_eq!(err.message_text(), "expected a nonnegative input, got -1.1");
        assert!(!err.has_deferred_fmt());
    }

    #[test]
    fn oefmt_name_error_one_sets_name_when_the_instance_is_built() {
        // `error.py OpErrFmtWithNameError`: the raise stores `x0` alone;
        // `get_w_value` passes it as the message operand and as `name`.
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let raise = || {
            let payload =
                pyre_object::unicodeobject::alloc_utf8_payload("h\u{e9}".as_bytes(), true);
            super::oefmt_name_error_one(
                pyre_object::interp_exceptions::lookup_exc_class_for_kind(
                    pyre_object::interp_exceptions::ExcKind::NameError,
                ),
                payload as pyre_object::gc_hook::GCREF,
                b's',
                "free variable '",
                "'",
            )
        };
        let check = |w_value: pyre_object::PyObjectRef| {
            let w_name = unsafe { pyre_object::interp_exceptions::w_exception_get_name(w_value) };
            assert!(!w_name.is_null());
            assert_eq!(
                unsafe { pyre_object::w_str_get_wtf8(w_name) }.as_bytes(),
                "h\u{e9}".as_bytes()
            );
        };
        let mut err = raise();
        assert!(err.has_deferred_fmt());
        assert!(
            err.w_name_context.is_null(),
            "nothing is wrapped at the raise"
        );
        check(err.to_exc_object());
        assert_eq!(err.message_text(), "free variable 'h\u{e9}'");
        let mut err = raise();
        let Ok(w_value) = err.normalize_exception(pyre_object::PY_NULL) else {
            panic!("normalize");
        };
        check(w_value);
        // `get_w_value` itself answers the instance, not the message, and
        // stores it; a message read before it leaves `x0` for `name`.
        for read_message_first in [false, true] {
            let mut err = raise();
            if read_message_first {
                assert_eq!(err.message_text(), "free variable 'h\u{e9}'");
            }
            let w_value = err.get_w_value(pyre_object::PY_NULL).expect("get_w_value");
            assert!(unsafe { pyre_object::is_exception(w_value) });
            check(w_value);
            assert_eq!(err.to_exc_object(), w_value);
            assert_eq!(
                err.normalize_exception(pyre_object::PY_NULL).ok(),
                Some(w_value)
            );
            assert_eq!(err.render_exception(), "NameError: free variable 'h\u{e9}'");
        }
    }

    #[test]
    fn oefmt_one_percent_r_defers_until_message_read() {
        // `error.py get_operrcls2.OpErrFmt.__init__`: store w_type, x0, and
        // the `xstrings`. `_compute_value` runs `space.repr` on first read.
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let _ = crate::builtins::new_builtin_module_dict();
        let w_src = pyre_object::w_str_new_managed("x");
        let err = super::oefmt_one(
            super::PyErrorKind::ValueError,
            std::ptr::null_mut(),
            w_src as pyre_object::gc_hook::GCREF,
            b'R',
            "invalid literal for int() with base 10: ",
            "",
        );
        assert!(
            err.has_deferred_fmt(),
            "OpErrFmt stores the %R operand until _compute_value"
        );
        assert_eq!(
            err.message_text(),
            "invalid literal for int() with base 10: 'x'"
        );
        assert!(!err.has_deferred_fmt());
    }

    #[test]
    fn oefmt_single_t_folds_literal_percents_around_the_code() {
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let _ = crate::builtins::new_builtin_module_dict();
        let w_src = pyre_object::w_str_new_managed("x");
        let err = majit_macros::split_valuefmt!(
            super::oefmt_single_t(std::ptr::null_mut()),
            "100%% of %T is 50%%",
            w_src as pyre_object::gc_hook::GCREF,
        );
        assert!(err.has_deferred_fmt());
        assert_eq!(err.message_text(), "100% of str is 50%");
    }

    #[test]
    fn split_valuefmt_is_decompose_valuefmt_of_the_literal() {
        fn parts(
            _x0: (),
            code: u8,
            xstring0: &'static str,
            xstring1: &'static str,
        ) -> (Vec<String>, Vec<String>) {
            (
                vec![xstring0.to_string(), xstring1.to_string()],
                vec![char::from(code).to_string()],
            )
        }
        macro_rules! check {
            ($($valuefmt:literal,)*) => {
                $(assert_eq!(
                    majit_macros::split_valuefmt!(parts(), $valuefmt, ()),
                    super::decompose_valuefmt($valuefmt),
                    "for {:?}",
                    $valuefmt
                );)*
            };
        }
        check!(
            "100%% of %T is 50%%",
            "%%%s%%",
            "%s leads",
            "trails %T",
            "%T",
            "caf\u{e9} \"%s\" \\ tail",
            // The formats of the converted sites.
            "cannot access local variable '%s' where it is not associated with a value",
            "'%T' object cannot be interpreted as an integer",
            "__index__ returned non-int (type %T)",
            "'%T' object is not iterable",
            "object of type '%T' has no len()",
            "Value after * must be an iterable, not %T",
            "Value after ** must be a mapping, not %T",
            "expected a nonnegative input, got %s",
        );
    }

    #[test]
    fn oefmt_one_message_bytes_are_the_xstrings_around_the_value() {
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let _ = crate::builtins::new_builtin_module_dict();
        // WTF-8 for a lone `U+D800`.
        let surrogate: &[u8] = &[0xED, 0xA0, 0x80];
        let text = |bytes: &[u8]| {
            pyre_object::unicodeobject::alloc_utf8_payload(bytes, true)
                as pyre_object::gc_hook::GCREF
        };
        let w_str = |s: &str| pyre_object::w_str_new_managed(s) as pyre_object::gc_hook::GCREF;
        let w_surrogate = pyre_object::unicodeobject::w_str_from_wtf8_managed(
            rustpython_wtf8::Wtf8::from_bytes(surrogate)
                .expect("the encoding of a lone surrogate is WTF-8")
                .to_owned(),
        ) as pyre_object::gc_hook::GCREF;
        let accents = "\u{e9}".repeat(300);
        let clipped = format!("<'{}>", "\u{e9}".repeat(199));
        let cases: &[(&str, u8, pyre_object::gc_hook::GCREF, &str, &str, &[u8])] = &[
            ("s", b's', text(b"abc"), "<", ">", b"<abc>"),
            ("s_empty_head", b's', text(b"abc"), "", ">", b"abc>"),
            ("s_empty_tail", b's', text(b"abc"), "<", "", b"<abc"),
            ("s_empty_value", b's', text(b""), "<", ">", b"<>"),
            (
                "s_surrogate",
                b's',
                text(surrogate),
                "<",
                ">",
                b"<\xED\xA0\x80>",
            ),
            ("T", b'T', w_str("x"), "<", ">", b"<str>"),
            ("T_empty_head", b'T', w_str("x"), "", ">", b"str>"),
            ("T_empty_tail", b'T', w_str("x"), "<", "", b"<str"),
            (
                "N",
                b'N',
                crate::typedef::gettypeobject(&pyre_object::INT_TYPE)
                    as pyre_object::gc_hook::GCREF,
                "<",
                ">",
                b"<int>",
            ),
            ("R", b'R', w_str("x"), "<", ">", b"<'x'>"),
            ("R_empty_head", b'R', w_str("x"), "", ">", b"'x'>"),
            ("R_empty_tail", b'R', w_str("x"), "<", "", b"<'x'"),
            ("R_surrogate", b'R', w_surrogate, "<", ">", b"<'\\ud800'>"),
            (
                "R_clipped",
                b'R',
                w_str(&accents),
                "<",
                ">",
                clipped.as_bytes(),
            ),
        ];
        for &(name, code, x0, xstring0, xstring1, want) in cases {
            let err = super::oefmt_one(
                PyErrorKind::ValueError,
                std::ptr::null_mut(),
                x0,
                code,
                xstring0,
                xstring1,
            );
            assert!(err.message.is_null(), "case {name}");
            assert!(err.has_deferred_fmt(), "case {name}");
            let operands = (err.fmt_x0, err.fmt_xstring0, err.fmt_xstring1);
            assert!(err.ensure_deferred_computed(), "case {name}");
            let message = err.message as *const pyre_object::unicodeobject::UnicodeValueStorage;
            assert_eq!(
                unsafe { pyre_object::unicodeobject::utf8_payload_bytes(message) },
                want,
                "case {name}"
            );
            // `_compute_value` leaves `x0` and `xstrings` on the instance.
            assert_eq!(err.fmt_code, code, "case {name}");
            assert_eq!(
                (err.fmt_x0, err.fmt_xstring0, err.fmt_xstring1),
                operands,
                "case {name}"
            );
            assert!(!err.has_deferred_fmt(), "case {name}");
            // `get_w_value` tests `_w_value`: no second computation.
            let computed = err.message;
            assert!(err.ensure_deferred_computed(), "case {name}");
            assert_eq!(err.message, computed, "case {name}");
        }
    }

    #[test]
    fn a_computed_deferred_message_reads_like_a_stored_one() {
        let _ = crate::builtins::new_builtin_module_dict();
        crate::test_hooks::install_hash_hook();
        let w_type = crate::builtins::lookup_exc_class("TypeError").expect("TypeError");
        let mut err = majit_macros::split_valuefmt!(
            super::oefmt_single_t(w_type),
            "object of type '%T' has no len()",
            pyre_object::w_int_new(5) as pyre_object::gc_hook::GCREF,
        );
        let want = "object of type 'int' has no len()";
        assert!(err.has_display_message());
        assert!(!err.has_deferred_fmt());
        assert_eq!(err.fmt_code, b'T');
        let computed = err.message;
        assert_eq!(err.message_text(), want);
        let exc = err.to_exc_object();
        let w_value = err.get_w_value(pyre_object::PY_NULL).expect("get_w_value");
        assert_eq!(w_value, exc);
        assert_eq!(err.render_exception(), format!("TypeError: {want}"));
        assert_eq!(err.message, computed);
    }

    /// `_compute_value` raises MemoryError out of `get_w_value`; `_w_value`
    /// stays None, so the next read computes it.
    #[test]
    fn a_refused_compute_value_is_memory_error_and_stays_pending() {
        // A type id no other type of this test uses; only `STR` is refused.
        const STR_TYPE_ID: u32 = 4095;
        fn refuse_str(type_id: u32, payload_size: usize) -> pyre_object::gc_hook::GCREF {
            if type_id == STR_TYPE_ID {
                return std::ptr::null_mut();
            }
            majit_gc::header::alloc_varsize_with_gc_header_zeroed(payload_size, type_id)
                as pyre_object::gc_hook::GCREF
        }
        // `exc_data` belongs to the thread that raised, as in a real raise.
        fn published() -> bool {
            majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|cell| cell.get()) != 0
        }
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                majit_gc::set_active_raise_memory_error(None);
                majit_gc::set_active_exception_occurred(None);
                pyre_object::gc_hook::clear_gc_alloc_hook();
                pyre_object::lowlevel_string::clear_lowlevel_str_gc_type_id();
                let _ = crate::runtime_ops::rpyexc_fetch_exception();
            }
        }
        let _ctx = crate::PyExecutionContext::default();
        let _ = crate::builtins::new_builtin_module_dict();
        crate::test_hooks::install_hash_hook();
        let w_type = crate::builtins::lookup_exc_class("ValueError").expect("ValueError");
        let mut err = majit_macros::split_valuefmt!(
            super::oefmt_single_s(w_type),
            "expected a nonnegative input, got %s",
            "-1.1",
        );
        let operands = (err.fmt_x0, err.fmt_xstring0, err.fmt_xstring1, err.fmt_code);
        {
            let _hook_lock = pyre_object::gc_hook::hook_test_guard();
            let _ = crate::runtime_ops::rpyexc_fetch_exception();
            let _restore = Restore;
            majit_gc::set_active_raise_memory_error(Some(
                pyre_object::interp_exceptions::publish_memory_error,
            ));
            majit_gc::set_active_exception_occurred(Some(published));
            pyre_object::lowlevel_string::set_lowlevel_str_gc_type_id(STR_TYPE_ID);
            pyre_object::gc_hook::register_gc_alloc_hook(refuse_str);

            assert!(!err.ensure_deferred_computed());
            assert!(published());
            assert!(err.has_deferred_fmt());
            assert_eq!(
                (err.fmt_x0, err.fmt_xstring0, err.fmt_xstring1, err.fmt_code),
                operands
            );
            let raised = crate::runtime_ops::fetch_memory_error();
            assert_eq!(raised.kind, PyErrorKind::MemoryError);
            assert!(!published());

            // `get_w_value` raises it and leaves `_w_value` unset.
            let raised = err
                .get_w_value(pyre_object::PY_NULL)
                .expect_err("_compute_value raised MemoryError");
            assert_eq!(raised.kind, PyErrorKind::MemoryError);
            assert!(!published());
            assert!(err.exc_object.is_null());
            assert!(err.has_deferred_fmt());

            // So does its caller.
            let raised = err
                .normalize_exception(pyre_object::PY_NULL)
                .expect_err("_compute_value raised MemoryError");
            assert_eq!(raised.kind, PyErrorKind::MemoryError);
            assert!(!published());

            // A caller with no error channel leaves it published.
            assert!(!err.has_display_message());
            assert!(published());
            assert!(err.has_deferred_fmt());
            assert!(err.to_exc_object().is_null());
            assert!(published());
            assert!(err.has_deferred_fmt());
            let _ = crate::runtime_ops::rpyexc_fetch_exception();

            // `pyopcode.py PyFrame.handle_bytecode`: MemoryError raised inside
            // the `except OperationError` handler leaves this frame.
            let mut in_flight = err.clone();
            assert!(!crate::eval::handle_bytecode_record_context(
                &mut in_flight,
                crate::eval::ContextSource::GeneratorChain,
            ));
            assert_eq!(in_flight.kind, PyErrorKind::MemoryError);
            assert_ne!(in_flight.as_raw(), err.as_raw());
            assert!(!published());
            assert!(err.has_deferred_fmt());
        }
        assert_eq!(err.message_text(), "expected a nonnegative input, got -1.1");
        assert!(!err.has_deferred_fmt());
    }

    #[test]
    fn oefmt_single_s_defers_until_message_read() {
        // `error.py OpErrFmt.__init__` stores xstrings and x0; `_compute_value`
        // joins them on first read. A single `%s` text takes that path so the
        // except arm is malloc + setfield, not `String::from` + `make_pyerror`.
        let err = majit_macros::split_valuefmt!(
            super::oefmt_single_s(std::ptr::null_mut()),
            "expected a nonnegative input, got %s",
            "-1.1",
        );
        assert!(
            err.has_deferred_fmt(),
            "OpErrFmt stores the %s operand until _compute_value"
        );
        assert_eq!(err.message_text(), "expected a nonnegative input, got -1.1");
        assert!(
            !err.has_deferred_fmt(),
            "the computed message ends the pending state"
        );

        // Stored operand is the rstr STR itself (`OpErrFmt.__init__` x0).
        let text = "abc \u{e0}\u{e8}\u{ec}\u{f2}\u{f9}";
        let err = majit_macros::split_valuefmt!(
            super::oefmt_single_s(std::ptr::null_mut()),
            "got %s",
            text,
        );
        assert!(err.has_deferred_fmt());
        assert_eq!(
            unsafe { pyre_object::unicodeobject::utf8_payload_wtf8(err.fmt_x0 as _) }.as_bytes(),
            text.as_bytes()
        );
        assert_eq!(err.message_text(), format!("got {text}"));
    }

    #[test]
    fn oefmt_takes_a_byte_string_for_percent_s() {
        // `error.py _compute_value`'s final `else`, which
        // `interpreter/test/test_error.py test_oefmt_utf8` exercises: a UTF-8
        // byte string reaches `%s` and reads back as the same text a `str`
        // operand would have produced.
        let text = "abc \u{e0}\u{e8}\u{ec}\u{f2}\u{f9}";
        let from_bytes = super::oefmt(
            std::ptr::null_mut(),
            "%s",
            &[super::FmtArg::Bytes(text.as_bytes())],
        );
        let from_text = super::oefmt(std::ptr::null_mut(), "%s", &[super::FmtArg::Text(text)]);
        assert_eq!(from_bytes.message_wtf8(), from_text.message_wtf8());
        assert_eq!(
            from_bytes.render_exception(),
            format!("RuntimeError: {text}")
        );
    }

    #[test]
    fn oefmt_keeps_a_surrogate_encoded_in_a_byte_string() {
        // WTF-8 for a lone `U+D800`.  `_compute_value` decodes `%8` with
        // `allow_surrogates` and hands `%s` its bytes untouched, so neither
        // conversion replaces this.
        let bytes = [0xEDu8, 0xA0, 0x80];
        let expected = rustpython_wtf8::Wtf8::from_bytes(&bytes)
            .expect("the encoding of a lone surrogate is WTF-8")
            .to_owned();
        for valuefmt in ["%s", "%8"] {
            let err = super::oefmt(
                std::ptr::null_mut(),
                valuefmt,
                &[super::FmtArg::Bytes(&bytes)],
            );
            assert_eq!(err.message_wtf8(), expected, "for {valuefmt}");
        }
    }

    #[test]
    fn oefmt_replaces_invalid_utf8_for_percent_8() {
        let err = super::oefmt(
            std::ptr::null_mut(),
            "bad bytes: %8",
            &[super::FmtArg::Bytes(b"left\xffright")],
        );
        assert_eq!(
            err.render_exception(),
            "RuntimeError: bad bytes: left\u{fffd}right"
        );
    }

    #[test]
    #[should_panic(expected = "oefmt format %d requires Int argument, got Text")]
    fn oefmt_rejects_an_operand_of_the_wrong_kind() {
        let _ = super::oefmt(
            std::ptr::null_mut(),
            "count: %d",
            &[super::FmtArg::Text("not an integer")],
        );
    }

    #[test]
    fn write_exception_includes_traceback_header() {
        let err = PyError::type_error("bad operand");
        let mut out = Vec::new();
        write_exception(&mut out, &err, true).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("Traceback (most recent call last):"));
        assert!(text.contains("TypeError: bad operand"));
    }

    #[test]
    fn traceback_frame_names_module_matches_frozen_and_installed_paths() {
        let cases: &[(&str, &str, &[&str], bool)] = &[
            (
                "frozen_exact",
                "<frozen importlib._bootstrap>",
                &["<frozen importlib._bootstrap>", "importlib/_bootstrap.py"],
                true,
            ),
            (
                "frozen_longer_prefix",
                "<frozen importlib._bootstrap_external>",
                &["<frozen importlib._bootstrap>", "importlib/_bootstrap.py"],
                false,
            ),
            (
                "installed_tail",
                "/usr/lib/python3.14/importlib/_bootstrap.py",
                &["importlib/_bootstrap.py"],
                true,
            ),
            (
                "installed_tail_windows",
                r"C:\Python314\Lib\importlib\_bootstrap.py",
                &["importlib/_bootstrap.py"],
                true,
            ),
            (
                "needs_separator",
                "/app/my_importlib/_bootstrap.py",
                &["importlib/_bootstrap.py"],
                false,
            ),
            (
                "needs_separator_prefix",
                "/app/notimportlib/_bootstrap.py",
                &["importlib/_bootstrap.py"],
                false,
            ),
            (
                "application_frame",
                "/app/main.py",
                &["<frozen importlib._bootstrap>", "importlib/_bootstrap.py"],
                false,
            ),
            ("application_frame_empty_names", "/app/main.py", &[], false),
        ];
        for (name, filename, modules, want) in cases {
            assert_eq!(
                super::traceback_frame_names_module(filename, modules),
                *want,
                "case {name}",
            );
        }
    }

    #[test]
    fn an_unmaterialised_error_reports_no_traceback() {
        // `error.py OperationError._application_traceback` starts as `None`.
        // Reading the carrier field must not materialise the application
        // exception merely to answer that no traceback has been recorded.
        let err = super::PyError::type_error("bad operand");
        assert!(err.exc_object.is_null());
        assert!(err.get_traceback().is_null());
        assert!(!err.has_any_traceback());
        assert!(!err.got_any_traceback());
        assert!(err.exc_object.is_null(), "the reads must not materialise");
    }

    #[test]
    fn an_unmaterialised_error_answers_async_from_its_kind() {
        // The guard sites ask this on the swallow path of every miss, so it
        // must not build an instance to answer.  `kind` settles both
        // disjuncts before materialisation: nothing unmaterialised is a
        // `KeyboardInterrupt`, which has no `ExcKind` at all.
        let mut ordinary = super::PyError::type_error("bad operand");
        assert!(!ordinary.r#async(pyre_object::PY_NULL));
        assert!(
            ordinary.exc_object.is_null(),
            "the read must not materialise"
        );

        let mut exiting = super::PyError::new(super::PyErrorKind::SystemExit, "0");
        assert!(exiting.r#async(pyre_object::PY_NULL));
        assert!(
            exiting.exc_object.is_null(),
            "the read must not materialise"
        );
    }

    #[test]
    fn attribute_error_with_context_keeps_the_receiver_through_materialisation() {
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let obj = pyre_object::w_list_new(vec![]);
        let mut err = PyError::attribute_error_with_context("missing", obj, "absent");
        assert!(!err.w_obj_context.is_null());
        assert!(!err.w_name_context.is_null());
        let exc = err.to_exc_object();
        assert!(!exc.is_null());
        let stored = unsafe { pyre_object::interp_exceptions::w_exception_get_attr_obj(exc) };
        assert!(!stored.is_null());
        let name = unsafe { pyre_object::interp_exceptions::w_exception_get_name(exc) };
        assert!(!name.is_null());
    }

    /// A collection copies the carrier and writes the new address into the
    /// rooted slot. Reload must follow that slot, so the GC fields
    /// are read from the copy rather than from the pre-move object.
    #[test]
    fn pinned_carrier_reloads_every_gc_field_a_walk_rewrites() {
        let dummy = |addr: usize| addr as pyre_object::PyObjectRef;
        let mut err = PyError::attribute_error("missing");
        err.set_w_type(dummy(0x0400));
        err.set_exc_object(dummy(0x1000));
        err.set_w_name_context(dummy(0x2000));
        err.set_w_obj_context(dummy(0x3000));
        err.set_fmt_x0(dummy(0x4000) as pyre_object::gc_hook::GCREF);
        unsafe {
            (*err.raw()).fmt_xstring0 = dummy(0x5000) as pyre_object::gc_hook::GCREF;
            (*err.raw()).fmt_xstring1 = dummy(0x6000) as pyre_object::gc_hook::GCREF;
        }
        let roots = pyre_object::gc_roots::push_roots();
        let base = err.pin(&roots);
        let handle = err.as_raw();
        // A moving collection copies the object, then stores the new
        // address in the rooted slot. Adding to the pointer in place
        // lands inside the old object and reads the next field.
        let forwarded =
            pyre_object::lltype::malloc_typed_managed(unsafe { std::ptr::read(handle) });
        pyre_object::gc_roots::walk_shadow_stack(|slot| {
            if std::ptr::eq(*slot, handle as pyre_object::PyObjectRef) {
                *slot = forwarded as pyre_object::PyObjectRef;
            }
        });
        err.reload(&roots, base);
        assert_eq!(err.as_raw(), forwarded);
        assert_eq!(err.w_type as usize, 0x0400);
        assert_eq!(err.exc_object as usize, 0x1000);
        assert_eq!(err.w_name_context as usize, 0x2000);
        assert_eq!(err.w_obj_context as usize, 0x3000);
        assert_eq!(err.fmt_x0 as usize, 0x4000);
        assert_eq!(err.fmt_xstring0 as usize, 0x5000);
        assert_eq!(err.fmt_xstring1 as usize, 0x6000);
    }

    #[test]
    fn match_compares_w_type_without_materialising() {
        let _ = crate::builtins::new_builtin_module_dict();
        let mut err = super::PyError::type_error("bad operand");
        let type_error = crate::builtins::lookup_exc_class("TypeError").expect("TypeError");
        let value_error = crate::builtins::lookup_exc_class("ValueError").expect("ValueError");
        assert!(err.match_(pyre_object::PY_NULL, type_error));
        assert!(!err.match_(pyre_object::PY_NULL, value_error));
        assert!(
            err.exc_object.is_null(),
            "match_ must not instantiate w_type(w_value)"
        );
    }

    #[test]
    fn oefmt_percent_t_dropped_without_a_read_leaves_message_null() {
        let _ = crate::builtins::new_builtin_module_dict();
        crate::test_hooks::install_hash_hook();
        let obj = pyre_object::w_int_new(5);
        let w_type = crate::builtins::lookup_exc_class("TypeError").expect("TypeError");
        let err = majit_macros::split_valuefmt!(
            super::oefmt_single_t(w_type),
            "object of type '%T' has no len()",
            obj as pyre_object::gc_hook::GCREF,
        );
        assert!(
            err.message.is_null(),
            "OpErrFmt.__init__ must not call _compute_value"
        );
        assert!(!err.fmt_x0.is_null());
        assert_eq!(err.fmt_code, b'T');
        // `OpErrFmt.xstrings` are the constants themselves, not copies.
        assert_eq!(
            err.fmt_xstring0,
            pyre_object::unicodeobject::prebuilt_str_storage("object of type '")
                as pyre_object::gc_hook::GCREF
        );
        assert_eq!(
            err.fmt_xstring1,
            pyre_object::unicodeobject::prebuilt_str_storage("' has no len()")
                as pyre_object::gc_hook::GCREF
        );
        assert_eq!(err.kind, PyErrorKind::TypeError);
        drop(err);
    }

    #[test]
    fn oefmt_property_r_and_s_format_is_eager() {
        // `PyErrorObject.fmt_x0` is `OpErrFmt.x0` for a single `%T`.
        // `_properror`'s `"property %R of '%s' object has no %s"` needs a
        // carrier extension to defer; until then `_compute_value` runs here.
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let _ = crate::builtins::new_builtin_module_dict();
        let w_name = pyre_object::w_str_new_managed("foo");
        let w_type = crate::builtins::lookup_exc_class("AttributeError").expect("AttributeError");
        let err = super::oefmt(
            w_type,
            "property %R of '%s' object has no %s",
            &[
                super::FmtArg::Obj(w_name),
                super::FmtArg::Text("C"),
                super::FmtArg::Text("setter"),
            ],
        );
        assert!(
            !err.message.is_null(),
            "mixed %R+%s cannot ride the single-%T deferred carrier"
        );
        assert_eq!(err.fmt_code, 0);
        assert_eq!(
            err.message_wtf8().as_str(),
            Ok("property 'foo' of 'C' object has no setter")
        );
        assert_eq!(err.kind, PyErrorKind::AttributeError);
    }

    #[test]
    fn oefmt_noargs_stores_the_prebuilt_literal_verbatim() {
        let _ = crate::builtins::new_builtin_module_dict();
        let err = super::oefmt_noargs(PyErrorKind::IndexError, "pop %s from empty list");
        let index_error = crate::builtins::lookup_exc_class("IndexError").expect("IndexError");
        assert_eq!(err.kind, PyErrorKind::IndexError);
        assert_eq!(err.w_type, index_error);
        assert_eq!(err.message_text(), "pop %s from empty list");
        // `OpErrFmtNoArgs._value` is the constant itself, not a copy.
        let again = super::oefmt_noargs(PyErrorKind::IndexError, "pop %s from empty list");
        assert_eq!(err.message, again.message);
    }

    #[test]
    fn oefmt_noargs_zero_division_keeps_the_value_lazy() {
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let _ = crate::builtins::new_builtin_module_dict();
        let w_type =
            crate::builtins::lookup_exc_class("ZeroDivisionError").expect("ZeroDivisionError");
        let roots = pyre_object::gc_roots::push_roots();
        let type_slot = roots.pin_roots(&[w_type]);
        let mut err = super::oefmt_noargs(PyErrorKind::ZeroDivisionError, "division by zero");
        let err_slot = err.pin(&roots);
        err.reload(&roots, err_slot);
        let message = pyre_object::unicodeobject::prebuilt_str_storage("division by zero")
            as pyre_object::gc_hook::GCREF;
        assert_eq!(err.kind, PyErrorKind::ZeroDivisionError);
        assert_eq!(err.w_type, roots.get(type_slot));
        assert_eq!(err.message, message);
        assert!(err.exc_object.is_null());
        assert_eq!(err.fmt_code, 0);
        let again = super::oefmt_noargs(PyErrorKind::ZeroDivisionError, "division by zero");
        err.reload(&roots, err_slot);
        assert_eq!(err.message, again.message);
        assert!(err.exc_object.is_null());
        assert!(again.exc_object.is_null());
    }

    #[test]
    fn oefmt_noargs_zero_division_normalizes_args_and_str() {
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let _ = crate::builtins::new_builtin_module_dict();
        let w_type =
            crate::builtins::lookup_exc_class("ZeroDivisionError").expect("ZeroDivisionError");
        let roots = pyre_object::gc_roots::push_roots();
        let type_slot = roots.pin_roots(&[w_type]);
        for normalize in [false, true] {
            let mut err = super::oefmt_noargs(PyErrorKind::ZeroDivisionError, "division by zero");
            let err_slot = err.pin(&roots);
            err.reload(&roots, err_slot);
            assert!(err.exc_object.is_null());
            let exc = if normalize {
                err.normalize_exception(pyre_object::PY_NULL)
                    .expect("normalize ZeroDivisionError")
            } else {
                err.to_exc_object()
            };
            let exc_slot = roots.pin_roots(&[exc]);
            err.reload(&roots, err_slot);
            assert_eq!(err.exc_object, roots.get(exc_slot));
            assert_eq!(err.w_type, roots.get(type_slot));
            assert_eq!(
                crate::baseobjspace::exception_getclass(roots.get(exc_slot)),
                roots.get(type_slot)
            );
            let args = unsafe {
                pyre_object::interp_exceptions::w_exception_get_args_storage(roots.get(exc_slot))
            };
            assert_eq!(
                unsafe { pyre_object::interp_exceptions::rlist_len(args) },
                1
            );
            let msg = unsafe { pyre_object::interp_exceptions::rlist_getitem(args, 0) };
            assert_eq!(
                unsafe { pyre_object::w_str_get_value_opt(msg) },
                Some("division by zero")
            );
            assert_eq!(
                unsafe { pyre_object::unicodeobject::w_str_storage(msg) }
                    as pyre_object::gc_hook::GCREF,
                err.message
            );
            let text = unsafe { crate::display::py_str_wtf8(roots.get(exc_slot)) }
                .expect("str(ZeroDivisionError)");
            assert_eq!(text.as_str(), Ok("division by zero"));
            err.reload(&roots, err_slot);
            assert_eq!(err.to_exc_object(), roots.get(exc_slot));
        }
    }

    #[test]
    fn get_w_value_wraps_the_message_str() {
        // `error.py OperationError.get_w_value`: `space.newtext(value, lgt)`
        // wraps the existing rstr (`OpErrFmtNoArgs._value`).
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let _ = crate::builtins::new_builtin_module_dict();
        let mut err = super::oefmt_noargs(
            PyErrorKind::ValueError,
            "type name must not contain null characters",
        );
        let message = err.message;
        let w_value = err.get_w_value(pyre_object::PY_NULL).expect("get_w_value");
        assert_eq!(
            unsafe { pyre_object::unicodeobject::w_str_storage(w_value) }
                as pyre_object::gc_hook::GCREF,
            message
        );
        assert_eq!(
            unsafe { pyre_object::w_str_get_value_opt(w_value) },
            Some("type name must not contain null characters")
        );
    }

    #[test]
    fn oefmt_percent_t_len_messages_match_type_name() {
        let _ = crate::builtins::new_builtin_module_dict();
        crate::test_hooks::install_hash_hook();

        let range = pyre_object::w_range_new_i64(0, 3, 1);
        let iter = crate::baseobjspace::iter(range).expect("iter(range(3))");
        let hint = crate::baseobjspace::length_hint(iter, 0).expect("length_hint");
        assert_eq!(hint, 3);
        let err = crate::baseobjspace::len(iter).expect_err("len(iter(range(3)))");
        assert_eq!(
            err.message_text(),
            "object of type 'range_iterator' has no len()"
        );

        let err = crate::baseobjspace::len(pyre_object::w_int_new(5)).expect_err("len(5)");
        assert_eq!(err.message_text(), "object of type 'int' has no len()");

        let w_cls = pyre_object::w_type_new("NoLen", pyre_object::PY_NULL, std::ptr::null_mut());
        let inst = pyre_object::w_instance_new(w_cls);
        let err = crate::baseobjspace::len(inst).expect_err("len(NoLen())");
        assert_eq!(err.message_text(), "object of type 'NoLen' has no len()");
    }

    #[test]
    fn oefmt_percent_t_readers_see_the_same_text() {
        let _ = crate::builtins::new_builtin_module_dict();
        crate::test_hooks::install_hash_hook();
        let obj = pyre_object::w_int_new(5);
        let w_type = crate::builtins::lookup_exc_class("TypeError").expect("TypeError");
        let mut err = majit_macros::split_valuefmt!(
            super::oefmt_single_t(w_type),
            "object of type '%T' has no len()",
            obj as pyre_object::gc_hook::GCREF,
        );
        let want = "object of type 'int' has no len()";
        assert_eq!(err.message_text(), want);
        assert_eq!(
            err.message_wtf8(),
            rustpython_wtf8::Wtf8Buf::from_string(want.to_string())
        );
        assert_eq!(err.render_exception(), format!("TypeError: {want}"));
        let w_value = err.get_w_value(pyre_object::PY_NULL).expect("get_w_value");
        let text = crate::baseobjspace::text_w(w_value).expect("text_w");
        assert_eq!(text, want);
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__error.rs"
    ));
}
