//! `_lsprof` module — PyPy: `pypy/module/_lsprof/interp_lsprof.py`.
//!
//! `moduledef.py` publishes only `Profiler`; the stats entry objects are
//! returned by `Profiler.getstats()` but are not bound in the module namespace.

use pyre_interpreter::module::time::timeutils;
use pyre_object::gc_hook::GCREF;
use pyre_object::identitydict::{IdentityDictStrategy, IdentityKey};
use pyre_object::*;
use rustpython_wtf8::{Wtf8, Wtf8Buf};

/// `interp_lsprof.py W_Profiler`. The entry trees and the context stack
/// belong to the wrapper object. A user subclass (`cProfile.Profile`) is
/// `typedef.py` `_getusercls` (`MapdictStorageMixin`).
#[pyre_interpreter::pyre_class("_lsprof.Profiler", cpython_heaptype, user_layout)]
#[derive(Default)]
pub struct W_Profiler {
    subcalls: bool,
    builtins: bool,
    current_context: PyObjectRef,
    w_callable: PyObjectRef,
    time_unit: f64,
    data: GCREF,
    /// `builtin_data` / `_get_or_make_builtin_entry`: stage-1 association
    /// list; the `(w_func, w_type)` RDict key is a follow-up.
    builtin_data: Vec<BuiltinEntry>,
    is_enabled: bool,
    total_timestamp: i64,
    total_real_time: f64,
}

/// `interp_lsprof.py W_StatsEntry`.  Its typedef publishes no `__new__`, so
/// no subclass of it can be instantiated and it carries no mapdict prefix; the
/// two references below are ordinary inline `gc_ptr_offsets` edges.
#[pyre_interpreter::pyre_class("_lsprof.profiler_entry", cpython_mutable)]
pub struct W_StatsEntry {
    frame: PyObjectRef,
    callcount: i64,
    reccallcount: i64,
    tt: f64,
    it: f64,
    w_calls: PyObjectRef,
}

/// `interp_lsprof.py W_StatsSubEntry`, likewise not instantiable and
/// therefore prefix-free.
#[pyre_interpreter::pyre_class("_lsprof.profiler_subentry", cpython_mutable)]
pub struct W_StatsSubEntry {
    frame: PyObjectRef,
    callcount: i64,
    reccallcount: i64,
    tt: f64,
    it: f64,
}

/// `interp_lsprof.py ProfilerSubEntry`.
#[pyre_interpreter::pyre_class("_lsprof._ProfilerSubEntry")]
pub struct ProfilerSubEntry {
    frame: PyObjectRef,
    ll_tt: i64,
    ll_it: i64,
    callcount: i64,
    recursivecallcount: i64,
    recursion_level: i64,
}

/// `interp_lsprof.py ProfilerEntry(ProfilerSubEntry)`. Leading payload is
/// field-for-field `ProfilerSubEntry`; `calls` is `self.calls = {}`.
#[pyre_interpreter::pyre_class("_lsprof._ProfilerEntry")]
pub struct ProfilerEntry {
    frame: PyObjectRef,
    ll_tt: i64,
    ll_it: i64,
    callcount: i64,
    recursivecallcount: i64,
    recursion_level: i64,
    /// `{ProfilerEntry: ProfilerSubEntry}` — erased `IdentityDictStorage` box.
    calls: GCREF,
}

/// `ProfilerEntry(ProfilerSubEntry)`: sibling structs, `_stop` twice.
const _: () = {
    assert!(
        std::mem::offset_of!(ProfilerEntry, frame) == std::mem::offset_of!(ProfilerSubEntry, frame)
    );
    assert!(
        std::mem::offset_of!(ProfilerEntry, ll_tt) == std::mem::offset_of!(ProfilerSubEntry, ll_tt)
    );
    assert!(
        std::mem::offset_of!(ProfilerEntry, ll_it) == std::mem::offset_of!(ProfilerSubEntry, ll_it)
    );
    assert!(
        std::mem::offset_of!(ProfilerEntry, callcount)
            == std::mem::offset_of!(ProfilerSubEntry, callcount)
    );
    assert!(
        std::mem::offset_of!(ProfilerEntry, recursivecallcount)
            == std::mem::offset_of!(ProfilerSubEntry, recursivecallcount)
    );
    assert!(
        std::mem::offset_of!(ProfilerEntry, recursion_level)
            == std::mem::offset_of!(ProfilerSubEntry, recursion_level)
    );
};

/// `interp_lsprof.py ProfilerContext`.
#[pyre_interpreter::pyre_class("_lsprof._ProfilerContext")]
pub struct ProfilerContext {
    entry: PyObjectRef,
    ll_subt: i64,
    previous: PyObjectRef,
    ll_t0: i64,
}

/// `interp_lsprof.py W_DelayedBuiltinStr`.
#[pyre_interpreter::pyre_class("DelayedBuiltinStr")]
#[majit_macros::jit_immutable_fields("w_func", "w_type")]
pub struct W_DelayedBuiltinStr {
    w_func: PyObjectRef,
    w_type: PyObjectRef,
    w_string: PyObjectRef,
}

struct BuiltinEntry {
    w_func: PyObjectRef,
    w_type: PyObjectRef,
    entry: PyObjectRef,
}

#[inline]
unsafe fn subentry<'a>(p: PyObjectRef) -> &'a mut ProfilerSubEntry {
    unsafe { &mut *(p as *mut ProfilerSubEntry) }
}

#[inline]
unsafe fn entry<'a>(p: PyObjectRef) -> &'a mut ProfilerEntry {
    unsafe { &mut *(p as *mut ProfilerEntry) }
}

#[inline]
unsafe fn context<'a>(p: PyObjectRef) -> &'a mut ProfilerContext {
    unsafe { &mut *(p as *mut ProfilerContext) }
}

#[inline]
unsafe fn profiler<'a>(p: PyObjectRef) -> &'a mut W_Profiler {
    unsafe { &mut *(p as *mut W_Profiler) }
}

#[inline]
unsafe fn identity_dict<'a>(d: GCREF) -> &'a mut pyre_object::identitydict::IdentityDictStorage {
    unsafe { &mut *(d as *mut pyre_object::identitydict::IdentityDictStorage) }
}

fn write_barrier_obj(obj: PyObjectRef) {
    pyre_object::gc_hook::try_gc_write_barrier(obj as GCREF);
}

fn read_timestamp() -> i64 {
    majit_rlib::rtimer::read_timestamp()
}

/// `time.time()` for `total_real_time`. Residual: unix `TIMEVAL` / `zeroed`.
#[majit_macros::dont_look_inside]
fn read_real_time() -> f64 {
    #[cfg(unix)]
    {
        majit_rlib::rtime::time()
    }
    #[cfg(not(unix))]
    {
        majit_rlib::rtimer::read_real_time()
    }
}

/// `isinstance(w_self, W_Profiler)` for `lsprof_call`.
#[majit_macros::dont_look_inside]
fn is_profiler(obj: PyObjectRef) -> bool {
    W_Profiler::from_obj(obj).is_some()
}

/// `event == 'call'` (and the other `lsprof_call` arms). Residual so the
/// `&str` compare does not flow into `w_str_new_managed`.
#[majit_macros::dont_look_inside]
fn event_is(event: &str, kind: &str) -> bool {
    event == kind
}

#[majit_macros::dont_look_inside]
fn profiler_builtins(w_self: PyObjectRef) -> bool {
    unsafe { profiler(w_self).builtins }
}

/// `W_Profiler` method receiver as the `PyObject` `setllprofile` stores.
#[majit_macros::dont_look_inside]
fn profiler_as_object(p: *mut W_Profiler) -> PyObjectRef {
    p as PyObjectRef
}

/// The seconds one unit of an external timer stands for.
///
/// [3.15-spec] with `timeunit=0` the timer's results are seconds, kept as
/// nanoseconds ↔ PyPy `timer_factor_for_external_timer` divides by the largest
/// word; evidence: v3.15.0 `Modules/_lsprof.c`
/// `_lsprof_Profiler_getstats_impl` sets `collect.factor` to one nanosecond,
/// or to `externalTimerUnit` when that is not zero.
fn timer_factor_for_external_timer(time_unit: f64) -> f64 {
    if time_unit == 0.0 {
        1.0 / timeutils::SECS_TO_NS as f64
    } else {
        time_unit
    }
}

impl ProfilerSubEntry {
    fn new(frame: PyObjectRef) -> PyObjectRef {
        let mut frame = frame;
        pyre_object::with_roots!(frame => {
            ProfilerSubEntry::allocate(ProfilerSubEntry {
                ob: PyObject::default(),
                frame,
                ll_tt: 0,
                ll_it: 0,
                callcount: 0,
                recursivecallcount: 0,
                recursion_level: 0,
            })
        })
    }

    fn stats(&self, factor: f64) -> PyObjectRef {
        let _roots = pyre_object::gc_roots::push_roots();
        let frame_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(self.frame);
        W_StatsSubEntry::allocate_stable(W_StatsSubEntry {
            ob: PyObject::default(),
            frame: pyre_object::gc_roots::shadow_stack_get(frame_slot),
            callcount: self.callcount,
            reccallcount: self.recursivecallcount,
            tt: factor * self.ll_tt as f64,
            it: factor * self.ll_it as f64,
        })
    }

    /// `ProfilerSubEntry._stop`.
    fn _stop(&mut self, tt: i64, it: i64) {
        self.recursion_level -= 1;
        if self.recursion_level == 0 {
            self.ll_tt += tt;
        } else {
            self.recursivecallcount += 1;
        }
        self.ll_it += it;
        self.callcount += 1;
    }
}

impl ProfilerEntry {
    fn new(frame: PyObjectRef) -> PyObjectRef {
        let mut frame = frame;
        pyre_object::with_roots!(frame => {
            let w_entry = ProfilerEntry::allocate(ProfilerEntry {
                ob: PyObject::default(),
                frame,
                ll_tt: 0,
                ll_it: 0,
                callcount: 0,
                recursivecallcount: 0,
                recursion_level: 0,
                calls: std::ptr::null_mut(),
            });
            let mut w_entry = w_entry;
            pyre_object::with_roots!(w_entry => {
                let calls = IdentityDictStrategy::cached().get_empty_storage();
                write_barrier_obj(w_entry);
                unsafe {
                    entry(w_entry).calls = calls;
                }
                w_entry
            })
        })
    }

    fn stats(&self, factor: f64) -> PyObjectRef {
        let _roots = pyre_object::gc_roots::push_roots();
        let frame_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(self.frame);
        let w_sublist = if self.calls.is_null() || unsafe { identity_dict(self.calls).is_empty() } {
            w_none()
        } else {
            let copy_base = pyre_object::gc_roots::shadow_stack_len();
            for &w_sub in unsafe { identity_dict(self.calls).values() } {
                let _ = pyre_object::gc_roots::pin_root(w_sub);
            }
            let copy_end = pyre_object::gc_roots::shadow_stack_len();
            let result_base = copy_end;
            for i in copy_base..copy_end {
                let w_sub = pyre_object::gc_roots::shadow_stack_get(i);
                let _ = pyre_object::gc_roots::pin_root(unsafe { subentry(w_sub) }.stats(factor));
            }
            let items = (result_base..pyre_object::gc_roots::shadow_stack_len())
                .map(pyre_object::gc_roots::shadow_stack_get)
                .collect();
            pyre_object::w_list_new(items)
        };
        let sublist_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_sublist);
        W_StatsEntry::allocate_stable(W_StatsEntry {
            ob: PyObject::default(),
            frame: pyre_object::gc_roots::shadow_stack_get(frame_slot),
            callcount: self.callcount,
            reccallcount: self.recursivecallcount,
            tt: factor * self.ll_tt as f64,
            it: factor * self.ll_it as f64,
            w_calls: pyre_object::gc_roots::shadow_stack_get(sublist_slot),
        })
    }

    /// `ProfilerEntry(ProfilerSubEntry)`: `_stop` is inherited upstream.
    fn _stop(&mut self, tt: i64, it: i64) {
        self.recursion_level -= 1;
        if self.recursion_level == 0 {
            self.ll_tt += tt;
        } else {
            self.recursivecallcount += 1;
        }
        self.ll_it += it;
        self.callcount += 1;
    }
}

impl W_DelayedBuiltinStr {
    fn new(w_func: PyObjectRef, w_type: PyObjectRef) -> PyObjectRef {
        let mut w_func = w_func;
        let mut w_type = w_type;
        pyre_object::with_roots!(w_func, w_type => {
            W_DelayedBuiltinStr::allocate(W_DelayedBuiltinStr {
                ob: PyObject::default(),
                w_func,
                w_type,
                w_string: PY_NULL,
            })
        })
    }

    fn wrap_string(&mut self) -> PyObjectRef {
        if self.w_string.is_null() {
            let mut w_func = self.w_func;
            let mut w_type = self.w_type;
            let w_string = pyre_object::with_roots!(w_func, w_type => {
                if w_type.is_null() {
                    create_spec_for_function(w_func)
                } else if w_func.is_null() {
                    create_spec_for_object(w_type)
                } else {
                    create_spec_for_method(w_func, w_type)
                }
            });
            let owner = self as *mut Self as PyObjectRef;
            write_barrier_obj(owner);
            self.w_string = w_string;
        }
        self.w_string
    }
}

/// `ProfilerEntry._get_or_make_subentry`. `PY_NULL` is `raise KeyError`
/// (miss with `make == false`).
#[majit_macros::elidable]
pub(crate) fn _get_or_make_subentry(
    w_self: PyObjectRef,
    w_entry: PyObjectRef,
    make: bool,
) -> PyObjectRef {
    let mut w_self = w_self;
    let mut w_entry = w_entry;
    if let Some(w_sub) = pyre_object::with_roots!(w_self, w_entry => {
        unsafe { identity_dict(entry(w_self).calls).getitem(&IdentityKey(w_entry)) }
    }) {
        return w_sub;
    }
    if make {
        pyre_object::with_roots!(w_self, w_entry => {
            let w_frame = unsafe { entry(w_entry).frame };
            let w_sub = ProfilerSubEntry::new(w_frame);
            let mut w_sub = w_sub;
            pyre_object::with_roots!(w_self, w_entry, w_sub => {
                unsafe {
                    identity_dict(entry(w_self).calls)
                        .insert(IdentityKey(w_entry), w_sub);
                }
                w_sub
            })
        })
    } else {
        PY_NULL
    }
}

#[majit_macros::dont_look_inside]
fn profiler_context_new(w_prof: PyObjectRef, w_entry: PyObjectRef) -> PyObjectRef {
    let mut w_entry = w_entry;
    let mut w_previous = unsafe { profiler(w_prof).current_context };
    let mut w_prof = w_prof;
    pyre_object::with_roots!(w_entry, w_previous, w_prof => {
        let w_ctx = ProfilerContext::allocate(ProfilerContext {
            ob: PyObject::default(),
            entry: w_entry,
            ll_subt: 0,
            previous: w_previous,
            ll_t0: 0,
        });
        let mut w_ctx = w_ctx;
        pyre_object::with_roots!(w_entry, w_prof, w_ctx => {
            unsafe {
                entry(w_entry).recursion_level += 1;
            }
            let previous = unsafe { context(w_ctx).previous };
            if unsafe { profiler(w_prof).subcalls } && !previous.is_null() {
                let w_caller =
                    majit_metainterp::jit::promote(unsafe { context(previous).entry });
                let w_sub = _get_or_make_subentry(w_caller, w_entry, true);
                unsafe {
                    subentry(w_sub).recursion_level += 1;
                }
            }
            unsafe {
                context(w_ctx).ll_t0 = ll_timer(w_prof);
            }
            w_ctx
        })
    })
}

#[majit_macros::dont_look_inside]
fn profiler_context_stop(w_ctx: PyObjectRef, w_prof: PyObjectRef, w_entry: PyObjectRef) {
    let mut w_ctx = w_ctx;
    let mut w_entry = w_entry;
    let mut w_prof = w_prof;
    pyre_object::with_roots!(w_ctx, w_entry, w_prof => {
        let tt = ll_timer(w_prof) - unsafe { context(w_ctx).ll_t0 };
        let it = tt - unsafe { context(w_ctx).ll_subt };
        let previous = unsafe { context(w_ctx).previous };
        if !previous.is_null() {
            unsafe {
                context(previous).ll_subt += tt;
            }
        }
        unsafe {
            entry(w_entry)._stop(tt, it);
        }
        if unsafe { profiler(w_prof).subcalls } && !previous.is_null() {
            let w_caller =
                majit_metainterp::jit::promote(unsafe { context(previous).entry });
            let w_sub = _get_or_make_subentry(w_caller, w_entry, false);
            if !w_sub.is_null() {
                unsafe {
                    subentry(w_sub)._stop(tt, it);
                }
            }
        }
    });
}

fn returns_code(w_frame: PyObjectRef) -> PyObjectRef {
    if let Some(delayed) = W_DelayedBuiltinStr::from_obj(w_frame) {
        delayed.wrap_string()
    } else {
        w_frame
    }
}

/// The `("<frame>", callcount, reccallcount, tt, it` opening both stats reprs
/// share, up to but not including the closing paren.
///
/// The two numeric pairs arrive already rendered.  A helper taking `tt`/`it` as
/// `f64` alongside the frame and both counts is a six-argument float-bearing
/// residual call, and the blackhole's dispatch table enumerates float-bearing
/// signatures only to five — a deopt through it would panic.
fn stats_repr_open(
    w_frame: PyObjectRef,
    callcount: i64,
    reccallcount: i64,
    tt: &str,
    it: &str,
) -> Result<Wtf8Buf, pyre_interpreter::PyError> {
    let mut w_frame = w_frame;
    pyre_object::with_roots!(w_frame => {
        let mut w_code = returns_code(w_frame);
        pyre_object::with_roots!(w_code => {
            let frame_repr = unsafe { pyre_interpreter::display::py_repr_wtf8(w_code)? };
            Ok(pyre_interpreter::wtf8_format!(
                "(\"",
                frame_repr,
                "\", ",
                callcount.to_string(),
                ", ",
                reccallcount.to_string(),
                ", ",
                tt,
                ", ",
                it
            ))
        })
    })
}

mod stats_entry_methods {
    use super::*;

    #[pyre_interpreter::pyre_methods]
    impl W_StatsEntry {
        #[getter]
        fn code(&self) -> PyObjectRef {
            returns_code(self.frame)
        }

        #[getter]
        fn callcount(&self) -> i64 {
            self.callcount
        }

        #[getter]
        fn reccallcount(&self) -> i64 {
            self.reccallcount
        }

        #[getter]
        fn inlinetime(&self) -> f64 {
            self.it
        }

        #[getter]
        fn totaltime(&self) -> f64 {
            self.tt
        }

        #[getter]
        fn calls(&self) -> PyObjectRef {
            self.w_calls
        }

        fn __repr__(&self) -> Result<PyObjectRef, pyre_interpreter::PyError> {
            let open = stats_repr_open(
                self.frame,
                self.callcount,
                self.reccallcount,
                &format!("{:.6}", self.tt),
                &format!("{:.6}", self.it),
            )?;
            let calls_repr = if unsafe { pyre_object::is_none(self.w_calls) } {
                Wtf8Buf::from_string("None".to_string())
            } else {
                unsafe { pyre_interpreter::display::py_repr_wtf8(self.w_calls)? }
            };
            Ok(pyre_object::w_str_from_wtf8_managed(
                pyre_interpreter::wtf8_format!(open, ", ", calls_repr, ")"),
            ))
        }
    }
}

mod stats_subentry_methods {
    use super::*;

    #[pyre_interpreter::pyre_methods]
    impl W_StatsSubEntry {
        #[getter]
        fn code(&self) -> PyObjectRef {
            returns_code(self.frame)
        }

        #[getter]
        fn callcount(&self) -> i64 {
            self.callcount
        }

        #[getter]
        fn reccallcount(&self) -> i64 {
            self.reccallcount
        }

        #[getter]
        fn inlinetime(&self) -> f64 {
            self.it
        }

        #[getter]
        fn totaltime(&self) -> f64 {
            self.tt
        }

        fn __repr__(&self) -> Result<PyObjectRef, pyre_interpreter::PyError> {
            let open = stats_repr_open(
                self.frame,
                self.callcount,
                self.reccallcount,
                &format!("{:.6}", self.tt),
                &format!("{:.6}", self.it),
            )?;
            Ok(pyre_object::w_str_from_wtf8_managed(
                pyre_interpreter::wtf8_format!(open, ")"),
            ))
        }
    }
}

mod delayed_builtin_str_methods {
    use super::*;

    #[pyre_interpreter::pyre_methods]
    impl W_DelayedBuiltinStr {
        fn __str__(&mut self) -> PyObjectRef {
            self.wrap_string()
        }
    }
}

fn module_name_wtf8(w_module: PyObjectRef) -> Option<Wtf8Buf> {
    if w_module.is_null()
        || unsafe { pyre_object::is_none(w_module) || !pyre_object::is_str(w_module) }
    {
        None
    } else {
        Some(unsafe { pyre_object::w_str_get_wtf8(w_module) }.to_wtf8_buf())
    }
}

#[pyre_macros::gc_roots]
#[majit_macros::dont_look_inside]
fn create_spec_for_method(w_function: PyObjectRef, w_type: PyObjectRef) -> PyObjectRef {
    let mut w_function = w_function;
    let mut w_type = w_type;
    pyre_object::with_roots!(w_function, w_type => {
        let name = if !w_function.is_null()
            && unsafe { pyre_interpreter::function::is_function(w_function) }
        {
            unsafe { pyre_interpreter::function::function_get_name(w_function) }.to_string()
        } else {
            "?".to_string()
        };
        let class_name = if !w_function.is_null()
            && unsafe { pyre_interpreter::function::is_function(w_function) }
            && !w_type.is_null()
            && unsafe { pyre_object::is_type(w_type) }
        {
            unsafe {
                pyre_interpreter::baseobjspace::lookup_where_pair(w_type, Wtf8::new(name.as_str()))
            }
            .map(|(w_realclass, _)| unsafe { pyre_object::w_type_get_name(w_realclass) })
            .unwrap_or_else(|| unsafe { pyre_object::w_type_get_name(w_type) })
        } else if !w_type.is_null() && unsafe { pyre_object::is_type(w_type) } {
            unsafe { pyre_object::w_type_get_name(w_type) }
        } else {
            "object"
        };
        pyre_object::w_str_new_managed(&format!("<method '{name}' of '{class_name}' objects>"))
    })
}

#[majit_macros::dont_look_inside]
fn create_spec_for_function(w_func: PyObjectRef) -> PyObjectRef {
    let name = unsafe { pyre_interpreter::function::function_get_name(w_func) }.to_string();
    let w_module = unsafe { (*(w_func as *const pyre_interpreter::function::Function)).w_module };
    let text = if unsafe { pyre_interpreter::function::function_has_builtin_code(w_func) } {
        if let Some(module) = module_name_wtf8(w_module) {
            pyre_interpreter::wtf8_format!("<built-in method ", module, ".", name, ">")
        } else {
            pyre_interpreter::wtf8_format!("<built-in function ", name, ">")
        }
    } else if let Some(module) = module_name_wtf8(w_module) {
        pyre_interpreter::wtf8_format!("<", module, ".", name, ">")
    } else {
        pyre_interpreter::wtf8_format!("<", name, ">")
    };
    pyre_object::w_str_from_wtf8_managed(text)
}

#[majit_macros::dont_look_inside]
fn create_spec_for_object(w_type: PyObjectRef) -> PyObjectRef {
    let class_name = if !w_type.is_null() && unsafe { pyre_object::is_type(w_type) } {
        unsafe { pyre_object::w_type_get_name(w_type) }
    } else {
        "object"
    };
    pyre_object::w_str_new_managed(&format!("<'{class_name}' object>"))
}

#[majit_macros::always_inline]
#[inline(always)]
fn prepare_spec(w_arg: PyObjectRef) -> (PyObjectRef, PyObjectRef) {
    if !w_arg.is_null() && unsafe { pyre_object::function::is_method(w_arg) } {
        let w_func = unsafe { pyre_object::function::w_method_get_func(w_arg) };
        let w_self = unsafe { pyre_object::function::w_method_get_self(w_arg) };
        let w_type = pyre_interpreter::typedef::r#type(w_self)
            .map_or(pyre_object::PY_NULL, |ty| ty.as_ptr());
        (w_func, w_type)
    } else if !w_arg.is_null() && unsafe { pyre_interpreter::function::is_function(w_arg) } {
        (w_arg, pyre_object::PY_NULL)
    } else {
        let w_type =
            pyre_interpreter::typedef::r#type(w_arg).map_or(pyre_object::PY_NULL, |ty| ty.as_ptr());
        (pyre_object::PY_NULL, w_type)
    }
}

/// `interp_lsprof.py lsprof_call`.
fn lsprof_call(
    _space: PyObjectRef,
    w_self: PyObjectRef,
    frame: *mut pyre_interpreter::pyframe::PyFrame,
    event: &str,
    w_arg: PyObjectRef,
) -> Result<(), pyre_interpreter::PyError> {
    if !is_profiler(w_self) {
        return Ok(());
    }
    let mut w_self = w_self;
    let mut w_arg = w_arg;
    pyre_object::with_roots!(w_self, w_arg => {
        if event_is(event, "call") {
            if !frame.is_null() {
                _enter_call(w_self, unsafe { (*frame).fget_f_code() });
            }
        } else if event_is(event, "return") {
            if !frame.is_null() {
                _enter_return(w_self, unsafe { (*frame).fget_f_code() });
            }
        } else if event_is(event, "c_call") {
            if profiler_builtins(w_self) {
                _enter_builtin_call(w_self, w_arg);
            }
        } else if event_is(event, "c_return") || event_is(event, "c_exception") {
            if profiler_builtins(w_self) {
                _enter_builtin_return(w_self, w_arg);
            }
        }
    });
    Ok(())
}

/// `_get_or_make_entry`. `PY_NULL` is `raise KeyError`.
#[majit_macros::elidable]
pub(crate) fn _get_or_make_entry(
    w_self: PyObjectRef,
    f_code: PyObjectRef,
    make: bool,
) -> PyObjectRef {
    let mut w_self = w_self;
    let mut f_code = f_code;
    if let Some(e) = pyre_object::with_roots!(w_self, f_code => {
        unsafe { identity_dict(profiler(w_self).data).getitem(&IdentityKey(f_code)) }
    }) {
        return e;
    }
    if make {
        pyre_object::with_roots!(w_self, f_code => {
            let w_entry = ProfilerEntry::new(f_code);
            let mut w_entry = w_entry;
            pyre_object::with_roots!(w_self, f_code, w_entry => {
                unsafe {
                    identity_dict(profiler(w_self).data)
                        .insert(IdentityKey(f_code), w_entry);
                }
                w_entry
            })
        })
    } else {
        PY_NULL
    }
}

/// `_get_or_make_builtin_entry`. `PY_NULL` is `raise KeyError`.
#[majit_macros::elidable_promote]
pub(crate) fn _get_or_make_builtin_entry(
    w_self: PyObjectRef,
    w_func: PyObjectRef,
    w_type: PyObjectRef,
    make: bool,
) -> PyObjectRef {
    // `builtin_data` / `_get_or_make_builtin_entry`: scan stays inside the
    // elidable body; the `(w_func, w_type)` RDict key is a follow-up.
    unsafe {
        let profiler = profiler(w_self);
        for row in &profiler.builtin_data {
            if row.w_func == w_func && row.w_type == w_type {
                return row.entry;
            }
        }
    }
    if make {
        let mut w_self = w_self;
        let mut w_func = w_func;
        let mut w_type = w_type;
        pyre_object::with_roots!(w_self, w_func, w_type => {
            let w_frame = W_DelayedBuiltinStr::new(w_func, w_type);
            let mut w_frame = w_frame;
            pyre_object::with_roots!(w_self, w_func, w_type, w_frame => {
                let w_entry = ProfilerEntry::new(w_frame);
                let mut w_entry = w_entry;
                pyre_object::with_roots!(w_self, w_func, w_type, w_entry => {
                    let p = unsafe { profiler(w_self) };
                    p.write_barrier();
                    p.builtin_data.push(BuiltinEntry {
                        w_func,
                        w_type,
                        entry: w_entry,
                    });
                    w_entry
                })
            })
        })
    } else {
        PY_NULL
    }
}

#[majit_macros::dont_look_inside]
fn ll_timer(w_self: PyObjectRef) -> i64 {
    if unsafe { profiler(w_self).w_callable }.is_null() {
        read_timestamp()
    } else {
        ll_timer_from_callable(w_self)
    }
}

/// `W_Profiler.ll_timer` callable arm: `space.call_function` + `int_w`.
///
/// [3.15-spec] `int_w` applies only with a positive `timeunit`; otherwise the
/// result is a number of seconds, so `Profile(time.perf_counter)` works ↔ PyPy
/// `W_Profiler.ll_timer` takes an integer always; evidence: v3.15.0
/// `Modules/_lsprof.c` `CallExternalTimer` calls `_PyTime_FromSecondsObject`
/// with `_PyTime_ROUND_FLOOR` there.
#[majit_macros::dont_look_inside]
fn ll_timer_from_callable(w_self: PyObjectRef) -> i64 {
    let mut w_callable = unsafe { profiler(w_self).w_callable };
    let time_unit = unsafe { profiler(w_self).time_unit };
    match pyre_object::with_roots!(w_callable => {
        pyre_interpreter::call::call_function_impl_result(w_callable, &[])
            .and_then(|w_result| {
                if time_unit > 0.0 {
                    // `PyLong_AsInt64`.
                    pyre_interpreter::baseobjspace::space_index(w_result)
                        .and_then(pyre_interpreter::baseobjspace::int_w)
                        .map_err(|err| {
                            if err.kind == pyre_interpreter::PyErrorKind::OverflowError {
                                pyre_interpreter::PyError::overflow_error(
                                    "Python int too large to convert to C int64_t",
                                )
                            } else {
                                err
                            }
                        })
                } else {
                    timeutils::timestamp_w(w_result, timeutils::Round::Floor)
                }
            })
    }) {
        Ok(value) => value,
        Err(err) => {
            let _roots = pyre_object::gc_roots::push_roots();
            let mut err = err;
            let slot = err.pin(&_roots);
            let _ = pyre_object::gc_roots::pin_root(w_callable);
            let callable_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let repr = unsafe {
                pyre_interpreter::display::py_repr_wtf8(pyre_object::gc_roots::shadow_stack_get(
                    callable_slot,
                ))
            };
            err.reload(&_roots, slot);
            let repr = repr.unwrap_or_else(|_| Wtf8Buf::from_string("<timer>".to_string()));
            err.write_unraisable_with_traceback(
                w_none(),
                &pyre_interpreter::wtf8_format!("while calling _lsprof timer ", repr),
                w_none(),
                true,
                rustpython_wtf8::Wtf8::new(""),
            );
            0
        }
    }
}

#[majit_macros::dont_look_inside]
fn _enter_call(w_self: PyObjectRef, f_code: PyObjectRef) {
    let mut w_self = majit_metainterp::jit::promote(w_self);
    let mut f_code = f_code;
    let w_entry = pyre_object::with_roots!(w_self, f_code => {
        _get_or_make_entry(w_self, f_code, true)
    });
    let mut w_entry = w_entry;
    let w_ctx = pyre_object::with_roots!(w_self, w_entry => {
        profiler_context_new(w_self, w_entry)
    });
    let mut w_ctx = w_ctx;
    pyre_object::with_roots!(w_self, w_ctx => {
        write_barrier_obj(w_self);
        unsafe {
            profiler(w_self).current_context = w_ctx;
        }
    });
}

#[majit_macros::dont_look_inside]
fn _enter_return(w_self: PyObjectRef, f_code: PyObjectRef) {
    let mut w_ctx = unsafe { profiler(w_self).current_context };
    if w_ctx.is_null() {
        return;
    }
    let mut w_self = majit_metainterp::jit::promote(w_self);
    let mut f_code = f_code;
    let w_entry = pyre_object::with_roots!(w_ctx, w_self, f_code => {
        _get_or_make_entry(w_self, f_code, false)
    });
    if !w_entry.is_null() {
        let mut w_entry = w_entry;
        pyre_object::with_roots!(w_ctx, w_self, w_entry => {
            profiler_context_stop(w_ctx, w_self, w_entry);
        });
    }
    pyre_object::with_roots!(w_ctx, w_self => {
        write_barrier_obj(w_self);
        unsafe {
            profiler(w_self).current_context = context(w_ctx).previous;
        }
    });
}

#[majit_macros::dont_look_inside]
fn _enter_builtin_call(w_self: PyObjectRef, w_arg: PyObjectRef) {
    let mut w_self = w_self;
    let mut w_arg = w_arg;
    let (w_func, w_type) = pyre_object::with_roots!(w_self, w_arg => prepare_spec(w_arg));
    let mut w_func = w_func;
    let mut w_type = w_type;
    let w_entry = pyre_object::with_roots!(w_self, w_func, w_type => {
        _get_or_make_builtin_entry(w_self, w_func, w_type, true)
    });
    let mut w_entry = w_entry;
    let w_ctx = pyre_object::with_roots!(w_self, w_entry => {
        profiler_context_new(w_self, w_entry)
    });
    let mut w_ctx = w_ctx;
    pyre_object::with_roots!(w_self, w_ctx => {
        write_barrier_obj(w_self);
        unsafe {
            profiler(w_self).current_context = w_ctx;
        }
    });
}

#[majit_macros::dont_look_inside]
fn _enter_builtin_return(w_self: PyObjectRef, w_arg: PyObjectRef) {
    let mut w_ctx = unsafe { profiler(w_self).current_context };
    if w_ctx.is_null() {
        return;
    }
    let mut w_self = w_self;
    let mut w_arg = w_arg;
    let (w_func, w_type) = pyre_object::with_roots!(w_ctx, w_self, w_arg => prepare_spec(w_arg));
    let mut w_func = w_func;
    let mut w_type = w_type;
    let w_entry = pyre_object::with_roots!(w_ctx, w_self, w_func, w_type => {
        _get_or_make_builtin_entry(w_self, w_func, w_type, false)
    });
    if !w_entry.is_null() {
        let mut w_entry = w_entry;
        pyre_object::with_roots!(w_ctx, w_self, w_entry => {
            profiler_context_stop(w_ctx, w_self, w_entry);
        });
    }
    pyre_object::with_roots!(w_ctx, w_self => {
        write_barrier_obj(w_self);
        unsafe {
            profiler(w_self).current_context = context(w_ctx).previous;
        }
    });
}

fn _flush_unmatched(w_self: PyObjectRef) {
    let _roots = pyre_object::gc_roots::push_roots();
    let self_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_self);
    let copy_base = pyre_object::gc_roots::shadow_stack_len();
    let mut w_ctx =
        unsafe { profiler(pyre_object::gc_roots::shadow_stack_get(self_slot)).current_context };
    while !w_ctx.is_null() {
        let ctx_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_ctx);
        w_ctx = unsafe { context(pyre_object::gc_roots::shadow_stack_get(ctx_slot)).previous };
    }
    let copy_end = pyre_object::gc_roots::shadow_stack_len();
    for i in copy_base..copy_end {
        let w_ctx = pyre_object::gc_roots::shadow_stack_get(i);
        let w_entry = unsafe { context(w_ctx).entry };
        if !w_entry.is_null() {
            let entry_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(w_entry);
            profiler_context_stop(
                pyre_object::gc_roots::shadow_stack_get(i),
                pyre_object::gc_roots::shadow_stack_get(self_slot),
                pyre_object::gc_roots::shadow_stack_get(entry_slot),
            );
        }
    }
    write_barrier_obj(pyre_object::gc_roots::shadow_stack_get(self_slot));
    unsafe {
        profiler(pyre_object::gc_roots::shadow_stack_get(self_slot)).current_context = PY_NULL;
    }
}

impl W_Profiler {
    fn write_barrier(&self) {
        let self_obj = self as *const Self as PyObjectRef;
        pyre_object::gc_hook::try_gc_write_barrier(self_obj as GCREF);
    }

    /// `stats(space, values, factor)`: `data` then `builtin_data`.
    #[majit_macros::dont_look_inside]
    fn stats(&self, factor: f64) -> PyObjectRef {
        let _roots = pyre_object::gc_roots::push_roots();
        let copy_base = pyre_object::gc_roots::shadow_stack_len();
        if !self.data.is_null() {
            for &v in unsafe { identity_dict(self.data) }.values() {
                let _ = pyre_object::gc_roots::pin_root(v);
            }
        }
        for row in &self.builtin_data {
            let _ = pyre_object::gc_roots::pin_root(row.entry);
        }
        let copy_end = pyre_object::gc_roots::shadow_stack_len();
        let result_base = copy_end;
        for i in copy_base..copy_end {
            let w_entry = pyre_object::gc_roots::shadow_stack_get(i);
            if unsafe { entry(w_entry) }.callcount != 0 {
                let _ = pyre_object::gc_roots::pin_root(unsafe { entry(w_entry) }.stats(factor));
            }
        }
        let items = (result_base..pyre_object::gc_roots::shadow_stack_len())
            .map(pyre_object::gc_roots::shadow_stack_get)
            .collect();
        pyre_object::w_list_new(items)
    }

    fn walk_owned_refs(&mut self, f: &mut dyn FnMut(*mut majit_ir::GcRef)) {
        fn visit(slot: &mut PyObjectRef, f: &mut dyn FnMut(*mut majit_ir::GcRef)) {
            if !slot.is_null() {
                f(slot as *mut PyObjectRef as *mut majit_ir::GcRef);
            }
        }

        visit(&mut self.w_callable, f);
        visit(&mut self.current_context, f);
        if !self.data.is_null() {
            f((&mut self.data) as *mut GCREF as *mut majit_ir::GcRef);
        }
        for row in &mut self.builtin_data {
            visit(&mut row.w_func, f);
            visit(&mut row.w_type, f);
            visit(&mut row.entry, f);
        }
    }
}

mod profiler_methods {
    use super::*;

    #[pyre_interpreter::pyre_methods]
    impl W_Profiler {
        #[staticmethod]
        fn __new__(
            cls: PyObjectRef,
            #[default(w_none())] w_callable: PyObjectRef,
            #[default(0.0f64)] time_unit: f64,
            #[default(1i32)] subcalls: i32,
            #[default(1i32)] builtins: i32,
        ) -> Result<PyObjectRef, pyre_interpreter::PyError> {
            pyre_interpreter::typedef::check_user_subclass(type_object(), cls)?;
            let callable = if unsafe { pyre_object::is_none(w_callable) } {
                pyre_object::PY_NULL
            } else {
                w_callable
            };
            let _roots = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(cls);
            let _ = pyre_object::gc_roots::pin_root(callable);
            let cls_slot = pyre_object::gc_roots::shadow_stack_len() - 2;
            let callable_slot = cls_slot + 1;
            // `objspace.py` `allocate_instance`: the builtin is the base
            // layout; a subclass is `typedef.py` `_getusercls` and enqueues
            // `__del__` from that class.
            let w_obj = W_Profiler::allocate_instance(
                W_Profiler {
                    ob: PyObject::default(),
                    subcalls: subcalls != 0,
                    builtins: builtins != 0,
                    w_callable: pyre_object::gc_roots::shadow_stack_get(callable_slot),
                    time_unit,
                    ..W_Profiler::default()
                },
                pyre_object::gc_roots::shadow_stack_get(cls_slot),
            );
            let obj_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(w_obj);
            let profiler = W_Profiler::from_obj(pyre_object::gc_roots::shadow_stack_get(obj_slot))
                .expect("allocate_instance returns a Profiler");
            let data = IdentityDictStrategy::cached().get_empty_storage();
            profiler.write_barrier();
            profiler.data = data;
            Ok(pyre_object::gc_roots::shadow_stack_get(obj_slot))
        }

        fn enable(
            &mut self,
            #[default(w_none())] w_subcalls: PyObjectRef,
            #[default(w_none())] w_builtins: PyObjectRef,
        ) -> Result<(), pyre_interpreter::PyError> {
            if self.is_enabled {
                return Ok(());
            }
            // `subcalls` and `builtins` are declared `bool`, so their truth
            // value is taken while the arguments are parsed -- before
            // `profiler_enable` reaches `use_tool_id`. Converting them after
            // the claim instead would leave the tool id held when `__bool__`
            // raises, and nothing could release it: `disable` returns early
            // while `is_enabled` is still false.
            let flag = |w: PyObjectRef| -> Result<Option<bool>, pyre_interpreter::PyError> {
                if unsafe { pyre_object::is_none(w) } {
                    Ok(None)
                } else {
                    Ok(Some(pyre_interpreter::baseobjspace::is_true(w)?))
                }
            };
            let mut w_builtins = w_builtins;
            let subcalls = pyre_object::with_roots!(w_builtins => flag(w_subcalls))?;
            let builtins = flag(w_builtins)?;
            // The tool id is claimed before any of the profiler's own state is
            // touched, so a second profiler's `enable` reports the conflict and
            // leaves the first one installed.
            pyre_interpreter::module::sys::vm::monitoring_use_tool_id(
                pyre_interpreter::module::sys::vm::MONITORING_PROFILER_ID,
                pyre_object::w_str_new("cProfile"),
            )?;
            if let Some(value) = subcalls {
                self.subcalls = value;
            }
            if let Some(value) = builtins {
                self.builtins = value;
            }
            self.is_enabled = true;
            self.total_real_time -= read_real_time();
            self.total_timestamp -= read_timestamp();
            let ec = pyre_interpreter::call::getexecutioncontext()
                as *mut pyre_interpreter::PyExecutionContext;
            unsafe {
                (*ec).setllprofile(Some(lsprof_call), profiler_as_object(self as *mut Self))?;
            }
            Ok(())
        }

        fn disable(&mut self) -> Result<(), pyre_interpreter::PyError> {
            if !self.is_enabled {
                return Ok(());
            }
            pyre_interpreter::module::sys::vm::monitoring_free_tool_id(
                pyre_interpreter::module::sys::vm::MONITORING_PROFILER_ID,
            );
            self.is_enabled = false;
            self.total_timestamp += read_timestamp();
            self.total_real_time += read_real_time();
            let ec = pyre_interpreter::call::getexecutioncontext()
                as *mut pyre_interpreter::PyExecutionContext;
            unsafe {
                (*ec).setllprofile(None, pyre_object::PY_NULL)?;
            }
            _flush_unmatched(profiler_as_object(self as *mut Self));
            Ok(())
        }

        /// Settle the contexts still on the stack, then drop the accumulated
        /// entries. `interp_lsprof.py`'s typedef publishes no `clear`, but
        /// `cProfile.Profile` calls it, so the method belongs on the type.
        fn clear(&mut self) {
            let mut w_self = profiler_as_object(self as *mut Self);
            pyre_object::with_roots!(w_self => {
                _flush_unmatched(w_self);
            });
            pyre_object::with_roots!(w_self => {
                let data = IdentityDictStrategy::cached().get_empty_storage();
                write_barrier_obj(w_self);
                let p = unsafe { profiler(w_self) };
                p.data = data;
                p.builtin_data.clear();
            });
        }

        fn getstats(&self) -> Result<PyObjectRef, pyre_interpreter::PyError> {
            let factor = if self.w_callable.is_null() {
                if self.is_enabled {
                    return Err(pyre_interpreter::PyError::runtime_error(
                        "Profiler instance must be disabled before getting the stats",
                    ));
                }
                if self.total_timestamp != 0 {
                    self.total_real_time / self.total_timestamp as f64
                } else {
                    1.0
                }
            } else {
                timer_factor_for_external_timer(self.time_unit)
            };
            Ok(self.stats(factor))
        }
    }
}

/// Drop the Rust-owned profiler bookkeeping.
///
/// # Safety
/// `obj` must be a GC-dead `W_Profiler`.
pub unsafe fn w_profiler_dealloc(obj: PyObjectRef) {
    unsafe {
        std::ptr::drop_in_place(obj as *mut W_Profiler);
    }
}

/// Walk `W_Profiler`'s indirect entry trees.
///
/// # Safety
/// `obj_addr` must point at a live `W_Profiler`.
pub unsafe fn w_profiler_custom_trace(obj_addr: usize, f: &mut dyn FnMut(*mut majit_ir::GcRef)) {
    let profiler = unsafe { &mut *(obj_addr as *mut W_Profiler) };
    profiler.walk_owned_refs(f);
}

pyre_interpreter::py_module! {
    "_lsprof",
    interpleveldefs: {
        "Profiler" => profiler_methods::type_object(),
    },
    extra_init: |ns| {
        let _ = ns;
        let _ = stats_entry_methods::type_object();
        let _ = stats_subentry_methods::type_object();
        let _ = delayed_builtin_str_methods::type_object();
    },
}

/// `_lsprof.Profiler`'s trace: `w_class`, then the entry trees. Mapdict
/// storage belongs to the `_getusercls` layout, not this base.
unsafe fn profiler_custom_trace(obj_addr: usize, f: &mut dyn FnMut(*mut majit_ir::GcRef)) {
    let profiler = unsafe { &mut *(obj_addr as *mut W_Profiler) };
    f(std::ptr::addr_of_mut!(profiler.ob.w_class) as *mut majit_ir::GcRef);
    unsafe { w_profiler_custom_trace(obj_addr, f) };
}

/// User layout (`typedef.py` `_getusercls`): the base edges plus
/// `MapdictStorageMixin` storage.
unsafe fn profiler_user_custom_trace(obj_addr: usize, f: &mut dyn FnMut(*mut majit_ir::GcRef)) {
    unsafe { profiler_custom_trace(obj_addr, f) };
    unsafe {
        pyre_interpreter::objspace::std::mapdict::instance_walk_boxed_storage(
            obj_addr as PyObjectRef,
            &mut |slot| f(slot as *mut majit_ir::GcRef),
        );
    }
}

unsafe fn profiler_entry_custom_trace(obj_addr: usize, f: &mut dyn FnMut(*mut majit_ir::GcRef)) {
    let entry = unsafe { &mut *(obj_addr as *mut ProfilerEntry) };
    f(std::ptr::addr_of_mut!(entry.ob.w_class) as *mut majit_ir::GcRef);
    if !entry.frame.is_null() {
        f(std::ptr::addr_of_mut!(entry.frame) as *mut majit_ir::GcRef);
    }
    if !entry.calls.is_null() {
        f(std::ptr::addr_of_mut!(entry.calls) as *mut majit_ir::GcRef);
    }
}

/// The GC types this module owns, in `build_gc` registration order.
pub(crate) fn gc_types(types: &mut Vec<pyre_interpreter::importing::ModuleGcType>) {
    use pyre_interpreter::importing::{ModuleGcLayout, ModuleGcType};
    use pyre_object::lltype::PyreClassPyTypeOf;
    types.push(ModuleGcType {
        descriptor: <W_Profiler as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::CustomTrace(profiler_custom_trace),
        destructor: Some(gc_destructor!(w_profiler_dealloc)),
    });
    types.push(ModuleGcType {
        descriptor: &W_PROFILER_USER_PYRE_CLASS_DESCRIPTOR,
        layout: ModuleGcLayout::CustomTrace(profiler_user_custom_trace),
        destructor: Some(gc_destructor!(w_profiler_dealloc)),
    });
    types.push(ModuleGcType {
        descriptor: <ProfilerEntry as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::CustomTrace(profiler_entry_custom_trace),
        destructor: None,
    });
    types.push(ModuleGcType {
        descriptor: <ProfilerSubEntry as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::WithGcPtrs,
        destructor: None,
    });
    types.push(ModuleGcType {
        descriptor: <ProfilerContext as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::WithGcPtrs,
        destructor: None,
    });
    types.push(ModuleGcType {
        descriptor: <W_DelayedBuiltinStr as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::PyreClass {
            memory_pressure_offset: None,
        },
        destructor: None,
    });
    types.push(ModuleGcType {
        descriptor: <W_StatsEntry as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::PyreClass {
            memory_pressure_offset: None,
        },
        destructor: None,
    });
    types.push(ModuleGcType {
        descriptor: <W_StatsSubEntry as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::PyreClass {
            memory_pressure_offset: None,
        },
        destructor: None,
    });
}
