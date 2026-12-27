//! `pypy/module/pypyjit/interp_jit.py` — app-level JIT control and helper surface.
//!
//! The driver and dispatch stay in `pyre-jit` / `majit-metainterp`; this file
//! owns the functions and `not_from_assembler` type exposed by `moduledef.py`.

/// interp_jit.py — `set_param(space, __args__)`.
///
/// Accepts the PyPy calling conventions:
///   * `set_param("name=value,name=value")` / `set_param("off")` /
///     `set_param("default")` — the positional string form.
///   * `set_param(name=value, ...)` — keyword arguments.
///
/// The positional string goes through `set_user_param`
/// (`call::set_jit_param_string`). A keyword `enable_opts` goes to
/// `set_param_enable_opts` with the whole string. Every other keyword is an
/// integer (`space.int_w`) whose name is in `unroll_parameters`, then one
/// `name=value` list through the same string parser.
pub(super) fn set_param_args(
    args: &pyre_interpreter::argument::Arguments,
) -> Result<pyre_object::PyObjectRef, pyre_interpreter::PyError> {
    let (pos, kwargs) = pyre_interpreter::builtins::arguments_pos_and_kwargs(args)?;
    set_param_from(&pos, kwargs)
}

pub(super) fn set_param(
    args: &[pyre_object::PyObjectRef],
) -> Result<pyre_object::PyObjectRef, pyre_interpreter::PyError> {
    set_param_from(args, None)
}

fn set_param_from(
    pos: &[pyre_object::PyObjectRef],
    mut kwds: Option<pyre_object::PyObjectRef>,
) -> Result<pyre_object::PyObjectRef, pyre_interpreter::PyError> {
    // interp_jit.py:147-148 — at most one non-keyword argument.
    if pos.len() > 1 {
        return Err(pyre_interpreter::PyError::type_error(format!(
            "set_param() takes at most 1 non-keyword argument, {} given",
            pos.len()
        )));
    }

    // interp_jit.py:151-156 — positional string → set_user_param(None, text).
    if let Some(&text_obj) = pos.first() {
        let roots = pyre_object::gc_roots::push_roots();
        let base = roots.pin_roots(&[kwds.unwrap_or(pyre_object::PY_NULL)]);
        let text = pyre_interpreter::baseobjspace::text_w(text_obj);
        let w = roots.get(base);
        kwds = if w.is_null() { None } else { Some(w) };
        drop(roots);
        let text = text?;
        if pyre_interpreter::call::set_jit_param_string(text).is_err() {
            return Err(pyre_interpreter::PyError::new(
                pyre_interpreter::PyErrorKind::ValueError,
                "error in JIT parameters string".to_string(),
            ));
        }
    }

    // interp_jit.py:159-170 — keyword arguments.
    // `enable_opts` is `jit.set_param(None, 'enable_opts', text)` and is not
    // split on commas. Other names are `space.int_w` plus `unroll_parameters`,
    // then one `name=value` string for `set_user_param`.
    if let Some(kw_dict) = kwds {
        let mut parts: Vec<String> = Vec::new();
        let mut enable_opts: Option<&str> = None;
        for (k, v) in unsafe { pyre_object::dictmultiobject::w_dict_items(kw_dict) } {
            if !unsafe { pyre_object::is_str(k) } {
                continue;
            }
            let key = unsafe { pyre_object::w_str_get_wtf8(k) };
            if key == "enable_opts" {
                enable_opts = Some(pyre_interpreter::baseobjspace::text_w(v)?);
            } else {
                let value = pyre_interpreter::baseobjspace::int_w(v)?;
                let known = majit_metainterp::jit::UNROLL_PARAMETERS
                    .iter()
                    .any(|&(name, _)| key == name && name != "enable_opts");
                if !known {
                    return Err(pyre_interpreter::PyError::type_error(format!(
                        "no JIT parameter '{key}'"
                    )));
                }
                parts.push(format!("{key}={value}"));
            }
        }
        if !parts.is_empty()
            && pyre_interpreter::call::set_jit_param_string(&parts.join(",")).is_err()
        {
            return Err(pyre_interpreter::PyError::new(
                pyre_interpreter::PyErrorKind::ValueError,
                "error in JIT parameters string".to_string(),
            ));
        }
        if let Some(value) = enable_opts {
            pyre_interpreter::call::set_jit_param_enable_opts(value);
        }
    }

    Ok(pyre_object::w_none())
}

/// `moduledef.py` `setup_after_space_initialization` — `defaults` dict
/// mirroring `rpython/rlib/jit.py` `PARAMETERS` in exact key order.
pub(super) fn build_defaults_dict() -> pyre_object::PyObjectRef {
    let _roots = pyre_object::gc_roots::push_roots();
    let dict_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(pyre_object::w_dict_new());
    let val_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(pyre_object::PY_NULL);
    for &(name, default) in majit_metainterp::jit::UNROLL_PARAMETERS {
        if name == "max_unroll_recursion" {
            let opt_val = pyre_object::w_str_new_managed("all");
            pyre_object::gc_roots::shadow_stack_set(val_slot, opt_val);
            unsafe {
                pyre_object::w_dict_setitem_str(
                    pyre_object::gc_roots::shadow_stack_get(dict_slot),
                    "enable_opts",
                    pyre_object::gc_roots::shadow_stack_get(val_slot),
                );
            }
        }
        let val = pyre_object::w_int_new(default);
        pyre_object::gc_roots::shadow_stack_set(val_slot, val);
        unsafe {
            pyre_object::w_dict_setitem_str(
                pyre_object::gc_roots::shadow_stack_get(dict_slot),
                name,
                pyre_object::gc_roots::shadow_stack_get(val_slot),
            );
        }
    }
    pyre_object::gc_roots::shadow_stack_get(dict_slot)
}

/// `moduledef.py` `PARAMETER_DOCS` — dict built from
/// `rpython/rlib/jit.py` `PARAMETER_DOCS`.
pub(super) fn build_parameter_docs_dict() -> pyre_object::PyObjectRef {
    let _roots = pyre_object::gc_roots::push_roots();
    let dict_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(pyre_object::w_dict_new());
    let val_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(pyre_object::PY_NULL);
    for &(name, doc) in majit_metainterp::jit::PARAMETER_DOCS {
        let val = pyre_object::w_str_new_managed(doc);
        pyre_object::gc_roots::shadow_stack_set(val_slot, val);
        unsafe {
            pyre_object::w_dict_setitem_str(
                pyre_object::gc_roots::shadow_stack_get(dict_slot),
                name,
                pyre_object::gc_roots::shadow_stack_get(val_slot),
            );
        }
    }
    pyre_object::gc_roots::shadow_stack_get(dict_slot)
}

/// `pypy/module/pypyjit/interp_jit.py` `residual_call(space, w_callable, __args__)`.
#[majit_macros::dont_look_inside]
pub(super) fn residual_call(
    args: &[pyre_object::PyObjectRef],
) -> Result<pyre_object::PyObjectRef, pyre_interpreter::PyError> {
    let Some((&callable, rest)) = args.split_first() else {
        return Err(pyre_interpreter::PyError::type_error(
            "residual_call() missing 1 required positional argument: 'callable'".to_string(),
        ));
    };
    pyre_interpreter::call::call_function_impl_result(callable, rest)
}

/// `residual_call` passthrough preserving keyword arguments (including a
/// forwarded `callable=` keyword when a positional callable was already given).
#[majit_macros::dont_look_inside]
pub(super) fn residual_call_args(
    args: &pyre_interpreter::argument::Arguments,
) -> Result<pyre_object::PyObjectRef, pyre_interpreter::PyError> {
    if let Some((&callable, pos_rest)) = args.args_slice().split_first() {
        let roots = pyre_object::gc_roots::push_roots();
        let callable_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(callable);
        let n_rest = pos_rest.len();
        let rest_base = pyre_object::gc_roots::publish_roots(pos_rest);
        let kw_base = pyre_object::gc_roots::publish_roots(&[
            args.keyword_names_w as pyre_object::PyObjectRef,
            args.keywords_w as pyre_object::PyObjectRef,
        ]);
        pyre_object::gc_roots::normalize_roots(callable_slot, 1 + n_rest + 2);
        let rest_arr = pyre_interpreter::argument::array_from_roots(rest_base, n_rest)?;
        let rest = pyre_interpreter::argument::Arguments::new(
            rest_arr,
            pyre_object::gc_roots::shadow_stack_get(kw_base) as *mut pyre_object::FixedObjectArray,
            pyre_object::gc_roots::shadow_stack_get(kw_base + 1)
                as *mut pyre_object::FixedObjectArray,
            None,
            None,
            false,
            None,
        )?;
        let rest = pyre_interpreter::rooted_arguments!(rest);
        let callable = pyre_object::gc_roots::shadow_stack_get(callable_slot);
        return pyre_interpreter::baseobjspace::call_args(callable, &rest);
    }

    let names = args.keyword_names_slice();
    let values = args.keywords_slice();
    let found = names.iter().position(|&k| {
        !k.is_null()
            && unsafe { pyre_object::is_str(k) }
            && unsafe { pyre_object::w_str_get_wtf8(k) } == "callable"
    });
    let Some(idx) = found else {
        return Err(pyre_interpreter::PyError::type_error(
            "residual_call() missing 1 required positional argument: 'callable'".to_string(),
        ));
    };
    let callable = values[idx];
    let mut rem_names = Vec::with_capacity(names.len().saturating_sub(1));
    let mut rem_vals = Vec::with_capacity(values.len().saturating_sub(1));
    for (i, (&k, &v)) in names.iter().zip(values.iter()).enumerate() {
        if i != idx {
            rem_names.push(k);
            rem_vals.push(v);
        }
    }
    let roots = pyre_object::gc_roots::push_roots();
    let callable_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(callable);
    let rest = if rem_names.is_empty() {
        pyre_interpreter::argument::Arguments::positional_only(&[])?
    } else {
        pyre_interpreter::argument::Arguments::with_kw(&[], &rem_names, &rem_vals)?
    };
    let rest = pyre_interpreter::rooted_arguments!(rest);
    let callable = pyre_object::gc_roots::shadow_stack_get(callable_slot);
    pyre_interpreter::baseobjspace::call_args(callable, &rest)
}

fn unwrap_pycode(
    obj: pyre_object::PyObjectRef,
) -> Result<pyre_object::PyObjectRef, pyre_interpreter::PyError> {
    if !obj.is_null() && unsafe { pyre_interpreter::pycode::is_code(obj) } {
        return Ok(obj);
    }
    let obj_typename = if obj.is_null() {
        "NoneType".to_string()
    } else {
        match pyre_interpreter::typedef::r#type(obj) {
            Some(tp) => unsafe { pyre_object::w_type_get_name(tp.as_ptr()).to_string() },
            None => unsafe { (*(*obj).ob_type).name.to_string() },
        }
    };
    Err(pyre_interpreter::PyError::type_error(format!(
        "'code' object expected, got '{obj_typename}' instead"
    )))
}

fn unpack_green_key_int_flag(
    args: &[pyre_object::PyObjectRef],
) -> Result<(usize, bool, pyre_object::PyObjectRef), pyre_interpreter::PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[args[1], args[2]]);
    let next_instr = pyre_interpreter::baseobjspace::int_w(args[0]);
    let w_prof = roots.get(base);
    let w_code = roots.get(base + 1);
    drop(roots);
    let next_instr = next_instr? as usize;

    let roots = pyre_object::gc_roots::push_roots();
    let code_slot = roots.pin_roots(&[w_code]);
    let is_being_profiled = pyre_interpreter::baseobjspace::int_w(w_prof);
    let w_code = roots.get(code_slot);
    drop(roots);
    let is_being_profiled = is_being_profiled? != 0;

    let w_code = unwrap_pycode(w_code)?;
    Ok((next_instr, is_being_profiled, w_code))
}

/// `pypy/module/pypyjit/interp_jit.py` `get_jitcell_at_key`.
#[majit_macros::dont_look_inside]
pub(super) fn get_jitcell_at_key(
    args: &[pyre_object::PyObjectRef],
) -> Result<pyre_object::PyObjectRef, pyre_interpreter::PyError> {
    let (next_instr, is_being_profiled, w_code) = unpack_green_key_int_flag(args)?;
    Ok(pyre_object::w_bool_from(
        pyre_interpreter::call::get_jitcell_at_key(next_instr, is_being_profiled, w_code),
    ))
}

/// `pypy/module/pypyjit/interp_jit.py` `dont_trace_here`.
#[majit_macros::dont_look_inside]
pub(super) fn dont_trace_here(
    args: &[pyre_object::PyObjectRef],
) -> Result<pyre_object::PyObjectRef, pyre_interpreter::PyError> {
    let (next_instr, is_being_profiled, w_code) = unpack_green_key_int_flag(args)?;
    pyre_interpreter::call::dont_trace_here(next_instr, is_being_profiled, w_code);
    Ok(pyre_object::w_none())
}

/// `pypy/module/pypyjit/interp_jit.py` `mark_as_being_traced`.
#[majit_macros::dont_look_inside]
pub(super) fn mark_as_being_traced(
    args: &[pyre_object::PyObjectRef],
) -> Result<pyre_object::PyObjectRef, pyre_interpreter::PyError> {
    let (next_instr, is_being_profiled, w_code) = unpack_green_key_int_flag(args)?;
    pyre_interpreter::call::mark_as_being_traced(next_instr, is_being_profiled, w_code);
    Ok(pyre_object::w_none())
}

/// `pypy/module/pypyjit/interp_jit.py` `trace_next_iteration`.
#[majit_macros::dont_look_inside]
pub(super) fn trace_next_iteration(
    args: &[pyre_object::PyObjectRef],
) -> Result<pyre_object::PyObjectRef, pyre_interpreter::PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[args[1], args[2]]);
    let next_instr = pyre_interpreter::baseobjspace::int_w(args[0]);
    let w_prof = roots.get(base);
    let w_code = roots.get(base + 1);
    drop(roots);
    let next_instr = next_instr? as usize;

    let roots = pyre_object::gc_roots::push_roots();
    let code_slot = roots.pin_roots(&[w_code]);
    let is_being_profiled = pyre_interpreter::baseobjspace::is_true(w_prof);
    let w_code = roots.get(code_slot);
    drop(roots);
    let is_being_profiled = is_being_profiled?;

    let w_code = unwrap_pycode(w_code)?;
    pyre_interpreter::call::trace_next_iteration(next_instr, is_being_profiled, w_code);
    Ok(pyre_object::w_none())
}

/// `pypy/module/pypyjit/interp_jit.py` `trace_next_iteration_hash`.
#[majit_macros::dont_look_inside]
pub(super) fn trace_next_iteration_hash(
    args: &[pyre_object::PyObjectRef],
) -> Result<pyre_object::PyObjectRef, pyre_interpreter::PyError> {
    let hash = pyre_interpreter::baseobjspace::uint_w(args[0])? as usize;
    pyre_interpreter::call::trace_next_iteration_hash(hash);
    Ok(pyre_object::w_none())
}

/// `pypy/module/pypyjit/interp_jit.py` `W_NotFromAssembler`.
pub(crate) mod not_from_assembler {
    use pyre_object::*;

    #[pyre_interpreter::pyre_class("not_from_assembler")]
    pub struct W_NotFromAssembler {
        pub(crate) w_callable: PyObjectRef,
    }

    #[pyre_interpreter::pyre_methods(doc = "\
A decorator that returns a callable that invokes the original
callable, but not from the JIT-produced assembler.  It is called
from the interpreted mode, and from the JIT creation (pyjitpl) or
exiting (blackhole) steps, but just not from the final assembler.

Note that the return value of the callable is ignored, because
there is no reasonable way to guess what it should be in case the
function is not called.  Instead, calling the callable returns
the callable itself, for convenience (see below).

This is meant to be used notably in sys.settrace() for coverage-
like tools.  For that purpose, if g = not_from_assembler(f), then
'g(*args)' may call 'f(*args)' or not.  As g() always returns g
itself, you can directly set sys.settrace(g).
")]
    impl W_NotFromAssembler {}

    fn descr_new(args: &[PyObjectRef]) -> Result<PyObjectRef, pyre_interpreter::PyError> {
        let _ = type_object();
        let Some(&callable) = args.get(1) else {
            return Err(pyre_interpreter::PyError::type_error(
                "not_from_assembler() missing 1 required positional argument: 'callable'",
            ));
        };
        let roots = pyre_object::gc_roots::push_roots();
        let callable_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(callable);
        let obj = W_NotFromAssembler::allocate(W_NotFromAssembler {
            ob: PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            w_callable: roots.get(callable_slot),
        });
        drop(roots);
        Ok(obj)
    }

    /// `interp_jit.py` `_call_not_in_trace` — returns `()` so LLBC lowers it
    /// to `ValueType::Void`, matching `jtransform.rs`'s `jit.not_in_trace` check.
    #[majit_macros::not_in_trace]
    pub(crate) fn _call_not_in_trace(
        w_callable: PyObjectRef,
        args: &[PyObjectRef],
    ) -> Result<(), pyre_interpreter::PyError> {
        let _ = pyre_interpreter::call::call_function_impl_result(w_callable, args)?;
        Ok(())
    }

    /// Keyword-forwarding sibling of [`_call_not_in_trace`].
    #[majit_macros::not_in_trace]
    pub(crate) fn _call_not_in_trace_args(
        w_callable: PyObjectRef,
        args: &pyre_interpreter::argument::Arguments,
    ) -> Result<(), pyre_interpreter::PyError> {
        let _ = pyre_interpreter::baseobjspace::call_args(w_callable, args)?;
        Ok(())
    }

    pub(crate) fn not_from_assembler_call(
        args: &[PyObjectRef],
    ) -> Result<PyObjectRef, pyre_interpreter::PyError> {
        let Some((&self_obj, rest)) = args.split_first() else {
            return Err(pyre_interpreter::PyError::type_error(
                "descriptor '__call__' of 'not_from_assembler' object needs an argument",
            ));
        };
        let Some(this) = W_NotFromAssembler::from_obj(self_obj) else {
            return pyre_interpreter::gateway::receiver_mismatch(
                "not_from_assembler",
                "__call__",
                Some(self_obj),
            );
        };
        let roots = pyre_object::gc_roots::push_roots();
        let self_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(self_obj);
        let w_callable = this.w_callable;
        _call_not_in_trace(w_callable, rest)?;
        let out = roots.get(self_slot);
        drop(roots);
        Ok(out)
    }

    pub(crate) fn not_from_assembler_call_args(
        self_obj: PyObjectRef,
        args: &pyre_interpreter::argument::Arguments,
    ) -> Result<PyObjectRef, pyre_interpreter::PyError> {
        let Some(this) = W_NotFromAssembler::from_obj(self_obj) else {
            return pyre_interpreter::gateway::receiver_mismatch(
                "not_from_assembler",
                "__call__",
                Some(self_obj),
            );
        };
        let roots = pyre_object::gc_roots::push_roots();
        let self_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(self_obj);
        let w_callable = this.w_callable;
        _call_not_in_trace_args(w_callable, args)?;
        let out = roots.get(self_slot);
        drop(roots);
        Ok(out)
    }

    /// Initialize `not_from_assembler` flags and passthrough `__call__` once.
    pub(crate) fn public_type() -> PyObjectRef {
        static INIT: std::sync::Once = std::sync::Once::new();
        let ty = type_object();
        INIT.call_once(|| {
            let roots = pyre_object::gc_roots::push_roots();
            let ty_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(ty);
            let dict = unsafe { pyre_object::w_type_get_dict_ptr(ty) } as PyObjectRef;
            let dict_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(dict);
            unsafe {
                pyre_object::w_type_set_acceptable_as_base_class(
                    pyre_object::gc_roots::shadow_stack_get(ty_slot),
                    false,
                );
            }
            let new_descr = pyre_interpreter::typedef::make_new_descr_with_signature(
                descr_new,
                pyre_interpreter::gateway::Signature::new(
                    vec!["cls", "callable"],
                    None,
                    None,
                    0,
                    1,
                ),
            );
            let new_descr_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(new_descr);
            unsafe {
                pyre_object::w_dict_setitem_str(
                    pyre_object::gc_roots::shadow_stack_get(dict_slot),
                    "__new__",
                    pyre_object::gc_roots::shadow_stack_get(new_descr_slot),
                );
            }
            let call_descr = pyre_interpreter::gateway::make_builtin_function_passthrough1(
                "__call__",
                not_from_assembler_call,
                not_from_assembler_call_args,
            );
            let call_descr_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(call_descr);
            unsafe {
                pyre_object::w_dict_setitem_str(
                    pyre_object::gc_roots::shadow_stack_get(dict_slot),
                    "__call__",
                    pyre_object::gc_roots::shadow_stack_get(call_descr_slot),
                );
            }
        });
        ty
    }

    #[cfg(majit_fnaddr_fragments)]
    pub(crate) mod __majit_fnaddr {
        include!(concat!(
            env!("MAJIT_FNADDR_PUBLICATION_DIR"),
            "/pyre_interpreter__module__pypyjit__interp_jit__not_from_assembler.rs"
        ));
    }
}

/// `pypy/module/pypyjit/interp_jit.py` `releaseall`.
#[majit_macros::dont_look_inside]
pub(super) fn releaseall(
    _args: &[pyre_object::PyObjectRef],
) -> Result<pyre_object::PyObjectRef, pyre_interpreter::PyError> {
    pyre_interpreter::call::releaseall();
    Ok(pyre_object::w_none())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_parameter_docs_match_upstream_keys_and_types() {
        let _ctx = pyre_interpreter::PyExecutionContext::default();
        let defaults = build_defaults_dict();
        let docs = build_parameter_docs_dict();
        unsafe {
            assert_eq!(pyre_object::dictmultiobject::w_dict_len(defaults), 17);
            assert_eq!(pyre_object::dictmultiobject::w_dict_len(docs), 17);
            let enable_val =
                pyre_object::dictmultiobject::w_dict_getitem_str(defaults, "enable_opts").unwrap();
            assert_eq!(pyre_object::w_str_get_wtf8(enable_val), "all");
            let thr_val =
                pyre_object::dictmultiobject::w_dict_getitem_str(defaults, "threshold").unwrap();
            assert_eq!(pyre_object::intobject::w_int_get_value(thr_val), 1039);
            let thr_doc =
                pyre_object::dictmultiobject::w_dict_getitem_str(docs, "threshold").unwrap();
            assert_eq!(
                pyre_object::w_str_get_wtf8(thr_doc),
                "number of times a loop has to run for it to become hot"
            );
            let enable_doc =
                pyre_object::dictmultiobject::w_dict_getitem_str(docs, "enable_opts").unwrap();
            assert!(
                pyre_object::w_str_get_wtf8(enable_doc)
                    .ends_with(majit_metainterp::jit::ENABLE_ALL_OPTS)
            );
        }
    }

    #[test]
    fn residual_call_forwards_pos_and_kwargs() {
        let _ctx = pyre_interpreter::PyExecutionContext::default();
        let err = residual_call(&[]).unwrap_err();
        assert_eq!(err.kind, pyre_interpreter::PyErrorKind::TypeError);

        let f = pyre_interpreter::gateway::make_module_builtin_function_passthrough0(
            "echo",
            |pos| {
                Ok(pyre_object::w_tuple_new(vec![
                    pyre_object::w_tuple_new(pos.to_vec()),
                    pyre_object::w_dict_new(),
                ]))
            },
            |args| {
                let (pos, kw) = pyre_interpreter::builtins::arguments_pos_and_kwargs(args)?;
                let kw_obj = kw.unwrap_or_else(pyre_object::w_dict_new);
                Ok(pyre_object::w_tuple_new(vec![
                    pyre_object::w_tuple_new(pos),
                    kw_obj,
                ]))
            },
        );
        let kw_name = pyre_object::w_str_new_managed("callable");
        let kw_val = pyre_object::w_int_new(99);
        let pos_arg = pyre_object::w_int_new(7);

        let args =
            pyre_interpreter::argument::Arguments::with_kw(&[f, pos_arg], &[kw_name], &[kw_val])
                .unwrap();
        let res = residual_call_args(&args).unwrap();
        unsafe {
            assert_eq!(pyre_object::w_tuple_len(res), 2);
            let pos_tuple = pyre_object::w_tuple_getitem(res, 0).unwrap();
            let kw_dict = pyre_object::w_tuple_getitem(res, 1).unwrap();
            assert_eq!(pyre_object::w_tuple_len(pos_tuple), 1);
            let pos_0 = pyre_object::w_tuple_getitem(pos_tuple, 0).unwrap();
            assert_eq!(pyre_object::intobject::w_int_get_value(pos_0), 7);
            let got_kw =
                pyre_object::dictmultiobject::w_dict_getitem_str(kw_dict, "callable").unwrap();
            assert_eq!(pyre_object::intobject::w_int_get_value(got_kw), 99);
        }

        let kw_only =
            pyre_interpreter::argument::Arguments::with_kw(&[], &[kw_name], &[f]).unwrap();
        let res2 = residual_call_args(&kw_only).unwrap();
        unsafe {
            assert_eq!(pyre_object::w_tuple_len(res2), 2);
            let pos_tuple = pyre_object::w_tuple_getitem(res2, 0).unwrap();
            let kw_dict = pyre_object::w_tuple_getitem(res2, 1).unwrap();
            assert_eq!(pyre_object::w_tuple_len(pos_tuple), 0);
            assert_eq!(pyre_object::dictmultiobject::w_dict_len(kw_dict), 0);
        }
    }

    #[test]
    fn green_key_and_releaseall_validate_arguments() {
        let _ctx = pyre_interpreter::PyExecutionContext::default();
        let int0 = pyre_object::w_int_new(0);
        let int_neg1 = pyre_object::w_int_new(-1);
        let err = get_jitcell_at_key(&[int0, int0, int0]).unwrap_err();
        assert_eq!(err.kind, pyre_interpreter::PyErrorKind::TypeError);
        assert!(
            err.message_text()
                .contains("'code' object expected, got 'int' instead")
        );

        let code = pyre_interpreter::compile_exec("x = 1\n").expect("compile failed");
        let w_code = pyre_interpreter::box_code_object(code).expect("box code failed");
        let got = get_jitcell_at_key(&[int_neg1, int0, w_code]).unwrap();
        assert!(unsafe { !pyre_object::w_bool_get_value(got) });
        assert!(dont_trace_here(&[int0, int0, w_code]).is_ok());
        assert!(mark_as_being_traced(&[int0, int0, w_code]).is_ok());
        assert!(trace_next_iteration(&[int0, pyre_object::w_bool_from(false), w_code]).is_ok());

        let hash_err = trace_next_iteration_hash(&[int_neg1]).unwrap_err();
        assert_eq!(hash_err.kind, pyre_interpreter::PyErrorKind::ValueError);
        assert!(trace_next_iteration_hash(&[pyre_object::w_int_new(42)]).is_ok());
        assert!(releaseall(&[]).is_ok());
    }

    #[test]
    fn not_from_assembler_returns_self_and_forwards_args_and_errors() {
        let _ctx = pyre_interpreter::PyExecutionContext::default();
        let ty = not_from_assembler::public_type();
        assert!(unsafe { !pyre_object::w_type_get_acceptable_as_base_class(ty) });

        let echo = pyre_interpreter::gateway::make_module_builtin_function_passthrough0(
            "echo",
            |_pos| Ok(pyre_object::w_int_new(42)),
            |_args| Ok(pyre_object::w_int_new(42)),
        );
        let wrapper =
            pyre_interpreter::call::call_function_impl_result(ty, &[echo]).expect("new failed");
        let ret = not_from_assembler::not_from_assembler_call(&[
            wrapper,
            pyre_object::w_int_new(3),
            pyre_object::w_int_new(4),
        ])
        .unwrap();
        assert_eq!(ret, wrapper);

        let kw_args = pyre_interpreter::argument::Arguments::with_kw(
            &[pyre_object::w_int_new(1)],
            &[pyre_object::w_str_new_managed("k")],
            &[pyre_object::w_int_new(2)],
        )
        .unwrap();
        let ret_kw = not_from_assembler::not_from_assembler_call_args(wrapper, &kw_args).unwrap();
        assert_eq!(ret_kw, wrapper);

        let raiser = pyre_interpreter::gateway::make_module_builtin_function_passthrough0(
            "raiser",
            |_pos| Err(pyre_interpreter::PyError::value_error("boom")),
            |_args| Err(pyre_interpreter::PyError::value_error("boom")),
        );
        let rwrapper =
            pyre_interpreter::call::call_function_impl_result(ty, &[raiser]).expect("new failed");
        let err = not_from_assembler::not_from_assembler_call(&[rwrapper]).unwrap_err();
        assert_eq!(err.kind, pyre_interpreter::PyErrorKind::ValueError);
        assert!(err.message_text().contains("boom"));

        // Upstream `not_from_assembler_new` ignores `w_subtype` and returns
        // a concrete `not_from_assembler` instance.
        let int_ty = pyre_interpreter::typedef::gettypeobject(&pyre_object::pyobject::INT_TYPE);
        let nfa_new = pyre_interpreter::baseobjspace::getattr_str(ty, "__new__").unwrap();
        let ignored_sub =
            pyre_interpreter::call::call_function_impl_result(nfa_new, &[int_ty, echo]).unwrap();
        assert_eq!(
            pyre_interpreter::typedef::r#type(ignored_sub)
                .unwrap()
                .as_ptr(),
            ty
        );
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__module__pypyjit__interp_jit.rs"
    ));
}
