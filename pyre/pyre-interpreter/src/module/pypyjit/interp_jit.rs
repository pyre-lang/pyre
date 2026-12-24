//! `pypy/module/pypyjit/interp_jit.py` — the public `set_param` entry.
//!
//! The rest of that module (the driver, dispatch, `residual_call`) stays in
//! the JIT crates. This file owns only the function `moduledef.py` binds as
//! `interp_jit.set_param`.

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
    if let Some((&callable, pos_rest)) = args.arguments_w.split_first() {
        let roots = pyre_object::gc_roots::push_roots();
        let callable_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(callable);
        let rest = pyre_interpreter::argument::Arguments::from_owned_vecs(
            pos_rest.to_vec(),
            args.keyword_names_w.clone(),
            args.keywords_w.clone(),
            args.jit_few_keywords,
            false,
        )?;
        let callable = pyre_object::gc_roots::shadow_stack_get(callable_slot);
        drop(roots);
        return pyre_interpreter::baseobjspace::call_args(callable, &rest);
    }

    let names = args.keyword_names_w.as_deref().unwrap_or(&[]);
    let values = args.keywords_w.as_deref().unwrap_or(&[]);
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
    let (kw_names, kw_vals) = if rem_names.is_empty() {
        (None, None)
    } else {
        (Some(rem_names), Some(rem_vals))
    };
    let roots = pyre_object::gc_roots::push_roots();
    let callable_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(callable);
    let rest = pyre_interpreter::argument::Arguments::from_owned_vecs(
        Vec::new(),
        kw_names,
        kw_vals,
        true,
        false,
    )?;
    let callable = pyre_object::gc_roots::shadow_stack_get(callable_slot);
    drop(roots);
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

        let args = pyre_interpreter::argument::Arguments::from_owned_vecs(
            vec![f, pos_arg],
            Some(vec![kw_name]),
            Some(vec![kw_val]),
            true,
            false,
        )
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

        let kw_only = pyre_interpreter::argument::Arguments::from_owned_vecs(
            vec![],
            Some(vec![kw_name]),
            Some(vec![f]),
            true,
            false,
        )
        .unwrap();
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
}
