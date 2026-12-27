//! `pypy/module/pypyjit/interp_resop.py` — `ResOperation`, `GuardOp`,
//! `DebugMergePoint`, `JitLoopInfo`, `JitInfoSnapshot`, `get_stats_snapshot`,
//! and `get_stats_asmmemmgr`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use pyre_interpreter::baseobjspace;
use pyre_interpreter::{PyError, PyErrorKind};
use pyre_object::*;

/// `pypy/module/pypyjit/interp_resop.py` `Cache`, owned per `ObjSpace` via
/// `space.fromcache(SpaceCacheClass::PyPyJitCache)`.
pub struct Cache {
    _space: baseobjspace::SpaceHandle,
    w_compile_hook: AtomicUsize,
    w_abort_hook: AtomicUsize,
    w_trace_too_long_hook: AtomicUsize,
    compile_hook_with_ops: AtomicBool,
    in_recursion: AtomicBool,
}

impl Cache {
    pub fn new(space: baseobjspace::SpaceHandle) -> Self {
        Self {
            _space: space,
            w_compile_hook: AtomicUsize::new(0),
            w_abort_hook: AtomicUsize::new(0),
            w_trace_too_long_hook: AtomicUsize::new(0),
            compile_hook_with_ops: AtomicBool::new(false),
            in_recursion: AtomicBool::new(false),
        }
    }

    fn store_hook_slot(slot: &AtomicUsize, w_hook: PyObjectRef) {
        let addr = if w_hook.is_null() || unsafe { is_none(w_hook) } {
            0
        } else {
            w_hook as usize
        };
        slot.store(addr, Ordering::Release);
        if addr != 0 {
            // `walk_object_space_cache_roots` is gated by `prebuilt_roots_dirty`
            // on minor GCs; mark dirty so a newly installed young callable is
            // forwarded on the next minor collection.
            pyre_object::gc_roots::mark_prebuilt_roots_dirty();
        }
    }

    pub fn walk_roots(&self, forward: &mut dyn FnMut(&mut PyObjectRef)) {
        for slot in [
            &self.w_compile_hook,
            &self.w_abort_hook,
            &self.w_trace_too_long_hook,
        ] {
            let addr = slot.load(Ordering::Relaxed);
            if addr == 0 {
                continue;
            }
            let mut root = addr as PyObjectRef;
            forward(&mut root);
            slot.store(root as usize, Ordering::Relaxed);
        }
    }

    pub(crate) fn set_compile_hook(&self, w_hook: PyObjectRef, with_ops: bool) {
        Self::store_hook_slot(&self.w_compile_hook, w_hook);
        self.compile_hook_with_ops
            .store(with_ops, Ordering::Release);
        self.in_recursion.store(false, Ordering::Release);
    }

    pub(crate) fn set_abort_hook(&self, w_hook: PyObjectRef) {
        Self::store_hook_slot(&self.w_abort_hook, w_hook);
        self.in_recursion.store(false, Ordering::Release);
    }

    pub(crate) fn set_trace_too_long_hook(&self, w_hook: PyObjectRef) {
        Self::store_hook_slot(&self.w_trace_too_long_hook, w_hook);
        self.in_recursion.store(false, Ordering::Release);
    }

    pub(crate) fn are_hooks_enabled(&self) -> bool {
        self.w_compile_hook.load(Ordering::Acquire) != 0
            || self.w_abort_hook.load(Ordering::Acquire) != 0
            || self.w_trace_too_long_hook.load(Ordering::Acquire) != 0
    }

    pub(crate) fn wants_compile_ops(&self) -> bool {
        self.compile_hook_with_ops.load(Ordering::Acquire)
    }

    pub(crate) fn in_recursion(&self) -> bool {
        self.in_recursion.load(Ordering::Acquire)
    }

    pub(crate) fn set_in_recursion(&self, val: bool) {
        self.in_recursion.store(val, Ordering::Release);
    }

    pub(crate) fn compile_hook_addr(&self) -> usize {
        self.w_compile_hook.load(Ordering::Acquire)
    }

    pub(crate) fn abort_hook_addr(&self) -> usize {
        self.w_abort_hook.load(Ordering::Acquire)
    }

    pub(crate) fn trace_too_long_hook_addr(&self) -> usize {
        self.w_trace_too_long_hook.load(Ordering::Acquire)
    }

    pub(crate) fn compile_hook_or_none(&self) -> PyObjectRef {
        match self.compile_hook_addr() {
            0 => w_none(),
            addr => addr as PyObjectRef,
        }
    }

    pub(crate) fn abort_hook_or_none(&self) -> PyObjectRef {
        match self.abort_hook_addr() {
            0 => w_none(),
            addr => addr as PyObjectRef,
        }
    }

    pub(crate) fn trace_too_long_hook_or_none(&self) -> PyObjectRef {
        match self.trace_too_long_hook_addr() {
            0 => w_none(),
            addr => addr as PyObjectRef,
        }
    }
}

/// Obtain the `pypyjit` hook [`Cache`] owned by `space`
/// (`space.fromcache(Cache)`).
pub fn cache_for_space(space: &baseobjspace::ObjSpace) -> std::sync::Arc<Cache> {
    match space.fromcache(baseobjspace::SpaceCacheClass::PyPyJitCache) {
        baseobjspace::SpaceCacheInstance::PyPyJitCache(cache) => cache,
        _ => unreachable!("PyPyJitCache fromcache"),
    }
}

/// Obtain the `pypyjit` hook [`Cache`] for the current object space.
pub fn current_cache() -> std::sync::Arc<Cache> {
    cache_for_space(baseobjspace::object_space())
}

pub(crate) fn pin_greenkey_code_ref(
    roots: &pyre_object::gc_roots::RootScope,
    jd_name: &str,
    greenkey: Option<&majit_ir::GreenKey>,
) -> Option<usize> {
    if jd_name != "pypyjit" {
        return None;
    }
    let gk = greenkey?;
    if gk.values.len() < 3 {
        return None;
    }
    let code_ptr = gk.values[2] as PyObjectRef;
    let slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(code_ptr);
    Some(slot)
}

/// `pypy/module/pypyjit/interp_resop.py` `wrap_greenkey`, reading any
/// `pypyjit` `PyCode` ref from its pre-pinned shadow-stack slot so allocations
/// cannot invalidate it.
pub(crate) fn wrap_greenkey_pinned(
    roots: &pyre_object::gc_roots::RootScope,
    jd_name: &str,
    greenkey: Option<&majit_ir::GreenKey>,
    greenkey_repr: &str,
    code_slot: Option<usize>,
) -> PyObjectRef {
    let Some(gk) = greenkey else {
        return w_none();
    };
    if jd_name == "pypyjit"
        && gk.values.len() >= 3
        && let Some(slot) = code_slot
    {
        let next_instr = gk.values[0];
        let is_being_profiled = gk.values[1] != 0;
        let w_ofs = w_int_new(next_instr);
        let ofs_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_ofs);
        let w_code = pyre_object::gc_roots::shadow_stack_get(slot);
        let w_ofs = pyre_object::gc_roots::shadow_stack_get(ofs_slot);
        let w_prof = w_bool_from(is_being_profiled);
        return w_tuple_new_from_slice(&[w_code, w_ofs, w_prof]);
    }
    w_str_new_managed(greenkey_repr)
}

/// `pypy/module/pypyjit/interp_resop.py` `wrap_oplist`, using pre-pinned
/// `DebugMergePoint` code slots pushed before any allocation occurred.
pub(crate) fn wrap_oplist_pinned(
    roots: &pyre_object::gc_roots::RootScope,
    ops: &[majit_metainterp::JitHookOp],
    dmp_code_slots: &[Option<usize>],
) -> PyObjectRef {
    if ops.is_empty() {
        return w_list_new_empty();
    }
    let _ = wrapped_op::public_type();
    let _ = guard_op::public_type();
    let _ = debug_merge_point::public_type();

    let mut item_slots: Vec<usize> = Vec::with_capacity(ops.len());
    for (idx, op) in ops.iter().enumerate() {
        let w_name = w_str_new_managed(&op.name);
        let name_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_name);

        let w_repr = w_str_new_managed(&op.repr);
        let repr_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_repr);

        let obj = match &op.kind {
            majit_metainterp::JitHookOpKind::DebugMergePoint {
                jd_name,
                call_depth,
                call_id,
                greenkey,
                greenkey_repr,
            } => {
                let w_jd_name = w_str_new_managed(jd_name);
                let jd_slot = pyre_object::gc_roots::shadow_stack_len();
                let _ = roots.pin_root(w_jd_name);

                let code_slot = dmp_code_slots.get(idx).copied().flatten();
                let w_gk = wrap_greenkey_pinned(
                    roots,
                    jd_name,
                    greenkey.as_ref(),
                    greenkey_repr,
                    code_slot,
                );
                let gk_slot = pyre_object::gc_roots::shadow_stack_len();
                let _ = roots.pin_root(w_gk);

                debug_merge_point::W_DebugMergePoint::allocate(
                    debug_merge_point::W_DebugMergePoint {
                        ob: PyObject {
                            ob_type: std::ptr::null(),
                            w_class: std::ptr::null_mut(),
                        },
                        w_name: pyre_object::gc_roots::shadow_stack_get(name_slot),
                        w_repr: pyre_object::gc_roots::shadow_stack_get(repr_slot),
                        offset: -1,
                        w_jd_name: pyre_object::gc_roots::shadow_stack_get(jd_slot),
                        call_depth: *call_depth,
                        call_id: *call_id,
                        w_greenkey: pyre_object::gc_roots::shadow_stack_get(gk_slot),
                    },
                )
            }
            majit_metainterp::JitHookOpKind::Guard { hash } => {
                guard_op::W_GuardOp::allocate(guard_op::W_GuardOp {
                    ob: PyObject {
                        ob_type: std::ptr::null(),
                        w_class: std::ptr::null_mut(),
                    },
                    w_name: pyre_object::gc_roots::shadow_stack_get(name_slot),
                    w_repr: pyre_object::gc_roots::shadow_stack_get(repr_slot),
                    offset: op.offset,
                    hash: *hash,
                })
            }
            majit_metainterp::JitHookOpKind::Normal => {
                wrapped_op::W_WrappedOp::allocate(wrapped_op::W_WrappedOp {
                    ob: PyObject {
                        ob_type: std::ptr::null(),
                        w_class: std::ptr::null_mut(),
                    },
                    w_name: pyre_object::gc_roots::shadow_stack_get(name_slot),
                    w_repr: pyre_object::gc_roots::shadow_stack_get(repr_slot),
                    offset: op.offset,
                })
            }
        };
        let slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(obj);
        item_slots.push(slot);
    }

    let items: Vec<PyObjectRef> = item_slots
        .into_iter()
        .map(pyre_object::gc_roots::shadow_stack_get)
        .collect();
    w_list_new_object(items)
}

fn w_str_from_arg(obj: PyObjectRef) -> Result<PyObjectRef, PyError> {
    let text = baseobjspace::text_wtf8_w(obj)?.to_owned();
    Ok(pyre_object::unicodeobject::w_str_from_wtf8_managed(text))
}

fn wrapped_op_fields(obj: PyObjectRef) -> Option<(PyObjectRef, PyObjectRef, i64)> {
    if obj.is_null() {
        return None;
    }
    if let Some(op) = wrapped_op::W_WrappedOp::from_obj(obj) {
        return Some((op.w_name, op.w_repr, op.offset));
    }
    if let Some(dmp) = debug_merge_point::W_DebugMergePoint::from_obj(obj) {
        return Some((dmp.w_name, dmp.w_repr, dmp.offset));
    }
    None
}

fn w_unsigned_new(v: u64) -> PyObjectRef {
    if v <= i64::MAX as u64 {
        w_int_new(v as i64)
    } else {
        pyre_object::longobject::w_long_new(majit_rlib::rbigint::RBigInt::from(v))
    }
}

fn pin_opt_slice(
    roots: &pyre_object::gc_roots::RootScope,
    args: &[PyObjectRef],
    count: usize,
) -> usize {
    let base = pyre_object::gc_roots::shadow_stack_len();
    for i in 0..count {
        let _ = roots.pin_root(args.get(i).copied().unwrap_or(PY_NULL));
    }
    base
}

fn reload_slot(base: usize, idx: usize) -> Option<PyObjectRef> {
    let v = pyre_object::gc_roots::shadow_stack_get(base + idx);
    if v.is_null() { None } else { Some(v) }
}

fn install_new_and_seal(
    ty: PyObjectRef,
    param_names: &[&'static str],
    required: usize,
    func: fn(&[PyObjectRef]) -> Result<PyObjectRef, PyError>,
) {
    let mut argnames = Vec::with_capacity(1 + param_names.len());
    argnames.push("cls");
    argnames.extend_from_slice(param_names);
    let defaults = param_names.len().saturating_sub(required);
    let roots = pyre_object::gc_roots::push_roots();
    let ty_slot = pyre_object::gc_roots::shadow_stack_len();
    let ty = roots.pin_root(ty);
    let dict = unsafe { w_type_get_dict_ptr(ty) } as PyObjectRef;
    let dict_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(dict);
    unsafe {
        w_type_set_acceptable_as_base_class(
            pyre_object::gc_roots::shadow_stack_get(ty_slot),
            false,
        );
    }
    let new_descr = pyre_interpreter::gateway::function_set_null_positional_defaults(
        pyre_interpreter::typedef::make_new_descr_with_signature(
            func,
            pyre_interpreter::gateway::Signature::new(argnames, None, None, 0, 1),
        ),
        defaults,
    );
    let new_descr_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(new_descr);
    unsafe {
        w_dict_setitem_str(
            pyre_object::gc_roots::shadow_stack_get(dict_slot),
            "__new__",
            pyre_object::gc_roots::shadow_stack_get(new_descr_slot),
        );
    }
}

/// `pypy/module/pypyjit/interp_resop.py` `WrappedOp` (`ResOperation`).
pub(crate) mod wrapped_op {
    use super::*;

    #[pyre_interpreter::pyre_class("ResOperation")]
    pub struct W_WrappedOp {
        pub(crate) w_name: PyObjectRef,
        pub(crate) w_repr: PyObjectRef,
        pub(crate) offset: i64,
    }

    #[pyre_interpreter::pyre_methods(
        doc = " A class representing a single ResOperation, wrapped nicely\n    "
    )]
    impl W_WrappedOp {}

    fn descr_repr(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
        let Some(&self_obj) = args.first() else {
            return pyre_interpreter::gateway::receiver_mismatch("ResOperation", "__repr__", None);
        };
        let Some((_, w_repr, _)) = wrapped_op_fields(self_obj) else {
            return pyre_interpreter::gateway::receiver_mismatch(
                "ResOperation",
                "__repr__",
                Some(self_obj),
            );
        };
        Ok(w_repr)
    }

    fn descr_name(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
        let Some(&self_obj) = args.get(1) else {
            return pyre_interpreter::gateway::receiver_mismatch("ResOperation", "name", None);
        };
        let Some((w_name, _, _)) = wrapped_op_fields(self_obj) else {
            return pyre_interpreter::gateway::receiver_mismatch(
                "ResOperation",
                "name",
                Some(self_obj),
            );
        };
        Ok(w_name)
    }

    fn descr_offset(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
        let Some(&self_obj) = args.get(1) else {
            return pyre_interpreter::gateway::receiver_mismatch("ResOperation", "offset", None);
        };
        let Some((_, _, offset)) = wrapped_op_fields(self_obj) else {
            return pyre_interpreter::gateway::receiver_mismatch(
                "ResOperation",
                "offset",
                Some(self_obj),
            );
        };
        Ok(w_int_new(offset))
    }

    fn descr_new(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
        let _ = type_object();
        let rest = args.get(1..).unwrap_or(&[]);
        let roots = pyre_object::gc_roots::push_roots();
        let base = pin_opt_slice(&roots, rest, 3);

        let name_obj = reload_slot(base, 0).unwrap();
        let w_name = w_str_from_arg(name_obj)?;
        let w_name_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_name);

        let offset = match reload_slot(base, 1) {
            Some(obj) => baseobjspace::int_w(obj)?,
            None => -1,
        };
        let w_repr = match reload_slot(base, 2) {
            Some(obj) => w_str_from_arg(obj)?,
            None => w_str_new_managed(""),
        };
        let w_repr_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_repr);

        let out = W_WrappedOp::allocate(W_WrappedOp {
            ob: PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            w_name: pyre_object::gc_roots::shadow_stack_get(w_name_slot),
            w_repr: pyre_object::gc_roots::shadow_stack_get(w_repr_slot),
            offset,
        });
        drop(roots);
        Ok(out)
    }

    pub(crate) fn public_type() -> PyObjectRef {
        static INIT: std::sync::Once = std::sync::Once::new();
        let ty = type_object();
        INIT.call_once(|| {
            install_new_and_seal(ty, &["name", "offset", "repr"], 1, descr_new);
            let roots = pyre_object::gc_roots::push_roots();
            let dict = unsafe { w_type_get_dict_ptr(ty) } as PyObjectRef;
            let dict_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(dict);

            let repr_fn = pyre_interpreter::gateway::make_builtin_function_with_arity(
                "__repr__", descr_repr, 1,
            );
            let repr_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(repr_fn);
            unsafe {
                w_dict_setitem_str(
                    pyre_object::gc_roots::shadow_stack_get(dict_slot),
                    "__repr__",
                    pyre_object::gc_roots::shadow_stack_get(repr_slot),
                );
            }

            let name_get =
                pyre_interpreter::gateway::make_builtin_function_with_arity("name", descr_name, 2);
            let name_prop =
                pyre_interpreter::typedef::make_getset_descriptor_named(name_get, "name");
            let name_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(name_prop);
            unsafe {
                w_dict_setitem_str(
                    pyre_object::gc_roots::shadow_stack_get(dict_slot),
                    "name",
                    pyre_object::gc_roots::shadow_stack_get(name_slot),
                );
            }

            let offset_get = pyre_interpreter::gateway::make_builtin_function_with_arity(
                "offset",
                descr_offset,
                2,
            );
            let offset_prop =
                pyre_interpreter::typedef::make_getset_descriptor_named(offset_get, "offset");
            let offset_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(offset_prop);
            unsafe {
                w_dict_setitem_str(
                    pyre_object::gc_roots::shadow_stack_get(dict_slot),
                    "offset",
                    pyre_object::gc_roots::shadow_stack_get(offset_slot),
                );
            }
        });
        ty
    }

    #[cfg(majit_fnaddr_fragments)]
    pub(crate) mod __majit_fnaddr {
        include!(concat!(
            env!("MAJIT_FNADDR_PUBLICATION_DIR"),
            "/pyre_interpreter__module__pypyjit__interp_resop__wrapped_op.rs"
        ));
    }
}

/// `pypy/module/pypyjit/interp_resop.py` `GuardOp`.
pub(crate) mod guard_op {
    use super::*;

    #[pyre_interpreter::pyre_class("GuardOp")]
    pub struct W_GuardOp {
        pub(crate) w_name: PyObjectRef,
        pub(crate) w_repr: PyObjectRef,
        pub(crate) offset: i64,
        pub(crate) hash: u64,
    }

    #[pyre_interpreter::pyre_methods]
    impl W_GuardOp {
        fn __repr__(&self) -> PyObjectRef {
            self.w_repr
        }

        #[getter]
        fn name(&self) -> PyObjectRef {
            self.w_name
        }

        #[getter]
        fn offset(&self) -> i64 {
            self.offset
        }

        #[getter]
        fn hash(&self) -> PyObjectRef {
            w_unsigned_new(self.hash)
        }
    }

    fn descr_new(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
        let _ = type_object();
        let rest = args.get(1..).unwrap_or(&[]);
        let roots = pyre_object::gc_roots::push_roots();
        let base = pin_opt_slice(&roots, rest, 4);

        let name_obj = reload_slot(base, 0).unwrap();
        let w_name = w_str_from_arg(name_obj)?;
        let w_name_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_name);

        let offset = match reload_slot(base, 1) {
            Some(obj) => baseobjspace::int_w(obj)?,
            None => -1,
        };
        let w_repr = match reload_slot(base, 2) {
            Some(obj) => w_str_from_arg(obj)?,
            None => w_str_new_managed(""),
        };
        let w_repr_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_repr);

        let hash = match reload_slot(base, 3) {
            Some(obj) => baseobjspace::uint_w(obj)?,
            None => 0,
        };

        let out = W_GuardOp::allocate(W_GuardOp {
            ob: PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            w_name: pyre_object::gc_roots::shadow_stack_get(w_name_slot),
            w_repr: pyre_object::gc_roots::shadow_stack_get(w_repr_slot),
            offset,
            hash,
        });
        drop(roots);
        Ok(out)
    }

    pub(crate) fn public_type() -> PyObjectRef {
        static INIT: std::sync::Once = std::sync::Once::new();
        let ty = type_object();
        INIT.call_once(|| {
            install_new_and_seal(ty, &["name", "offset", "repr", "hash"], 1, descr_new)
        });
        ty
    }

    #[cfg(majit_fnaddr_fragments)]
    pub(crate) mod __majit_fnaddr {
        include!(concat!(
            env!("MAJIT_FNADDR_PUBLICATION_DIR"),
            "/pyre_interpreter__module__pypyjit__interp_resop__guard_op.rs"
        ));
    }
}

/// `pypy/module/pypyjit/interp_resop.py` `DebugMergePoint`.
pub(crate) mod debug_merge_point {
    use super::*;

    const NOT_MAIN_DRIVER_MSG: &str =
        "This DebugMergePoint doesn't belong to the main Python JitDriver";

    #[pyre_interpreter::pyre_class("DebugMergePoint")]
    pub struct W_DebugMergePoint {
        pub(crate) w_name: PyObjectRef,
        pub(crate) w_repr: PyObjectRef,
        pub(crate) offset: i64,
        pub(crate) w_jd_name: PyObjectRef,
        pub(crate) call_depth: i64,
        pub(crate) call_id: i64,
        pub(crate) w_greenkey: PyObjectRef,
    }

    #[pyre_interpreter::pyre_methods(
        base = super::wrapped_op::public_type(),
        doc = " A class representing Debug Merge Point - the entry point\n    to a jitted loop.\n    "
    )]
    impl W_DebugMergePoint {
        #[getter(
            doc = "Representation of place where the loop was compiled. In the case of the main interpreter loop, it's a triplet (code, ofs, is_profiled)"
        )]
        fn greenkey(&self) -> PyObjectRef {
            self.w_greenkey
        }

        #[getter]
        fn pycode(&self) -> Result<PyObjectRef, PyError> {
            let is_main =
                unsafe { is_str(self.w_jd_name) && w_str_get_wtf8(self.w_jd_name) == "pypyjit" };
            if !is_main {
                return Err(PyError::attribute_error(NOT_MAIN_DRIVER_MSG));
            }
            let roots = pyre_object::gc_roots::push_roots();
            let gk_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(self.w_greenkey);
            let idx = w_int_new(0);
            let gk = roots.get(gk_slot);
            drop(roots);
            baseobjspace::getitem(gk, idx)
        }

        #[getter(doc = "offset in the bytecode")]
        fn bytecode_no(&self) -> Result<PyObjectRef, PyError> {
            let is_main =
                unsafe { is_str(self.w_jd_name) && w_str_get_wtf8(self.w_jd_name) == "pypyjit" };
            if !is_main {
                return Err(PyError::attribute_error(NOT_MAIN_DRIVER_MSG));
            }
            let roots = pyre_object::gc_roots::push_roots();
            let gk_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(self.w_greenkey);
            let idx = w_int_new(1);
            let gk = roots.get(gk_slot);
            drop(roots);
            baseobjspace::getitem(gk, idx)
        }

        #[getter(doc = "Depth of calls within this loop")]
        fn call_depth(&self) -> i64 {
            self.call_depth
        }

        #[getter(doc = "Number of applevel function traced in this loop")]
        fn call_id(&self) -> i64 {
            self.call_id
        }

        #[getter(doc = "Name of the jitdriver 'pypyjit' in the case of the main interpreter loop")]
        fn jitdriver_name(&self) -> PyObjectRef {
            self.w_jd_name
        }
    }

    fn descr_new(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
        let _ = type_object();
        let rest = args.get(1..).unwrap_or(&[]);
        let roots = pyre_object::gc_roots::push_roots();
        let base = pin_opt_slice(&roots, rest, 6);

        let w_name = w_str_from_arg(reload_slot(base, 0).unwrap())?;
        let w_name_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_name);

        let w_repr = w_str_from_arg(reload_slot(base, 1).unwrap())?;
        let w_repr_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_repr);

        let w_jd_name = w_str_from_arg(reload_slot(base, 2).unwrap())?;
        let w_jd_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_jd_name);

        let call_depth = baseobjspace::int_w(reload_slot(base, 3).unwrap())?;
        let call_id = baseobjspace::int_w(reload_slot(base, 4).unwrap())?;
        let w_greenkey = reload_slot(base, 5).unwrap();

        let out = W_DebugMergePoint::allocate(W_DebugMergePoint {
            ob: PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            w_name: pyre_object::gc_roots::shadow_stack_get(w_name_slot),
            w_repr: pyre_object::gc_roots::shadow_stack_get(w_repr_slot),
            offset: -1,
            w_jd_name: pyre_object::gc_roots::shadow_stack_get(w_jd_slot),
            call_depth,
            call_id,
            w_greenkey,
        });
        drop(roots);
        Ok(out)
    }

    pub(crate) fn public_type() -> PyObjectRef {
        static INIT: std::sync::Once = std::sync::Once::new();
        let ty = type_object();
        INIT.call_once(|| {
            install_new_and_seal(
                ty,
                &[
                    "name",
                    "repr",
                    "jd_name",
                    "call_depth",
                    "call_id",
                    "greenkey",
                ],
                6,
                descr_new,
            )
        });
        ty
    }

    #[cfg(majit_fnaddr_fragments)]
    pub(crate) mod __majit_fnaddr {
        include!(concat!(
            env!("MAJIT_FNADDR_PUBLICATION_DIR"),
            "/pyre_interpreter__module__pypyjit__interp_resop__debug_merge_point.rs"
        ));
    }
}

/// `pypy/module/pypyjit/interp_resop.py` `W_JitLoopInfo` (`JitLoopInfo`).
pub(crate) mod jit_loop_info {
    use super::*;

    #[pyre_interpreter::pyre_class("JitLoopInfo")]
    pub struct W_JitLoopInfo {
        pub(crate) w_green_key: PyObjectRef,
        pub(crate) w_ops: PyObjectRef,
        pub(crate) w_type: PyObjectRef,
        pub(crate) w_jd_name: PyObjectRef,
        pub(crate) loop_no: i64,
        pub(crate) bridge_no: i64,
        pub(crate) asmaddr: i64,
        pub(crate) asmlen: i64,
    }

    #[pyre_interpreter::pyre_methods(doc = " Loop debug information\n    ")]
    impl W_JitLoopInfo {
        #[getter(doc = "Name of the JitDriver, pypyjit for the main one")]
        fn jitdriver_name(&self) -> PyObjectRef {
            self.w_jd_name
        }

        #[getter(
            doc = "Representation of place where the loop was compiled. In the case of the main interpreter loop, it's a triplet (code, ofs, is_profiled)"
        )]
        fn greenkey(&self) -> PyObjectRef {
            self.w_green_key
        }

        #[getter(doc = "List of operations in this loop.")]
        fn operations(&self) -> PyObjectRef {
            self.w_ops
        }

        #[getter(doc = "Loop cardinal number")]
        fn loop_no(&self) -> i64 {
            self.loop_no
        }

        #[getter(doc = "bridge number (if a bridge)")]
        fn bridge_no(&self) -> Result<i64, PyError> {
            if unsafe { is_none(self.w_green_key) } {
                Ok(self.bridge_no)
            } else {
                Err(PyError::type_error("not a bridge"))
            }
        }

        #[getter("type", doc = "Loop type")]
        fn r#type(&self) -> PyObjectRef {
            self.w_type
        }

        #[getter(doc = "Address of machine code")]
        fn asmaddr(&self) -> i64 {
            self.asmaddr
        }

        #[getter(doc = "Length of machine code")]
        fn asmlen(&self) -> i64 {
            self.asmlen
        }

        fn __repr__(&self) -> Result<PyObjectRef, PyError> {
            let self_obj = self as *const Self as PyObjectRef;
            let roots = pyre_object::gc_roots::push_roots();
            let self_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(self_obj);
            let w_ops = W_JitLoopInfo::from_obj(roots.get(self_slot)).unwrap().w_ops;
            let w_len = baseobjspace::len(w_ops)?;
            let lgt = baseobjspace::int_w(w_len)?;

            let this = W_JitLoopInfo::from_obj(roots.get(self_slot)).unwrap();
            let is_bridge =
                unsafe { is_str(this.w_type) && w_str_get_wtf8(this.w_type) == "bridge" };
            let code_repr = if is_bridge {
                rustpython_wtf8::Wtf8Buf::from_string(format!("bridge no {}", this.bridge_no))
            } else {
                let w_gk = this.w_green_key;
                let w_r = pyre_interpreter::builtins::builtin_repr(&[w_gk])?;
                baseobjspace::text_wtf8_w(w_r)?.to_owned()
            };

            let this = W_JitLoopInfo::from_obj(roots.get(self_slot)).unwrap();
            let mut buf = rustpython_wtf8::Wtf8Buf::new();
            buf.push_str("<JitLoopInfo ");
            buf.push_wtf8(unsafe { w_str_get_wtf8(this.w_jd_name) });
            buf.push_str(&format!(", {lgt} operations, starting at <"));
            buf.push_wtf8(&code_repr);
            buf.push_str(">>");
            let out = pyre_object::unicodeobject::w_str_from_wtf8_managed(buf);
            drop(roots);
            Ok(out)
        }
    }

    fn descr_new(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
        let cls = args.first().copied().unwrap_or(PY_NULL);
        let rest = args.get(1..).unwrap_or(&[]);
        let roots = pyre_object::gc_roots::push_roots();
        let base = pin_opt_slice(&roots, rest, 9);
        pyre_interpreter::typedef::check_user_subclass(type_object(), cls)?;

        let _loopno = baseobjspace::int_w(reload_slot(base, 2).unwrap())?;
        let asmaddr = baseobjspace::int_w(reload_slot(base, 3).unwrap())?;
        let asmlen = baseobjspace::int_w(reload_slot(base, 4).unwrap())?;
        let loop_no = baseobjspace::int_w(reload_slot(base, 5).unwrap())?;

        let w_type = w_str_from_arg(reload_slot(base, 6).unwrap())?;
        let w_type_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_type);

        let w_jd_name = w_str_from_arg(reload_slot(base, 7).unwrap())?;
        let w_jd_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_jd_name);

        let bridge_no = match reload_slot(base, 8) {
            Some(obj) => baseobjspace::int_w(obj)?,
            None => -1,
        };

        let out = W_JitLoopInfo::allocate(W_JitLoopInfo {
            ob: PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            w_green_key: reload_slot(base, 0).unwrap(),
            w_ops: reload_slot(base, 1).unwrap(),
            w_type: pyre_object::gc_roots::shadow_stack_get(w_type_slot),
            w_jd_name: pyre_object::gc_roots::shadow_stack_get(w_jd_slot),
            loop_no,
            bridge_no,
            asmaddr,
            asmlen,
        });
        drop(roots);
        Ok(out)
    }

    pub(crate) fn public_type() -> PyObjectRef {
        static INIT: std::sync::Once = std::sync::Once::new();
        let ty = type_object();
        INIT.call_once(|| {
            install_new_and_seal(
                ty,
                &[
                    "greenkey",
                    "ops",
                    "loopno",
                    "asmaddr",
                    "asmlen",
                    "loop_no",
                    "type",
                    "jd_name",
                    "bridge_no",
                ],
                8,
                descr_new,
            )
        });
        ty
    }

    #[cfg(majit_fnaddr_fragments)]
    pub(crate) mod __majit_fnaddr {
        include!(concat!(
            env!("MAJIT_FNADDR_PUBLICATION_DIR"),
            "/pyre_interpreter__module__pypyjit__interp_resop__jit_loop_info.rs"
        ));
    }
}

/// `pypy/module/pypyjit/interp_resop.py` `W_JitInfoSnapshot`.
pub(crate) mod jit_info_snapshot {
    use super::*;

    #[pyre_interpreter::pyre_class("JitInfoSnapshot")]
    pub struct W_JitInfoSnapshot {
        pub(crate) w_loop_run_times: PyObjectRef,
        pub(crate) w_counters: PyObjectRef,
        pub(crate) w_counter_times: PyObjectRef,
    }

    #[pyre_interpreter::pyre_methods]
    impl W_JitInfoSnapshot {
        #[getter]
        fn loop_run_times(&self) -> PyObjectRef {
            self.w_loop_run_times
        }

        #[getter(doc = "various JIT counters")]
        fn counters(&self) -> PyObjectRef {
            self.w_counters
        }

        #[getter(doc = "various JIT timers")]
        fn counter_times(&self) -> PyObjectRef {
            self.w_counter_times
        }
    }

    pub(crate) fn public_type() -> PyObjectRef {
        static INIT: std::sync::Once = std::sync::Once::new();
        let ty = type_object();
        INIT.call_once(|| unsafe {
            w_type_set_acceptable_as_base_class(ty, false);
            w_type_set_disallow_instantiation(ty);
        });
        ty
    }

    #[cfg(majit_fnaddr_fragments)]
    pub(crate) mod __majit_fnaddr {
        include!(concat!(
            env!("MAJIT_FNADDR_PUBLICATION_DIR"),
            "/pyre_interpreter__module__pypyjit__interp_resop__jit_info_snapshot.rs"
        ));
    }
}

/// `pypy/module/pypyjit/interp_resop.py` `get_stats_snapshot`.
pub(super) fn get_stats_snapshot(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
    if !args.is_empty() {
        return Err(PyError::type_error(format!(
            "get_stats_snapshot() takes no arguments ({} given)",
            args.len()
        )));
    }
    let data = pyre_interpreter::call::get_stats_snapshot();
    let _ = jit_info_snapshot::public_type();

    let roots = pyre_object::gc_roots::push_roots();
    let times_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_dict_new());
    let counters_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_dict_new());
    let ctimes_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_dict_new());
    let k_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(PY_NULL);
    let v_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(PY_NULL);
    let tmp_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(PY_NULL);

    for (ty, number, counter) in data.loop_run_times {
        let mut buf = [0u8; 4];
        let ty_str = (ty as char).encode_utf8(&mut buf);
        let w_ty = w_str_new_managed(ty_str);
        pyre_object::gc_roots::shadow_stack_set(tmp_slot, w_ty);
        let w_num = w_int_new(number);
        let w_key = wraptuple2(pyre_object::gc_roots::shadow_stack_get(tmp_slot), w_num);
        pyre_object::gc_roots::shadow_stack_set(k_slot, w_key);
        let w_val = w_int_new(counter);
        pyre_object::gc_roots::shadow_stack_set(v_slot, w_val);
        baseobjspace::setitem(
            pyre_object::gc_roots::shadow_stack_get(times_slot),
            pyre_object::gc_roots::shadow_stack_get(k_slot),
            pyre_object::gc_roots::shadow_stack_get(v_slot),
        )?;
    }

    for (i, &name) in majit_metainterp::counters::COUNTER_NAMES.iter().enumerate() {
        let w_val = w_unsigned_new(data.counters[i] as u64);
        pyre_object::gc_roots::shadow_stack_set(v_slot, w_val);
        unsafe {
            w_dict_setitem_str(
                pyre_object::gc_roots::shadow_stack_get(counters_slot),
                name,
                pyre_object::gc_roots::shadow_stack_get(v_slot),
            );
        }
    }

    let w_tracing = w_float_new(data.tracing_time);
    pyre_object::gc_roots::shadow_stack_set(v_slot, w_tracing);
    unsafe {
        w_dict_setitem_str(
            pyre_object::gc_roots::shadow_stack_get(ctimes_slot),
            "TRACING",
            pyre_object::gc_roots::shadow_stack_get(v_slot),
        );
    }
    let w_backend = w_float_new(data.backend_time);
    pyre_object::gc_roots::shadow_stack_set(v_slot, w_backend);
    unsafe {
        w_dict_setitem_str(
            pyre_object::gc_roots::shadow_stack_get(ctimes_slot),
            "BACKEND",
            pyre_object::gc_roots::shadow_stack_get(v_slot),
        );
    }

    let out =
        jit_info_snapshot::W_JitInfoSnapshot::allocate(jit_info_snapshot::W_JitInfoSnapshot {
            ob: PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            w_loop_run_times: pyre_object::gc_roots::shadow_stack_get(times_slot),
            w_counters: pyre_object::gc_roots::shadow_stack_get(counters_slot),
            w_counter_times: pyre_object::gc_roots::shadow_stack_get(ctimes_slot),
        });
    drop(roots);
    Ok(out)
}

/// `pypy/module/pypyjit/interp_resop.py` `get_stats_asmmemmgr`.
pub(super) fn get_stats_asmmemmgr(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
    if !args.is_empty() {
        return Err(PyError::type_error(format!(
            "get_stats_asmmemmgr() takes no arguments ({} given)",
            args.len()
        )));
    }
    let (allocated, used) = majit_gc::active_jit_backend_memory_stats();
    let roots = pyre_object::gc_roots::push_roots();
    let alloc_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_unsigned_new(allocated as u64));
    let w_used = w_unsigned_new(used as u64);
    let out = wraptuple2(roots.get(alloc_slot), w_used);
    drop(roots);
    Ok(out)
}

/// `pypy/module/pypyjit/interp_resop.py` `set_compile_hook`.
pub(super) fn set_compile_hook(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
    let cache = current_cache();
    let roots = pyre_object::gc_roots::push_roots();
    let base = pin_opt_slice(&roots, args, 2);
    let operations = match reload_slot(base, 1) {
        Some(obj) => baseobjspace::int_w(obj)?,
        None => 1,
    };
    let w_hook = reload_slot(base, 0).unwrap_or_else(w_none);
    drop(roots);
    cache.set_compile_hook(w_hook, operations != 0);
    Ok(w_none())
}

/// `pypy/module/pypyjit/interp_resop.py` `set_abort_hook`.
pub(super) fn set_abort_hook(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
    let cache = current_cache();
    let w_hook = args.first().copied().unwrap_or_else(w_none);
    cache.set_abort_hook(w_hook);
    Ok(w_none())
}

/// `pypy/module/pypyjit/interp_resop.py` `set_trace_too_long_hook`.
pub(super) fn set_trace_too_long_hook(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
    let cache = current_cache();
    let w_hook = args.first().copied().unwrap_or_else(w_none);
    cache.set_trace_too_long_hook(w_hook);
    Ok(w_none())
}

pub(crate) fn gc_types(types: &mut Vec<pyre_interpreter::importing::ModuleGcType>) {
    use pyre_interpreter::importing::{ModuleGcLayout, ModuleGcType};
    use pyre_object::lltype::PyreClassPyTypeOf;
    let push = |types: &mut Vec<ModuleGcType>, descriptor| {
        types.push(ModuleGcType {
            descriptor,
            layout: ModuleGcLayout::PyreClass {
                memory_pressure_offset: None,
            },
            destructor: None,
        });
    };
    push(
        types,
        <super::interp_jit::not_from_assembler::W_NotFromAssembler as PyreClassPyTypeOf>::DESCRIPTOR,
    );
    push(
        types,
        <wrapped_op::W_WrappedOp as PyreClassPyTypeOf>::DESCRIPTOR,
    );
    push(
        types,
        <guard_op::W_GuardOp as PyreClassPyTypeOf>::DESCRIPTOR,
    );
    push(
        types,
        <debug_merge_point::W_DebugMergePoint as PyreClassPyTypeOf>::DESCRIPTOR,
    );
    push(
        types,
        <jit_loop_info::W_JitLoopInfo as PyreClassPyTypeOf>::DESCRIPTOR,
    );
    push(
        types,
        <jit_info_snapshot::W_JitInfoSnapshot as PyreClassPyTypeOf>::DESCRIPTOR,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyre_interpreter::argument::Arguments;

    fn is_instance(obj: PyObjectRef, cls: PyObjectRef) -> bool {
        let Some(tp) = pyre_interpreter::typedef::r#type(obj) else {
            return false;
        };
        unsafe { pyre_object::w_type_issubtype(tp.as_ptr(), cls) }
    }

    #[test]
    fn resop_guardop_and_debug_merge_point_parity() {
        let _ctx = pyre_interpreter::PyExecutionContext::default();
        let resop_ty = wrapped_op::public_type();
        let guard_ty = guard_op::public_type();
        let dmp_ty = debug_merge_point::public_type();
        assert!(unsafe { !w_type_get_acceptable_as_base_class(resop_ty) });
        assert!(unsafe { !w_type_get_acceptable_as_base_class(guard_ty) });
        assert!(unsafe { !w_type_get_acceptable_as_base_class(dmp_ty) });

        // ResOperation defaults and keyword construction.
        let op = pyre_interpreter::call::call_function_impl_result(
            resop_ty,
            &[w_str_new_managed("int_add")],
        )
        .unwrap();
        let op_data = wrapped_op::W_WrappedOp::from_obj(op).unwrap();
        assert_eq!(unsafe { w_str_get_wtf8(op_data.w_name) }, "int_add");
        assert_eq!(op_data.offset, -1);
        assert_eq!(unsafe { w_str_get_wtf8(op_data.w_repr) }, "");

        let kw = Arguments::from_owned_vecs(
            vec![],
            Some(vec![
                w_str_new_managed("name"),
                w_str_new_managed("offset"),
                w_str_new_managed("repr"),
            ]),
            Some(vec![
                w_str_new_managed("int_sub"),
                w_int_new(4),
                w_str_new_managed("r"),
            ]),
            true,
            false,
        )
        .unwrap();
        let op2 = baseobjspace::call_args(resop_ty, &kw).unwrap();
        let op2_data = wrapped_op::W_WrappedOp::from_obj(op2).unwrap();
        assert_eq!(unsafe { w_str_get_wtf8(op2_data.w_name) }, "int_sub");
        assert_eq!(op2_data.offset, 4);
        assert_eq!(unsafe { w_str_get_wtf8(op2_data.w_repr) }, "r");

        // GuardOp is NOT a subclass of ResOperation and rejects negative hash.
        let gop = pyre_interpreter::call::call_function_impl_result(
            guard_ty,
            &[
                w_str_new_managed("guard_true"),
                w_int_new(20),
                w_str_new_managed("guard_true(i0)"),
                w_int_new(42),
            ],
        )
        .unwrap();
        assert!(!is_instance(gop, resop_ty));
        let gop_data = guard_op::W_GuardOp::from_obj(gop).unwrap();
        assert_eq!(gop_data.offset, 20);
        assert_eq!(gop_data.hash, 42);
        let neg_err = pyre_interpreter::call::call_function_impl_result(
            guard_ty,
            &[
                w_str_new_managed("guard_true"),
                w_int_new(0),
                w_str_new_managed(""),
                w_int_new(-1),
            ],
        )
        .unwrap_err();
        assert_eq!(neg_err.kind, PyErrorKind::ValueError);

        // DebugMergePoint IS a subclass of ResOperation.
        let code = pyre_interpreter::compile_exec("x = 1\n").unwrap();
        let w_code = pyre_interpreter::box_code_object(code).unwrap();
        let gk = w_tuple_new(vec![w_code, w_int_new(3), w_bool_from(false)]);
        let dmp = pyre_interpreter::call::call_function_impl_result(
            dmp_ty,
            &[
                w_str_new_managed("debug_merge_point"),
                w_str_new_managed("dmp_repr"),
                w_str_new_managed("pypyjit"),
                w_int_new(1),
                w_int_new(2),
                gk,
            ],
        )
        .unwrap();
        assert!(is_instance(dmp, resop_ty));
        let dmp_data = debug_merge_point::W_DebugMergePoint::from_obj(dmp).unwrap();
        assert_eq!(dmp_data.offset, -1);
        assert_eq!(dmp_data.call_depth, 1);
        assert_eq!(dmp_data.call_id, 2);
        assert_eq!(baseobjspace::getattr_str(dmp, "pycode").unwrap(), w_code);
        let bno = baseobjspace::getattr_str(dmp, "bytecode_no").unwrap();
        assert_eq!(unsafe { pyre_object::intobject::w_int_get_value(bno) }, 3);

        let dmp_other = pyre_interpreter::call::call_function_impl_result(
            dmp_ty,
            &[
                w_str_new_managed("debug_merge_point"),
                w_str_new_managed("dmp2"),
                w_str_new_managed("other"),
                w_int_new(5),
                w_int_new(4),
                w_str_new_managed("abc"),
            ],
        )
        .unwrap();
        assert_eq!(
            baseobjspace::getattr_str(dmp_other, "pycode")
                .unwrap_err()
                .kind,
            PyErrorKind::AttributeError
        );
        assert_eq!(
            baseobjspace::getattr_str(dmp_other, "bytecode_no")
                .unwrap_err()
                .kind,
            PyErrorKind::AttributeError
        );

        // Base-class descriptors on ResOperation accept DebugMergePoint.
        let base_repr = baseobjspace::getattr_str(resop_ty, "__repr__").unwrap();
        let got_repr =
            pyre_interpreter::call::call_function_impl_result(base_repr, &[dmp]).unwrap();
        assert_eq!(unsafe { w_str_get_wtf8(got_repr) }, "dmp_repr");
        let base_name = baseobjspace::getattr_str(resop_ty, "name").unwrap();
        let base_name_get = baseobjspace::getattr_str(base_name, "__get__").unwrap();
        let got_name =
            pyre_interpreter::call::call_function_impl_result(base_name_get, &[dmp]).unwrap();
        assert_eq!(unsafe { w_str_get_wtf8(got_name) }, "debug_merge_point");
        let base_offset = baseobjspace::getattr_str(resop_ty, "offset").unwrap();
        let base_offset_get = baseobjspace::getattr_str(base_offset, "__get__").unwrap();
        let got_offset =
            pyre_interpreter::call::call_function_impl_result(base_offset_get, &[dmp]).unwrap();
        assert_eq!(
            unsafe { pyre_object::intobject::w_int_get_value(got_offset) },
            -1
        );

        // Lone surrogates survive in string constructor arguments.
        let mut sur = rustpython_wtf8::Wtf8Buf::new();
        sur.push(unsafe { rustpython_wtf8::CodePoint::from_u32_unchecked(0xd800) });
        let w_sur = pyre_object::unicodeobject::w_str_from_wtf8_managed(sur.clone());
        let sur_op = pyre_interpreter::call::call_function_impl_result(resop_ty, &[w_sur]).unwrap();
        let sur_name = wrapped_op::W_WrappedOp::from_obj(sur_op).unwrap().w_name;
        assert_eq!(unsafe { w_str_get_wtf8(sur_name) }, &*sur);

        // str subclasses are unwrapped to plain str.
        let str_ty = pyre_interpreter::typedef::gettypeobject(&pyre_object::STR_TYPE);
        let type_ty = pyre_interpreter::typedef::gettypeobject(&pyre_object::pyobject::TYPE_TYPE);
        let sub_ns = w_dict_new();
        let sub_str_ty = pyre_interpreter::call::call_function_impl_result(
            type_ty,
            &[w_str_new_managed("S"), w_tuple_new(vec![str_ty]), sub_ns],
        )
        .unwrap();
        let w_sub = pyre_object::unicodeobject::w_str_subclass_from_wtf8(
            rustpython_wtf8::Wtf8Buf::from_string("abc".to_string()),
            sub_str_ty,
        );
        let sub_op = pyre_interpreter::call::call_function_impl_result(resop_ty, &[w_sub]).unwrap();
        let sub_name = wrapped_op::W_WrappedOp::from_obj(sub_op).unwrap().w_name;
        assert_eq!(
            pyre_interpreter::typedef::r#type(sub_name)
                .unwrap()
                .as_ptr(),
            str_ty
        );
        assert_eq!(unsafe { w_str_get_wtf8(sub_name) }, "abc");

        // ResOperation.__new__ ignores w_tp (returns ResOperation).
        let int_ty = pyre_interpreter::typedef::gettypeobject(&pyre_object::pyobject::INT_TYPE);
        let op_new = baseobjspace::getattr_str(resop_ty, "__new__").unwrap();
        let ignored = pyre_interpreter::call::call_function_impl_result(
            op_new,
            &[int_ty, w_str_new_managed("x")],
        )
        .unwrap();
        assert_eq!(
            pyre_interpreter::typedef::r#type(ignored).unwrap().as_ptr(),
            resop_ty
        );
    }

    #[test]
    fn jit_loop_info_and_stats_parity() {
        let _ctx = pyre_interpreter::PyExecutionContext::default();
        let info_ty = jit_loop_info::public_type();
        let op = pyre_interpreter::call::call_function_impl_result(
            wrapped_op::public_type(),
            &[w_str_new_managed("int_add")],
        )
        .unwrap();
        let ops = w_list_new(vec![op]);
        let gk = w_tuple_new(vec![w_none(), w_int_new(0), w_bool_from(false)]);
        let loop_info = pyre_interpreter::call::call_function_impl_result(
            info_ty,
            &[
                gk,
                ops,
                w_int_new(0),
                w_int_new(100),
                w_int_new(200),
                w_int_new(5),
                w_str_new_managed("loop"),
                w_str_new_managed("pypyjit"),
            ],
        )
        .unwrap();
        assert_eq!(
            baseobjspace::getattr_str(loop_info, "bridge_no")
                .unwrap_err()
                .kind,
            PyErrorKind::TypeError
        );
        let loop_repr = pyre_interpreter::builtins::builtin_repr(&[loop_info]).unwrap();
        assert_eq!(
            unsafe { w_str_get_wtf8(loop_repr) },
            "<JitLoopInfo pypyjit, 1 operations, starting at <(None, 0, False)>>"
        );
        let ty_attr = baseobjspace::getattr_str(loop_info, "type").unwrap();
        assert_eq!(unsafe { w_str_get_wtf8(ty_attr) }, "loop");

        let bridge_info = pyre_interpreter::call::call_function_impl_result(
            info_ty,
            &[
                w_none(),
                ops,
                w_int_new(0),
                w_int_new(100),
                w_int_new(200),
                w_int_new(5),
                w_str_new_managed("bridge"),
                w_str_new_managed("pypyjit"),
            ],
        )
        .unwrap();
        let bno = baseobjspace::getattr_str(bridge_info, "bridge_no").unwrap();
        assert_eq!(unsafe { pyre_object::intobject::w_int_get_value(bno) }, -1);
        let bridge_repr = pyre_interpreter::builtins::builtin_repr(&[bridge_info]).unwrap();
        assert_eq!(
            unsafe { w_str_get_wtf8(bridge_repr) },
            "<JitLoopInfo pypyjit, 1 operations, starting at <bridge no -1>>"
        );

        let none_ops_info = pyre_interpreter::call::call_function_impl_result(
            info_ty,
            &[
                w_none(),
                w_none(),
                w_int_new(0),
                w_int_new(0),
                w_int_new(0),
                w_int_new(0),
                w_str_new_managed("bridge"),
                w_str_new_managed("pypyjit"),
            ],
        )
        .unwrap();
        assert_eq!(
            pyre_interpreter::builtins::builtin_repr(&[none_ops_info])
                .unwrap_err()
                .kind,
            PyErrorKind::TypeError
        );

        // get_stats_snapshot
        let snap = get_stats_snapshot(&[]).unwrap();
        let snap_data = jit_info_snapshot::W_JitInfoSnapshot::from_obj(snap).unwrap();
        assert!(unsafe { is_dict(snap_data.w_loop_run_times) });
        assert_eq!(
            unsafe { w_dict_len(snap_data.w_counters) },
            majit_metainterp::counters::COUNTER_NAMES.len()
        );
        for &name in &majit_metainterp::counters::COUNTER_NAMES {
            assert!(unsafe { w_dict_getitem_str(snap_data.w_counters, name) }.is_some());
        }
        assert_eq!(unsafe { w_dict_len(snap_data.w_counter_times) }, 2);
        let tr = unsafe { w_dict_getitem_str(snap_data.w_counter_times, "TRACING") }.unwrap();
        let bk = unsafe { w_dict_getitem_str(snap_data.w_counter_times, "BACKEND") }.unwrap();
        assert!(unsafe { is_float(tr) && is_float(bk) });

        // get_stats_asmmemmgr
        let mem = get_stats_asmmemmgr(&[]).unwrap();
        assert_eq!(unsafe { w_tuple_len(mem) }, 2);
        let m0 = unsafe { w_tuple_getitem(mem, 0) }.unwrap();
        let m1 = unsafe { w_tuple_getitem(mem, 1) }.unwrap();
        assert!(unsafe { is_int(m0) && is_int(m1) });
    }

    #[test]
    fn hook_setters_and_module_surface_parity() {
        use crate::module::pypyjit::hooks;
        let _ctx = pyre_interpreter::PyExecutionContext::default();
        let ns = w_dict_new();
        crate::module::pypyjit::init(ns).unwrap();
        let expected = [
            "PARAMETER_DOCS",
            "DebugMergePoint",
            "GuardOp",
            "JitLoopInfo",
            "ResOperation",
            "defaults",
            "dont_trace_here",
            "get_jitcell_at_key",
            "get_stats_asmmemmgr",
            "get_stats_snapshot",
            "mark_as_being_traced",
            "not_from_assembler",
            "releaseall",
            "residual_call",
            "set_abort_hook",
            "set_compile_hook",
            "set_param",
            "set_trace_too_long_hook",
            "trace_next_iteration",
            "trace_next_iteration_hash",
        ];
        for name in expected {
            assert!(
                unsafe { w_dict_getitem_str(ns, name) }.is_some(),
                "missing pypyjit.{name}"
            );
        }

        let set_compile = unsafe { w_dict_getitem_str(ns, "set_compile_hook") }.unwrap();
        let set_abort = unsafe { w_dict_getitem_str(ns, "set_abort_hook") }.unwrap();
        let set_tl = unsafe { w_dict_getitem_str(ns, "set_trace_too_long_hook") }.unwrap();

        let hook_fn =
            pyre_interpreter::gateway::make_module_builtin_function("noop", |_| Ok(w_none()));
        // Default operations=True.
        pyre_interpreter::call::call_function_impl_result(set_compile, &[hook_fn]).unwrap();
        assert!(hooks::are_hooks_enabled());
        assert!(hooks::wants_compile_ops());
        // Keyword operations=False.
        let kw = Arguments::from_owned_vecs(
            vec![hook_fn],
            Some(vec![w_str_new_managed("operations")]),
            Some(vec![w_bool_from(false)]),
            true,
            false,
        )
        .unwrap();
        baseobjspace::call_args(set_compile, &kw).unwrap();
        assert!(!hooks::wants_compile_ops());

        // Clear all hooks.
        pyre_interpreter::call::call_function_impl_result(set_compile, &[w_none()]).unwrap();
        pyre_interpreter::call::call_function_impl_result(set_abort, &[hook_fn]).unwrap();
        assert!(hooks::are_hooks_enabled());
        pyre_interpreter::call::call_function_impl_result(set_abort, &[w_none()]).unwrap();
        pyre_interpreter::call::call_function_impl_result(set_tl, &[hook_fn]).unwrap();
        assert!(hooks::are_hooks_enabled());
        pyre_interpreter::call::call_function_impl_result(set_tl, &[w_none()]).unwrap();
        assert!(!hooks::are_hooks_enabled());
    }

    #[test]
    fn pypyjit_cache_is_isolated_per_space_and_preserves_empty_greenkey() {
        let _ctx = pyre_interpreter::PyExecutionContext::default();
        let space_a = baseobjspace::ObjSpace::new();
        let space_b = baseobjspace::ObjSpace::new();
        let cache_a = cache_for_space(&space_a);
        let cache_b = cache_for_space(&space_b);
        assert!(!std::sync::Arc::ptr_eq(&cache_a, &cache_b));

        let hook_fn =
            pyre_interpreter::gateway::make_module_builtin_function("noop", |_| Ok(w_none()));
        cache_a.set_compile_hook(hook_fn, true);
        assert!(cache_a.are_hooks_enabled());
        assert!(!cache_b.are_hooks_enabled());
        assert!(!current_cache().are_hooks_enabled());

        // Empty green key on non-pypyjit driver returns the repr string, not None.
        let roots = pyre_object::gc_roots::push_roots();
        let empty = majit_ir::GreenKey::default();
        let w_gk = wrap_greenkey_pinned(&roots, "unpackiterable", Some(&empty), "loc_str", None);
        assert!(unsafe { !is_none(w_gk) });
        assert_eq!(unsafe { w_str_get_wtf8(w_gk) }, "loc_str");
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__module__pypyjit__interp_resop.rs"
    ));
}
