//! `pypy/module/pypyjit/hooks.py` (`PyPyJitIface`).
//!
//! Reads the per-`ObjSpace` [`Cache`] and calls `wrap_greenkey_pinned` /
//! `wrap_oplist_pinned` in `interp_resop.rs`, matching PyPy's module layout.

use pyre_object::*;

use super::interp_resop::{
    Cache, current_cache, jit_loop_info, pin_greenkey_code_ref, wrap_greenkey_pinned,
    wrap_oplist_pinned,
};

struct InRecursionGuard<'a>(&'a Cache);

impl<'a> InRecursionGuard<'a> {
    fn enter(cache: &'a Cache) -> Self {
        cache.set_in_recursion(true);
        Self(cache)
    }
}

impl Drop for InRecursionGuard<'_> {
    fn drop(&mut self) {
        self.0.set_in_recursion(false);
    }
}

/// `PyPyJitIface.are_hooks_enabled`.
pub fn are_hooks_enabled() -> bool {
    current_cache().are_hooks_enabled()
}

/// Whether `set_compile_hook` requested `operations=True`.
pub fn wants_compile_ops() -> bool {
    current_cache().wants_compile_ops()
}

pub fn can_fire_compile_hook() -> bool {
    let cache = current_cache();
    cache.compile_hook_addr() != 0 && !cache.in_recursion()
}

pub fn can_fire_abort_hook() -> bool {
    let cache = current_cache();
    cache.abort_hook_addr() != 0 && !cache.in_recursion()
}

pub fn can_fire_trace_too_long_hook() -> bool {
    let cache = current_cache();
    cache.trace_too_long_hook_addr() != 0 && !cache.in_recursion()
}

/// `PyPyJitIface.after_compile` / `after_compile_bridge` / `_compile_hook`.
pub fn on_after_compile(info: majit_metainterp::JitHookDebugInfo, is_bridge: bool) {
    let cache = current_cache();
    if cache.in_recursion() {
        return;
    }
    let hook_addr = cache.compile_hook_addr();
    if hook_addr == 0 {
        return;
    }

    let roots = pyre_object::gc_roots::push_roots();
    let hook_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(hook_addr as PyObjectRef);

    // Pin every raw GcRef inside greenkeys BEFORE any allocating call runs.
    let main_code_slot = if is_bridge {
        None
    } else {
        pin_greenkey_code_ref(&roots, &info.jitdriver_name, info.greenkey.as_ref())
    };
    let dmp_code_slots: Vec<Option<usize>> = match info.ops.as_deref() {
        Some(ops) => ops
            .iter()
            .map(|op| match &op.kind {
                majit_metainterp::JitHookOpKind::DebugMergePoint {
                    jd_name, greenkey, ..
                } => pin_greenkey_code_ref(&roots, jd_name, greenkey.as_ref()),
                _ => None,
            })
            .collect(),
        None => Vec::new(),
    };

    let _ = jit_loop_info::public_type();

    let w_ops = match info.ops.as_deref() {
        Some(ops) => wrap_oplist_pinned(&roots, ops, &dmp_code_slots),
        None => w_none(),
    };
    let ops_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_ops);

    let w_green_key = if is_bridge {
        w_none()
    } else {
        wrap_greenkey_pinned(
            &roots,
            &info.jitdriver_name,
            info.greenkey.as_ref(),
            &info.greenkey_repr,
            main_code_slot,
        )
    };
    let gk_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_green_key);

    let w_type = w_str_new_managed(info.loop_type);
    let type_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_type);

    let w_jd_name = w_str_new_managed(&info.jitdriver_name);
    let jd_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_jd_name);

    let w_info = jit_loop_info::W_JitLoopInfo::allocate(jit_loop_info::W_JitLoopInfo {
        ob: PyObject {
            ob_type: std::ptr::null(),
            w_class: std::ptr::null_mut(),
        },
        w_green_key: pyre_object::gc_roots::shadow_stack_get(gk_slot),
        w_ops: pyre_object::gc_roots::shadow_stack_get(ops_slot),
        w_type: pyre_object::gc_roots::shadow_stack_get(type_slot),
        w_jd_name: pyre_object::gc_roots::shadow_stack_get(jd_slot),
        loop_no: info.loop_no,
        bridge_no: info.bridge_no,
        asmaddr: info.asmaddr,
        asmlen: info.asmlen,
    });
    let info_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_info);

    let _guard = InRecursionGuard::enter(&cache);
    if let Err(mut err) = pyre_interpreter::call::call_function_impl_result(
        pyre_object::gc_roots::shadow_stack_get(hook_slot),
        &[pyre_object::gc_roots::shadow_stack_get(info_slot)],
    ) {
        // Reread `cache.w_compile_hook` after the call (`hooks.py` `_compile_hook`).
        err.write_unraisable(
            w_none(),
            rustpython_wtf8::Wtf8::new("jit hook "),
            cache.compile_hook_or_none(),
        );
    }
    drop(_guard);
    drop(roots);
}

/// `PyPyJitIface.on_abort`.
pub fn on_abort(
    reason: i32,
    jd_name: &str,
    greenkey: Option<&majit_ir::GreenKey>,
    greenkey_repr: &str,
    ops: Vec<majit_metainterp::JitHookOp>,
) {
    let cache = current_cache();
    if cache.in_recursion() {
        return;
    }
    let hook_addr = cache.abort_hook_addr();
    if hook_addr == 0 {
        return;
    }

    let _guard = InRecursionGuard::enter(&cache);
    let roots = pyre_object::gc_roots::push_roots();
    let hook_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(hook_addr as PyObjectRef);

    let main_code_slot = pin_greenkey_code_ref(&roots, jd_name, greenkey);
    let dmp_code_slots: Vec<Option<usize>> = ops
        .iter()
        .map(|op| match &op.kind {
            majit_metainterp::JitHookOpKind::DebugMergePoint {
                jd_name, greenkey, ..
            } => pin_greenkey_code_ref(&roots, jd_name, greenkey.as_ref()),
            _ => None,
        })
        .collect();

    let w_oplist = wrap_oplist_pinned(&roots, &ops, &dmp_code_slots);
    let oplist_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_oplist);

    let w_jd_name = w_str_new_managed(jd_name);
    let jd_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_jd_name);

    let w_greenkey = wrap_greenkey_pinned(&roots, jd_name, greenkey, greenkey_repr, main_code_slot);
    let gk_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_greenkey);

    let reason_str = if reason >= 0 {
        majit_metainterp::counters::COUNTER_NAMES
            .get(reason as usize)
            .copied()
            .unwrap_or("")
    } else {
        ""
    };
    let w_reason = w_str_new_managed(reason_str);
    let reason_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_reason);

    if let Err(mut err) = pyre_interpreter::call::call_function_impl_result(
        pyre_object::gc_roots::shadow_stack_get(hook_slot),
        &[
            pyre_object::gc_roots::shadow_stack_get(jd_slot),
            pyre_object::gc_roots::shadow_stack_get(gk_slot),
            pyre_object::gc_roots::shadow_stack_get(reason_slot),
            pyre_object::gc_roots::shadow_stack_get(oplist_slot),
        ],
    ) {
        // Reread `cache.w_abort_hook` after the call (`hooks.py` `on_abort`).
        err.write_unraisable(
            w_none(),
            rustpython_wtf8::Wtf8::new("jit hook "),
            cache.abort_hook_or_none(),
        );
    }
    drop(roots);
    drop(_guard);
}

/// `PyPyJitIface.on_trace_too_long`.
pub fn on_trace_too_long(
    jd_name: &str,
    greenkey: Option<&majit_ir::GreenKey>,
    greenkey_repr: &str,
) {
    let cache = current_cache();
    if cache.in_recursion() {
        return;
    }
    let hook_addr = cache.trace_too_long_hook_addr();
    if hook_addr == 0 {
        return;
    }

    let _guard = InRecursionGuard::enter(&cache);
    let roots = pyre_object::gc_roots::push_roots();
    let hook_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(hook_addr as PyObjectRef);

    let main_code_slot = pin_greenkey_code_ref(&roots, jd_name, greenkey);

    let w_jd_name = w_str_new_managed(jd_name);
    let jd_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_jd_name);

    let w_greenkey = wrap_greenkey_pinned(&roots, jd_name, greenkey, greenkey_repr, main_code_slot);
    let gk_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_greenkey);

    if let Err(mut err) = pyre_interpreter::call::call_function_impl_result(
        pyre_object::gc_roots::shadow_stack_get(hook_slot),
        &[
            pyre_object::gc_roots::shadow_stack_get(jd_slot),
            pyre_object::gc_roots::shadow_stack_get(gk_slot),
        ],
    ) {
        // Reread `cache.w_trace_too_long_hook` after the call (`hooks.py` `on_trace_too_long`).
        err.write_unraisable(
            w_none(),
            rustpython_wtf8::Wtf8::new("jit hook"),
            cache.trace_too_long_hook_or_none(),
        );
    }
    drop(roots);
    drop(_guard);
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__module__pypyjit__hooks.rs"
    ));
}
