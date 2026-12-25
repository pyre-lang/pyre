//! `pypy/module/pypyjit/hooks.py` (`PyPyJitIface`) plus the process-global
//! `Cache`, `wrap_greenkey`, and `wrap_oplist` helpers from
//! `pypy/module/pypyjit/interp_resop.py`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use pyre_object::*;

use super::interp_resop::{debug_merge_point, guard_op, jit_loop_info, wrapped_op};

// Process-global hook storage (`interp_resop.py` `Cache`). Held as raw object
// addresses and forwarded by `walk_pypyjit_hook_roots`, following the
// `sys/vm.rs::MONITORING_TOOL_NAMES` pattern.
static W_COMPILE_HOOK: AtomicUsize = AtomicUsize::new(0);
static W_ABORT_HOOK: AtomicUsize = AtomicUsize::new(0);
static W_TRACE_TOO_LONG_HOOK: AtomicUsize = AtomicUsize::new(0);
static COMPILE_HOOK_WITH_OPS: AtomicBool = AtomicBool::new(false);
static IN_RECURSION: AtomicBool = AtomicBool::new(false);

struct InRecursionGuard;

impl InRecursionGuard {
    fn enter() -> Self {
        IN_RECURSION.store(true, Ordering::Release);
        Self
    }
}

impl Drop for InRecursionGuard {
    fn drop(&mut self) {
        IN_RECURSION.store(false, Ordering::Release);
    }
}

/// Forward installed `pypyjit` hook callables for the process-global root walk.
pub fn walk_pypyjit_hook_roots(visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    for slot in [&W_COMPILE_HOOK, &W_ABORT_HOOK, &W_TRACE_TOO_LONG_HOOK] {
        let addr = slot.load(Ordering::Relaxed);
        if addr == 0 {
            continue;
        }
        let mut root = majit_ir::GcRef(addr);
        visitor(&mut root);
        slot.store(root.0, Ordering::Relaxed);
    }
}

fn store_hook_slot(slot: &AtomicUsize, w_hook: PyObjectRef) {
    let addr = if w_hook.is_null() || unsafe { is_none(w_hook) } {
        0
    } else {
        w_hook as usize
    };
    slot.store(addr, Ordering::Release);
}

/// `interp_resop.py` `set_compile_hook` state write.
pub(crate) fn set_compile_hook_state(w_hook: PyObjectRef, with_ops: bool) {
    store_hook_slot(&W_COMPILE_HOOK, w_hook);
    COMPILE_HOOK_WITH_OPS.store(with_ops, Ordering::Release);
    IN_RECURSION.store(false, Ordering::Release);
}

/// `interp_resop.py` `set_abort_hook` state write.
pub(crate) fn set_abort_hook_state(w_hook: PyObjectRef) {
    store_hook_slot(&W_ABORT_HOOK, w_hook);
    IN_RECURSION.store(false, Ordering::Release);
}

/// `interp_resop.py` `set_trace_too_long_hook` state write.
pub(crate) fn set_trace_too_long_hook_state(w_hook: PyObjectRef) {
    store_hook_slot(&W_TRACE_TOO_LONG_HOOK, w_hook);
    IN_RECURSION.store(false, Ordering::Release);
}

/// `PyPyJitIface.are_hooks_enabled`.
pub fn are_hooks_enabled() -> bool {
    W_COMPILE_HOOK.load(Ordering::Acquire) != 0
        || W_ABORT_HOOK.load(Ordering::Acquire) != 0
        || W_TRACE_TOO_LONG_HOOK.load(Ordering::Acquire) != 0
}

/// Whether `set_compile_hook` requested `operations=True`.
pub fn wants_compile_ops() -> bool {
    COMPILE_HOOK_WITH_OPS.load(Ordering::Acquire)
}

pub fn can_fire_compile_hook() -> bool {
    W_COMPILE_HOOK.load(Ordering::Acquire) != 0 && !IN_RECURSION.load(Ordering::Acquire)
}

pub fn can_fire_abort_hook() -> bool {
    W_ABORT_HOOK.load(Ordering::Acquire) != 0 && !IN_RECURSION.load(Ordering::Acquire)
}

pub fn can_fire_trace_too_long_hook() -> bool {
    W_TRACE_TOO_LONG_HOOK.load(Ordering::Acquire) != 0 && !IN_RECURSION.load(Ordering::Acquire)
}

fn pin_greenkey_code_ref(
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

/// `interp_resop.py` `wrap_greenkey`, reading any `pypyjit` `PyCode` ref from
/// its pre-pinned shadow-stack slot so allocations cannot invalidate it.
fn wrap_greenkey_pinned(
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

/// `interp_resop.py` `wrap_oplist`, using pre-pinned `DebugMergePoint` code
/// slots pushed before any allocation occurred.
fn wrap_oplist_pinned(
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

/// `PyPyJitIface.after_compile` / `after_compile_bridge` / `_compile_hook`.
pub fn on_after_compile(info: majit_metainterp::JitHookDebugInfo, is_bridge: bool) {
    if IN_RECURSION.load(Ordering::Acquire) {
        return;
    }
    let hook_addr = W_COMPILE_HOOK.load(Ordering::Acquire);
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

    let _guard = InRecursionGuard::enter();
    if let Err(mut err) = pyre_interpreter::call::call_function_impl_result(
        pyre_object::gc_roots::shadow_stack_get(hook_slot),
        &[pyre_object::gc_roots::shadow_stack_get(info_slot)],
    ) {
        err.write_unraisable(
            w_none(),
            rustpython_wtf8::Wtf8::new("jit hook "),
            pyre_object::gc_roots::shadow_stack_get(hook_slot),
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
    if IN_RECURSION.load(Ordering::Acquire) {
        return;
    }
    let hook_addr = W_ABORT_HOOK.load(Ordering::Acquire);
    if hook_addr == 0 {
        return;
    }

    let _guard = InRecursionGuard::enter();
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
        err.write_unraisable(
            w_none(),
            rustpython_wtf8::Wtf8::new("jit hook "),
            pyre_object::gc_roots::shadow_stack_get(hook_slot),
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
    if IN_RECURSION.load(Ordering::Acquire) {
        return;
    }
    let hook_addr = W_TRACE_TOO_LONG_HOOK.load(Ordering::Acquire);
    if hook_addr == 0 {
        return;
    }

    let _guard = InRecursionGuard::enter();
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
        err.write_unraisable(
            w_none(),
            rustpython_wtf8::Wtf8::new("jit hook"),
            pyre_object::gc_roots::shadow_stack_get(hook_slot),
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
