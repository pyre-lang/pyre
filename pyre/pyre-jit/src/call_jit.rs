//! JIT-specific call infrastructure — force/bridge callbacks, callee
//! frame creation helpers, frame pool.
//!
//! Separated from pyre-interpreter/src/call.rs so pyre-interpreter stays JIT-free.

use pyre_interpreter::{locals_w, locals_w_mut};
use std::borrow::Cow;
use std::cell::UnsafeCell;
use std::sync::{Arc, Once};

use pyre_interpreter::bytecode::{Instruction, OpArgState};
use pyre_interpreter::{
    PyResult, function_get_closure, function_get_defaults, function_get_globals_obj,
    function_get_name, is_function, register_jit_exc_clearer, register_jit_exc_raiser,
    register_jit_function_caller,
};
use pyre_object::intobject::w_int_get_value;
use pyre_object::intobject::w_int_new;
use pyre_object::pyobject::is_int;
use pyre_object::{PY_NULL, PyObjectRef};

use majit_ir::GcRef;
use majit_ir::operand::Operand;
use pyre_interpreter::pyframe::{FrameBox, PyFrame};
use pyre_jit_trace::trace::trace_bytecode;

// Force cache removed: CallAssemblerI + bridge handles recursion
// natively without memoization.

thread_local! {
    /// Callee PyFrame address whose CALL_ASSEMBLER bridge walk committed
    /// and adopted its end-of-walk state (raise_continue_running_normally
    /// analogue). The CA slow path calls the bridge hook and then the
    /// blackhole hook back-to-back; the blackhole consumes this to
    /// complete the callee from the adopted state instead of re-running
    /// the guard-state resume over already-applied effects.
    static CA_WALK_ADOPTED_FRAME: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    static CA_WALK_RESUME_FRAME: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    static SELF_RECURSIVE_DISPATCH_CACHE: UnsafeCell<Option<(u64, bool)>> =
        const { UnsafeCell::new(None) };
}

/// Drop the `CA_WALK_*` handshake.  It belongs to one CALL_ASSEMBLER guard
/// failure: the bridge hook stamps it and the blackhole hook that runs right
/// after reads it.  When the bridge hook completes the callee itself, the
/// blackhole hook does not run, and a stamp left behind would be read by the
/// next guard failure of the same frame as if its own walk had adopted state.
fn reset_ca_walk_handshake() {
    CA_WALK_ADOPTED_FRAME.with(|c| c.set(0));
    CA_WALK_RESUME_FRAME.with(|c| c.set(0));
}

struct FrameRoot {
    depth: usize,
}

impl FrameRoot {
    fn new(frame: &mut PyFrame) -> Self {
        Self {
            depth: majit_gc::shadow_stack::push(majit_ir::GcRef(frame as *mut PyFrame as usize)),
        }
    }

    fn frame(&mut self) -> &mut PyFrame {
        let frame = majit_gc::shadow_stack::get(self.depth).0 as *mut PyFrame;
        unsafe { &mut *frame }
    }
}

impl Drop for FrameRoot {
    fn drop(&mut self) {
        majit_gc::shadow_stack::try_pop_to(self.depth);
    }
}

/// Host-side `PyreJitState.frame` after bridge resume decode.
///
/// `setup_bridge_sym` publishes the consume identity (`resume.py`
/// `consume_vable_info` `next_ref()`, `virtualizable_boxes[-1]`) onto
/// `TraceCtx`. Publish that rooted word so later host readers
/// (`set_valuestackdepth` via `live_frame`) see the live frame.
/// `FrameRoot` is the CA failarg 0 root, used only when the ctx has
/// no identity yet.
fn refresh_host_vable_frame(
    jit_state: &mut pyre_jit_trace::state::PyreJitState,
    bridge_frame_root: &mut FrameRoot,
) {
    let (driver, _) = crate::eval::driver_pair();
    jit_state.set_frame(
        driver
            .tracing_session()
            .meta_mut()
            .trace_ctx()
            .and_then(|c| c.standard_virtualizable_ptr())
            .unwrap_or_else(|| bridge_frame_root.frame() as *const PyFrame as usize),
    );
}

// warmspot.py `jd.result_type = getkind(portal.getreturnvar().concretetype)[0]`.
// The bytecode portal is Ref; `hash_driver` / `_do_extend_jitdriver` are Int.
// CALL_ASSEMBLER blackhole results follow that driver's `handle_jitexception`.

#[inline]
pub(crate) fn recursive_force_cache_safe(callable: PyObjectRef) -> bool {
    unsafe {
        if pyre_interpreter::is_builtin_code(
            pyre_interpreter::function_get_code(callable) as pyre_object::PyObjectRef
        ) {
            return false;
        }
        if !function_get_closure(callable).is_null() {
            return false;
        }
        let code =
            &*(pyre_interpreter::get_pycode(callable) as *const pyre_interpreter::CodeObject);
        let func_name = function_get_name(callable);
        let mut arg_state = OpArgState::default();
        let mut saw_self_reference = false;

        for code_unit in code.instructions.iter().copied() {
            let (instruction, op_arg) = arg_state.get(code_unit);
            match instruction {
                Instruction::LoadName { namei } => {
                    let idx = namei.get(op_arg).as_u32() as usize;
                    if code.names.as_slice()[idx].as_str() != func_name {
                        return false;
                    }
                    saw_self_reference = true;
                }
                Instruction::LoadGlobal { namei } => {
                    let raw = namei.get(op_arg).as_u32() as usize;
                    let name_idx = raw >> 1;
                    if code.names.as_slice()[name_idx].as_str() != func_name {
                        return false;
                    }
                    saw_self_reference = true;
                }
                Instruction::StoreName { .. }
                | Instruction::StoreGlobal { .. }
                | Instruction::LoadDeref { .. }
                | Instruction::StoreDeref { .. }
                | Instruction::DeleteDeref { .. }
                | Instruction::ImportName { .. }
                | Instruction::ImportFrom { .. }
                | Instruction::DeleteName { .. }
                | Instruction::DeleteGlobal { .. }
                | Instruction::MakeCell { .. }
                | Instruction::CopyFreeVars { .. } => return false,
                _ => {}
            }
        }

        if !saw_self_reference {
            return false;
        }
    }

    true
}

fn self_recursive_dispatch(green_key: u64) -> bool {
    SELF_RECURSIVE_DISPATCH_CACHE.with(|cell| unsafe {
        let slot = &mut *cell.get();
        if let Some((cached_key, hit)) = *slot
            && cached_key == green_key
            && hit
        {
            return true;
        }

        let (driver, _) = crate::eval::driver_pair();
        let hit = driver.get_loop_token(green_key).is_some();
        if hit {
            *slot = Some((green_key, true));
        }
        hit
    })
}

// Force cache implementation removed — CallAssemblerI + bridge
// handles recursive dispatch natively.

// ── JitFrame layout descriptors published to the backends ─────────

#[cfg(any(feature = "cranelift", feature = "dynasm", test))]
fn jitframe_layout_descrs() -> majit_gc::rewrite::JitFrameDescrs {
    use majit_backend::jitframe::*;
    majit_gc::rewrite::JitFrameDescrs {
        jitframe_tid: crate::jit::descr::JITFRAME_GC_TYPE_ID,
        jitframe_fixed_size: JITFRAME_FIXED_SIZE,
        jf_frame_info_ofs: JF_FRAME_INFO_OFS,
        jf_descr_ofs: JF_DESCR_OFS,
        jf_force_descr_ofs: JF_FORCE_DESCR_OFS,
        jf_savedata_ofs: JF_SAVEDATA_OFS,
        jf_guard_exc_ofs: JF_GUARD_EXC_OFS,
        jf_forward_ofs: JF_FORWARD_OFS,
        jf_frame_ofs: JF_FRAME_OFS,
        // RPython llmodel.py unpack_arraydescr + rewrite.py:680-684 consume  allow-line-citation
        // unpack_arraydescr()/lendescr offsets as jitframe-base-relative
        // addresses, not offsets relative to jf_frame itself.
        jf_frame_baseitemofs: FIRST_ITEM_OFFSET,
        jf_frame_lengthofs: JF_FRAME_OFS + LENGTHOFS,
        sign_size: SIGN_SIZE,
        jf_frame_itemsize: SIGN_SIZE,
    }
}

#[cfg(test)]
mod tests {
    use super::jitframe_layout_descrs;
    use majit_backend::jitframe::{FIRST_ITEM_OFFSET, JF_FRAME_OFS};
    use pyre_interpreter::pyframe::PyFrame;

    #[test]
    fn cancelled_novable_portal_is_done_only_for_empty_non_panic_walks() {
        // `pyjitpl.py run_blackhole_interp_to_cancel_tracing` /
        // `compile.py ResumeGuardDescr.handle_fail`: an empty stack is
        // finishframe. A refused residual with no committed call may
        // replay the guard; a committed `next` must not
        // (`note_residual_committed` / `ITER_NEXT`).
        assert!(super::cancelled_novable_portal_is_done(true, false, false));
        assert!(super::cancelled_novable_portal_is_done(true, false, true));
        assert!(!super::cancelled_novable_portal_is_done(true, true, false));
        assert!(super::cancelled_novable_portal_is_done(true, true, true));
        assert!(!super::cancelled_novable_portal_is_done(
            false, false, false
        ));
        assert!(!super::cancelled_novable_portal_is_done(false, true, true));
    }

    #[test]
    fn novable_finish_concrete_keeps_int_and_ref() {
        // `warmspot.py handle_jitexception` `DoneWithThisFrameInt` /
        // `DoneWithThisFrameRef`. A Ref-only reader would map the
        // list_extend count onto `Finished(Null)`.
        assert!(matches!(
            super::novable_finish_concrete(Some(majit_ir::Value::Int(3))),
            pyre_jit_trace::state::ConcreteValue::Int(3)
        ));
        assert!(matches!(
            super::novable_finish_concrete(Some(majit_ir::Value::Ref(majit_ir::GcRef(0x20)))),
            pyre_jit_trace::state::ConcreteValue::Ref(ptr) if ptr == 0x20 as pyre_object::PyObjectRef
        ));
        assert!(matches!(
            super::novable_finish_concrete(Some(majit_ir::Value::Ref(majit_ir::GcRef(0)))),
            pyre_jit_trace::state::ConcreteValue::Null
        ));
        assert!(matches!(
            super::novable_finish_concrete(None),
            pyre_jit_trace::state::ConcreteValue::Null
        ));
    }

    #[test]
    fn handle_blackhole_result_int_portal_returns_unboxed_int() {
        // `warmspot.py handle_jitexception` `result_kind == 'int'` returns
        // `e.result` unboxed. A bytecode-portal reader would `w_int_new`.
        fn int_hook(
            exc: &majit_metainterp::jitexc::JitException,
        ) -> Result<
            (majit_metainterp::blackhole::BhReturnType, i64),
            majit_metainterp::blackhole::PortalRunnerFailure,
        > {
            match exc {
                majit_metainterp::jitexc::JitException::DoneWithThisFrameInt(v) => {
                    Ok((majit_metainterp::blackhole::BhReturnType::Int, *v))
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(
            super::handle_non_bytecode_blackhole_result(
                super::BlackholeResult::DoneWithThisFrameInt(12345),
                int_hook,
            ),
            Some(12345),
        );
        // Same `result_kind == 'int'` word through the CALL_ASSEMBLER
        // finish-concrete door (`ca_finish_return_word`).
        assert_eq!(
            super::ca_finish_return_word(pyre_jit_trace::state::ConcreteValue::Int(12345), Some(3),),
            12345,
        );
    }

    #[test]
    fn jitframe_layout_descrs_uses_frame_relative_offsets() {
        let _test_gil = crate::TestGilGuard::acquire();
        let descrs = jitframe_layout_descrs();
        assert_eq!(descrs.jf_frame_baseitemofs, FIRST_ITEM_OFFSET);
        assert_eq!(descrs.jf_frame_lengthofs, JF_FRAME_OFS);
    }

    #[test]
    fn blackhole_leave_rejects_a_red_outside_the_open_frame_scope() {
        std::thread::spawn(|| {
            let _test_gil = crate::TestGilGuard::acquire();
            pyre_interpreter::test_hooks::install_hash_hook();
            let ec = pyre_interpreter::alloc_execution_context();
            pyre_interpreter::call::set_last_exec_ctx(ec.as_ptr());
            let mut bh = majit_metainterp::blackhole::BlackholeInterpreter::default();
            // A malformed recovered red must never be dereferenced merely
            // because it is nonzero. There is no matching execution scope.
            bh.virtualizable_ptr = 2;
            let _ = super::leave_resumed_blackhole_frame(&bh, false, pyre_object::w_none(), true);
            let _ = super::leave_resumed_blackhole_frame(&bh, true, pyre_object::w_none(), true);
            assert!(ec.topframeref().is_null());
            pyre_interpreter::call::set_last_exec_ctx(std::ptr::null_mut());
        })
        .join()
        .unwrap();
    }

    /// Stack `PyFrame` whose Drop-owned pointers stay null.
    fn stack_pyframe() -> PyFrame {
        unsafe { std::mem::zeroed::<PyFrame>() }
    }

    #[test]
    fn blackhole_leave_marks_an_on_chain_parent_without_rewriting_top() {
        std::thread::spawn(|| {
            let _test_gil = crate::TestGilGuard::acquire();
            pyre_interpreter::test_hooks::install_hash_hook();
            let ec = pyre_interpreter::alloc_execution_context();
            pyre_interpreter::call::set_last_exec_ctx(ec.as_ptr());
            let mut parent = stack_pyframe();
            let mut child = stack_pyframe();
            child.f_backref = &mut parent;
            // SAFETY: `ec` is the live `alloc_execution_context` handle for this thread.
            unsafe { (*ec.as_mut_ptr()).set_topframeref(&mut child) };
            let mut bh = majit_metainterp::blackhole::BlackholeInterpreter::default();
            bh.virtualizable_ptr = std::ptr::from_mut(&mut parent) as i64;
            let _ = super::leave_resumed_blackhole_frame(&bh, true, pyre_object::w_none(), true);
            assert!(parent.frame_finished_execution());
            assert!(!child.frame_finished_execution());
            assert!(std::ptr::eq(
                ec.topframeref(),
                std::ptr::from_mut(&mut child)
            ));
            pyre_interpreter::call::set_last_exec_ctx(std::ptr::null_mut());
        })
        .join()
        .unwrap();
    }

    #[test]
    fn blackhole_leave_marks_a_parent_beyond_1024_frames() {
        std::thread::spawn(|| {
            let _test_gil = crate::TestGilGuard::acquire();
            pyre_interpreter::test_hooks::install_hash_hook();
            let ec = pyre_interpreter::alloc_execution_context();
            // Allocate the complete chain before publishing any pointers.
            let mut frames: Vec<PyFrame> = (0..1026).map(|_| stack_pyframe()).collect();
            let base = frames.as_mut_ptr();
            for index in 1..frames.len() {
                // Keep accesses derived from the published allocation pointer;
                // do not reborrow the Vec's entire mutable slice between links.
                unsafe { (*base.add(index)).f_backref = base.add(index - 1) };
            }
            let top = unsafe { base.add(frames.len() - 1) };
            // SAFETY: `ec` is the live `alloc_execution_context` handle for this thread.
            unsafe { (*ec.as_mut_ptr()).set_topframeref(top) };
            pyre_interpreter::call::set_last_exec_ctx(ec.as_ptr());
            let mut bh = majit_metainterp::blackhole::BlackholeInterpreter::default();
            bh.virtualizable_ptr = base as i64;
            let _ = super::leave_resumed_blackhole_frame(&bh, true, pyre_object::w_none(), true);
            // Clear the TLS anchor before an assertion can unwind the frame owner.
            pyre_interpreter::call::set_last_exec_ctx(std::ptr::null_mut());
            assert!(frames[0].frame_finished_execution());
            assert!(
                frames[1..]
                    .iter()
                    .all(|frame| !frame.frame_finished_execution())
            );
            assert!(std::ptr::eq(ec.topframeref(), top));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn blackhole_leave_closes_the_open_scope() {
        std::thread::spawn(|| {
            let _test_gil = crate::TestGilGuard::acquire();
            pyre_interpreter::test_hooks::install_hash_hook();
            let ec = pyre_interpreter::alloc_execution_context();
            pyre_interpreter::call::set_last_exec_ctx(ec.as_ptr());
            let mut parent = stack_pyframe();
            let mut child = stack_pyframe();
            child.f_backref = &mut parent;
            // SAFETY: `ec` is the live `alloc_execution_context` handle for this thread.
            unsafe { (*ec.as_mut_ptr()).set_topframeref(&mut child) };
            let mut bh = majit_metainterp::blackhole::BlackholeInterpreter::default();
            bh.virtualizable_ptr = std::ptr::from_mut(&mut child) as i64;
            let _ = super::leave_resumed_blackhole_frame(&bh, false, pyre_object::w_none(), true);
            // A return leaves the flag to RETURN_VALUE's own store.
            assert!(!child.frame_finished_execution());
            assert!(!parent.frame_finished_execution());
            assert!(std::ptr::eq(
                ec.topframeref(),
                std::ptr::from_mut(&mut parent)
            ));
            pyre_interpreter::call::set_last_exec_ctx(std::ptr::null_mut());
        })
        .join()
        .unwrap();
    }

    #[test]
    fn blackhole_leave_skips_terminal_hooks_when_the_bracket_owns_them() {
        // Interpreter-bracketed terminal: `portal_activation_leave` still
        // runs `execute_frame`'s `return_trace` then `leave`. This helper
        // must not emit `leaveframe` or close `topframeref` itself.
        std::thread::spawn(|| {
            let _test_gil = crate::TestGilGuard::acquire();
            pyre_interpreter::test_hooks::install_hash_hook();
            let ec = pyre_interpreter::alloc_execution_context();
            pyre_interpreter::call::set_last_exec_ctx(ec.as_ptr());
            let mut child = stack_pyframe();
            // SAFETY: `ec` is the live `alloc_execution_context` handle for this thread.
            unsafe { (*ec.as_mut_ptr()).set_topframeref(&mut child) };
            let mut bh = majit_metainterp::blackhole::BlackholeInterpreter::default();
            bh.virtualizable_ptr = std::ptr::from_mut(&mut child) as i64;
            let _ = super::leave_resumed_blackhole_frame(&bh, false, pyre_object::w_none(), false);
            assert!(!child.frame_finished_execution());
            assert!(std::ptr::eq(
                ec.topframeref(),
                std::ptr::from_mut(&mut child)
            ));
            pyre_interpreter::call::set_last_exec_ctx(std::ptr::null_mut());
        })
        .join()
        .unwrap();
    }

    /// Abort convert must keep `executioncontext.py leave`'s
    /// `self.topframeref = frame.f_backref`. Reloading the live chain
    /// pointer after `finish_level(callee)` must leave the caller as top;
    /// writing the pre-drive callee back would make `sys._getframe()` name
    /// the finished frame.
    #[test]
    fn abort_blackhole_restore_does_not_replant_a_finished_callee_as_top() {
        let _test_gil = crate::TestGilGuard::acquire();
        let ec = pyre_interpreter::alloc_execution_context();
        let mut caller = stack_pyframe();
        let mut callee = stack_pyframe();
        callee.f_backref = std::ptr::from_mut(&mut caller);
        unsafe { (*ec.as_mut_ptr()).set_topframeref(std::ptr::from_mut(&mut callee)) };

        // `finish_level(callee)`: finished bit plus `leave`'s chain walk.
        // Exception leave is the only path this hook stamps; RETURN_VALUE
        // already stored the bit in the jitcode.
        pyre_jit_trace::state::finish_blackhole_level_frame(
            std::ptr::from_mut(&mut callee) as i64,
            true,
        );
        unsafe { (*ec.as_mut_ptr()).set_topframeref(callee.f_backref) };

        super::reload_live_topframeref_after_blackhole_drive(ec.as_mut_ptr());
        assert!(
            std::ptr::eq(ec.topframeref(), std::ptr::from_mut(&mut caller)),
            "leave already published the caller; the pre-drive pin must not re-plant the callee"
        );
    }

    thread_local! {
        static RETURN_TRACE_EVENTS: std::cell::RefCell<Vec<(String, pyre_object::PyObjectRef)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    fn record_return_trace(
        _space: pyre_object::PyObjectRef,
        _w_callable: pyre_object::PyObjectRef,
        _frame: *mut PyFrame,
        event: &str,
        w_arg: pyre_object::PyObjectRef,
    ) -> Result<(), pyre_interpreter::PyError> {
        RETURN_TRACE_EVENTS.with(|c| c.borrow_mut().push((event.to_string(), w_arg)));
        Ok(())
    }

    /// Per-code blackhole `on_leave_level` owes `pyframe.py execute_frame`'s
    /// finally pair: `executioncontext.py return_trace` then
    /// `ExecutionContext.leave`. `return_trace` sees the `LevelExit::Return`
    /// word; `leave` with an escaped callee marks the caller escaped.
    #[test]
    fn abort_blackhole_per_code_finish_level_runs_execute_frame_leave() {
        std::thread::spawn(|| {
            let _test_gil = crate::TestGilGuard::acquire();
            pyre_interpreter::test_hooks::install_hash_hook();
            RETURN_TRACE_EVENTS.with(|c| c.borrow_mut().clear());
            let ec = pyre_interpreter::alloc_execution_context();
            pyre_interpreter::call::set_last_exec_ctx(ec.as_ptr());
            // `return_trace` no-ops when `gettrace()` is null; a dummy
            // global plus `setllprofile`'s trampoline lets `_trace` record
            // the `('return', value)` `return_trace` hands it.
            unsafe {
                (*ec.as_mut_ptr()).settrace(pyre_object::w_bool_from(true));
                (*ec.as_mut_ptr())
                    .setllprofile(Some(record_return_trace), pyre_object::w_none())
                    .expect("setllprofile accepts a dummy trampoline");
            }
            let mut caller = stack_pyframe();
            let mut callee = stack_pyframe();
            callee.f_backref = std::ptr::from_mut(&mut caller);
            callee.mark_as_escaped();
            unsafe { (*ec.as_mut_ptr()).set_topframeref(std::ptr::from_mut(&mut callee)) };
            let callee_ptr = std::ptr::from_mut(&mut callee) as i64;
            let portal_frame = std::ptr::from_mut(&mut caller) as i64;
            let w_value = pyre_object::intobject::w_int_new(42);
            pyre_jit_trace::state::finish_blackhole_level(
                callee_ptr,
                portal_frame,
                ec.as_mut_ptr(),
                majit_metainterp::blackhole::LevelExit::Return(w_value as i64),
            );
            pyre_interpreter::call::set_last_exec_ctx(std::ptr::null_mut());
            // Return leave is `interp_jit.py dispatch` `except Yield` as well
            // as RETURN_VALUE. Only RETURN_VALUE stores the finished bit in
            // the jitcode; this hook must not stamp it on a Return word.
            assert!(!callee.frame_finished_execution());
            assert!(
                std::ptr::eq(ec.topframeref(), std::ptr::from_mut(&mut caller)),
                "leave publishes the caller as topframeref"
            );
            assert!(
                caller.escaped(),
                "execute_frame leave must mark the caller escaped"
            );
            let events = RETURN_TRACE_EVENTS.with(|c| c.borrow().clone());
            assert_eq!(
                events,
                vec![("return".to_string(), w_value)],
                "return_trace must see the LevelExit::Return word"
            );
        })
        .join()
        .unwrap();
    }

    /// Unwind: `execute_frame` sets `w_exitvalue = space.w_None` and
    /// `got_exception=True`. `leave` then marks the caller escaped even
    /// when the callee itself is not.
    #[test]
    fn abort_blackhole_per_code_finish_level_exception_sets_got_exception() {
        std::thread::spawn(|| {
            let _test_gil = crate::TestGilGuard::acquire();
            pyre_interpreter::test_hooks::install_hash_hook();
            let ec = pyre_interpreter::alloc_execution_context();
            pyre_interpreter::call::set_last_exec_ctx(ec.as_ptr());
            let mut caller = stack_pyframe();
            let mut callee = stack_pyframe();
            callee.f_backref = std::ptr::from_mut(&mut caller);
            unsafe { (*ec.as_mut_ptr()).set_topframeref(std::ptr::from_mut(&mut callee)) };
            let callee_ptr = std::ptr::from_mut(&mut callee) as i64;
            let portal_frame = std::ptr::from_mut(&mut caller) as i64;
            pyre_jit_trace::state::finish_blackhole_level(
                callee_ptr,
                portal_frame,
                ec.as_mut_ptr(),
                majit_metainterp::blackhole::LevelExit::Exception,
            );
            pyre_interpreter::call::set_last_exec_ctx(std::ptr::null_mut());
            assert!(callee.frame_finished_execution());
            assert!(
                std::ptr::eq(ec.topframeref(), std::ptr::from_mut(&mut caller)),
                "leave publishes the caller as topframeref"
            );
            assert!(
                caller.escaped(),
                "leave(got_exception=true) must mark the caller escaped"
            );
        })
        .join()
        .unwrap();
    }
}

#[cfg(feature = "cranelift")]
pub fn jitframe_layout_info() -> majit_backend_cranelift::JitFrameLayoutInfo {
    majit_backend_cranelift::JitFrameLayoutInfo {
        jitframe_descrs: Some(jitframe_layout_descrs()),
    }
}

#[cfg(feature = "dynasm")]
pub fn jitframe_layout_info_dynasm() -> majit_backend_dynasm::JitFrameLayoutInfo {
    majit_backend_dynasm::JitFrameLayoutInfo {
        jitframe_descrs: Some(jitframe_layout_descrs()),
    }
}

// ── Callee frame allocation ───────────────────────────────────────

thread_local! {
    /// Callee frames the JIT created and has not finished running.
    /// Their only root between `jit_create_callee_frame_*` and
    /// `jit_drop_callee_frame` is this list: compiled code holds the
    /// frame in a register / jitframe slot, and the frame sits on no
    /// `CURRENT_FRAME` chain. Walked by `walk_jit_callee_frame_roots`.
    static LIVE_CALLEE_FRAMES: UnsafeCell<Vec<*mut PyFrame>> = const { UnsafeCell::new(Vec::new()) };

    static JIT_CALLEE_FRAME_ROOT_AREA: JitCalleeFrameRootArea = JitCalleeFrameRootArea {
        live_frames: LIVE_CALLEE_FRAMES.with(|cell| cell as *const _),
    };
}

struct JitCalleeFrameRootArea {
    live_frames: *const UnsafeCell<Vec<*mut PyFrame>>,
}

/// Create a callee frame for a JIT call, exactly as the interpreter
/// creates every other frame: `baseobjspace.py createframe` on a
/// `pyframe.py class PyFrame(W_Root)`, a normal GC object whose
/// lifetime is its reachability. Nothing recycles the block, so a frame
/// the program retains past the call — a traceback node, an `f_back`
/// chain, a `sys._getframe` result — stays valid for as long as Python
/// can reach it.
fn alloc_callee_frame(
    code: *const (),
    args: &[PyObjectRef],
    w_globals: PyObjectRef,
    execution_context: *const pyre_interpreter::PyExecutionContext,
) -> *mut PyFrame {
    // `baseobjspace.py createframe` takes no argument list. Pin the
    // positionals across `pick_builtin` and write them after
    // (`function.py` `new_frame.locals_cells_stack_w[i] = args_w[i]`).
    let roots = pyre_object::gc_roots::push_roots();
    let mut live = Vec::with_capacity(2 + args.len());
    live.push(code as PyObjectRef);
    live.push(w_globals);
    live.extend_from_slice(args);
    let base = roots.pin_roots(&live);
    let mut frame = match PyFrame::try_new_for_call_with_closure_and_globals_obj(
        roots.get(base) as *const (),
        roots.get(base + 1),
        execution_context,
        PY_NULL,
        pyre_interpreter::pyframe::FrameLocalsArrayAllocation::OldGenGc,
    ) {
        Ok(frame) => frame,
        Err(mut e) => {
            publish_residual_call_error(e);
            return std::ptr::null_mut();
        }
    };
    for i in 0..args.len() {
        frame.set_locals_w(i, roots.get(base + 2 + i));
    }
    let boxed = match pyre_interpreter::pyframe::FrameBox::new(frame) {
        Ok(boxed) => boxed,
        Err(mut e) => {
            publish_residual_call_error(e);
            return std::ptr::null_mut();
        }
    };
    let ptr = boxed.into_raw();
    LIVE_CALLEE_FRAMES.with(|cell| unsafe { &mut *cell.get() }.push(ptr));
    ptr
}

/// Drop the JIT's root on a callee frame that finished running. The
/// frame itself is not freed — `executioncontext.py leave` frees
/// nothing either; the collector reclaims it once nothing reaches it.
fn unroot_callee_frame(ptr: *mut PyFrame) {
    if ptr.is_null() {
        return;
    }
    // This list is what makes a minor collection scan the frame's slots.
    // Once it stops, a young ref stored since the last minor — argument
    // boxing, for one — is reachable only through the old-gen locals
    // array's own items, which a minor does not walk. The frame outlives the call whenever the program
    // retained it (a traceback node, an `f_back` chain), so re-arm the
    // remembered set here, at the moment root-walking stops: the same barrier
    // `pyframe.py __init__` arms at creation, for the same reason.
    unsafe {
        pyre_interpreter::pyframe::remember_frame_locals_array((*ptr).locals_cells_stack_w);
    }
    if pyre_object::gc_hook::try_gc_owns_object(ptr as pyre_object::gc_hook::GCREF) {
        pyre_object::gc_hook::try_gc_write_barrier(ptr as pyre_object::gc_hook::GCREF);
    }
    LIVE_CALLEE_FRAMES.with(|cell| {
        let frames = unsafe { &mut *cell.get() };
        // Calls return in LIFO order, so the match is normally the last
        // entry.
        if let Some(pos) = frames.iter().rposition(|p| *p == ptr) {
            frames.swap_remove(pos);
        }
    });
}

/// Visit the GC-ref slots of one live callee frame: every
/// `locals_cells_stack_w` item plus the ref-bearing statics — the same
/// field set `walk_pyframe_roots` (pyre-interpreter::eval) visits for
/// interpreter frames on the `CURRENT_FRAME` chain.
///
/// # Safety
/// `frame` must point at a fully-initialized live `PyFrame`.
unsafe fn visit_callee_frame_roots(frame: *mut PyFrame, visitor: &mut dyn FnMut(&mut GcRef)) {
    let frame = unsafe { &mut *frame };
    for slot in locals_w_mut!(frame).as_mut_slice() {
        visitor(unsafe { &mut *(slot as *mut PyObjectRef as *mut GcRef) });
    }
    // Strong edge to the `f_generator_wref` WEAKREF box, the same slot
    // `walk_pyframe_roots` and `pyframe_object_custom_trace` forward; the
    // collector invalidates its `weakptr`.
    visitor(unsafe { &mut *(&mut frame.f_generator_wref as *mut PyObjectRef as *mut GcRef) });
    visitor(unsafe { &mut *(&mut frame.w_yielding_from as *mut PyObjectRef as *mut GcRef) });
    if !frame.debugdata.is_null() {
        let data = unsafe { &mut *frame.debugdata };
        visitor(unsafe { &mut *(&mut data.w_globals as *mut PyObjectRef as *mut GcRef) });
    }
}

/// Extra GC root walker for the callee frames a JIT call is running.
/// They sit on no `CURRENT_FRAME`/`f_backref` chain while compiled code
/// runs, so `walk_pyframe_roots` reaches neither the frames themselves
/// nor their locals: a major collection would sweep the block compiled
/// code is executing on, and a young object stored into a frame slot
/// (argument boxing, back-edge CALL_ASSEMBLER writeback) would be
/// invisible to a minor collection, leaving the slot pointing at
/// evacuated nursery memory. Registered via `register_extra_root_walker`,
/// mirroring the framework.py `root_walker.walk_roots` seam the collector
/// already uses for the other host-side root sources.
pub fn walk_jit_callee_frame_roots(visitor: &mut dyn FnMut(&mut GcRef)) {
    let data = capture_jit_callee_frame_root_area();
    unsafe { walk_jit_callee_frame_roots_area(data, visitor) };
}

pub fn capture_jit_callee_frame_root_area() -> *const () {
    JIT_CALLEE_FRAME_ROOT_AREA.with(|area| area as *const _ as *const ())
}

/// # Safety
/// `data` must come from [`capture_jit_callee_frame_root_area`], and the
/// owning thread must be quiesced.
pub unsafe fn walk_jit_callee_frame_roots_area(
    data: *const (),
    visitor: &mut dyn FnMut(&mut GcRef),
) {
    let area = unsafe { &*(data as *const JitCalleeFrameRootArea) };
    let live_frames = unsafe { &mut *(*area.live_frames).get() };
    for slot in live_frames.iter_mut() {
        // Mark the frame object itself — this list is its only root
        // until the call returns. The slot is handed over as a mutable
        // `GcRef` so the collector updates it in place when a nursery frame
        // moves (`shadowstack.py` `walk_stack_root`).
        visitor(unsafe { &mut *(slot as *mut *mut PyFrame as *mut GcRef) });
        unsafe { visit_callee_frame_roots(*slot, visitor) };
    }
}

// ── JIT call callbacks ───────────────────────────────────────────

extern "C" fn jit_call_user_function_from_frame(
    frame_ptr: *const PyFrame,
    callable: PyObjectRef,
    args_ptr: *const PyObjectRef,
    nargs: i64,
) -> i64 {
    let frame = unsafe { &*frame_ptr };
    let args = unsafe { std::slice::from_raw_parts(args_ptr, nargs as usize) };
    // Depth tracked by ExecutionContext::py_recursion_depth (eval-loop entry).
    match pyre_interpreter::call::call_user_function(frame, callable, args) {
        Ok(result) => result as i64,
        Err(err) => {
            // llmodel.py _store_exception: write the exception
            // to the backend's `_exception_emulator` tp/val cells. The
            // matching GUARD_NO_EXCEPTION in the trace then reads
            // pos_exception()/pos_exc_value() and fails, and resume
            // data hands control to the except block. Do NOT stash the
            // PyError through a side channel — that would let the
            // interpreter-side eval loop surface it before the guard
            // machinery sees it, bypassing try/except.
            store_jit_exception(error_carrier_for_publication(err) as i64);
            0 // garbage — GUARD_NO_EXCEPTION will fire
        }
    }
}

/// llmodel.py _store_exception: publish a materialised exception
/// object into the active backend's `_store_exception` cells so the
/// GuardNoException after the call detects it. One arm per backend; the wasm
/// backend keeps the pending exception in shared linear memory.
pub(crate) fn store_jit_exception(value: i64) {
    let obj = value as PyObjectRef;
    debug_assert!(
        !pyre_interpreter::error::is_pyerror_object(obj)
            || !unsafe { (*(obj as *mut pyre_interpreter::error::PyErrorObject)).exc_object }
                .is_null()
    );
    #[cfg(feature = "cranelift")]
    majit_backend_cranelift::jit_exc_raise(value);
    #[cfg(feature = "dynasm")]
    majit_backend_dynasm::jit_exc_raise(value);
    #[cfg(target_arch = "wasm32")]
    majit_backend_wasm::jit_exc_raise(value);
    #[cfg(not(any(feature = "cranelift", feature = "dynasm", target_arch = "wasm32")))]
    let _ = value;
}

/// Backend bridge for pyre-interpreter's residual-call helpers, which
/// cannot reference the backend crates directly. Publishes a materialised
/// exception object into the active backend's _store_exception cells so
/// the GuardNoException after the call detects it.
extern "C" fn jit_exc_raise_shim(value: i64) {
    store_jit_exception(value);
}

extern "C" fn jit_exc_clear_shim() {
    clear_residual_call_exception();
}

/// Peek the backend `_store_exception` cell `GUARD_NO_EXCEPTION` resets
/// (`assembler.py` `_store_and_reset_exception`). A leftover
/// `BH_LAST_EXC_VALUE` after that reset is not a pending raise.
extern "C" fn jit_exc_peek_shim() -> i64 {
    crate::eval::jit_exc_value_peek_backend()
}

/// `exceptiontransform.py` `rpyexc_fetch_exception` / `rpyexc_clear`
/// over the residual-call pair. Reads the same backend cell
/// [`jit_exc_peek_shim`] tests, so `rpyexc_occurred` and the fetch agree
/// (upstream's both read `exc_data`). Every residual raise writes that
/// cell and `BH_LAST_EXC_VALUE` together
/// ([`publish_residual_call_exception`]); the fetch clears both.
extern "C" fn jit_exc_fetch_shim() -> i64 {
    let value = crate::eval::jit_exc_value_peek_backend();
    drain_backend_jit_exc();
    majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(0));
    value
}

/// Publish a raise from a may-force residual helper to BOTH executors.
///
/// `bh_call_fn`/`bh_call_fn_N` is bound as the may-force CALL target
/// (`cpu.rs` `call_fn`, bound `CallFlavor::MayForce` by `codewriter.rs`'s
/// `register_helper_fn_pointers`), so the same helper runs under the blackhole
/// interpreter AND inside a compiled trace.  The blackhole reads the raise from
/// `BH_LAST_EXC_VALUE`; a compiled trace's `GUARD_NO_EXCEPTION` reads it from
/// the backend `_store_exception`
/// cells (`jit_exc_raise`).  Writing only `BH_LAST_EXC_VALUE` leaves
/// `GUARD_NO_EXCEPTION` reading a stale 0, so the guard wrongly passes and the
/// helper's NULL result flows to the consumer — keep both states in sync.
///
/// Both cells this writes — `BH_LAST_EXC_VALUE` and the backend `JIT_EXC_VALUE`
/// (via `store_jit_exception`) — are GC-rooted by `walk_parked_exception_roots`
/// and by the per-mutator `PyFrameRootArea`, so this writer needs no rooting of
/// its own.
pub(crate) fn publish_residual_call_exception(obj: PyObjectRef) {
    // Every residual raise enters the two exception channels here, so this is
    // the one place that can hold the line on what they may carry — and the
    // one place where the producer is still on the stack. During the carrier
    // migration the channels carry either a `W_BaseException` or a
    // `PyErrorObject`; see `exit_frame_exception_ref`.
    if !obj.is_null()
        && unsafe { pyre_object::interp_exceptions::w_exception_kind_checked(obj) }.is_none()
        && !pyre_interpreter::error::is_pyerror_object(obj)
    {
        reject_non_exception_channel_value(obj, "publish_residual_call_exception", String::new);
    }
    debug_assert!(
        !pyre_interpreter::error::is_pyerror_object(obj)
            || !unsafe { (*(obj as *mut pyre_interpreter::error::PyErrorObject)).exc_object }
                .is_null()
    );
    majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(obj as i64));
    store_jit_exception(obj as i64);
}

/// Memoise `OperationError.get_w_value` and return the carrier word used by
/// `blackhole.py _exit_frame_with_exception`.
fn memoise_error_carrier(error: &mut pyre_interpreter::PyError) -> PyObjectRef {
    let roots = pyre_object::gc_roots::push_roots();
    let slot = error.pin(&roots);
    let w_value = error.to_exc_object();
    error.reload(&roots, slot);
    // The materialisation raised MemoryError and published it. The caller
    // propagates the returned carrier, so the published cell is consumed.
    if w_value.is_null() {
        let carrier = pyre_interpreter::runtime_ops::rpyexc_fetch_exception();
        *error = pyre_interpreter::PyError::from_raw(carrier);
        return carrier;
    }
    debug_assert!(!unsafe { (*error.as_raw()).exc_object }.is_null());
    error.as_raw() as PyObjectRef
}

pub(crate) fn error_carrier_for_publication(mut error: pyre_interpreter::PyError) -> PyObjectRef {
    memoise_error_carrier(&mut error)
}

/// Publish an `OperationError` carrier through the residual exception pair.
///
/// `error.py OperationError.get_w_value` remains available through the
/// carrier's memo, while `blackhole.py _exit_frame_with_exception` propagates
/// the carrier itself.
pub(crate) fn publish_residual_call_error(error: pyre_interpreter::PyError) {
    publish_residual_call_exception(error_carrier_for_publication(error));
}

/// The caller's residual-call exception pair, taken out of its cells for the
/// span of a nested JIT re-entry by [`park_residual_call_exception`].
///
/// A cell is the only root its exception has (`walk_bh_last_exc_value` /
/// `walk_jit_exc_value`), so a value taken out of one is pinned on the shadow
/// stack for the span and read back relocated: an RPython local holding a GC
/// object is a shadow-stack root, a Rust local is not.
struct ParkedResidualException {
    /// `None` when both cells were empty — the ordinary case, since a
    /// residual call is reached with no exception in flight.
    scope: Option<pyre_object::gc_roots::RootScope>,
    save: usize,
    bh_pinned: bool,
    backend_pinned: bool,
}

/// Take the caller's `BH_LAST_EXC_VALUE` / backend `_store_exception` pair out
/// of their cells and leave both empty.
///
/// Upstream never needs this: the raise a residual call reports lives in
/// `metainterp.last_exc_value`, a field of the MetaInterp instance that owns
/// the call, and `llmodel.py _store_exception` is read back by the same
/// `bh_call_*` that armed it. Pyre keeps one cell per thread, so a nested
/// execution inside the call aliases the caller's.
fn park_residual_call_exception() -> ParkedResidualException {
    let bh = majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.get());
    let backend = crate::eval::jit_exc_value_peek_backend();
    if bh == 0 && backend == 0 {
        return ParkedResidualException {
            scope: None,
            save: 0,
            bh_pinned: false,
            backend_pinned: false,
        };
    }
    let scope = pyre_object::gc_roots::push_roots();
    let save = pyre_object::gc_roots::shadow_stack_len();
    let bh_pinned = bh != 0;
    let backend_pinned = backend != 0;
    // Publish both cells before any normalize: `pin_root` queries after the
    // first write and a collection there would move the still-unrooted one.
    let mut parked = [pyre_object::PY_NULL; 2];
    let mut n = 0;
    if bh_pinned {
        parked[n] = bh as pyre_object::PyObjectRef;
        n += 1;
    }
    if backend_pinned {
        parked[n] = backend as pyre_object::PyObjectRef;
        n += 1;
    }
    if n > 0 {
        let base = scope.publish(&parked[..n]);
        scope.normalize(base, n);
    }
    majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(0));
    drain_backend_jit_exc();
    ParkedResidualException {
        scope: Some(scope),
        save,
        bh_pinned,
        backend_pinned,
    }
}

/// Restore what [`park_residual_call_exception`] took, discarding whatever the
/// nested execution left in the cells: a raise the nested callee already
/// handled is not this helper's to report, and the caller's
/// `GUARD_NO_EXCEPTION` would read it as a spurious pending exception — the
/// failure [`drain_backend_jit_exc`] names for the walker's snapshot side.
fn unpark_residual_call_exception(parked: ParkedResidualException) {
    majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(0));
    drain_backend_jit_exc();
    if parked.scope.is_none() {
        return;
    }
    let mut index = parked.save;
    if parked.bh_pinned {
        let bh = pyre_object::gc_roots::shadow_stack_get(index) as i64;
        index += 1;
        majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(bh));
    }
    if parked.backend_pinned {
        store_jit_exception(pyre_object::gc_roots::shadow_stack_get(index) as i64);
    }
}

/// [`park_residual_call_exception`] as an RAII scope, for a region with more
/// than one exit.
///
/// A whole tracing session needs this for the same reason a single residual
/// call does. `pyjitpl.py execute_raised` records a residual's raise into
/// `metainterp.last_exc_value` — an instance field, so upstream's dies with the
/// MetaInterp that owned the session. Pyre's stand-in is one cell per thread,
/// so a session that ends with a raise still recorded (a walk that executes
/// residuals concretely ends on the loop-exit `StopIteration`) leaves that
/// value visible to whatever runs next, and the next guard failure's blackhole
/// resume reads it as its own pending raise.
///
/// Declare the guard before anything else in the scope so it drops last, after
/// every inner [`pyre_object::gc_roots::RootScope`] has unwound and the shadow
/// stack is back to the depth [`park_residual_call_exception`] recorded.
pub(crate) struct ResidualExceptionScope {
    parked: Option<ParkedResidualException>,
    dbg: bool,
}

impl ResidualExceptionScope {
    pub(crate) fn park(dbg: bool) -> Self {
        Self {
            parked: Some(park_residual_call_exception()),
            dbg,
        }
    }
}

impl Drop for ResidualExceptionScope {
    fn drop(&mut self) {
        if self.dbg {
            let bh = majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.get());
            let backend = crate::eval::jit_exc_value_peek_backend();
            if bh != 0 || backend != 0 {
                eprintln!("[residual-exc-scope] discarding bh={bh:#x} backend={backend:#x}");
            }
        }
        if let Some(parked) = self.parked.take() {
            unpark_residual_call_exception(parked);
        }
    }
}

/// Drain the backend `_store_exception` cells (`jit_exc_clear`) without
/// touching `BH_LAST_EXC_VALUE`.
///
/// `pyjitpl.py execute_raised` records a raise from a residual call
/// into `metainterp.last_exc_value` only — the backend `_store_exception`
/// cells (`llmodel.py` `_store_exception`) are written exclusively by
/// compiled / blackhole execution, never by metainterp tracing.  Pyre's
/// authoritative full-body walk shares the `bh_*` residual helpers with
/// the blackhole, so a raising helper publishes to BOTH cells
/// ([`publish_residual_call_exception`]).  The walker's `execute_raised`
/// analogue (`jitcode_dispatch.rs` residual-executor Err arm) keeps the
/// raise in `BH_LAST_EXC_VALUE` (= `last_exc_value`) but must drain the
/// backend cells so the recording leaves them pristine; otherwise an
/// aborted trace's snapshot-side raise leaks into the live frame's
/// re-run, where compiled `GUARD_NO_EXCEPTION` reads it as a spurious
/// pending exception.
pub(crate) fn drain_backend_jit_exc() {
    #[cfg(feature = "cranelift")]
    if majit_backend_cranelift::jit_exc_is_pending() {
        majit_backend_cranelift::jit_exc_clear();
    }
    #[cfg(feature = "dynasm")]
    if majit_backend_dynasm::jit_exc_is_pending() {
        majit_backend_dynasm::jit_exc_clear();
    }
    #[cfg(target_arch = "wasm32")]
    if majit_backend_wasm::jit_exc_value_peek() != 0 {
        majit_backend_wasm::jit_exc_clear();
    }
}

/// Clear the two pyre carriers for a residual-call exception after a compiled
/// frame has handled it and returned normally.
///
/// RPython keeps `MetaInterp.last_exc_value` on the metainterp that owns the
/// call and `handle_possible_exception()` clears it when control reaches the
/// handler.  Pyre's residual helpers publish to both this TLS stand-in and the
/// backend `_store_exception` cells, so a successful compiled portal exit must
/// leave both empty.  A caller exception that legitimately spans a nested JIT
/// entry is removed and restored by `park_residual_call_exception`, outside
/// this boundary.
pub(crate) fn clear_residual_call_exception() {
    majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(0));
    drain_backend_jit_exc();
}

/// `quasiimmut.py make_invalidation_function._invalidate_now` for the hidden
/// mutate field at `field_addr`: unlink the instance and flip every loop flag
/// it recorded.
///
/// This is the host half of `majit_metainterp::quasiimmut`'s
/// `do_force_quasi_immutable`.  Upstream reads a `GCREF` out of the field and
/// invalidates what it points at; pyre embeds the state in the owner, so
/// unlinking and sweeping is one call at the field's own address.
pub(crate) extern "C" fn force_quasi_immutable(field_addr: i64) {
    if field_addr == 0 {
        return;
    }
    // Safety: the only caller is `do_force_quasi_immutable`, which derives the
    // address from a live struct pointer plus the mutate field descr's offset;
    // that field is the mutate word, with the lock word immediately after.
    unsafe {
        pyre_object::quasiimmut::sweep_quasi_immut_field(
            field_addr as *const std::sync::atomic::AtomicPtr<pyre_object::quasiimmut::QuasiImmut>,
        )
    };
}

/// `quasiimmut.py QuasiImmut` published as a [`majit_ir::QuasiImmutHandle`].
struct HostQuasiImmut(Arc<pyre_object::quasiimmut::QuasiImmut>);

impl std::fmt::Debug for HostQuasiImmut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QuasiImmut({:p})", Arc::as_ptr(&self.0))
    }
}

impl majit_ir::QuasiImmutHandle for HostQuasiImmut {
    fn is_current(&self) -> bool {
        self.0.is_current()
    }

    fn register_loop_token(&self, token: &Arc<dyn majit_ir::QuasiImmutLoopToken>) {
        self.0.register_loop_token(token);
    }

    fn instance_identity(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
}

/// `quasiimmut.py get_current_qmut_instance` for the hidden mutate field
/// at `field_addr`.
///
/// This is the host half of `majit_metainterp::quasiimmut`'s
/// `get_current_qmut_instance`.  Upstream reads a `GCREF` out of the field
/// (and installs a fresh instance when it is null); pyre embeds the state
/// in the owner, so the field's own `get_current_qmut_instance` is the
/// whole body.
fn get_current_qmut_instance(field_addr: i64) -> Arc<dyn majit_ir::QuasiImmutHandle> {
    if field_addr == 0 {
        panic!(
            "get_current_qmut_instance: field_addr is 0; \
             call `publish_host_hooks` with a live mutate field"
        );
    }
    // Safety: the only caller is `majit_metainterp::quasiimmut::get_current_qmut_instance`,
    // which derives the address from a live struct pointer plus the mutate
    // field descr's offset; that field is the mutate word, with the lock
    // word immediately after.
    let field = unsafe {
        pyre_object::quasiimmut::QuasiImmutField::from_mutate_word(
            field_addr as *const std::sync::atomic::AtomicPtr<pyre_object::quasiimmut::QuasiImmut>,
        )
    };
    Arc::new(HostQuasiImmut(field.get_current_qmut_instance()))
}

/// `record_application_traceback` returned false: `PyTraceback.__init__`
/// raised before `operror.set_traceback`. Publish that allocation exception
/// on the residual/blackhole channels so compiled `GUARD_NO_EXCEPTION` and
/// `BH_LAST_EXC_VALUE` see it in place of the original exception.
fn publish_residual_traceback_alloc_error() {
    let mut err = pyre_interpreter::pytraceback::fetch_traceback_alloc_error();
    publish_residual_call_error(err);
}

pub(crate) extern "C" fn record_inline_traceback_for_recording(
    exc_value: i64,
    w_code_value: i64,
    w_globals_value: i64,
    jitcode_index: i64,
    opcode_position: i64,
) {
    let Ok(jitcode_index) = i32::try_from(jitcode_index) else {
        return;
    };
    let Ok(opcode_position) = i32::try_from(opcode_position) else {
        return;
    };
    // Inline frames follow the same rule as concrete blackhole frames: a raise
    // that forwards an already-propagating exception preserves the traceback
    // attached by the original raising instruction.
    if pyre_jit_trace::state::jitcode_pc_raise_keeps_existing_traceback(
        jitcode_index,
        opcode_position,
    ) {
        return;
    }
    if exc_value == 0 {
        return;
    }
    // A recording MIFrame may pass a null / sentinel `w_code` (the portal
    // virtualizable is the caller's frame). Resolve this jitcode's own
    // pycode; a helper with no Python code contributes no node.
    //
    // Keep the caller-supplied `w_globals`. `PyCode.w_globals` is only the
    // first namespace (`pycode.py frame_stores_global`); another function
    // using the same code can have different frame-owned globals
    // (`pyframe.py get_w_globals`).
    let w_code_value = if w_code_value == 0 || w_code_value as usize == usize::MAX {
        match pyre_jit_trace::state::code_for_jitcode_index(jitcode_index) {
            Some(w_code) if !w_code.is_null() && w_code as usize != usize::MAX => w_code as i64,
            _ => return,
        }
    } else {
        w_code_value
    };
    if w_globals_value == 0 || w_globals_value as usize == usize::MAX {
        return;
    }
    if w_code_value == 0 {
        return;
    }
    // The traceback leaf reads the carrier's `_application_traceback` directly.
    if !(unsafe { pyre_object::is_exception(exc_value as PyObjectRef) }
        || pyre_interpreter::error::is_pyerror_object(exc_value as PyObjectRef))
    {
        return;
    }
    let Some(last_instruction) = pyre_jit_trace::py_coord::containing_py_pc_for_jitcode_pc_public(
        jitcode_index,
        opcode_position,
    )
    .map(i64::from) else {
        return;
    };
    let w_exc = exc_value as PyObjectRef;
    let w_code = w_code_value as PyObjectRef;
    let w_globals = w_globals_value as PyObjectRef;
    let _roots = pyre_object::gc_roots::push_roots();
    let base = _roots.pin_roots(&[w_exc, w_code, w_globals]);
    let w_code = _roots.get(base + 1);
    let w_globals = _roots.get(base + 2);
    // `record_application_traceback` requires the traceback's own frame
    // identity. The recording walker cannot force the optimizer's virtual
    // locals, so materialize a traceback-only frame from the promoted callee
    // metadata instead of substituting the caller's frame.
    let Ok(mut frame) = pyre_interpreter::createframe_obj(
        w_code as *const (),
        w_globals,
        pyre_interpreter::call::getexecutioncontext(),
        None,
    ) else {
        return;
    };
    frame.last_instr = last_instruction as isize;
    // `pyopcode.py handle_operation_error` marks a propagating frame
    // finished before it leaves that frame.  This object materializes that
    // already-unwound inline callee, so preserve the same lifecycle state;
    // traceback.clear_frames() must not mistake it for a live activation.
    frame.set_frame_finished_execution(true);
    let frame_ptr = frame.into_raw();
    let _ = pyre_object::gc_roots::pin_root(frame_ptr as PyObjectRef);
    // `createframe_obj` allocates the frame and can collect; re-read the
    // exception from its root slot (`shadowstack.py` `pop_roots`).
    let w_exc = _roots.get(base);
    let recorded = unsafe {
        pyre_interpreter::pytraceback::record_application_traceback(
            w_exc,
            &mut *frame_ptr,
            last_instruction,
        )
    };
    if !recorded {
        publish_residual_traceback_alloc_error();
    }
}

/// `pytraceback.py record_application_traceback` for a frame the resume
/// crossed and discarded — an inlined callee the exception-edge bridge unwound
/// clear out of on its way to the live frame's own handler.
///
/// `pyopcode.py:148` runs BEFORE the `:152` exception-table lookup, so a frame
/// that only propagates contributes a node exactly like one that catches.  The
/// levels named here never reach a recorder that could speak for them: the
/// route exists because the unwind discards them, and by the time the walk
/// starts they are gone.
///
/// The node's frame is fabricated from the code object, as
/// [`record_inline_traceback_for_recording`] does and for the same reason —
/// the level's own `PyFrame` stayed virtual in the compiled trace and the
/// resume never materialized it, so there is no other object to name.  Unlike
/// that case there is also no seeded frame it could be confused with: nothing
/// else in this process can reach the discarded level either.
///
/// `py_pc` is the level's resume coordinate, which is `next_instr`-style — the
/// same coordinate `exc_table_offset` converts with `saturating_sub(1)` and
/// `set_last_instr_from_next_instr` converts for the live frame.  Everything
/// below wants the instruction that RAN: the opcode decode that answers the
/// bare-reraise question, `frame.last_instr`, and `record_application_traceback`'s
/// `tb_lasti`.  Convert once, up front.
pub(crate) extern "C" fn record_discarded_level_traceback(
    exc_value: i64,
    w_code_value: i64,
    py_pc: i64,
) {
    if exc_value == 0 || w_code_value == 0 || py_pc < 0 {
        return;
    }
    // The traceback leaf reads the carrier's `_application_traceback` directly.
    if !(unsafe { pyre_object::is_exception(exc_value as PyObjectRef) }
        || pyre_interpreter::error::is_pyerror_object(exc_value as PyObjectRef))
    {
        return;
    }
    let last_instruction = py_pc.saturating_sub(1);
    let w_code = w_code_value as PyObjectRef;
    let raw_code = unsafe { pyre_interpreter::w_code_get_ptr(w_code) };
    if raw_code.is_null() {
        return;
    }
    // Same rule the other two recorders follow: a raise that forwards an
    // already-propagating exception keeps the traceback it arrived with.
    if pyre_jit_trace::state::raise_at_py_pc_keeps_existing_traceback(
        unsafe { &*raw_code },
        last_instruction as usize,
    ) {
        return;
    }
    let w_globals = unsafe { pyre_interpreter::w_code_get_w_globals(w_code) };
    let w_exc = exc_value as PyObjectRef;
    let _roots = pyre_object::gc_roots::push_roots();
    let base = _roots.pin_roots(&[w_exc, w_code, w_globals]);
    let w_code = _roots.get(base + 1);
    let w_globals = _roots.get(base + 2);
    let Ok(mut frame) = pyre_interpreter::createframe_obj(
        w_code as *const (),
        w_globals,
        pyre_interpreter::call::getexecutioncontext(),
        None,
    ) else {
        return;
    };
    frame.last_instr = last_instruction as isize;
    // This discarded level has already propagated out during the inlined
    // unwind, exactly the `pyopcode.py:184` finished-frame transition.
    frame.set_frame_finished_execution(true);
    let frame_ptr = frame.into_raw();
    let _ = pyre_object::gc_roots::pin_root(frame_ptr as PyObjectRef);
    // `createframe_obj` allocates the frame and can collect; re-read the
    // exception from its root slot (`shadowstack.py` `pop_roots`).
    let w_exc = _roots.get(base);
    let recorded = unsafe {
        pyre_interpreter::pytraceback::record_application_traceback(
            w_exc,
            &mut *frame_ptr,
            last_instruction,
        )
    };
    if !recorded {
        publish_residual_traceback_alloc_error();
    }
}

#[majit_macros::jit_may_force]
pub extern "C" fn jit_force_callee_frame(frame_ptr: i64) -> i64 {
    // `assembler_call_helper` (warmspot.py) resumes the callee
    // frame the rewritten CALL_ASSEMBLER passed as arg 0.
    run_frame_through_portal(frame_ptr, PortalEntry::Resume)
}

#[derive(Clone, Copy)]
enum PortalEntry {
    /// `ll_portal_runner`: compiled code owns the EC vref bracket and this
    /// door supplies the activation's hook/recursion bracket.
    TracedActivation,
    /// `portal_ptr`: continue the body of an activation already in progress.
    Resume,
}

/// warmspot.py `ll_portal_runner` core — run the frame the JIT handed
/// in through the portal (`maybe_compile_and_run` + interpreter main loop;
/// ContinueRunningNormally re-enters the JIT via the portal,
/// warmspot.py).
///
/// The pointer is the callee `PyFrame` the trace itself built —
/// `emit_new_pyframe_inline_with_params` emits `NewWithVtable` +
/// `SetfieldGc` for `pycode` / `w_globals` / `execution_context` and the
/// locals array, and the GC rewriter stores that pointer into the callee
/// jitframe's first slot, which is what every force site reads back. It is
/// the `frame` red of `jd.portal_calldescr`, and `ll_portal_runner` forwards
/// its reds unchanged (`warmspot.py` `portal_ptr(*args)`).
///
/// Rebuilding a frame here instead would drop the callee's arguments (its
/// locals array) and its `last_instr`, and would run the interpreter on a
/// frame that dies with the C stack.
fn run_frame_through_portal(frame_ptr: i64, entry: PortalEntry) -> i64 {
    // `jit_drop_callee_frame` tolerates a tagged word on the same slot because
    // it only unroots; there is nothing sensible to run here for one. The
    // portal's result is a Ref whose NULL spelling means "exception stored",
    // so returning NULL for a non-frame would manufacture an exception-less
    // error rather than deopt cleanly.
    debug_assert!(
        frame_ptr != 0 && frame_ptr & 1 == 0,
        "CALL_ASSEMBLER arg 0 must be the callee PyFrame"
    );
    let frame = unsafe { &mut *(frame_ptr as *mut PyFrame) };
    // `warmspot.py` has two distinct functions: `ll_portal_runner` begins the
    // portal call and `portal_ptr` resumes its body from CRN/force handoff.
    // Keep that decision at the caller that knows which function it is
    // invoking; CURRENT_FRAME is an extra pyre TLS root, not activation
    // identity, and is neither complete nor stable enough to choose the door.
    let outcome = match entry {
        PortalEntry::TracedActivation => crate::eval::portal_traced_activation_result(frame),
        PortalEntry::Resume => crate::eval::call_assembler_portal_body_result(frame),
    };
    let result = match outcome {
        Ok(r) => r,
        Err(mut err) => {
            // `ll_portal_runner` raises into RPython's single ll exception
            // state, and every one of its executors reads that one state:
            // compiled `CALL_ASSEMBLER` through `pos_exception()` /
            // `pos_exc_value()` (`llmodel.py`), `bhimpl_recursive_call_*`
            // through the propagated RPython exception (`blackhole.py`), and
            // the trace-time execution `do_recursive_call` performs through
            // `metainterp.execute_raised` (`executor.py _do_call`).  Pyre spells
            // that one state as two carriers, so this raise owes both:
            // `execute_varargs_call` (majit-metainterp `executor.rs`) reads
            // only `BH_LAST_EXC_VALUE`, and with the backend cells alone it
            // sees no raise, records `GUARD_NO_EXCEPTION` over it, writes the
            // NULL result into the destination slot and leaves the backend
            // cells armed for an unrelated guard.
            publish_residual_call_error(err);
            pyre_object::PY_NULL
        }
    };

    // warmspot.py:449 result_type=REF: always boxed Ref
    result as i64
}

/// `PYRE_JIT=0` master off, resolved once through `jit_env` so a wasm
/// guest sees runner-forwarded values.
pub(crate) fn pyre_jit_disabled() -> bool {
    static PYRE_JIT_DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PYRE_JIT_DISABLED
        .get_or_init(|| majit_metainterp::jit_env::env_var("PYRE_JIT").as_deref() == Some("0"))
}

/// `warmspot.py ll_portal_runner` for the jd0 driver: the JIT half of
/// `maybe_compile_and_run` then `portal_ptr`. It never enters or leaves
/// the execution context; the caller's `execute_frame` bracket owns that.
pub(crate) fn pypyjit_ll_portal_runner(
    _next_instr: i64,
    _is_being_profiled: i64,
    _pycode: PyObjectRef,
    frame: &mut PyFrame,
    _ec: *mut pyre_interpreter::PyExecutionContext,
) -> PyResult {
    // `ensure_pyre_jit_process_setup` collects on the first frame
    // (`init_gc_root_walkers` / `install_jit_call_bridge`). The `&mut PyFrame`
    // is a register snapshot of a `FrameBox` DerefMut; `FrameRoot` is the
    // shadow-stack livevar (`shadowstack.py` `push_roots` / `pop_roots`)
    // re-read after that collect (`framework.py` `gct_direct_call`).
    let mut frame_root = crate::eval::FrameRoot::new(frame);
    crate::eval::ensure_pyre_jit_process_setup();
    // PYRE_JIT=0 disables JIT entirely, falling back to plain interpreter.
    if pyre_jit_disabled() {
        return pyre_interpreter::eval::eval_loop_plain(frame_root.frame());
    }
    // A frame with `f_trace` armed is declined inside
    // `try_function_entry_jit` (`get_w_f_trace`) so `eval_loop_jit` still
    // fires per-opcode `bytecode_trace`. `is_being_profiled` is a green on
    // `pypy/module/pypyjit/interp_jit.py` `PyPyJitDriver` (`pypyjitdriver`)
    // and is not tested here.
    let code = unsafe { &*pyre_interpreter::pyframe_get_pycode(frame_root.frame()) };
    // Re-read `frame.pycode` at the gate: `cached_unsupported_jit_shape` may
    // fill `jit_shape` / consult `graph_jit_shapes`, and a copied `W_Code`
    // would go stale (`gctransform/shadowstack.py`).
    let jit_shape = crate::eval::cached_unsupported_jit_shape(
        frame_root.frame().pycode as pyre_object::PyObjectRef,
        code,
    );
    // Every declining shape runs the frame in the plain interpreter, so the
    // tracer never sees it. Record the decline in the census — keyed by the
    // predicate that fired, not just the shape — rather than leaving a silent
    // no-token gap. `CurrentFrameOnly` covers three unrelated defects and
    // `ConstEncodingOverflow` is not a defect at all (the frame genuinely
    // cannot be encoded), so one key per shape cannot rank them. The key comes
    // from `unsupported_jit_shape`, read only on the decline path so the
    // `PyCode.jit_shape` fast path stays a single atomic load.
    // Declining is per-frame: nested callees stay JIT-eligible.
    match jit_shape {
        crate::eval::UnsupportedJitShape::None => {}
        crate::eval::UnsupportedJitShape::CurrentFrameOnly
        | crate::eval::UnsupportedJitShape::NestedBreakBridgeResume
        | crate::eval::UnsupportedJitShape::ConstEncodingOverflow => {
            pyre_jit_trace::trace::fbw_diag::record_gate_declined_shape();
            pyre_jit_trace::jitcode_dispatch::census_record_frame_shape_decline(
                code as *const _ as usize,
                crate::eval::unsupported_jit_shape(code).1,
            );
            return pyre_interpreter::eval::eval_loop_plain(frame_root.frame());
        }
    }
    // During bridge tracing, concrete force-helper calls use the plain
    // interpreter so they cannot nest a `MetaInterp` or feed ops into the
    // outer `TraceCtx`. `warmspot.py ll_portal_runner` still runs
    // `maybe_compile_and_run` first: residual portal entries during
    // `handle_guard_failure` tick other greenkeys, and `bound_reached`
    // constructs a nested `MetaInterp`. Tick here, park a fire at
    // `JitCell.trace_next_iteration`'s 0.98, and keep the body on
    // the plain loop.
    //
    // Declines before `install_current_frame`, like every decline above it.
    // A resume-rebuilt frame never reaches this door: guard-failure resume,
    // CALL_ASSEMBLER force, and the blackhole recursive portal call
    // `continue_entered_frame` (`blackhole.py` `_resume_mainloop`,
    // `resume_in_blackhole`, `bhimpl_jit_merge_point`).
    {
        let (drv, _) = crate::eval::driver_pair();
        if drv.is_bridge_tracing() {
            crate::eval::tick_function_entry_from_portal(&mut frame_root);
            return pyre_interpreter::eval::eval_loop_plain(frame_root.frame());
        }
    }
    // RPython warmspot.py ll_portal_runner:
    //   maybe_compile_and_run(increment_threshold, *args)
    //   return portal_ptr(*args)
    crate::eval::portal_runner_body_result(frame_root.frame())
}

/// warmspot.py `ll_portal_runner` — the raw-address portal entry whose
/// address is stored in `jd.portal_runner_adr` (warmspot.py) and
/// called by the synthetic callback loop that `compile_tmp_callback`
/// (compile.py:1125-1132) builds for a not-yet-compiled recursive callee.
///
/// The call uses the `jd.portal_calldescr` ABI —
/// `JitDriverStaticData::build_portal_calldescr` lays the args out in `vars`
/// declaration order: greens `[next_instr, is_being_profiled, pycode]` then
/// reds `[frame, ec]`. The red frame owns activation identity, while the green
/// `next_instr` remains the control coordinate forwarded to the portal.
/// The C-ABI door for CALL_ASSEMBLER callbacks: the walker's CALL_ASSEMBLER folds record the
/// execution-context enter/leave themselves (they jump over `execute_frame`), so this door owns only
/// the hook bracket. The interpreter's jd0 runner is [`pypyjit_ll_portal_runner`].
#[majit_macros::jit_may_force]
pub extern "C" fn ll_portal_runner_shim(
    next_instr: i64,
    _is_being_profiled: i64,
    _pycode: i64,
    frame_ptr: i64,
    _ec: i64,
) -> i64 {
    // `warmspot.py` `ll_portal_runner`: GCREF arguments are livevars.
    // `shadowstack.py` `push_roots` rewrites them at function entry.
    // The C ABI copies in x0–x7 are not that list.
    let mut refs = [_pycode, frame_ptr, _ec];
    let roots_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
    unsafe {
        majit_gc::shadow_stack::push_resume_ref_roots(&mut refs);
    }
    let frame_ptr = refs[1];
    // The callback loop `compile_tmp_callback` builds (compile.py)
    // passes the callee `frame` red that `emit_new_pyframe_inline_with_params`
    // constructed — a proper `PyFrame` with `locals_cells_stack_w` already
    // populated (NewWithVtable + SetfieldGc). PyPy `ll_portal_runner` forwards
    // every portal argument to `portal_ptr(*args)`. Preserve that exact
    // coordinate: a tracing MIFrame may be ahead of the heap frame's stale
    // `last_instr`, and using the latter resumes the right activation at the
    // wrong bytecode.
    if frame_ptr != 0 {
        let frame = unsafe { &mut *(frame_ptr as *mut PyFrame) };
        if let Some(pc) = crate::eval::green_pc_position(next_instr) {
            frame.set_last_instr_from_next_instr(pc);
        }
    }
    let result = run_frame_through_portal(frame_ptr, PortalEntry::TracedActivation);
    majit_gc::shadow_stack::pop_resume_ref_roots_to(roots_depth);
    result
}

/// warmspot.py — assembler_call_helper.
///
/// Called when CALL_ASSEMBLER guard-fails (not a finish exit).
/// Receives a JitFrame pointer, reconstructs a PyFrame from the
/// jf_frame slots, and resumes execution in the interpreter.
///
/// This is the JitFrame-aware counterpart to `jit_force_callee_frame`
/// (which operates on PyFrame directly). When the GC rewriter wires
/// nursery JitFrame allocation, this function replaces the force path.
#[majit_macros::jit_may_force]
pub extern "C" fn assembler_call_helper(jitframe_ptr: i64, _virtualizable_ref: i64) -> i64 {
    use majit_backend::jitframe::JitFrame;

    let jf = jitframe_ptr as *mut JitFrame;

    // warmspot.py:1022 — fail_descr = cpu.get_latest_descr(deadframe)
    // compile.py handle_fail: dispatches on fail_descr to either
    // _trace_and_compile_from_bridge or resume_in_blackhole.
    // Bridge compilation is driven by must_compile() in jitdriver.
    // This force path always resumes in the interpreter (blackhole).
    let _descr = unsafe { majit_backend::llmodel::get_latest_descr(jf) };

    // For now, reconstruct a PyFrame and run it in the interpreter.
    // This is the "blackhole" path — RPython resume.py parity.
    //
    // Step 1: read the raw int arg from jf_frame[0]
    let raw_local0 = unsafe { majit_backend::llmodel::get_int_value_direct(jf, 0) } as i64;

    // Step 2: create a PyFrame and run it
    // The caller_frame is in inputs[0] which was the JitFrame's first
    // virtualizable input. For now, fall back to the existing force path.
    jit_force_self_recursive_call_raw_1(jitframe_ptr, raw_local0)
}

/// C-ABI portal runner matching the `mainjitcode_calldescr` arg layout
/// (`"iirrr"`: `next_instr:i, is_being_profiled:i, pycode:r, frame:r, ec:r`).
///
/// `warmspot.py ll_portal_runner(*args)`, in the shape its callers dispatch.
/// The five scalars are the `portalfunc_ARGS` tuple `warmspot.py`
/// `handle_jitexception` rebuilds, already extracted from the merged banks
/// `blackhole.py bhimpl_recursive_call_r` passes as `greens_* + reds_*`:
/// greens `[next_instr:i, is_being_profiled:i, pycode:r]` then reds
/// `[frame:r, ec:r]`.  The merged-bank form that does the extraction itself is
/// `eval.rs pyre_portal_runner`, which serves the `ContinueRunningNormally`
/// leg rather than a call.
///
/// This is the function `get_portal_runner` hands to `bh_call_r` for
/// `bhimpl_recursive_call_*` (blackhole.py), and the one
/// `CallControl::get_jitcode_calldescr` publishes. `bh_call_r` invokes it
/// through `collect_call_args` + `bh_call_i_dispatch`, i.e. as a raw C function
/// whose five arguments arrive in integer registers per the calldescr — so the
/// runner must take those five scalars directly. (A Rust `fn(&[i64], …)` would
/// receive slice fat pointers there instead, corrupting every argument, which
/// is why no `fn(&[i64], …)` spelling of it may be published beside a descr.)
pub extern "C" fn bh_portal_runner_c(
    next_instr: i64,
    _is_being_profiled: i64,
    pycode: i64,
    frame_ptr: i64,
    ec: i64,
) -> i64 {
    let pycode = pycode as PyObjectRef;
    let frame_ptr = frame_ptr as *mut PyFrame;
    let ec = ec as *const pyre_interpreter::PyExecutionContext;

    if frame_ptr.is_null() {
        return pyre_object::PY_NULL as i64;
    }
    let frame = unsafe { &mut *frame_ptr };
    // warmspot.py:976 calls `portal_ptr(*args)`; it does not copy the green
    // `pycode` back onto the red frame. The frame owns its pycode while `ec`
    // is the independent second red for this activation. In particular,
    // a stale CRN green must never collapse this frame onto another code
    // object's identity.
    if majit_metainterp::majit_log_enabled()
        && !pycode.is_null()
        && frame.pycode != pycode as *const ()
    {
        eprintln!(
            "[blackhole-resume] CRN/frame identity mismatch: green_pycode={pycode:p} frame_pycode={:p} red_ec={ec:p}",
            frame.pycode,
        );
    }
    if let Some(pc) = crate::eval::green_pc_position(next_instr) {
        frame.set_last_instr_from_next_instr(pc);
    }
    // `blackhole.py bhimpl_jit_merge_point` inner arm (`nextblackholeinterp`
    // is not None): a portal merge reached by recursion.  Upstream calls
    // `ll_portal_runner` which ends in `portal_ptr(*args)` (`warmspot.py`),
    // and `portal_ptr` is `PyFrame.dispatch` — inside `execute_frame`'s
    // bracket, on the same frame red.  Every true-portal instruction start
    // now carries a `jit_merge_point` (`interp_jit.py PyFrame.dispatch`), so
    // this arm is taken for an inlined callee the parent trace already
    // entered, not only for a callee that was just constructed.  A second
    // `ExecutionContext.enter` / `call_trace` / `leave` rewrites `f_backref`
    // and `topframeref` while the still-open `virtual_ref` names the original
    // frame, and the traceback then records a fresh copy whose `f_back` is
    // wrong.  `portal_runner_body_result` keeps `ll_portal_runner`'s
    // `maybe_compile_and_run` and runs the body without a second `enter`.
    // `execute_frame`'s exit hooks run when this blackhole level finishes,
    // in `leave_resumed_blackhole_frame` (`pyframe.py execute_frame`'s
    // `return_trace` then `ExecutionContext.leave`).
    //
    // `ec` is a red arg and the frame no longer carries one, so publish it for
    // the duration of the call: `eval_loop_jit` reads its execution context
    // through `space.getexecutioncontext()`.
    let saved_ctx = pyre_interpreter::call::take_last_exec_ctx();
    let _root = pyre_object::gc_roots::push_roots();
    if !saved_ctx.is_null() {
        let _ = pyre_object::gc_roots::pin_root(saved_ctx as PyObjectRef);
    }
    if !ec.is_null() {
        pyre_interpreter::call::set_last_exec_ctx(ec);
    }
    let result = crate::eval::portal_runner_body_result(frame);
    pyre_interpreter::call::set_last_exec_ctx(saved_ctx);
    match result {
        Ok(result) => result as i64,
        Err(mut err) => {
            // The other portal door, and it owes the same two carriers for the
            // same reason: `warmspot.py handle_jitexception` raises for real,
            // so the state a portal raise arms is caller-blind.  This address
            // serves both `bhimpl_recursive_call_*` (`blackhole.py`), which
            // reads `BH_LAST_EXC_VALUE`, and — through `get_jitcode_calldescr`
            // — the `fnaddr` every JitCode carries, which upstream is a call
            // target for `bhimpl_inline_call_*` (`blackhole.py`) and for a
            // trace's own residual call, and those read the backend cells.
            // Publishing both is also what the catch side already assumes:
            // `route_to_catch` drains `BH_LAST_EXC_VALUE` and the backend cells
            // together.
            publish_residual_call_error(err);
            pyre_object::PY_NULL as i64
        }
    }
}

/// After convert-and-run, keep `executioncontext.py leave`'s
/// `self.topframeref = frame.f_backref`. `topframeref` is a GC-traced EC
/// field, so the collector already forwarded the live chain; re-read it
/// the way `PyFrame::live_mut` does (`try_gc_current_object_address`).
/// `set_topframeref` / `finish_blackhole_level` write the same pointer
/// field. `pyjitpl.py run_blackhole_interp_to_cancel_tracing` keeps no
/// pre-drive local.
pub(crate) fn reload_live_topframeref_after_blackhole_drive(
    ec: *mut pyre_interpreter::PyExecutionContext,
) {
    if ec.is_null() {
        return;
    }
    unsafe {
        let current = (*ec).topframeref() as pyre_object::gc_hook::GCREF;
        (*ec).set_topframeref(
            pyre_object::gc_hook::try_gc_current_object_address(current) as *mut PyFrame
        );
    }
}

/// `pyjitpl.py run_blackhole_interp_to_cancel_tracing` for the Python
/// portal: convert the abort framestack with the recursive-portal runner
/// and each level's own red frame.
fn run_python_portal_abort_blackhole(
    driver: &majit_metainterp::JitDriver<pyre_jit_trace::state::PyreJitState>,
    jit_state: &mut pyre_jit_trace::state::PyreJitState,
    env: &pyre_jit_trace::state::PyreEnv,
) -> Option<majit_metainterp::jitexc::PortalResume> {
    let mut per_frame = {
        let attempt = driver.read_attempt();
        let pending = attempt.pending_abort_blackhole()?;
        if let Some(banks) = pending.abort_banks.as_deref() {
            pyre_jit_trace::state::per_frame_vables_from_abort_banks(&pending.framestack, banks)
        } else {
            // `blackhole.py _copy_data_from_miframe` copies a box only when
            // it is not None. The walker writes the portal frame red at
            // `setup_call` / `dispatch_via_miframe` argboxes; a `newframe`
            // that never received that write is dropped before convert.
            let per_frame =
                pyre_jit_trace::state::per_frame_vables_from_framestack(&pending.framestack);
            if per_frame.first().map(|&(p, _)| p).unwrap_or(0) == 0 {
                // Frozen-framestack case only. `blackhole.py
                // _copy_data_from_miframe` copies a box only when it
                // is not None. `handle_guard_failure` except SwitchToBlackhole:
                // convert cannot name the virtualizable. Caller takes deadframe
                // `ResumeBlackhole`. The framestack staged for an abort at
                // `init_symbolic` can carry portal frames whose red was never
                // written.
                return None;
            }
            per_frame
        }
    };
    let mut frame_ptrs: Vec<i64> = per_frame.iter().map(|&(ptr, _)| ptr).collect();
    let _frame_ptr_roots = pyre_jit_trace::trace::ResumeRefSliceRoots::arm(&mut frame_ptrs);
    for (slot, &ptr) in per_frame.iter_mut().zip(frame_ptrs.iter()) {
        slot.0 = ptr;
    }
    let jitdrivers_sd =
        pyre_jit_trace::state::python_portal_bh_jitdrivers_sd(&driver.shared_meta().staticdata);
    let ec =
        pyre_interpreter::call::getexecutioncontext() as *mut pyre_interpreter::PyExecutionContext;
    let set_topframeref = |frame_ptr: i64| {
        if ec.is_null() || frame_ptr == 0 {
            return;
        }
        unsafe {
            (*ec).set_topframeref(frame_ptr as *mut PyFrame);
        }
    };
    // `pyframe.py execute_frame` `insert_stack_check_here` charges each
    // interpreter activation. Levels below the root were minted by the walker;
    // `eval.rs` `run_blackhole_interp_to_cancel_tracing` charges them for the
    // drive. Guards left when the drive returns early drop by RAII. The key
    // is the live frame GCREF after the publish above, stored through
    // `enter_recursive_frame`'s Ref path.
    let level_recursion = std::cell::RefCell::new(
        per_frame
            .iter()
            .skip(1)
            .filter(|&&(frame_ptr, _)| frame_ptr != 0)
            .map(|&(frame_ptr, _)| {
                pyre_interpreter::call::enter_recursive_frame(frame_ptr as *const PyFrame)
            })
            .collect::<Vec<_>>(),
    );
    let portal_frame = per_frame.first().map(|&(p, _)| p).unwrap_or(0);
    let finish_level = |frame_ptr: i64, exit: majit_metainterp::blackhole::LevelExit| {
        let replaced =
            pyre_jit_trace::state::finish_blackhole_level(frame_ptr, portal_frame, ec, exit);
        if frame_ptr != 0 {
            level_recursion.borrow_mut().pop();
        }
        replaced
    };
    let root_brackets = driver.take_pending_abort_root_brackets();
    let reopened = pyre_jit_trace::trace::ReopenedRootBrackets::reopen(root_brackets);
    let resume = driver.run_pending_abort_blackhole_configured(
        jit_state,
        env,
        Some(jitdrivers_sd),
        Some(per_frame.as_slice()),
        Some(&set_topframeref as &dyn Fn(i64)),
        Some(&finish_level as &dyn Fn(i64, majit_metainterp::blackhole::LevelExit) -> Option<i64>),
    );
    drop(reopened);
    reload_live_topframeref_after_blackhole_drive(ec);
    resume
}

/// jitexc.py JitException hierarchy — structural parity with RPython.
///
/// `_run_forever` must exit via exactly one of these variants.
// not all variants are constructed yet
pub enum JitException {
    /// jitexc.py ContinueRunningNormally(gi, gr, gf, ri, rr, rf):
    /// blackhole reached the merge point → restart the portal. The six
    /// vectors carry the green/red int/ref/float live-in arguments used
    /// by `maybe_compile_and_run` to resume execution.
    ContinueRunningNormally {
        green_int: Vec<i64>,
        green_ref: Vec<PyObjectRef>,
        green_float: Vec<f64>,
        red_int: Vec<i64>,
        red_ref: Vec<PyObjectRef>,
        red_float: Vec<f64>,
    },
    /// jitexc.py DoneWithThisFrameVoid.
    DoneWithThisFrameVoid,
    /// jitexc.py DoneWithThisFrameInt(result).
    DoneWithThisFrameInt(i64),
    /// jitexc.py DoneWithThisFrameRef(result).
    DoneWithThisFrameRef(PyObjectRef),
    /// jitexc.py DoneWithThisFrameFloat(result).
    DoneWithThisFrameFloat(f64),
    /// jitexc.py ExitFrameWithExceptionRef(value): blackhole ran out
    /// of caller frames while propagating a Python exception.
    ExitFrameWithExceptionRef(pyre_interpreter::error::PyError),
}

/// RPython jitexc.py parity: typed exception channels for blackhole result.
///
/// Each variant matches an RPython JitException subclass 1:1.
/// The value is carried in its native type — no boxing into PyObjectRef.
pub enum BlackholeResult {
    /// jitexc.py ContinueRunningNormally(gi, gr, gf, ri, rr, rf)
    ContinueRunningNormally {
        green_int: Vec<i64>,
        green_ref: Vec<PyObjectRef>,
        green_float: Vec<f64>,
        red_int: Vec<i64>,
        red_ref: Vec<PyObjectRef>,
        red_float: Vec<f64>,
    },
    /// jitexc.py DoneWithThisFrameVoid
    DoneWithThisFrameVoid,
    /// jitexc.py DoneWithThisFrameInt(result: Signed)
    DoneWithThisFrameInt(i64),
    /// jitexc.py DoneWithThisFrameRef(result: GCREF)
    DoneWithThisFrameRef(PyObjectRef),
    /// jitexc.py DoneWithThisFrameFloat(result: FLOATSTORAGE)
    DoneWithThisFrameFloat(f64),
    /// jitexc.py ExitFrameWithExceptionRef(value: GCREF)
    ExitFrameWithExceptionRef(pyre_interpreter::error::PyError),
    /// pyre-only: the blackhole stopped on a pyre `abort_permanent` marker.
    /// This is a designed bail whose resume coordinate the codewriter already
    /// stamped into the frame; the frame is resumable as-is and the compiled
    /// loop must not be invalidated.
    BailToInterpreter,
}

impl From<JitException> for BlackholeResult {
    /// jitexc.py parity: each JitException variant maps to BlackholeResult
    /// with its payload preserved — ContinueRunningNormally carries the
    /// 6 green/red lists through.
    fn from(exc: JitException) -> Self {
        match exc {
            JitException::ContinueRunningNormally {
                green_int,
                green_ref,
                green_float,
                red_int,
                red_ref,
                red_float,
            } => BlackholeResult::ContinueRunningNormally {
                green_int,
                green_ref,
                green_float,
                red_int,
                red_ref,
                red_float,
            },
            JitException::DoneWithThisFrameVoid => BlackholeResult::DoneWithThisFrameVoid,
            JitException::DoneWithThisFrameInt(v) => BlackholeResult::DoneWithThisFrameInt(v),
            JitException::DoneWithThisFrameRef(r) => BlackholeResult::DoneWithThisFrameRef(r),
            JitException::DoneWithThisFrameFloat(f) => BlackholeResult::DoneWithThisFrameFloat(f),
            JitException::ExitFrameWithExceptionRef(err) => {
                BlackholeResult::ExitFrameWithExceptionRef(err)
            }
        }
    }
}

impl BlackholeResult {
    /// warmspot.py:985-1005: convert typed DoneWithThisFrame* result to PyResult.
    ///
    /// This is the warmspot boundary where the typed JIT exception value
    /// is converted back into a Python-level result. RPython's warmspot
    /// does this implicitly via result_kind dispatch; pyre boxes here.
    pub fn to_pyresult(&self) -> Option<PyResult> {
        match self {
            BlackholeResult::DoneWithThisFrameVoid => Some(Ok(pyre_object::PY_NULL)),
            BlackholeResult::DoneWithThisFrameInt(v) => {
                Some(Ok(pyre_object::intobject::w_int_new(*v) as PyObjectRef))
            }
            BlackholeResult::DoneWithThisFrameRef(r) => Some(Ok(*r)),
            BlackholeResult::DoneWithThisFrameFloat(f) => {
                Some(Ok(pyre_object::floatobject::w_float_new(*f) as PyObjectRef))
            }
            // warmspot.py handle_jitexception: raise the exception. `Clone` aliases the
            // `OperationError` handle. The source stays in `bh_result` and is
            // dropped without a later mutation, so the returned alias is the
            // only carrier that unwinds. Do not propagate both.
            BlackholeResult::ExitFrameWithExceptionRef(err) => Some(Err(err.clone())),
            _ => None,
        }
    }

    /// [`to_pyresult`] as the hand-off it is: the blackhole activation is over
    /// and its result now belongs to the Rust caller, so the residual-call
    /// exception carriers are cleared with it.
    ///
    /// `metainterp.last_exc_value` (`pyjitpl.py execute_raised`) and the
    /// `llmodel.py _store_exception` cells belong to the activation that raised
    /// into them: upstream drops the first with the MetaInterp instance and
    /// reads the second back in the same `bh_call_*` that armed it.  Pyre keeps
    /// one of each per thread, so a raise this activation already turned into
    /// its own `PyResult` — or one a nested frame absorbed before finishing —
    /// stays armed for whatever the caller does next, where a compiled
    /// `GUARD_NO_EXCEPTION` or a blackhole residual reads it as its own pending
    /// raise.  `ContinueRunningNormally` drops those twins in
    /// [`blackhole_resume_via_rd_numb`] (`blackhole.py` `cleanup_registers`
    /// dies with the interpreter).  `BailToInterpreter` is not a hand-off and
    /// keeps the carriers, which is why this clears only where
    /// [`to_pyresult`] answers `Some`.
    ///
    /// [`to_pyresult`]: Self::to_pyresult
    pub fn take_pyresult(&self) -> Option<PyResult> {
        let result = self.to_pyresult()?;
        clear_residual_call_exception();
        Some(result)
    }
}

/// resume.py rebuild_from_numbering / read_jitcode_pos_pc output.
/// Each decoded frame section from rd_numb.
pub struct ResumedFrame {
    /// resume.py:1050 jitcode_pos → jitcodes[jitcode_pos].
    /// PyCode pointer — same level as frame.pycode / getcode(func).
    pub code: *const (),
    /// Python bytecode PC the resume data carries (from `frame.pc =
    /// orgpc` at trace time).  pyre's tracer records Python bytecode
    /// PCs because it interprets Python bytecode (not JitCode); `py_pc`
    /// is the raw, pre-adjustment value (before any Cache / ExtendedArg /
    /// NotTaken backtracking).
    pub py_pc: usize,
    /// `resume.py` jitcode_pos / pc for this section. A helper body has
    /// `code == null` and `py_pc == usize::MAX`; catch lookup uses these.
    pub jitcode_index: i32,
    pub jitcode_pc: i32,
    /// Raw frame.pc from rd_numb (= orgpc from snapshot).
    /// Some(pc): snapshot guard — orgpc known, liveness-based filling.
    ///   pc=0 is valid (function start / loop header at bytecode 0).
    /// None: no-snapshot guard (rd_numb pc=-1), positional fallback.
    /// This section's own PyFrame. Outermost is the jitdriver virtualizable
    /// (`consume_vable_info`). An inlined callee is that section's frame red
    /// (`interp_jit.py` `reds = ['frame', 'ec']`), materialized from
    /// TAGVIRTUAL by the reader (`rebuild_from_resumedata` /
    /// `blackhole_from_resumedata`, one `BlackholeInterpreter` per jitcode
    /// section).
    pub frame_ptr: *mut PyFrame,
    /// valuestackdepth: outermost from `consume_vable_info`, inner from
    /// this section's own materialized frame.
    pub vsd: usize,
    /// `pyframe.py` `get_w_globals` on this section's own frame.
    pub namespace: *const (),
    /// resume.py consume_one_section: resolved values.
    /// Structure: [live_registers...] — no scalar inputarg header.
    /// RPython parity: vable values come from snapshot, not fail_args.
    pub values: Vec<majit_ir::Value>,
    /// Whether this section's jitcode maps to a Python `CodeObject`
    /// (`raw_code_for_jitcode_index`). Helper jitcodes have none; an
    /// inlined Python callee does, including when its mapped `py_pc` is 0.
    pub has_python_twin: bool,
}

/// resume.py decode_ref / getvirtual_ptr parity.
///
/// Re-box optimizer-unboxed values back to PyObjectRef for the
/// blackhole's ref register file. RPython's decode_ref dispatches
/// on TAGVIRTUAL/TAGCONST/TAGBOX/TAGSMALLINT; pyre's deadframe
/// already contains typed Values, so we just box Int/Float to
/// W_IntObject/W_FloatObject.
#[expect(dead_code)] // resume.py ResumeDataDirectReader.decode_ref/getvirtual_ptr; current resume path decodes elsewhere
fn materialize_virtual(val: &majit_ir::Value) -> i64 {
    use majit_ir::Value;
    match val {
        Value::Ref(r) => r.as_usize() as i64,
        Value::Int(v) => pyre_object::intobject::w_int_new(*v) as i64,
        Value::Float(v) => pyre_object::floatobject::w_float_new(*v) as i64,
        Value::Void => 0i64,
    }
}

/// resume.py _callback_i → next_int() → write_an_int.
/// RPython trusts type discipline — no cross-type coercion.
#[expect(dead_code)] // resume.py AbstractResumeDataReader._callback_i; current resume path writes typed values directly
fn materialize_virtual_int(val: &majit_ir::Value) -> i64 {
    match val {
        majit_ir::Value::Int(v) => *v,
        other => panic!("materialize_virtual_int: expected Int, got {:?}", other),
    }
}

/// resume.py _callback_f → next_float() → write_a_float.
/// RPython trusts type discipline — no cross-type coercion.
#[expect(dead_code)] // resume.py AbstractResumeDataReader._callback_f; current resume path writes typed values directly
fn materialize_virtual_float(val: &majit_ir::Value) -> i64 {
    match val {
        majit_ir::Value::Float(v) => v.to_bits() as i64,
        other => panic!("materialize_virtual_float: expected Float, got {:?}", other),
    }
}

/// Fused recursive call with boxed arg.
#[majit_macros::dont_look_inside]
pub extern "C" fn jit_force_recursive_call_1(
    caller_frame: i64,
    callable: i64,
    boxed_arg: PyObjectRef,
) -> i64 {
    // result_type=REF: no RawInt unbox needed — arg is already boxed Ref
    if majit_metainterp::majit_log_enabled() {
        let caller = unsafe { &*(caller_frame as *const PyFrame) };
        let caller_arg0 = if locals_w!(caller).len() > 0
            && !locals_w!(caller)[0].is_null()
            && unsafe { is_int(locals_w!(caller)[0]) }
        {
            Some(unsafe { w_int_get_value(locals_w!(caller)[0]) })
        } else {
            None
        };
        let callee_arg0 = if !boxed_arg.is_null() && unsafe { is_int(boxed_arg) } {
            Some(unsafe { w_int_get_value(boxed_arg) })
        } else {
            None
        };
        eprintln!(
            "[jit][force-recursive-boxed] enter caller_arg0={:?} callee_arg0={:?}",
            caller_arg0, callee_arg0
        );
    }
    let caller_roots = pyre_object::gc_roots::push_roots();
    let caller_slot = caller_roots.pin_roots(&[caller_frame as PyObjectRef]);
    let frame_ptr = create_callee_frame_impl(caller_frame, callable, &[boxed_arg]);
    if frame_ptr == 0 {
        return 0;
    }
    let result = {
        let frame_roots = pyre_object::gc_roots::push_roots();
        let frame_slot = frame_roots.pin_roots(&[frame_ptr as PyObjectRef]);
        let result = jit_force_callee_frame(frame_ptr);
        let live_frame_ptr = frame_roots.get(frame_slot) as i64;
        jit_drop_callee_frame(live_frame_ptr);
        result
    };
    let caller_frame = caller_roots.get(caller_slot) as i64;
    if majit_metainterp::majit_log_enabled() {
        let caller = unsafe { &*(caller_frame as *const PyFrame) };
        let caller_arg0 = if locals_w!(caller).len() > 0
            && !locals_w!(caller)[0].is_null()
            && unsafe { is_int(locals_w!(caller)[0]) }
        {
            Some(unsafe { w_int_get_value(locals_w!(caller)[0]) })
        } else {
            None
        };
        eprintln!(
            "[jit][force-recursive-boxed] exit caller_arg0={:?}",
            caller_arg0
        );
    }
    result
}

/// Fused recursive call with RAW INT arg, boxed result.
///
/// This keeps the trace-side argument in raw-int form even before the callee
/// has stabilized on a raw-int finish protocol. It is a closer match to
/// RPython's recursive portal argument flow than boxing the argument in the
/// trace before every helper-boundary call.
#[majit_macros::dont_look_inside]
pub extern "C" fn jit_force_recursive_call_argraw_boxed_1(
    caller_frame: i64,
    callable: i64,
    raw_int_arg: i64,
) -> i64 {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[caller_frame as PyObjectRef, callable as PyObjectRef]);
    // result_type=REF: box the int arg, dispatch as boxed Ref
    let boxed = pyre_object::intobject::w_int_new(raw_int_arg);
    let caller_frame = roots.get(base) as i64;
    let callable = roots.get(base + 1) as i64;
    jit_force_recursive_call_1(caller_frame, callable, boxed)
}

/// Self-recursive single-arg boxed helper.
///
/// Keeps the boxed helper path off the generic callable redispatch and
/// blackhole fallback route. This mirrors the specialized raw helper:
/// the callee frame is created directly from the caller's code/globals.
/// RPython warmspot.py ll_portal_runner portal_runner parity.
///
#[majit_macros::dont_look_inside]
pub extern "C" fn jit_force_self_recursive_call_1(
    caller_frame: i64,
    boxed_arg: PyObjectRef,
) -> PyObjectRef {
    if caller_frame == 0 {
        return boxed_arg;
    }
    // result_type=REF: arg is already boxed Ref
    let frame_ptr = create_self_recursive_callee_frame_impl_1_boxed(caller_frame, boxed_arg);
    if frame_ptr == 0 {
        return PY_NULL;
    }
    let frame_roots = pyre_object::gc_roots::push_roots();
    let frame_slot = frame_roots.pin_roots(&[frame_ptr as PyObjectRef]);
    // blackhole.py bhimpl_recursive_call_r: calls
    // cpu.bh_call_r(portal_runner_adr, ...) which re-enters JIT.
    // warmspot.py ll_portal_runner: maybe_compile_and_run + portal_ptr.
    let result = {
        let frame = unsafe { &mut *(frame_ptr as *mut PyFrame) };
        crate::eval::portal_runner(frame)
    };
    let live_frame_ptr = frame_roots.get(frame_slot) as i64;
    jit_drop_callee_frame(live_frame_ptr);
    result
}

/// Self-recursive single-arg helper with raw-int arg and boxed result.
///
/// Mirrors `jit_force_self_recursive_call_1`, but keeps the trace-side
/// argument unboxed so recursive helper-boundary calls do not allocate a
/// temporary `W_Int` in the trace.
#[majit_macros::dont_look_inside]
pub extern "C" fn jit_force_self_recursive_call_argraw_boxed_1(
    caller_frame: i64,
    raw_int_arg: i64,
) -> i64 {
    let roots = pyre_object::gc_roots::push_roots();
    let caller_slot = roots.pin_roots(&[caller_frame as PyObjectRef]);
    // result_type=REF: box the int arg, dispatch as boxed Ref
    let boxed = pyre_object::intobject::w_int_new(raw_int_arg);
    let caller_frame = roots.get(caller_slot) as i64;
    jit_force_self_recursive_call_1(caller_frame, boxed) as i64
}

/// Fully fused recursive call with RAW INT arg — no boxing in trace at all.
///
/// Eliminates ALL per-recursive-call overhead from trace:
///   Before: CallI(box) + CallMayForce(force_1, frame, callable, boxed)
///   After:  CallMayForce(force_raw_1, frame, callable, raw_int)
///
/// Boxing happens inside this function, not in the trace.
#[majit_macros::dont_look_inside]
pub extern "C" fn jit_force_recursive_call_raw_1(
    caller_frame: i64,
    callable_ref: PyObjectRef,
    raw_int_arg: i64,
) -> i64 {
    let caller_roots = pyre_object::gc_roots::push_roots();
    let base = caller_roots.pin_roots(&[caller_frame as PyObjectRef, callable_ref]);
    let boxed = pyre_object::intobject::w_int_new(raw_int_arg);
    let caller_frame = caller_roots.get(base) as i64;
    let callable_ref = caller_roots.get(base + 1);
    let frame_ptr = create_callee_frame_impl_1_boxed(caller_frame, callable_ref, boxed);
    if frame_ptr == 0 {
        return 0;
    }
    let frame_roots = pyre_object::gc_roots::push_roots();
    let frame_slot = frame_roots.pin_roots(&[frame_ptr as PyObjectRef]);
    // blackhole.py bhimpl_recursive_call_r: a recursive call
    // from compiled assembler is `cpu.bh_call_r(portal_runner_adr, ...)`
    // — i.e. it always re-enters through the portal runner. The portal
    // runner (warmspot.py:944-953) calls `maybe_compile_and_run` and
    // then `portal_ptr(*args)`, so the JIT-vs-interpreter decision is
    // made there. There is no "try blackhole first, then fallback to
    // portal_runner" path in RPython.
    let result = {
        let frame = unsafe { &mut *(frame_ptr as *mut PyFrame) };
        // warmspot.py:449 result_type=REF: always boxed Ref
        crate::eval::portal_runner(frame) as i64
    };
    let live_frame_ptr = frame_roots.get(frame_slot) as i64;
    jit_drop_callee_frame(live_frame_ptr);
    result
}

/// Specialized raw-int recursive helper for closure-free self-recursion.
///
/// Unlike `jit_force_recursive_call_raw_1`, this does not need to rediscover
/// the callee's code/globals from a function object on every call. The caller
/// frame already carries the exact recursive target:
/// - `caller.pycode` is the callee code object
/// - `caller.get_w_globals()` resolves its code-global/common namespace
/// - the current activation supplies the shared execution context
///
/// Trace-time recursive CALL_ASSEMBLER handles the optimized path. The
/// concrete helper should mirror RPython's force_fn behavior: execute the
/// callee's own frame without JIT on that frame, but let nested portal
/// calls re-enter compiled code through the normal portal runner path.
#[majit_macros::dont_look_inside]
pub extern "C" fn jit_force_self_recursive_call_raw_1(caller_frame: i64, raw_int_arg: i64) -> i64 {
    if majit_metainterp::majit_log_enabled() && raw_int_arg <= 4 {
        eprintln!("[jit][force-self-recursive] enter arg={}", raw_int_arg);
    }
    let caller_roots = pyre_object::gc_roots::push_roots();
    let caller_slot = caller_roots.pin_roots(&[caller_frame as PyObjectRef]);
    let caller = unsafe { &*(caller_frame as *const PyFrame) };
    let w_code = caller.pycode;
    let green_key = crate::eval::make_green_key(w_code, 0, caller.get_is_being_profiled());
    let _ = self_recursive_dispatch(green_key);

    let boxed = pyre_object::intobject::w_int_new(raw_int_arg);
    let caller_frame = caller_roots.get(caller_slot) as i64;
    let frame_ptr = create_self_recursive_callee_frame_impl_1_boxed(caller_frame, boxed);
    if frame_ptr == 0 {
        return 0;
    }
    let frame_roots = pyre_object::gc_roots::push_roots();
    let frame_slot = frame_roots.pin_roots(&[frame_ptr as PyObjectRef]);
    // blackhole.py bhimpl_recursive_call_r: calls
    // cpu.bh_call_r(portal_runner_adr, ...) which invokes
    // warmspot.py ll_portal_runner. portal_runner re-enters
    // the JIT through maybe_compile_and_run + portal_ptr.
    let result = {
        let frame = unsafe { &mut *(frame_ptr as *mut PyFrame) };
        // warmspot.py:449 result_type=REF: always boxed Ref
        crate::eval::portal_runner(frame) as i64
    };
    let live_frame_ptr = frame_roots.get(frame_slot) as i64;
    jit_drop_callee_frame(live_frame_ptr);
    if majit_metainterp::majit_log_enabled() && raw_int_arg <= 4 {
        eprintln!(
            "[jit][force-self-recursive] exit arg={} result={}",
            raw_int_arg, result
        );
    }
    result
}

/// Unbox a Ref (PyObjectRef to boxed int) to a raw i64 value.
/// Used by call_assembler_guard_failure's FALLBACK path when the first
/// local is a Ref type (boxed int) instead of raw Int.
#[cfg(any(feature = "cranelift", feature = "dynasm"))]
fn unbox_int_for_force(raw: i64) -> i64 {
    let obj = raw as pyre_object::PyObjectRef;
    if !obj.is_null() && unsafe { is_int(obj) } {
        unsafe { w_int_get_value(obj) }
    } else {
        raw
    }
}

/// resume.py VStrPlainInfo.allocate / resume.py
/// VUniPlainInfo.allocate parity — materialize a Plain string/unicode
/// virtual via the frontend backend's bh_newstr / bh_strsetitem (and
/// unicode variants). Registered into Cranelift's guard-exit recovery
/// path so `rebuild_state_after_failure` hands bridge-input refs a real
/// string pointer instead of NULL (compiler.rs).
#[cfg(feature = "cranelift")]
fn materialize_str_plain_for_cranelift(is_unicode: bool, chars: &[i64]) -> i64 {
    use majit_backend::Backend;
    let (driver, _) = crate::eval::driver_pair();
    let backend = driver.shared_meta().backend();
    let length = chars.len() as i64;
    let string = if is_unicode {
        backend.bh_newunicode(length)
    } else {
        backend.bh_newstr(length)
    };
    for (i, c) in chars.iter().enumerate() {
        if is_unicode {
            backend.bh_unicodesetitem(string, i as i64, *c);
        } else {
            backend.bh_strsetitem(string, i as i64, *c);
        }
    }
    string
}

/// resume.py string_concat / slice_string and the unicode
/// counterparts — materialize Concat / Slice string virtuals via
/// cpu.bh_call_r(funcptr, args_i, args_r, args_f, calldescr).
#[cfg(feature = "cranelift")]
fn materialize_str_call_for_cranelift(
    _is_unicode: bool,
    func: i64,
    calldescr: &majit_ir::DescrRef,
    args_i: &[i64],
    args_r: &[i64],
) -> i64 {
    use majit_backend::Backend;
    let (driver, _) = crate::eval::driver_pair();
    let backend = driver.shared_meta().backend();
    let cd = calldescr
        .as_call_descr()
        .expect("materialize_str_call: calldescr must downcast to CallDescr");
    let bh_calldescr = majit_jitcode::jitcode::BhCallDescr::from_call_descr(cd);
    let result = backend.bh_call_r(func, args_i, args_r, &[], &bh_calldescr);
    result.0 as i64
}

/// Interpreter hooks for `MetaInterpStaticData.host`. One constructor
/// replaces the former `register_*` / `set_*` scatter.
fn make_portal_quasi_immut_descr(
    struct_ptr: i64,
    field: &majit_ir::DescrRef,
) -> Option<majit_ir::DescrRef> {
    pyre_jit_trace::state::quasi_immut_descr_for_struct(struct_ptr, field, None)
}

pub fn publish_pyre_host_hooks() {
    fn criticalcode_start_adapter() {
        pyre_interpreter::stack_check::pyre_stack_criticalcode_start();
    }
    fn criticalcode_stop_adapter() {
        pyre_interpreter::stack_check::pyre_stack_criticalcode_stop();
    }
    fn stack_almost_full_adapter() -> bool {
        pyre_interpreter::stack_check::stack_almost_full()
    }
    fn assertion_error_typeptr_adapter() -> i64 {
        // `bh_classof` / GUARD_CLASS consume this as `ConstInt`: the
        // `PyType` address (`ptr2int` of the typeptr word).
        &pyre_object::interp_exceptions::EXC_ASSERTION_ERROR_TYPE as *const _ as i64
    }
    majit_metainterp::publish_host_hooks(majit_metainterp::HostHooks {
        stack_almost_full: Some(stack_almost_full_adapter),
        criticalcode_start: Some(criticalcode_start_adapter),
        criticalcode_stop: Some(criticalcode_stop_adapter),
        // `blackhole.py` records nothing; `pyopcode.py handle_operation_error`
        // in the portal jitcode is the single attach.
        record_application_traceback: None,
        record_inline_application_traceback: Some(record_inline_traceback_for_recording),
        record_discarded_level_traceback: Some(record_discarded_level_traceback),
        force_quasi_immutable: Some(force_quasi_immutable),
        get_current_qmut_instance: Some(get_current_qmut_instance),
        symbolic_fnaddr_path_resolver: Some(
            pyre_jit_trace::runtime_fnaddr_patch::symbolic_fnaddr_path,
        ),
        assertion_error_typeptr: Some(assertion_error_typeptr_adapter),
        make_quasi_immut_descr: Some(make_portal_quasi_immut_descr),
        jitcode_pc_raise_keeps_existing_traceback: Some(
            pyre_jit_trace::state::jitcode_pc_raise_keeps_existing_traceback,
        ),
    });
}

pub fn install_jit_call_bridge() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        // warmstate.py equal_whatever ll_streq / ll_strhash registration —
        // pyre's `#[jit_interp]` macro emits the canonical `*const
        // &'static str` slot ABI for STR/UNICODE greens
        // (`majit-macros::jit_interp::emit_green_repr`).  Each frontend
        // owns its own `rstr.STR` / `rstr.UNICODE` decoder; pyre
        // registers its `default_str_eq` / `default_str_hash` /
        // `default_unicode_hash` here so `equal_whatever(GreenType::Str,
        // ..)` / `hash_whatever(GreenType::Str, ..)` route to content-
        // aware comparison/hashing for every `greens=[name: str]`
        // JitCell.  Lives on the pyre side (not in metainterp's
        // `JitDriver::new`) so non-pyre frontends supply their own slot
        // ABI without inheriting pyre's via a process-global default.
        majit_ir::value::set_str_resolver(
            majit_ir::value::default_str_eq,
            majit_ir::value::default_str_hash,
        );
        majit_ir::value::set_unicode_resolver(
            majit_ir::value::default_str_eq,
            majit_ir::value::default_unicode_hash,
        );
        // Residual trampolines rebuild `&str` / `&Wtf8` from one `Ref` word,
        // a pointer to an rstr `STR`. The reader is this frontend's layout.
        majit_ir::helper_fnaddr::set_rstr_payload_reader(
            pyre_object::unicodeobject::rstr_payload_word,
        );
        // Same frontend-owns-its-object-model split for the `w_class`
        // header identity `OptVirtualize` folds `new_with_vtable` reads
        // to: `SimpleSizeDescr` carries pyre's `ob_type` in its `vtable`
        // slot but knows nothing about `PyType`, so pyre registers the
        // `get_instantiate` decoder here.
        majit_ir::descr::set_w_class_obj_resolver(pyre_jit_trace::descr::w_class_obj_for_vtable);
        register_jit_function_caller(jit_call_user_function_from_frame);
        register_jit_exc_raiser(jit_exc_raise_shim);
        register_jit_exc_clearer(jit_exc_clear_shim);
        pyre_object::interp_exceptions::register_residual_exc_peek(jit_exc_peek_shim);
        pyre_object::interp_exceptions::register_residual_exc_fetch(jit_exc_fetch_shim);
        // compile.py `memory_error = MemoryError()` parity — give
        // the backend malloc helpers a way to set `JIT_EXC_VALUE` to
        // the reusable `W_BaseException(MemoryError, "")` singleton
        // before propagating NULL on OOM.  Backend-shared (mirrors
        // RPython where the same `memory_error` instance is reachable
        // from both the x86 and aarch64 backends).
        majit_backend::register_memory_error_provider(|| {
            pyre_object::interp_exceptions::memory_error_singleton() as i64
        });
        publish_pyre_host_hooks();
        #[cfg(feature = "cranelift")]
        {
            majit_backend_cranelift::register_call_assembler_force(jit_force_callee_frame);
            majit_backend_cranelift::register_call_assembler_bridge(jit_ca_handle_guard_failure);
            majit_backend_cranelift::register_call_assembler_blackhole(
                jit_blackhole_resume_from_guard,
            );
            majit_backend_cranelift::register_jitframe_layout(jitframe_layout_info());
            majit_backend_cranelift::register_call_assembler_unbox_int(unbox_int_for_force);
            // resume.py VStr/VUni.allocate parity — Cranelift
            // backend's materialize_virtual_recursive invokes these
            // callbacks so that bridge-input refs and call_assembler
            // blackhole inputs (compiler.rs) receive materialized string
            // pointers, not NULL.
            majit_backend_cranelift::register_materialize_str_plain(
                materialize_str_plain_for_cranelift,
            );
            majit_backend_cranelift::register_materialize_str_call(
                materialize_str_call_for_cranelift,
            );
            // rpython/jit/backend/llsupport/llmodel.py insert_stack_check
            // parity. Cranelift consumes these addresses to emit the same
            // load/sub/cmp fast path as dynasm, using a stack-slot address as
            // its current-stack approximation and calling slowpath only on miss.
            // `pyre_stack_check_slowpath_for_backend` raises into pos_exception
            // (`llmodel.py` `_store_exception`). `_build_stack_check_slowpath`
            // copies pos_exc_value into jf_guard_exc and jumps to
            // propagate_exception_path.
            majit_backend_cranelift::register_stack_check_addresses(
                pyre_interpreter::stack_check::pyre_stack_get_end_adr(),
                pyre_interpreter::stack_check::pyre_stack_get_length_adr(),
                pyre_interpreter::stack_check::pyre_stack_check_slowpath_for_backend as *const ()
                    as usize,
            );
            majit_backend_cranelift::register_prologue_probe_addr(
                pyre_interpreter::stack_check::pyre_stack_check_for_jit_prologue as *const ()
                    as usize,
            );
        }
        #[cfg(feature = "dynasm")]
        {
            majit_backend_dynasm::register_call_assembler_force(jit_force_callee_frame);
            majit_backend_dynasm::register_call_assembler_bridge(jit_ca_handle_guard_failure);
            majit_backend_dynasm::register_call_assembler_blackhole(
                jit_blackhole_resume_from_guard,
            );
            majit_backend_dynasm::register_jitframe_layout(jitframe_layout_info_dynasm());
            majit_backend_dynasm::register_call_assembler_unbox_int(unbox_int_for_force);
            // rpython/jit/backend/llsupport/llmodel.py insert_stack_check
            // parity. The backend inlines MOV [endaddr]; SUB rsp; CMP [lengthaddr]
            // in every JIT prologue and calls slowpath_addr on miss.
            // `pyre_stack_check_slowpath_for_backend` raises into pos_exception
            // (`llmodel.py` `_store_exception`). `_build_stack_check_slowpath`
            // copies pos_exc_value into jf_guard_exc and jumps to
            // propagate_exception_path.
            majit_backend_dynasm::register_stack_check_addresses(
                pyre_interpreter::stack_check::pyre_stack_get_end_adr(),
                pyre_interpreter::stack_check::pyre_stack_get_length_adr(),
                pyre_interpreter::stack_check::pyre_stack_check_slowpath_for_backend as *const ()
                    as usize,
            );
        }
    });
}

/// `DoneWithThisFrame` concrete return from an assembler-called frame.
///
/// `warmspot.py handle_jitexception` `result_kind`: an Int portal
/// (`hash_driver`, `_do_extend_jitdriver`) returns the integer unboxed;
/// the bytecode portal (jd0, `'ref'`) boxes. A void return stashes
/// `Null` — Python `None` on jd0, the 0 word on an Int portal.
fn ca_finish_return_word(cv: pyre_jit_trace::state::ConcreteValue, jd_index: Option<usize>) -> i64 {
    if jd_index.filter(|&n| n != 0).is_some() {
        return match cv {
            pyre_jit_trace::state::ConcreteValue::Int(v) => v,
            pyre_jit_trace::state::ConcreteValue::Float(f) => f.to_bits() as i64,
            pyre_jit_trace::state::ConcreteValue::Ref(r) => r as i64,
            pyre_jit_trace::state::ConcreteValue::Bool(v) => v as i64,
            pyre_jit_trace::state::ConcreteValue::Null => 0,
        };
    }
    let result = match cv {
        pyre_jit_trace::state::ConcreteValue::Null => pyre_object::w_none(),
        other => other.to_pyobj(),
    };
    result as i64
}

/// `blackhole.py` `_exit_frame_with_exception` / `jitexc.py`
/// `ExitFrameWithExceptionRef`: publish the uncaught exception and
/// return the CALL_ASSEMBLER null result so the caller's
/// `GUARD_NO_EXCEPTION` fires.
fn ca_finish_raise_word(cv: pyre_jit_trace::state::ConcreteValue) -> i64 {
    let pyre_jit_trace::state::ConcreteValue::Ref(exc_ref) = cv else {
        unreachable!("FinishConcrete::Raise must hold a concrete Ref")
    };
    debug_assert!(!exc_ref.is_null());
    publish_residual_call_exception(exc_ref);
    0
}

/// compile.py handle_fail → resume_in_blackhole parity.
///
/// RPython: guard failure always resumes via jitcode-level blackhole
/// (blackhole_from_resumedata → _run_forever). There is no IR-level
/// blackhole in RPython.
///
/// When rd_numb is available, uses ResumeDataDirectReader for exact
/// frame decoding (resume.py parity).
/// Complete a CALL_ASSEMBLER callee whose bridge walk already carried it past
/// the guard, so the guard-state resume must not re-run the region. A walk
/// that finished the callee does not reach this: the bridge hook delivers its
/// `BridgeResolution::Finished` / `FinishedException` itself.
///
/// `callee_frame` is the callee `PyFrame*` the guard failed in — pyre's CA
/// virtualizable layout puts it at `fail_values[0]` (the same layout
/// `jit_ca_handle_guard_failure` reads `raw_values[0]` under).
/// Returns `Some(result)` once the walk completed the callee, i.e. the
/// `DoneWithThisFrame` / `ExitFrameWithExceptionRef` the assembler caller
/// catches (pyjitpl.py opimpl_raise, jitexc.py), and `None` when the caller still
/// has to resume the guard state.
///
/// Shared by both CALL_ASSEMBLER completions — the native back-to-back
/// blackhole hook below and the wasm in-guest deopt helper
/// (`wasm_ca_resume_deopt`) — so the two cannot drift apart on which walk
/// outcomes are replay-safe.
fn ca_complete_after_bridge_walk(ca_adopted_frame: usize, callee_frame: usize) -> Option<i64> {
    // raise_continue_running_normally parity (pyjitpl.py +
    // warmspot.py:970-983): the CA bridge walk committed its end-of-walk
    // state into the live callee frame and the frame adopted it. The walk
    // already executed the resumed region's effects concretely, so a
    // guard-state resume would re-apply them over the advanced heap
    // (double-execution / stale-value return). Complete the callee from its
    // adopted state: enter already ran in compiled code, so dispatch then
    // `ExecutionContext.leave` — `execute_frame`'s `finally`.
    if ca_adopted_frame != 0 && ca_adopted_frame == callee_frame {
        let frame = unsafe { &mut *(ca_adopted_frame as *mut PyFrame) };
        return match crate::eval::call_assembler_portal_body_result(frame) {
            Ok(result) => Some(result as i64),
            Err(err) => {
                publish_residual_call_error(err);
                Some(0)
            }
        };
    }

    None
}

/// Whether the failing guard's jitdriver has no virtualizable.
///
/// `warmspot.py assembler_call_helper` is built per jitdriver and passes its
/// own `jitdriver_sd` to `handle_fail`, so `resume_in_blackhole` reads that
/// driver's `virtualizable_info`. One helper serves every driver here; the
/// failing guard's `rd_loop_token.outermost_jitdriver_sd` names the same
/// driver. A `generatorentry` callee has no virtualizable.
fn guard_driver_has_no_vable(descr_arc: &std::sync::Arc<dyn majit_ir::Descr>) -> bool {
    let (driver, _) = crate::eval::driver_pair();
    descr_arc
        .as_fail_descr()
        .and_then(majit_backend::descr_owning_jct)
        .and_then(|token| token.outermost_jitdriver_index)
        .and_then(|idx| driver.shared_meta().jitdriver_has_vinfo(idx))
        .is_some_and(|has_vinfo| !has_vinfo)
}

#[cfg(any(feature = "cranelift", feature = "dynasm"))]
fn jit_blackhole_resume_from_guard(
    descr_addr: usize,
    deadframe: *mut majit_backend::jitframe::JitFrame,
) -> Option<i64> {
    let ca_adopted_frame = CA_WALK_ADOPTED_FRAME.with(|c| c.replace(0));
    let ca_resume_frame = CA_WALK_RESUME_FRAME.with(|c| c.replace(0));

    // Drain the exception `park_jit_pending_error` parked
    // (`unpackiterable_driver`). The prologue stack check is not a
    // producer of that slot: `stack_check_slowpath` publishes through
    // `jit_publish_exception` into `pos_exception`, and
    // `_build_stack_check_slowpath` copies `pos_exc_value` into
    // `jf_guard_exc` before `propagate_exception_path`. Do this before
    // resume setup so a parked driver error is not overwritten by the
    // blackhole walk.
    if let Err(exc) = pyre_interpreter::stack_check::drain_jit_pending_exception() {
        // This callback returns as the result of CALL_ASSEMBLER, whose caller
        // immediately executes GUARD_NO_EXCEPTION.  Publish into the same two
        // exception cells as every raising residual call; merely stashing the
        // PyError for the outer eval loop would let the null call result reach
        // bytecode consumers before that boundary.
        publish_residual_call_error(exc);
        pyre_jit_trace::jitcode_dispatch::fbw_finish_concrete_reset();
        return None;
    }

    if deadframe.is_null() {
        pyre_jit_trace::jitcode_dispatch::fbw_finish_concrete_reset();
        return None;
    }
    // `llmodel.py grab_exc_value`: read `jf_guard_exc`. The slot stays put;
    // `jitframe_trace` is the root across this resume.
    let guard_exc = unsafe { (*deadframe).jf_guard_exc as i64 };
    // `blackhole.py _prepare_resume_from_failure` takes the exception off
    // this fail descr. A leftover residual cell from a nested `list(gen)`
    // that already caught `StopIteration` is not this guard's raise.
    if guard_exc == 0 {
        clear_residual_call_exception();
    }

    // compile.py `resume_in_blackhole(descr, deadframe)`:
    // recover the failed descr from `descr_addr` (`history.py
    // AbstractFailDescr` / `llmodel.py get_latest_descr` is the C-ABI
    // carrier).  The recovery is
    // infallible for live JIT code — `Backend::fail_descr_arc_from_addr`
    // panics if the raw value is not a live `FailDescrCell` pointer,
    // matching RPython's `cpu.get_latest_descr(deadframe)`
    // (warmspot.py assembler_call_helper) which has no failure mode.
    use majit_backend::Backend;
    let (driver, _) = crate::eval::driver_pair();
    let backend = driver.shared_meta().backend();
    let descr_arc = backend.fail_descr_arc_from_addr(descr_addr);
    let descr_fd = descr_arc
        .as_fail_descr()
        .expect("fail_descr_arc_from_addr returned non-FailDescr");
    let descr_id = descr_fd as *const dyn majit_ir::FailDescr as *const () as usize;
    let n_fail_args = descr_fd.fail_arg_types().len();
    // `resume_in_blackhole` reads fail args off the deadframe
    // (`cpu.grab_exc_value` / `get_latest_descr` path in `llmodel.py`).
    // This path has no `DeadFrame` holder; push the jitframe as a GCREF
    // local (`shadowstack.py` `push_stack`) the way `JitFrameDeadFrame`
    // does on the compiled guard-exit arm.
    let fail_arg_root =
        majit_gc::shadow_stack::ShadowRoot::new(majit_ir::GcRef(deadframe as usize));
    let fail0 = {
        let fail_args =
            majit_backend::FailArgSource::from_held_root(&fail_arg_root, descr_fd, n_fail_args);
        if ca_resume_frame != 0 {
            ca_resume_frame as i64
        } else if fail_args.len() > 0 {
            fail_args.get(0)
        } else {
            0
        }
    };

    let jd_index = failing_loop_jitdriver_index(&descr_arc);
    if let Some(result) = ca_complete_after_bridge_walk(ca_adopted_frame, fail0 as usize) {
        return Some(result);
    }

    if majit_metainterp::majit_log_enabled() {
        eprintln!(
            "[blackhole-resume] descr=0x{:x} nvals={}",
            descr_id, n_fail_args,
        );
    }

    // Path 1: rd_numb-based resume (resume.py blackhole_from_resumedata)
    // When rd_numb is present, use ResumeDataDirectReader to decode
    // frame sections precisely, matching RPython blackhole_from_resumedata.
    //
    // `resume_in_blackhole(metainterp_sd, jitdriver_sd, self, deadframe)`
    // is handed the failing descr and reads everything off it:
    // `ResumeGuardDescr.get_resumestorage()` for the `rd_*` pool (shared
    // through `Arc<ResumeStorage>` so blackhole resume reads the same
    // `rd_consts` the GC root walker updates) and the guard's own
    // `fail_arg_types` for the deadframe slot types
    // (`DeadFrameRefRoots`). Both come off the one descr so the
    // storage and the types cannot describe different deadframes.
    if let Some(storage) = majit_metainterp::resume::get_resumestorage(&descr_arc) {
        if majit_metainterp::majit_log_enabled() {
            eprintln!(
                "[blackhole-resume] rd_numb len={} rd_consts len={} raw_deadframe len={}",
                storage.rd_numb().expect("rd_numb").len(),
                storage.rd_consts().unwrap_or(&[]).len(),
                n_fail_args,
            );
        }
        // resume.py:922 storage.rd_consts: the decoder borrows the shared
        // pool; TAGCONST Ref entries stay visible to `walk_rd_consts_refs`.
        // resume.py _prepare_pendingfields(storage.rd_pendingfields):
        // deferred field writes must be replayed before consume_vref_and_vable.
        // blackhole.py `current_exc = _prepare_resume_from_failure(
        // guard_opnum, deadframe)`. `guard_exc` is `cpu.grab_exc_value`
        // (`llmodel.py`) read off this deadframe above, so a
        // GUARD_NO_EXCEPTION / GUARD_EXCEPTION / GUARD_NOT_FORCED failure
        // inside a CALL_ASSEMBLER-entered callee delivers its pending
        // exception to the blackhole resume instead of resuming the
        // no-exception continuation with a NULL result.
        // compile.py `ResumeGuardForcedDescr.handle_fail` fishes the
        // cache `handle_async_forcing` saved via `cpu.get_savedata_ref(deadframe)`.
        let savedata = crate::eval::savedata_from_jitframe(deadframe);
        let mut savedata_slot = [savedata.map_or(0, majit_ir::GcRef::as_usize) as i64];
        let _savedata_root = unsafe {
            majit_metainterp::resume::DeadFrameRefRoots::enter(&mut savedata_slot, |_| {
                savedata.is_some()
            })
        };
        let all_virtuals = if descr_arc.is_guard_forced() && savedata.is_some() {
            majit_metainterp::AllVirtuals::show(majit_ir::GcRef(savedata_slot[0] as usize))
        } else {
            None
        };
        let novable = guard_driver_has_no_vable(&descr_arc);
        let result = blackhole_resume_via_rd_numb(
            storage.rd_numb_ref().expect("rd_numb"),
            storage.rd_consts().unwrap_or(&[]),
            majit_backend::FailArgSource::from(&[] as &[i64]),
            storage.rd_pendingfields(),
            storage.rd_virtuals(),
            guard_exc,
            novable,
            all_virtuals,
            None, // `raw_deadframe` is rooted only by the copy made inside
            Some((fail_arg_root, descr_fd, n_fail_args)),
            true,
        );
        return handle_blackhole_result(result, jd_index);
    }

    // RPython compile.py:701-716 parity: every guard must have rd_numb
    // from capture_resumedata + store_final_boxes_in_guard (resume.py:397).
    // Hitting this path means a guard was compiled without snapshot data.
    //
    // `PropagateExceptionDescr.handle_fail` (compile.py) still has to
    // re-raise: the failure stub stored the exception in `jf_guard_exc`
    // and this function already received it as `guard_exc`. Dropping it
    // and returning no result makes the CALL_ASSEMBLER caller observe a
    // NULL return with no exception set.
    if guard_exc != 0 {
        publish_residual_call_exception(guard_exc as PyObjectRef);
        return Some(0);
    }
    if majit_metainterp::majit_log_enabled() {
        eprintln!(
            "[blackhole-resume] no rd_numb for descr=0x{:x} (force_fn fallback)",
            descr_id,
        );
    }
    None
}

/// RAII guard rooting a single bare `Ref`-carrying `i64` slot across an
/// allocating region. Mirrors the dynasm CA helper's `gc_add_root` over the
/// grabbed guard exception (majit-backend-dynasm `ca_helper`): once the slot is
/// registered the collector forwards `*slot` in place if it moves the object,
/// so the bare carrier stays valid across a hook that may allocate. `register`
/// is a no-op for a null slot (non-exception guards leave `grab_exc_value` 0).
#[cfg(target_arch = "wasm32")]
struct BareRefRoot {
    slot: Option<*mut pyre_object::gc_hook::GCREF>,
}

#[cfg(target_arch = "wasm32")]
impl BareRefRoot {
    fn register(value: &mut i64) -> Self {
        if *value == 0 {
            return Self { slot: None };
        }
        let slot = value as *mut i64 as *mut pyre_object::gc_hook::GCREF;
        let registered = unsafe { pyre_object::gc_hook::try_gc_add_root(slot) };
        Self {
            slot: registered.then_some(slot),
        }
    }
}

#[cfg(target_arch = "wasm32")]
impl Drop for BareRefRoot {
    fn drop(&mut self) {
        if let Some(slot) = self.slot {
            pyre_object::gc_hook::try_gc_remove_root(slot);
        }
    }
}

/// `blackhole.py _exit_frame_with_exception`:
///
/// ```python
/// e = cast_opaque_ptr(GCREF, e)
/// raise ExitFrameWithExceptionRef(e)
/// ```
///
/// Upstream hands the value on as an opaque GCREF and every later
/// classification runs through a real class lookup.  Pyre instead reads a
/// `#[repr(u8)]` `ExcKind` tag out of the object and feeds it to
/// `kind_from_exc`, a wildcard-free match the compiler may lower to a
/// bounds-check-free jump table — so a word that is not a `W_BaseException`
/// becomes an indirect branch to an address derived from whatever byte sits
/// at the tag offset.  `w_exception_kind_checked` restores the class check in
/// front of that read; a value that fails it names itself here instead.
fn exit_frame_exception_ref(
    exc_value: i64,
    site: &str,
    context: impl FnOnce() -> String,
) -> pyre_interpreter::PyError {
    let obj = exc_value as PyObjectRef;
    if pyre_interpreter::error::is_pyerror_object(obj)
        || unsafe { pyre_object::interp_exceptions::w_exception_kind_checked(obj) }.is_some()
    {
        // `pyopcode.py handle_asynchronous_error`: the low-level
        // MemoryError singleton becomes `OperationError(w_MemoryError,
        // w_None)`. Other exception-cell words keep their carrier domain.
        return pyre_interpreter::pyerror_from_rpyexc_value(obj);
    }
    if obj.is_null() {
        return pyre_interpreter::PyError::new(
            pyre_interpreter::PyErrorKind::RuntimeError,
            "blackhole exception (null exc_value)",
        );
    }
    reject_non_exception_channel_value(obj, site, context)
}

/// Report a value that reached an exception channel without being a
/// `W_BaseException`, and abort.
///
/// Never returns: the caller is about to classify the value by its `ExcKind`
/// tag, and there is no correct classification for a value that has no tag.
/// Name lookups through `ob_type` / `w_class` are intentionally omitted —
/// an aligned word is not a live type, and following one is how this
/// reporter SIGSEGVed after already printing the header dump.
fn reject_non_exception_channel_value(
    obj: PyObjectRef,
    site: &str,
    context: impl FnOnce() -> String,
) -> ! {
    // Nothing has been read out of `obj` yet, and this function only runs for a
    // value already known not to be a `W_BaseException` — a small integer or an
    // address at the end of a mapping reaches here too, and every read below
    // can fault. Emit the pointer first so that a fault still leaves evidence.
    //
    // Every line goes through the interpreter's own fd-2 seam, not `eprintln!`:
    // the wasm guest has no process stderr, so an `eprintln!` here is a silent
    // sink and this reporter — whose only job is producing evidence before the
    // abort — would leave nothing but the panic string on the one backend where
    // the value is hardest to reconstruct.
    pyre_interpreter::host_seam::emit_stderr(
        format!("[jit][BUG] {site}: not a W_BaseException: obj={obj:p}\n").as_bytes(),
    );
    // Then the raw header, before touching anything reached *through* it: if
    // `ob_type` is itself garbage the name lookup below faults, and then this
    // line is all the evidence there is.
    let tag = unsafe { pyre_object::interp_exceptions::w_exception_kind_byte(obj) };
    let words = unsafe { std::slice::from_raw_parts(obj as *const u64, 4) };
    pyre_interpreter::host_seam::emit_stderr(
        format!(
            "[jit][BUG] {site}: obj={obj:p} tag_byte={tag} \
             words=[{:#018x} {:#018x} {:#018x} {:#018x}]\n",
            words[0], words[1], words[2], words[3],
        )
        .as_bytes(),
    );
    // Second line, and only now: the context may probe words of unproven
    // provenance, so the header above must already be out.
    pyre_interpreter::host_seam::emit_stderr(
        format!("[jit][BUG] {site}: context: {}\n", context()).as_bytes(),
    );
    // Do not follow `ob_type` / `w_class`. Alignment is not a type proof —
    // a reused nursery word that happens to be 8-aligned still faults
    // `type_name_of` / `w_type_get_name`.
    panic!(
        "{site}: exception channel value is not a W_BaseException \
         (obj={obj:p} tag_byte={tag} \
         words=[{:#018x} {:#018x} {:#018x} {:#018x}])",
        words[0], words[1], words[2], words[3]
    );
}

/// `pyframe.py execute_frame`'s exit sequence for a frame a blackhole
/// resumed into and has now finished: `executioncontext.return_trace` then
/// `ExecutionContext.leave` (`leaveframe_trace`, then the frame-chain half).
///
/// Hands back `w_exitvalue` at its live address: both hooks run
/// application-level Python and may move the recovered nursery frame and
/// the exit value.  A hook that raises replaces the body's result, while
/// the chain half still runs (`execute_frame`'s nested `try`/`finally`).
///
/// The hooks run only when this blackhole level owns that `finally`:
/// an inlined / recursive-portal frame (`nextblackholeinterp` was Some),
/// or the terminal CALL_ASSEMBLER door (`handle_blackhole_result`).
/// The terminal level of an interpreter-bracketed portal still sits
/// inside `portal_activation_bracketed`, which runs the same pair
/// (`PyFrame.execute_frame`: one `return_trace` + one `leave` per frame).
///
/// The hooks run only when the recovered red is the open scope or is on
/// the unforced EC chain; a garbage red is not dereferenced.
fn leave_resumed_blackhole_frame(
    frame: &majit_metainterp::blackhole::BlackholeInterpreter,
    got_exception: bool,
    w_exitvalue: PyObjectRef,
    run_execute_frame_hooks: bool,
) -> PyResult {
    let recovered = frame.virtualizable_ptr as *mut PyFrame;
    if recovered.is_null() {
        return Ok(w_exitvalue);
    }
    if !run_execute_frame_hooks {
        return Ok(w_exitvalue);
    }
    let ec =
        pyre_interpreter::call::getexecutioncontext() as *mut pyre_interpreter::PyExecutionContext;
    if ec.is_null() {
        return Ok(w_exitvalue);
    }
    let open = unsafe { pyre_interpreter::executioncontext::vref_referent((*ec).topframeref()) };
    let is_open = std::ptr::eq(open, recovered);
    if !is_open && !frame_is_on_unforced_ec_chain(ec, recovered) {
        return Ok(w_exitvalue);
    }
    let roots = pyre_object::gc_roots::push_roots();
    let frame_slot = roots.pin_roots(&[recovered as PyObjectRef, w_exitvalue]);
    let exit_slot = frame_slot + 1;
    let recovered = roots.get(frame_slot) as *mut PyFrame;
    let exit = roots.get(exit_slot);
    let mut hook_err: Option<pyre_interpreter::PyError> = None;
    let mut hook_err_slot = None;
    match unsafe { (*ec).return_trace(recovered, exit) } {
        Ok(_) => {}
        Err(mut err) => {
            hook_err_slot = Some(err.pin(&roots));
            hook_err = Some(err);
        }
    }
    let recovered = roots.get(frame_slot) as *mut PyFrame;
    let exit = roots.get(exit_slot);
    let return_trace_raised = hook_err.is_some();
    match unsafe { (*ec).leaveframe_trace(recovered, exit) } {
        Ok(_) => {}
        Err(mut err) => {
            hook_err_slot = Some(err.pin(&roots));
            hook_err = Some(err);
        }
    }
    let recovered = roots.get(frame_slot) as *mut PyFrame;
    let chain_got_exception = got_exception || return_trace_raised;
    let open = unsafe { pyre_interpreter::executioncontext::vref_referent((*ec).topframeref()) };
    if std::ptr::eq(open, recovered) {
        // `leave(frame)` is given the current top. The recovered red is that
        // frame, so run the chain half in full.
        leave_compiled_frame_chain(recovered, chain_got_exception);
    } else if frame_is_on_unforced_ec_chain(ec, recovered) {
        // Not the open scope. `leave` must not rewrite `topframeref` or it
        // would drop an inlined callee still sitting there.
        // `handle_operation_error` marks a frame left by a no-handler
        // exception; a return already executed the RETURN_VALUE flags store,
        // and a yield stores nothing.
        if got_exception {
            unsafe { (*recovered).set_frame_finished_execution(true) };
        }
    }
    if let (Some(mut err), Some(slot)) = (hook_err, hook_err_slot) {
        err.reload(&roots, slot);
        Err(err)
    } else {
        Ok(roots.get(exit_slot))
    }
}

/// Walk `topframeref` / `f_backref` without forcing, the way
/// `executioncontext.py` moves those slots (no parens) rather than
/// `frame.f_backref()`.
fn frame_is_on_unforced_ec_chain(
    ec: *mut pyre_interpreter::PyExecutionContext,
    frame_ptr: *mut PyFrame,
) -> bool {
    let mut cur = unsafe { pyre_interpreter::executioncontext::vref_referent((*ec).topframeref()) };
    // ExecutionContext.enter/leave (executioncontext.py) maintain a chain
    // ending at null, not a fixed-depth window. A recovered ancestor may be
    // arbitrarily far below the open scope when the recursion limit is raised.
    while !cur.is_null() {
        if std::ptr::eq(cur, frame_ptr) {
            return true;
        }
        cur = unsafe { pyre_interpreter::executioncontext::vref_referent((*cur).f_backref) };
    }
    false
}

/// `executioncontext.py ExecutionContext.leave`'s frame-chain half for a frame
/// resumed by the blackhole interpreter after compiled code has gone away.
///
/// It closes a scope whose `enter` ran somewhere the interpreter's `leave`
/// never reaches, once the compiled frame is gone.  That is what makes this a
/// narrower recovery operation than `leave` itself:
///
/// * The identity guard. `leave` reads `frame_vref` off `topframeref` and
///   forces it; that word only names this frame while its scope is the open
///   one. A walk that materialised an inlined callee can leave a different vref
///   there, and the caller has no other way to find out.
/// * No force OF THIS FRAME'S OWN VREF. The guard has already established that
///   `frame_vref` resolves to this frame, so `leave`'s `frame_vref()` has
///   nothing left to materialize, and forcing a vref that was finished with the
///   NULL form is exactly what `force_pyframe_vref` refuses — measured as
///   `InvalidVirtualRef: frame-chain vref forced after its frame died` on
///   `exception_escape_inlined_midframe_tb_node` and
///   `exception_try_call_inlined_callee_raise`.
///
/// That measurement scoped only the `frame_vref()` half.  This bullet used to
/// carry a third one extending it to the caller — "reached through
/// `vref_referent` rather than `get_f_back`, which forces, for the same
/// reason" — and the reason does not carry: see below.  Both fixtures named
/// above pass with the caller force restored.
///
/// The caller, then, is reached with the force — `f_back =
/// frame.f_backref()`, parens included, i.e. [`PyFrame::get_f_back`].  That
/// force is NOT covered by the argument above: the identity guard establishes
/// something about `frame_vref`, and nothing about `f_backref`.  Reading the
/// caller with the non-forcing `vref_referent` answers NULL whenever the caller
/// is a still-virtual inlined frame, and NULL is then taken for "no caller", so
/// the caller is neither materialised nor marked escaped.  `force_pyframe_vref`
/// (`eval.rs`) states the invariant that breaks: a leaving frame that escaped
/// "marks the caller escaped so its own leave does the same", and the state that
/// reaches its refusal "requires that propagation to have been skipped".  With
/// the propagation skipped, `walker_ec_leave`'s unescaped arm records the NULL
/// form of `VIRTUAL_REF_FINISH`, which leaves the caller's vref at
/// `virtual_token == TOKEN_NONE` with `forced == NULL` — the invalid state
/// `virtualref.py` names `InvalidVirtualRef`.  Reading the escaped callee's
/// `f_back` afterwards then aborts the process, a non-unwinding panic:
/// measured on a residual callee whose frame escapes into a traceback and which
/// returns NORMALLY under an inlined caller.
///
fn leave_compiled_frame_chain(frame_ptr: *mut PyFrame, got_exception: bool) {
    let ec =
        pyre_interpreter::call::getexecutioncontext() as *mut pyre_interpreter::PyExecutionContext;
    if ec.is_null() {
        return;
    }
    let frame_vref = unsafe { (*ec).topframeref() };
    if !std::ptr::eq(
        pyre_interpreter::executioncontext::vref_referent(frame_vref),
        frame_ptr,
    ) {
        return;
    }
    // executioncontext.py `leave`: a guard-failure blackhole resumes
    // inside a frame whose `enter` already ran in compiled code. Advancing to
    // `nextblackholeinterp` therefore has to close that still-open scope. The
    // resume-data frame chain itself is not the application frame chain, and
    // releasing a BlackholeInterpreter does not restore `topframeref`.
    unsafe {
        // `handle_operation_error` marks a frame left by a no-handler
        // exception; a return already executed the RETURN_VALUE flags store,
        // and a yield stores nothing.
        if got_exception {
            (*frame_ptr).set_frame_finished_execution(true);
        }
        (*ec).set_topframeref((*frame_ptr).f_backref);
        if (*frame_ptr).escaped() || got_exception {
            // `f_back = frame.f_backref()` — with the parens, so an inlined
            // caller that is still virtual is materialised here rather than
            // read as absent.  The mark is what makes the caller's own leave
            // record the non-NULL `VIRTUAL_REF_FINISH`; skipping it strands the
            // caller's vref in the state `force_pyframe_vref` aborts on.
            let f_back = (*frame_ptr).get_f_back();
            if !f_back.is_null() {
                (*f_back).mark_as_escaped();
            }
        }
    }
}

/// `pyframe.py execute_frame`'s `finally: ec.leave(self, ...)` for a frame
/// whose portal call returned into a guard that then failed.
///
/// Upstream's merge point sits on `PyFrame.dispatch`, so the frame that made
/// the recursive portal call is `execute_frame`, and a guard failing behind the
/// CALL_ASSEMBLER resumes a blackhole frame that still runs that `finally`.
/// pyre's portal is `execute_frame` itself: the trace records the `enter` ahead
/// of the call and the `leave` behind `GUARD_NOT_FORCED`
/// (`record_ec_leave_frame_chain`), and the resume data names only the caller.
/// A failing `GUARD_NOT_FORCED` therefore resumes past a `leave` nothing runs,
/// with the returned frame still in `topframeref`.
///
/// Such a frame is recognised by what it is not: it sits above every frame
/// this resume rebuilds, and it has finished executing.  A frame an inlined
/// call entered and the snapshot still holds open is one of the rebuilt frames;
/// one that is neither is left alone.
fn leave_frames_handed_to_portal_call(
    bh: &majit_metainterp::blackhole::BlackholeInterpreter,
    got_exception: bool,
) {
    let ec =
        pyre_interpreter::call::getexecutioncontext() as *mut pyre_interpreter::PyExecutionContext;
    if ec.is_null() {
        return;
    }
    let resumed = |frame: *mut PyFrame| {
        let mut current = Some(bh);
        while let Some(interp) = current {
            if std::ptr::eq(interp.virtualizable_ptr as *mut PyFrame, frame) {
                return true;
            }
            current = interp.nextblackholeinterp.as_deref();
        }
        false
    };
    // The exception the guard grabbed belongs to the innermost call alone.
    let mut got_exception = got_exception;
    loop {
        let top = unsafe { pyre_interpreter::executioncontext::vref_referent((*ec).topframeref()) };
        if top.is_null() || resumed(top) || !unsafe { (*top).frame_finished_execution() } {
            return;
        }
        leave_compiled_frame_chain(top, got_exception);
        got_exception = false;
    }
}

/// The escape-propagation arm of `ExecutionContext.leave`, for the portal
/// activation whose chain restore is emitted by the compiled trace.
///
/// `record_ec_leave_frame_chain` owns the `topframeref` restore after
/// CALL_ASSEMBLER returns.  This is the independent half of the same
/// upstream `finally`.  A frame that escaped (or raised) forces and marks
/// its caller so a later `f_back` walk cannot reach a caller virtual
/// reference that was finished unforced.
pub(crate) fn propagate_portal_frame_escape(frame: *mut PyFrame, got_exception: bool) {
    if frame.is_null() {
        return;
    }
    unsafe {
        if (*frame).escaped() || got_exception {
            // `ExecutionContext.leave`: `f_back = frame.f_backref()`; the
            // call forces a still-virtual caller before marking it escaped.
            let f_back = (*frame).get_f_back();
            if !f_back.is_null() {
                (*f_back).mark_as_escaped();
            }
        }
    }
}

/// `resume.py` `blackhole_from_resumedata` indexes `jitcodes[jitcode_pos]`.
/// Python jitcodes with `abort()` cannot be blackhole-dispatched
/// (`has_abort` is pyre-only). A helper body still carries `abort()` on
/// unlowered branches; `blackhole.py` `_resume_mainloop` runs that jitcode
/// from the guard, and `bhimpl_abort` raises only if reached.
pub(crate) fn resolve_jitcode_for_blackhole(
    jitcode_index: i32,
    pc: i32,
) -> Option<majit_metainterp::resume::ResolvedJitCode<'static>> {
    if pc < 0 {
        return None;
    }
    let op_live = pyre_jit_trace::state::blackhole_control_opcodes().0 as u8;
    let pyjitcode = pyre_jit_trace::state::pyjitcode_for_jitcode_index(jitcode_index)?;
    // Capture-time `helper_resume_reaches_blocker` treats a reachable
    // `abort` as a blocker, so a numbered helper section never resumes
    // at a pc that can reach one. Refusing the whole helper section here
    // would collapse deopt onto the caller's CALL and re-run the helper.
    if pyjitcode.has_abort_opcode()
        && !pyre_jit_trace::state::jitcode_is_transparent_helper(jitcode_index)
    {
        return None;
    }
    // A published resume frame carries a decodable JitCode `-live-`
    // coordinate. An unrepresentable frame declines this blackhole path.
    if !pyjitcode.jitcode.can_decode_live_vars(pc as usize, op_live) {
        return None;
    }
    let resolved_pc = pc as usize;
    Some(
        majit_metainterp::resume::ResolvedJitCode::new(pyjitcode.jitcode.clone(), resolved_pc)
            .with_virtualizable_stack_base(pyjitcode.metadata.stack_base),
    )
}

/// resume.py blackhole_from_resumedata parity:
/// Decode rd_numb via ResumeDataDirectReader, build blackhole chain,
/// run _run_forever.
pub fn blackhole_resume_via_rd_numb<'df>(
    rd_numb: &majit_ir::NumberingRef,
    rd_consts: &[majit_ir::Const],
    deadframe: majit_backend::FailArgSource<'df>,
    rd_guard_pendingfields: Option<&[majit_ir::GuardPendingFieldEntry]>,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    guard_exc: i64,
    // compile.py `vinfo = self.jitdriver_sd.virtualizable_info`: a novable
    // jitdriver (jd1 `unpackiterable_driver`) has `vinfo=None`, so its resume
    // data carries no vable section. Decoding with the (jd0) vinfo would try to
    // consume a phantom vable and dereference garbage; a novable resume passes
    // `None` for both the vinfo and the per-frame virtualizable handle.
    novable: bool,
    // compile.py — the cache `handle_async_forcing` already
    // materialized, when this resume is the GUARD_NOT_FORCED that follows a
    // force. `None` for every other guard.
    all_virtuals: Option<(Vec<i64>, Vec<i64>)>,
    // The caller's own rooting of the `deadframe` slice it passed, when it has
    // one. It covers the same window as `deadframe_roots` below and must end at
    // the same point, so the caller hands ownership over instead of holding it
    // across this call: a caller-side scope would stay registered for the whole
    // forward run.
    caller_deadframe_roots: Option<majit_metainterp::resume::DeadFrameRefRoots>,
    // `llmodel.py` GCREF local for a jitframe deadframe, plus the descr
    // used to rebuild `FailArgSource` after the root is moved in. Dropped
    // with `caller_deadframe_roots` after the last TAGBOX read, before
    // `bh.run()` (`blackhole.py` `resume_in_blackhole`).
    held_deadframe_root: Option<(
        majit_gc::shadow_stack::ShadowRoot,
        &'df dyn majit_ir::FailDescr,
        usize,
    )>,
    // Terminal `DoneWithThisFrame` / unhandled exception: CALL_ASSEMBLER
    // (`handle_blackhole_result`) owns `execute_frame`'s hooks; an
    // interpreter-bracketed portal still runs them in
    // `portal_activation_bracketed`. Inlined levels always own the hooks.
    terminal_owns_execute_frame_hooks: bool,
) -> BlackholeResult {
    let deadframe = if let Some((ref root, descr, n)) = held_deadframe_root {
        majit_backend::FailArgSource::from_held_root(root, descr, n)
    } else {
        deadframe
    };
    // Same window as `handle_fail`, for every blackhole resume including the
    // CALL_ASSEMBLER caller: the decode below rebuilds virtuals through the
    // blackhole allocator while the grabbed exception is still only a bare
    // pointer with no deadframe root behind it.
    let guard_exc_root = majit_metainterp::blackhole::GuardExcRoot::park(guard_exc);

    use majit_metainterp::resume;

    // `blackhole.py` `resume_in_blackhole` uses
    // `metainterp_sd.blackholeinterpbuilder`. `borrow_mut` only for
    // acquire/release and chain construction; `bh.run()` drops it so a
    // nested resume pops another interpreter off the same builder.
    let (driver, driver_vinfo) = crate::eval::driver_pair();
    let staticdata = std::sync::Arc::clone(&driver.shared_meta().staticdata);
    let release_bh_rd = |bh: Box<majit_metainterp::blackhole::BlackholeInterpreter>| {
        // SAFETY: GIL held; the guard is a statement temporary that recycles the interpreter after the run and no other builder guard is live.
        unsafe { staticdata.blackholeinterpbuilder.borrow_mut() }.release_interp(bh);
    };

    // `resume.py` `blackhole_from_resumedata` indexes `jitcodes[jitcode_pos]`,
    // the list `blackhole.py` `resume_in_blackhole` passes
    // (`MetaInterpStaticData.jitcodes` from `CodeWriter.make_jitcodes`).
    // `novable` only means this stream has no vable section.
    let resolve_jitcode = resolve_jitcode_for_blackhole;

    // resume.py `cpu.get_int_value(deadframe, i)`: values stay in
    // `jf_frame[]`. `jitframe_trace` walks the Ref slots. A host copy
    // is not a deadframe.

    // resume.py _prepare_virtuals: convert RdVirtualInfo → VirtualInfo
    // for lazy materialization in getvirtual_ptr/getvirtual_int.
    let count = deadframe.len() as i32;
    let rd_virtuals_converted: Option<Vec<resume::VirtualInfo>> = rd_virtuals.map(|rd_virts| {
        let num_virtuals = rd_virts.len();
        rd_virts
            .iter()
            .map(|rd| resume::rd_virtual_to_virtual_info(rd, rd_consts, count, num_virtuals))
            .collect()
    });
    let rd_virtuals_slice = rd_virtuals_converted.as_deref();

    // resume.py blackhole_from_resumedata:
    // ResumeDataDirectReader decodes rd_numb, builds BH chain.
    // compile.py:990 parity: vinfo = self.jitdriver_sd.virtualizable_info —
    // read the active driver's cached Arc instead of rebuilding a fresh
    // VirtualizableInfo, so a single VirtualizableInfo identity is shared
    // with tracing, setup_bridge_sym, and the guard-failure recovery
    // consumers. resume.py vrefinfo = metainterp_sd.virtualref_info —
    // hand the metainterp's own VRefInfo through so consume_virtualref_info
    // can decode JIT_VIRTUAL_REF handles. resume.py ginfo is currently
    // unused in pyre (no greenfield_info installed on the driver).
    let vinfo_dyn: &dyn resume::VirtualizableInfo = driver_vinfo.as_ref();
    // A novable driver's resume data has no vable section; pass no vinfo so the
    // decoder skips `consume_vable_info` entirely.
    let vinfo_arg: Option<&dyn resume::VirtualizableInfo> =
        if novable { None } else { Some(vinfo_dyn) };
    let vrefinfo = driver.shared_meta().virtualref_info();
    let vrefinfo_dyn: &dyn resume::VRefInfo = &vrefinfo;
    let allocator = crate::eval::PyreBlackholeAllocator;
    // resume.py `self.metainterp_sd.liveness_info` — the one pool, for
    // every driver. A novable drain frame's `-live-` markers carry offsets
    // baked at extraction into the build-time byte stream; those bytes are the
    // prefix of this buffer (`Assembler::resuming_build_time_liveness`), so a
    // baked offset and a runtime-interned one address the same space and no
    // per-driver pick is needed. Snapshot once per call so the slice outlives
    // ResumeDataDirectReader.
    let all_liveness = pyre_jit_trace::state::liveness_info_snapshot();
    // `borrow_mut` only for `blackhole_from_resumedata` chain construction;
    // `bh.run()` below must not hold it.
    let bh = {
        // SAFETY: GIL held; the guard is dropped before bh.run() and no other builder guard is live.
        let mut builder = unsafe { staticdata.blackholeinterpbuilder.borrow_mut() };
        builder.debug_assert_cpu(driver.shared_meta().blackhole_cpu());
        resume::blackhole_from_resumedata_with(
            &mut builder,
            resolve_jitcode,
            rd_consts,
            &all_liveness,
            deadframe.clone(),
            rd_virtuals_slice,      // rd_virtuals
            rd_guard_pendingfields, // rd_guard_pendingfields
            Some(vrefinfo_dyn), // resume.py blackhole_from_resumedata metainterp_sd.virtualref_info
            vinfo_arg, // resume.py blackhole_from_resumedata self.jitdriver_sd.virtualizable_info
            None,      // resume.py blackhole_from_resumedata greenfield_info unused in pyre
            all_virtuals, // resume.py blackhole_from_resumedata GUARD_NOT_FORCED cache
            &allocator,
            rd_numb,
        )
    };

    let (mut bh, virtualizable_ptr) = bh;

    // resume.py: virtualizable_ptr was read by consume_vable_info
    // from the vable section. A novable driver's resume data has no
    // vable section (`vinfo_arg` is None above), so the identity pointer
    // stays 0. vable opcodes in an inlined callee still run:
    // `blackhole.py` `bhimpl_setarrayitem_vable_r` uses
    // `fdescr.get_vinfo()` (TYPE vinfo), not the current driver.
    if !novable {
        if virtualizable_ptr != 0 {
            bh.virtualizable_ptr = virtualizable_ptr;
        } else if deadframe.len() > 0 {
            // Fallback for guards without vable section.
            bh.virtualizable_ptr = deadframe.get(0);
        }
    } else {
        bh.virtualizable_ptr = 0;
    }
    // Inlined callees keep operand slots in the MIFrame register file
    // (`pyjitpl.py get_list_of_active_boxes`). `consume_one_section`
    // restores those registers; `bhimpl_jit_merge_point` then
    // recursive-portals (`bhimpl_recursive_call_r`) and the portal
    // reads the HEAP frame (`pyframe.py popvalue`). Bridge resume
    // already overlays stream slots (`reconstruct_inline_recipe`
    // `overlay_stream_ref_slots`). Do the same for the guard's own
    // frame and every inner BH section before `_run_forever`. A
    // single-frame portal is that guard frame (`nextblackholeinterp`
    // is None); skipping it leaves BINARY_SUBTRACT to pop locals
    // off an empty merge-point stack (`consume_boxes` /
    // `write_from_resume_data_partial`).
    {
        let mut interp: Option<&majit_metainterp::blackhole::BlackholeInterpreter> = Some(&bh);
        let mut innermost = true;
        while let Some(cur) = interp {
            if innermost || cur.nextblackholeinterp.is_some() {
                if let Some(jc) = cur.jitcode.try_index() {
                    pyre_jit_trace::state::sync_inlined_bh_section_heap_frame(
                        jc as i32,
                        cur.position as i32,
                        &cur.registers_i,
                        &cur.registers_r,
                        &cur.registers_f,
                    );
                }
            }
            innermost = false;
            interp = cur.nextblackholeinterp.as_deref();
        }
    }
    bh.virtualizable_info = crate::eval::get_virtualizable_info();
    // Last read of `deadframe`.  `blackhole_from_resumedata` has copied every
    // live value into the blackhole register banks, which the collector reaches
    // through their own root source (`walk_bh_regs`), so the off-heap copy is
    // dead from here on.  Release its roots BEFORE the forward run: `bh.run()`
    // executes the whole remainder of the resumed frame — for a module-level
    // frame that is the rest of the program — and every `Ref` cell left
    // registered pins the object it happened to hold at the guard, whether or
    // not the resumed code still uses it.  A `for v in gen(): break` leaves the
    // abandoned generator in such a cell, so it is never collected and its
    // `finally` never runs.  `blackhole.py resume_in_blackhole` ends
    // `deadframe`'s live range at `_prepare_resume_from_failure`, before
    // `_run_forever`, for the same reason.
    // Snapshot `{deadframe:x?}` for the exception-propagation dump: that
    // format runs after `bh.run()`, past this drop.
    let deadframe_debug = format!("{deadframe:x?}");
    drop(deadframe);
    drop(caller_deadframe_roots);
    drop(held_deadframe_root);
    // resume.py builds the caller chain (`nextblackholeinterp`)
    // but does not set the virtualizable-info handle on each frame.  pyre
    // stores the vinfo per-`BlackholeInterpreter` (RPython reads it from
    // the field descriptor `blackhole.py fielddescr.get_vinfo()`, a
    // global), so every caller frame that runs a vable opcode after the
    // innermost frame returns to it needs the same handle.  Propagate it
    // down the whole chain, mirroring the forward-exec inheritance
    // `self.virtualizable_info = parent.virtualizable_info` performed when
    // a frame enters a callee.
    let jitdrivers_sd =
        pyre_jit_trace::state::python_portal_bh_jitdrivers_sd(&driver.shared_meta().staticdata);
    {
        let vinfo = bh.virtualizable_info;
        let mut current = Some(&mut *bh);
        while let Some(frame) = current {
            frame.virtualizable_info = vinfo;
            // `blackhole.py handle_exception_in_frame` has no traceback hook.
            frame.record_caught_exception = None;
            // Upstream resolves `jitdrivers_sd[jdindex]` through
            // `self.builder.metainterp_sd` (blackhole.py:1079, :1096), so every
            // frame of a chain shares one table.  `BlackholeInterpBuilder`
            // carries that snapshot and `acquire_interp` hands it out, but this
            // path derives the entry from the innermost frame's own jitcode and
            // so cannot seed the builder before `blackhole_from_resumedata`
            // acquires the chain.  Publish it to every frame instead: any frame
            // above the bottom one reaches `bhimpl_jit_merge_point`'s
            // recursive-portal branch, which indexes the table directly.
            frame.jitdrivers_sd = std::sync::Arc::clone(&jitdrivers_sd);
            current = frame.nextblackholeinterp.as_deref_mut();
        }
    }

    // Portal red-arg registers (`pypy/module/pypyjit/interp_jit.py
    // reds = ['frame', 'ec']`) are filled per-frame by
    // `consume_one_section` from each section's `-live-` op
    // (`_prepare_next_section`). RPython's vable bytecodes use that live
    // frame red directly. Pyre's blackhole vable handlers address
    // `BlackholeInterpreter::virtualizable_ptr`, so bind that cache from
    // EACH frame's own red. An inlined callee (`nextblackholeinterp` is
    // the caller) must have its own PyFrame. A helper body and a
    // codeless continuation (`ctor_continuation`, `OperatorTail`) are
    // `from_core_degenerate` and keep `portal_frame_reg` at `u16::MAX` —
    // `convert_and_run_from_pyjitpl`
    // copies that level with no virtualizable. The outermost keeps the
    // jitdriver virtualizable when the red is absent.
    {
        let mut current = Some(&mut *bh);
        let mut frame_index = 0usize;
        let mut jitdriver_vable = 0i64;
        while let Some(frame) = current {
            let has_caller = frame.nextblackholeinterp.is_some();
            if majit_metainterp::bh_debug_enabled() {
                let raw_code =
                    pyre_jit_trace::state::raw_code_for_jitcode_index(frame.jitcode.index() as i32);
                let qualname = raw_code
                    .map(|raw| unsafe { &*raw }.qualname.as_str())
                    .unwrap_or("<null>");
                let py_pc = pyre_jit_trace::py_coord::containing_py_pc_for_jitcode_pc_public(
                    frame.jitcode.index() as i32,
                    frame.position as i32,
                );
                eprintln!(
                    "[bh-chain] frame={frame_index} jitcode={} qualname={qualname} position={} py_pc={py_pc:?}",
                    frame.jitcode.index(),
                    frame.position,
                );
            }
            if let Some(jitcode_index) = frame.jitcode.try_index() {
                let (frame_reg, _) =
                    pyre_jit_trace::state::portal_red_regs_at(jitcode_index as i32);
                if majit_metainterp::bh_debug_enabled() {
                    eprintln!(
                        "[bh-chain] frame={frame_index} jitcode={jitcode_index} \
                         frame_reg={frame_reg} registers_r={:x?}",
                        frame.registers_r,
                    );
                }
                let own = if frame_reg != u16::MAX {
                    frame
                        .registers_r
                        .get(frame_reg as usize)
                        .copied()
                        .unwrap_or(0)
                } else {
                    0
                };
                if has_caller {
                    if frame_reg == u16::MAX {
                        // A level with no Python frame red (helper or
                        // codeless continuation) is not a Python frame
                        // level; the jitdriver virtualizable
                        // `consume_vable_info` handed it belongs to the
                        // outermost section, and keeping it would close
                        // that frame's execution scope when the level
                        // returns (`blackhole.py` `_resume_mainloop`: only
                        // MIFrame levels with a PyFrame leave it).
                        if frame.virtualizable_ptr != 0 {
                            jitdriver_vable = frame.virtualizable_ptr;
                        }
                        frame.virtualizable_ptr = 0;
                    } else if own == 0 {
                        panic!(
                            "blackhole inner section jitcode={jitcode_index} \
                             has no callee frame red at portal_frame_reg={frame_reg}; \
                             consume_one_section (resume.py) writes that register \
                             from the section -live- R-bank"
                        );
                    } else {
                        frame.virtualizable_ptr = own;
                    }
                } else if own != 0 {
                    frame.virtualizable_ptr = own;
                } else if frame.virtualizable_ptr == 0 {
                    frame.virtualizable_ptr = jitdriver_vable;
                }
            }
            current = frame.nextblackholeinterp.as_deref_mut();
            frame_index += 1;
        }
    }

    leave_frames_handed_to_portal_call(&bh, guard_exc != 0);

    // Opcode-entry / `jit_merge_point` resume re-pops
    // `locals_cells_stack_w`. Mid-opcode parents (a nested helper's
    // CALL `-live-`) keep the register section and the vable image
    // `write_from_resume_data_partial` already wrote.
    pyre_jit_trace::state::restore_inner_blackhole_opcode_entry_stack(&mut bh, guard_exc != 0);

    if majit_metainterp::majit_log_enabled() {
        eprintln!("[blackhole-resume] rd_numb path, chain built, running _run_forever",);
    }

    // #326: no rollback snapshot is taken across `bh.run()`.  The blackhole
    // commits every STORE_FAST / operand push to the virtualizable heap frame
    // as it runs forward, and an abort used to restore that frame to the
    // guard snapshot so the interpreter's re-run from the guard resume PC
    // "applied each side effect exactly once".  That reasoning only covered
    // frame-local state: a `print`, a heap store or a user frame the blackhole
    // already executed has no undo, so rewinding re-applied every one of them
    // (`x = [1,2]; <hot loop>; x.append(3); class C: pass` left `[1,2,3,3]`).
    // The only abort that can reach the blackhole at runtime sits on a Python
    // opcode boundary — `abort` is gated out of blackhole dispatch by
    // `PyJitCode::has_abort_opcode`, leaving `abort_permanent` (a whole
    // unsupported opcode) and the two declined-call rejections (whose call
    // never ran) — so the frame the blackhole leaves behind is a valid resume
    // point and the interpreter continues from it.  This is
    // `convert_and_run_from_pyjitpl`'s shape (`blackhole.py`): each
    // frame resumes at its own current pc, never rewound.

    // blackhole.py resume_in_blackhole:
    //   current_exc = _prepare_resume_from_failure(guard_opnum, deadframe)
    //   _run_forever(blackholeinterp, current_exc)
    // `_prepare_resume_from_failure` is `cpu.grab_exc_value(deadframe)`; the
    // live exception is that grab (`guard_exc` / `GuardExcRoot`), not the
    // TLS twin. Compiled `GUARD_EXCEPTION` resets only the backend cells,
    // so the helper zeros `BH_LAST_EXC_VALUE` here.
    // `_resume_mainloop` prologue (blackhole.py): when the guard
    // failure carries a pending exception (GUARD_NO_EXCEPTION /
    // GUARD_EXCEPTION / GUARD_NOT_FORCED → `cpu.grab_exc_value(deadframe)`),
    // hand it to the resumed frame before running any bytecode so an
    // exception guard unwinds to its `catch_exception` handler instead of
    // resuming the no-exception path. `_run_forever` re-offers the exception
    // to each caller in turn (resume_mainloop returns the unhandled exc, the
    // loop advances to nextblackholeinterp), so walk the chain here.
    let current_exc =
        majit_metainterp::blackhole::BlackholeInterpreter::prepare_resume_from_failure(guard_exc);
    if current_exc != 0 {
        loop {
            // `leave_resumed_blackhole_frame` can collect; the park
            // holds the exception's forwarded address, `guard_exc` the
            // pre-move copy.
            let guard_exc = guard_exc_root.get();
            if bh.handle_exception_in_frame(guard_exc) {
                // Handler found in this frame; `position` now points at it.
                // Fall through to the run loop to execute the handler.
                break;
            }
            // blackhole.py no handler here → propagate to the caller.
            let next = bh.nextblackholeinterp.take();
            let jitcode_index = bh.jitcode.try_index().map(|v| v as i32);
            let last_opcode_position = bh.last_opcode_position;
            let run_hooks = next.is_some() || terminal_owns_execute_frame_hooks;
            if let Err(err) =
                leave_resumed_blackhole_frame(&bh, true, pyre_object::w_none(), run_hooks)
            {
                majit_metainterp::blackhole::GUARD_EXC_VALUE
                    .with(|c| c.set(error_carrier_for_publication(err) as i64));
            }
            release_bh_rd(bh);
            match next {
                Some(caller) => {
                    // `blackhole.py _run_forever` records nothing and
                    // passes `current_exc` to `nextblackholeinterp`.
                    bh = caller;
                }
                None => {
                    // blackhole.py:1629 bottommost frame, unhandled →
                    // raise ExitFrameWithExceptionRef(exc).
                    // `pyopcode.py handle_operation_error` is the single
                    // traceback attach; leftover of `raise/r` just reraise.
                    let err = exit_frame_exception_ref(
                        guard_exc_root.get(),
                        "guard_exc propagation",
                        || {
                            format!(
                                "jitcode={jitcode_index:?} \
                                 last_opcode_position={last_opcode_position}"
                            )
                        },
                    );
                    // `guard_exc` is now owned by the typed
                    // `ExitFrameWithExceptionRef` result. A can-raise
                    // residual helper published the same value to both the
                    // backend exception cell and pyre's blackhole adapter;
                    // the guard supplied the former as `guard_exc`, so the
                    // latter must be consumed at this terminal handoff.
                    // RPython has only the deadframe/exception-result
                    // transfer here, not a second TLS owner.
                    majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(0));
                    return BlackholeResult::ExitFrameWithExceptionRef(err);
                }
            }
        }
    }

    // `BH_LAST_EXC_VALUE` stands in for the blackhole interpreter's
    // `exception_last_value` (`blackhole.py`). `resume_in_blackhole` starts
    // the chain with the only exception `_prepare_resume_from_failure`
    // (`cpu.grab_exc_value(deadframe)`) returns, which a non-exception guard
    // leaves null (`pyjitpl.py` `_prepare_exception_resumption`). The backend
    // cell is the CPU's exception state (`_store_exception`) and is not the
    // blackhole's; it is left as is. A `StopIteration` an inner generator
    // call published and compiled `FOR_ITER` already matched would otherwise
    // be re-raised by `bhimpl_abort_permanent` and reported by `generator.py`
    // `_leak_stopiteration`.
    if guard_exc == 0 {
        majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(0));
    }

    // blackhole.py _run_forever parity.
    loop {
        // `_resume_mainloop` can hand an unhandled exception to a suspended
        // caller by setting `got_exception` below. Propagate that state before
        // dispatching the caller: its current position is the normal post-call
        // continuation and the call result is deliberately garbage on raise.
        // Running even one opcode first consumes that garbage as a successful
        // return and replaces the real exception with a secondary TypeError.
        let run_outcome = (!bh.got_exception).then(|| bh.run());
        if let Some(majit_metainterp::blackhole::BhRunOutcome::ContinueRunningNormally(args)) =
            run_outcome
        {
            // `bhimpl_jit_merge_point` raises ContinueRunningNormally on the
            // outermost frame.  Upstream `blackhole.py cleanup_registers`
            // drops `exception_last_value` with that interpreter, so
            // `warmspot.py handle_jitexception` calls `portal_ptr` with a
            // clean exception state.  Pyre's TLS `BH_LAST_EXC_VALUE` twin is
            // written by `publish_residual_call_exception` and stays set when
            // compiled code catches the raise (the except consumes only the
            // backend `_store_exception` cell).  The merge is reached with no
            // unhandled exception, so a value still in those twins is a
            // consumed one.  Drop them here (`clear_residual_call_exception`);
            // do not raise or deliver them.
            clear_residual_call_exception();
            let frame_ptr = bh.virtualizable_ptr as *mut PyFrame;

            let mut red_ref: Vec<PyObjectRef> =
                args.red_ref.iter().map(|&v| v as PyObjectRef).collect();
            // `warmspot.py assembler_call_helper` is per jitdriver. A driver
            // with `virtualizable_info is None` (`hash_driver`, …) has no
            // PyFrame in the reds; inject the recovered vable only when this
            // resume's driver has one. `novable` is `guard_driver_has_no_vable`
            // of the failing descr (`outermost_jitdriver_sd.virtualizable_info`).
            if !novable && red_ref.is_empty() {
                red_ref.push(frame_ptr as PyObjectRef);
            }
            return BlackholeResult::ContinueRunningNormally {
                green_int: args.green_int,
                green_ref: args.green_ref.iter().map(|&v| v as PyObjectRef).collect(),
                green_float: args
                    .green_float
                    .iter()
                    .map(|&v| f64::from_bits(v as u64))
                    .collect(),
                red_int: args.red_int,
                red_ref,
                red_float: args
                    .red_float
                    .iter()
                    .map(|&v| f64::from_bits(v as u64))
                    .collect(),
            };
        }
        if !bh.got_exception && bh.aborted {
            if bh.abort_permanent_bail {
                release_bh_rd(bh);
                return BlackholeResult::BailToInterpreter;
            }
            let position = bh.position;
            let last_opcode_position = bh.last_opcode_position;
            release_bh_rd(bh);
            panic!(
                "blackhole_resume_via_rd_numb: canonical blackhole aborted at \
                 position {position} (last opcode {last_opcode_position})"
            );
        }
        if bh.got_exception {
            // `run()` brackets `exception_last_value` with `push_bh_regs` and
            // pops that bracket on return, so from here the propagating
            // exception lives only in a Rust local — and this block
            // allocates: `leave_resumed_blackhole_frame` and the caller's
            // `handle_exception_in_frame` → `route_to_catch`.  The
            // exception is a nursery object (`w_exception_new_empty` →
            // `alloc_exception_nursery`, `malloc_fixedsize` →
            // `collect_and_reserve`), so that allocation moves it.  An
            // unrooted local keeps the pre-move address, which is what
            // hands `exit_frame_exception_ref` a mapped object of the
            // wrong class.
            // `blackhole.py _run_forever` keeps every interp in the chain
            // — and with it `exception_last_value` — transitively traced for
            // its whole life; root the value across the equivalent window.
            let _exc_roots = pyre_object::gc_roots::push_roots();
            let mut exc_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(bh.exception_last_value as PyObjectRef);
            let exc_value = pyre_object::gc_roots::shadow_stack_get(exc_slot) as i64;
            let next = bh.nextblackholeinterp.take();
            // Same `push_roots` / `pop_roots` window as the exception:
            // `leave_resumed_blackhole_frame` collects, so the frame lives
            // in a rooted slot rather than a copied `virtualizable_ptr`.
            let frame_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(bh.virtualizable_ptr as PyObjectRef);
            let jitcode_index = bh.jitcode.try_index().map(|v| v as i32);
            let last_opcode_position = bh.last_opcode_position;
            let bh_entry_position = bh.entry_position;
            let bh_opcode_at = bh.jitcode.code.get(last_opcode_position).copied();
            let bh_jitcode_name = bh.jitcode.name().to_string();
            // For `BC_RAISE` (`raise/r`) the following byte is the register the
            // exception was read out of, so record which slot of which bank
            // produced the value.
            let bh_raise_reg = bh.jitcode.code.get(last_opcode_position + 1).copied();
            let bh_regs_r_len = bh.registers_r.len();
            // A copy, not a probe: a ref register may hold a raw non-object
            // word (a force token, an erased unboxed buffer), so anything that
            // dereferences these belongs on the failure path only.
            //
            // The copy has to be taken here because `release_bh_rd` below ends
            // the borrow before the diagnostic closure runs, but it is only
            // ever read when `exit_frame_exception_ref` rejects the value, so
            // the same screen decides whether to pay for it. A move between
            // here and the closure does not change the answer: the class of the
            // propagating value is what is being screened.
            let bh_regs_r = if unsafe {
                pyre_object::interp_exceptions::w_exception_kind_checked(exc_value as PyObjectRef)
            }
            .is_none()
            {
                bh.registers_r.clone()
            } else {
                Vec::new()
            };
            let bh_code_window: Vec<u8> = bh
                .jitcode
                .code
                .get(last_opcode_position.saturating_sub(10)..=last_opcode_position + 1)
                .unwrap_or(&[])
                .to_vec();
            // `blackhole.py _run_forever` records nothing: leftover of
            // `raise/r` just reraise, and `handle_operation_error` in the
            // portal jitcode is the single attach.
            bh.virtualizable_ptr = pyre_object::gc_roots::shadow_stack_get(frame_slot) as i64;
            let run_hooks = next.is_some() || terminal_owns_execute_frame_hooks;
            if let Err(err) =
                leave_resumed_blackhole_frame(&bh, true, pyre_object::w_none(), run_hooks)
            {
                exc_slot = pyre_object::gc_roots::shadow_stack_len();
                let _ = pyre_object::gc_roots::pin_root(error_carrier_for_publication(err));
            }
            release_bh_rd(bh);
            // Re-read through the pin: `leave_resumed_blackhole_frame` is
            // an allocation point, so the pinned slot — not the stale
            // local — is the live value from here on.
            let exc_value = pyre_object::gc_roots::shadow_stack_get(exc_slot) as i64;
            let Some(mut caller_bh) = next else {
                let err =
                    exit_frame_exception_ref(exc_value, "blackhole exception propagation", || {
                        format!(
                            "jitcode={jitcode_index:?} name={bh_jitcode_name} \
                             entry_position={bh_entry_position} \
                             last_opcode_position={last_opcode_position} opcode={:?} \
                             operand_reg={bh_raise_reg:?} registers_r.len={bh_regs_r_len} \
                             regs_holding_exception={:?} \
                             code[-10..]={bh_code_window:?} \
                             guard_exc={guard_exc:x} py_pc={:?} entry_py_pc={:?} \
                             deadframe={deadframe_debug} \
                             registers_r={bh_regs_r:x?}",
                            bh_opcode_at,
                            // Which ref registers hold a real
                            // `W_BaseException`: a hit in a slot other than
                            // `operand_reg` means the operand index is wrong,
                            // no hit anywhere means the bank never received
                            // the exception.
                            bh_regs_r
                                .iter()
                                .enumerate()
                                .filter(|(_, v)| unsafe {
                                    pyre_object::interp_exceptions::w_exception_kind_checked(
                                        **v as PyObjectRef,
                                    )
                                    .is_some()
                                })
                                .map(|(i, _)| i)
                                .collect::<Vec<_>>(),
                            jitcode_index.and_then(|index| {
                                pyre_jit_trace::py_coord::containing_py_pc_for_jitcode_pc_public(
                                    index,
                                    last_opcode_position as i32,
                                )
                            }),
                            jitcode_index.and_then(|index| {
                                pyre_jit_trace::py_coord::containing_py_pc_for_jitcode_pc_public(
                                    index,
                                    bh_entry_position as i32,
                                )
                            }),
                        )
                    });
                // `attach_tb` stays true on the way out. This frame's node
                // was attached in the portal jitcode; `handle_exception`
                // clears the flag once a frame is done with it. Clearing
                // it here hands the suppression one frame further: the
                // compiled frame never runs `handle_exception` itself, so
                // the interpreter caller would drop its own node.
                //
                // A residual helper can publish a raise to both exception
                // channels.  Blackhole propagation has consumed its own
                // channel into `ExitFrameWithExceptionRef`; keep the backend
                // cell in sync before the outer interpreter receives it.
                drain_backend_jit_exc();
                return BlackholeResult::ExitFrameWithExceptionRef(err);
            };
            caller_bh.last_opcode_position = caller_bh.position;
            if caller_bh.handle_exception_in_frame(exc_value) {
                bh = caller_bh;
                continue;
            }
            // `leave_resumed_blackhole_frame` can collect; take the pinned
            // value again for the store.
            caller_bh.exception_last_value =
                pyre_object::gc_roots::shadow_stack_get(exc_slot) as i64;
            caller_bh.got_exception = true;
            bh = caller_bh;
            continue;
        }

        // blackhole.py:1632-1644: pass return value to caller by _return_type.
        // `execute_frame`'s exit hooks run on the callee before the caller
        // sees the value (`return_trace` then `leave`).
        use majit_metainterp::blackhole::BhReturnType;
        let rt = bh.return_type;
        let next = bh.nextblackholeinterp.take();
        let caller = next;
        let w_exitvalue = if matches!(rt, BhReturnType::Ref) {
            bh.get_tmpreg_r() as PyObjectRef
        } else {
            pyre_object::w_none()
        };
        let roots = pyre_object::gc_roots::push_roots();
        if matches!(rt, BhReturnType::Ref) {
            let _ = roots.pin_root(w_exitvalue);
        }
        // `leave_resumed_blackhole_frame` collects (`return_trace` / `leave`
        // / caller vref). Root the frame beside `w_exitvalue` and reload
        // `virtualizable_ptr` so leave's copy is the forwarded address
        // (`shadowstack.py` `push_roots` / `pop_roots`).
        let frame_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(bh.virtualizable_ptr as PyObjectRef);
        let w_exitvalue = if matches!(rt, BhReturnType::Ref) {
            roots.get(roots.base())
        } else {
            w_exitvalue
        };
        bh.virtualizable_ptr = roots.get(frame_slot) as i64;
        let run_hooks = caller.is_some() || terminal_owns_execute_frame_hooks;
        match leave_resumed_blackhole_frame(&bh, false, w_exitvalue, run_hooks) {
            Ok(live) => {
                if caller.is_none() {
                    // blackhole.py _done_with_this_frame
                    let result = match rt {
                        BhReturnType::Void => BlackholeResult::DoneWithThisFrameVoid,
                        BhReturnType::Int => {
                            BlackholeResult::DoneWithThisFrameInt(bh.get_tmpreg_i())
                        }
                        BhReturnType::Ref => BlackholeResult::DoneWithThisFrameRef(live),
                        BhReturnType::Float => BlackholeResult::DoneWithThisFrameFloat(
                            f64::from_bits(bh.get_tmpreg_f() as u64),
                        ),
                    };
                    release_bh_rd(bh);
                    return result;
                }
                let mut caller_bh = caller.unwrap();
                match rt {
                    BhReturnType::Int => caller_bh.setup_return_value_i(bh.get_tmpreg_i()),
                    BhReturnType::Ref => caller_bh.setup_return_value_r(live as i64),
                    BhReturnType::Float => caller_bh.setup_return_value_f(bh.get_tmpreg_f()),
                    BhReturnType::Void => {}
                }
                release_bh_rd(bh);
                bh = caller_bh;
            }
            Err(mut err) => {
                let exc_slot = pyre_object::gc_roots::shadow_stack_len();
                let _ = roots.pin_root(memoise_error_carrier(&mut err));
                let exc_value = roots.get(exc_slot) as i64;
                release_bh_rd(bh);
                let Some(mut caller_bh) = caller else {
                    drain_backend_jit_exc();
                    // The interpreter takes this error. `pyopcode.py
                    // handle_asynchronous_error`: the low-level MemoryError
                    // becomes a fresh `OperationError(w_MemoryError,
                    // w_None)`; an ordinary carrier is the same object.
                    return BlackholeResult::ExitFrameWithExceptionRef(
                        pyre_interpreter::pyerror_from_rpyexc_value(roots.get(exc_slot)),
                    );
                };
                caller_bh.last_opcode_position = caller_bh.position;
                if caller_bh.handle_exception_in_frame(exc_value) {
                    bh = caller_bh;
                    continue;
                }
                caller_bh.exception_last_value = roots.get(exc_slot) as i64;
                caller_bh.got_exception = true;
                bh = caller_bh;
            }
        }
    }
}

/// Convert a CALL_ASSEMBLER blackhole result into `jitexc.py JitException`.
///
/// `ContinueRunningNormally` keeps the six banks `tuple_hash_portal_runner`
/// (and the other `handle_jitexc_from_bh` hooks) read; floats travel as
/// floatstorage bits (`warmstate.py unspecialize_value`).
fn blackhole_result_to_jitexc(
    bh_result: BlackholeResult,
) -> majit_metainterp::jitexc::JitException {
    use majit_metainterp::jitexc::{ContinueRunningNormallyArgs, JitException};
    match bh_result {
        BlackholeResult::DoneWithThisFrameVoid => JitException::DoneWithThisFrameVoid,
        BlackholeResult::DoneWithThisFrameInt(v) => JitException::DoneWithThisFrameInt(v),
        BlackholeResult::DoneWithThisFrameRef(r) => {
            JitException::DoneWithThisFrameRef(majit_ir::GcRef(r as usize))
        }
        BlackholeResult::DoneWithThisFrameFloat(f) => JitException::DoneWithThisFrameFloat(f),
        BlackholeResult::ExitFrameWithExceptionRef(err) => JitException::ExitFrameWithExceptionRef(
            majit_ir::GcRef(error_carrier_for_publication(err) as usize),
        ),
        BlackholeResult::ContinueRunningNormally {
            green_int,
            green_ref,
            green_float,
            red_int,
            red_ref,
            red_float,
        } => JitException::ContinueRunningNormally(Box::new(ContinueRunningNormallyArgs {
            green_int,
            green_ref: green_ref.into_iter().map(|r| r as i64).collect(),
            green_float: green_float
                .into_iter()
                .map(|f| f.to_bits() as i64)
                .collect(),
            red_int,
            red_ref: red_ref.into_iter().map(|r| r as i64).collect(),
            red_float: red_float.into_iter().map(|f| f.to_bits() as i64).collect(),
        })),
        BlackholeResult::BailToInterpreter => JitException::BailToInterpreter,
    }
}

/// `warmspot.py` `jd.handle_jitexc_from_bh` for `jitdrivers_sd[jd_index]`.
///
/// Same registry `portal_dispatch_for` / `with_jitdriver_sd` read.
fn handle_jitexc_from_bh_for(
    jd_index: usize,
) -> Option<majit_metainterp::blackhole::PortalRunnerHook> {
    let (driver, _) = crate::eval::driver_pair();
    driver
        .shared_meta()
        .staticdata
        .with_jitdriver_sd(jd_index, |jd| jd.handle_jitexc_from_bh)
        .flatten()
}

/// `warmspot.py handle_jitexception`: `portal_ptr(*args)` may raise another
/// `JitException` and loop. `ExitFrameWithExceptionRef` publishes like the
/// bytecode arm; `PortalRunnerFailure` carries that GCREF.
fn invoke_handle_jitexc_from_bh(
    hook: majit_metainterp::blackhole::PortalRunnerHook,
    mut exc: majit_metainterp::jitexc::JitException,
) -> Option<i64> {
    use majit_metainterp::jitexc::JitException;
    loop {
        match hook(&exc) {
            Ok((_, v)) => return Some(v),
            Err(failure) => match failure.into_exception() {
                JitException::ExitFrameWithExceptionRef(gcref) => {
                    publish_residual_call_exception(gcref.0 as PyObjectRef);
                    return Some(0);
                }
                JitException::BailToInterpreter => return None,
                next => exc = next,
            },
        }
    }
}

/// `warmspot.py handle_jitexception` for a non-bytecode portal.
///
/// `DoneWithThisFrame*` return the unboxed word (`result_kind == 'int'` →
/// `return e.result`). `ContinueRunningNormally` calls this driver's
/// `handle_jitexc_from_bh` (`portal_ptr(*args)`).
fn handle_non_bytecode_blackhole_result(
    bh_result: BlackholeResult,
    hook: majit_metainterp::blackhole::PortalRunnerHook,
) -> Option<i64> {
    use majit_metainterp::jitexc::JitException;
    let exc = blackhole_result_to_jitexc(bh_result);
    match exc {
        JitException::DoneWithThisFrameVoid => Some(0),
        JitException::DoneWithThisFrameInt(v) => Some(v),
        JitException::DoneWithThisFrameRef(r) => Some(r.0 as i64),
        JitException::DoneWithThisFrameFloat(f) => Some(f.to_bits() as i64),
        JitException::ExitFrameWithExceptionRef(gcref) => {
            publish_residual_call_exception(gcref.0 as PyObjectRef);
            Some(0)
        }
        JitException::BailToInterpreter => None,
        crn @ JitException::ContinueRunningNormally(_) => invoke_handle_jitexc_from_bh(hook, crn),
    }
}

/// `warmspot.py handle_jitexception` / `assembler_call_helper` parity.
///
/// Each jitdriver closes `handle_jitexception` over that driver's
/// `portal_ptr` and `result_kind`. `assembler_call_helper` calls the same
/// function. A non-bytecode portal (`jd_index != 0`) uses that driver's
/// `handle_jitexc_from_bh`; the bytecode portal (jd0) keeps the frame-entry
/// arm (`call_assembler_portal_body_result`).
fn handle_blackhole_result(bh_result: BlackholeResult, jd_index: Option<usize>) -> Option<i64> {
    if let Some(jd_index) = jd_index.filter(|&n| n != 0) {
        match handle_jitexc_from_bh_for(jd_index) {
            Some(hook) => return handle_non_bytecode_blackhole_result(bh_result, hook),
            None => {
                if majit_metainterp::majit_log_enabled() {
                    eprintln!(
                        "[blackhole-resume] jd{jd_index} has no handle_jitexc_from_bh; \
                         bytecode portal arm"
                    );
                }
            }
        }
    }
    match bh_result {
        // warmspot.py:985-987: DoneWithThisFrameVoid → return None
        BlackholeResult::DoneWithThisFrameVoid => {
            if majit_metainterp::majit_log_enabled() {
                eprintln!("[blackhole-resume] DoneWithThisFrameVoid");
            }
            Some(0)
        }
        // warmspot.py handle_jitexception: the bytecode portal is
        // result_kind `'ref'`, so a DoneWithThisFrameInt finish boxes.
        // Int portals take the `handle_non_bytecode_blackhole_result` arm above.
        BlackholeResult::DoneWithThisFrameInt(v) => {
            if majit_metainterp::majit_log_enabled() {
                eprintln!(
                    "[blackhole-resume] DoneWithThisFrameInt({}) → box to Ref",
                    v
                );
            }
            Some(w_int_new(v) as i64)
        }
        // warmspot.py:991-993: DoneWithThisFrameRef → return e.result
        BlackholeResult::DoneWithThisFrameRef(r) => {
            if majit_metainterp::majit_log_enabled() {
                eprintln!("[blackhole-resume] DoneWithThisFrameRef({:?})", r);
            }
            Some(r as i64)
        }
        // warmspot.py:994-996: DoneWithThisFrameFloat → return e.result
        BlackholeResult::DoneWithThisFrameFloat(f) => {
            if majit_metainterp::majit_log_enabled() {
                eprintln!("[blackhole-resume] DoneWithThisFrameFloat({})", f);
            }
            Some(f.to_bits() as i64)
        }
        // warmspot.py:998-1005: ExitFrameWithExceptionRef → raise value.
        BlackholeResult::ExitFrameWithExceptionRef(err) => {
            if majit_metainterp::majit_log_enabled() {
                eprintln!("[blackhole-resume] ExitFrameWithExceptionRef → raise");
            }
            // Symmetric with the `ContinueRunningNormally` arm's
            // `portal_body_result` error fall-through below and with
            // `lib.rs::jit_exc_raise` — every backend's blackhole resume
            // publishes the pending exception, not just cranelift.
            //
            // Both carriers, because `handle_jitexception` reaches this arm
            // by `raise value` (warmspot.py) into RPython's single
            // ll exception state, which is caller-blind: the compiled
            // `CALL_ASSEMBLER` reads it through the backend cells and the
            // walker's trace-time `execute_varargs_call` reads it through
            // `BH_LAST_EXC_VALUE`.  `clear_residual_call_exception` empties
            // both, so arming both cannot leave one behind.
            publish_residual_call_error(err);
            Some(0) // garbage return — GUARD_NO_EXCEPTION will fire
        }
        // warmspot.py:970-983: ContinueRunningNormally → portal_ptr(*args).
        BlackholeResult::ContinueRunningNormally {
            green_int,
            green_ref,
            green_float,
            red_int,
            red_ref,
            red_float,
        } => {
            // warmspot.py:972-975: portalfunc_ARGS extraction.
            // Build merged arg lists: all_i = gi + ri, all_r = gr + rr, all_f = gf + rf.
            // warmstate.py unspecialize_value: Ref→GCREF(i64), Float→FLOATSTORAGE(i64).
            let mut all_i = green_int;
            all_i.extend(&red_int);
            let mut all_r: Vec<i64> = green_ref.iter().map(|r| *r as i64).collect();
            all_r.extend(red_ref.iter().map(|r| *r as i64));
            let mut all_f: Vec<i64> = green_float.iter().map(|f| f.to_bits() as i64).collect();
            all_f.extend(red_float.iter().map(|f| f.to_bits() as i64));
            if majit_metainterp::majit_log_enabled() {
                eprintln!(
                    "[blackhole-resume] ContinueRunningNormally → portal_ptr(all_i={:?}, all_r=[{:#x?}])",
                    all_i, all_r,
                );
            }
            // warmspot.py:976-1005: portal_ptr(*args), and if it raises a
            // regular exception propagate it like ExitFrameWithExceptionRef
            // instead of collapsing it to a null Ref.
            let next_instr = match all_i.first().copied() {
                None => Some(0),
                Some(pc) => crate::eval::green_pc_position(pc),
            };
            let pycode = all_r.first().copied().unwrap_or(0) as PyObjectRef;
            let frame_ptr = all_r.get(1).copied().unwrap_or(0) as *mut PyFrame;
            let ec =
                all_r.get(2).copied().unwrap_or(0) as *const pyre_interpreter::PyExecutionContext;
            if frame_ptr.is_null() {
                return Some(pyre_object::PY_NULL as i64);
            }
            let frame = unsafe { &mut *frame_ptr };
            // The red frame is the activation identity.  PyPy forwards the
            // CRN arguments to `portal_ptr` without mutating that frame; pyre's
            // frame-only portal entry likewise reads the pycode / execution
            // context is the separate red argument. Do not overwrite pycode
            // from a possibly stale green snapshot.
            if majit_metainterp::majit_log_enabled()
                && !pycode.is_null()
                && frame.pycode != pycode as *const ()
            {
                eprintln!(
                    "[blackhole-resume] CALL_ASSEMBLER CRN/frame identity mismatch: green_pycode={pycode:p} frame_pycode={:p} red_ec={ec:p}",
                    frame.pycode,
                );
            }
            if let Some(next_instr) = next_instr {
                frame.set_last_instr_from_next_instr(next_instr);
            }
            let saved_ctx = pyre_interpreter::call::take_last_exec_ctx();
            let _root = pyre_object::gc_roots::push_roots();
            if !saved_ctx.is_null() {
                let _ = pyre_object::gc_roots::pin_root(saved_ctx as PyObjectRef);
            }
            if !ec.is_null() {
                pyre_interpreter::call::set_last_exec_ctx(ec);
            }
            let result = crate::eval::call_assembler_portal_body_result(frame);
            pyre_interpreter::call::set_last_exec_ctx(saved_ctx);
            match result {
                Ok(result) => Some(result as i64),
                Err(err) => {
                    publish_residual_call_error(err);
                    Some(0)
                }
            }
        }
        BlackholeResult::BailToInterpreter => {
            if majit_metainterp::majit_log_enabled() {
                eprintln!("[blackhole-resume] BailToInterpreter");
            }
            None
        }
    }
}

/// Derive the bridge-source green key from the failing guard's descr Arc.
///
/// `pyjitpl.py handle_guard_failure(self, resumedescr, deadframe)`
/// reads identity from `resumedescr` directly: `resumedescr.rd_loop_token
/// .loop_token_wref()` yields the owning `JitCellToken`.
/// Pyre's `descr_owning_jct(arc).green_key` is the line-by-line equivalent.
///
/// Returns `None` when the owning loop's `JitCellToken` weakref is dead
/// (the loop was evicted by the memory manager): RPython raises
/// `compile.giveup()` from `_trace_and_compile_from_bridge`
/// (`compile.py _trace_and_compile_from_bridge`) in the same case, falling
/// through to `resume_in_blackhole`.  Pyre's caller signals the same intent
/// by returning `false` to drop into blackhole resume.
// dont_look_inside: bridge-compile identity machinery the tracer must not enter.
#[majit_macros::dont_look_inside]
pub(crate) fn bridge_source_green_key_from_descr(
    descr_arc: &std::sync::Arc<dyn majit_ir::Descr>,
) -> Option<u64> {
    let descr_fd = descr_arc.as_fail_descr()?;
    majit_backend::descr_owning_jct(descr_fd).map(|jct| jct.green_key())
}

/// Outcome of `trace_and_compile_from_bridge`.
///
/// `pyjitpl.py handle_guard_failure` never returns — it raises
/// `ContinueRunningNormally` (bridge attached, resume in compiled code),
/// switches to the blackhole, or raises `DoneWithThisFrame` when
/// `interpret()` runs the resumed frames forward to a `Finish`.  Pyre
/// reifies those three exits so the caller can act on each.
pub enum BridgeResolution {
    /// Bridge attached — caller re-enters compiled code
    /// (`ContinueRunningNormally`).  The legacy `true` return.
    /// The pypyjit arm re-enters through the live frame.
    CompiledContinue,
    /// Generatorentry `ContinueRunningNormally`: concrete merge-point
    /// args (`pycode`, `gen`, `w_arg`) the walk closed on.
    /// `pyjitpl.py compile_trace` / `raise_continue_running_normally`
    /// (`live_arg_boxes`) then `warmspot.py handle_jitexception`
    /// `portal_ptr(*args)`.
    CompiledContinueLive(Vec<majit_ir::Value>),
    /// Resume the region in the blackhole interpreter
    /// (`SwitchToBlackhole`).  The legacy `false` return.
    ResumeBlackhole,
    /// The single-frame bridge walk ran the resumed frame forward to a
    /// `Finish` (`Terminate`) and captured its concrete return value —
    /// `pyjitpl.py` `interpret()` raising `DoneWithThisFrame` from the
    /// post-walk state.  The caller returns this value directly instead of
    /// rewinding the live frame and re-running the region (#177).
    Finished(pyre_jit_trace::state::ConcreteValue),
    /// Uncaught exception leaving the resumed frames. Either the walk's
    /// `FinishConcrete::Raise`, or `prepare_resume_from_failure`
    /// returning `ExitFrameWithExceptionRef` after
    /// `finishframe_exception` drained the framestack
    /// (`jitexc.py` `ExitFrameWithExceptionRef`). The caller propagates
    /// it and does not resume the frame.
    FinishedException(pyre_jit_trace::state::ConcreteValue),
}

/// Map the legacy bool bridge outcome (`true` = continue in compiled code,
/// `false` = resume in the blackhole) onto [`BridgeResolution`].
fn bridge_resolution_from_bool(compiled_continue: bool) -> BridgeResolution {
    if compiled_continue {
        BridgeResolution::CompiledContinue
    } else {
        BridgeResolution::ResumeBlackhole
    }
}

/// `jitexc.py ExitFrameWithExceptionRef` after `abort_trace`.
///
/// `abort_trace` / `compile_exit_frame_with_exception` allocate;
/// `GUARD_EXC_VALUE` is the walked park (`GuardExcRoot` /
/// `llmodel.py grab_exc_value`). The Copy inside the signal is
/// from-space (`prepare_resume_from_failure` already re-reads the
/// cell for the same reason). This is reached only from
/// `prepare_resume_from_failure` (no except body runs), so the cell
/// and the carried word name the same object.
fn finished_exception_after_abort(copied: usize) -> BridgeResolution {
    let live = majit_metainterp::blackhole::GUARD_EXC_VALUE.with(|cell| cell.get());
    let word = if live != 0 { live as usize } else { copied };
    BridgeResolution::FinishedException(pyre_jit_trace::state::ConcreteValue::Ref(
        word as PyObjectRef,
    ))
}

/// `pyjitpl.py run_blackhole_interp_to_cancel_tracing` →
/// `convert_and_run_from_pyjitpl` on the live framestack. `compile.py
/// handle_fail`'s `must_compile` arm never falls through to
/// `resume_in_blackhole` from the deadframe; this mapping is that raise.
fn bridge_resolution_from_abort_blackhole(
    resume: majit_metainterp::jitexc::PortalResume,
    driver: &majit_metainterp::JitDriver<pyre_jit_trace::state::PyreJitState>,
    frame: &mut PyFrame,
) -> BridgeResolution {
    use majit_metainterp::jitexc::PortalResume;
    match resume {
        PortalResume::DoneWithThisFrame(_) => {
            let cv = match driver.take_single_pass_finish_ref() {
                Some(ptr) => pyre_jit_trace::state::ConcreteValue::Ref(ptr as PyObjectRef),
                None => pyre_jit_trace::state::ConcreteValue::Null,
            };
            let _ = driver.take_single_pass_finish();
            BridgeResolution::Finished(cv)
        }
        PortalResume::ContinueRunningNormally(args) => {
            // `handle_jitexception` (`warmspot.py`) calls `portal_ptr(*args)`
            // and leaves `valuestackdepth` as `bhimpl_setfield_vable_i` wrote it.
            if let Some(&ni) = args.green_int.first()
                && let Some(pc) = crate::eval::green_pc_position(ni)
            {
                frame.set_last_instr_from_next_instr(pc);
            }
            BridgeResolution::CompiledContinue
        }
        PortalResume::ExitFrameWithException { .. } => {
            let exc = majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.get());
            BridgeResolution::FinishedException(pyre_jit_trace::state::ConcreteValue::Ref(
                exc as PyObjectRef,
            ))
        }
        PortalResume::BailToInterpreter(_) | PortalResume::ResumeAt(_) => {
            BridgeResolution::CompiledContinue
        }
    }
}

/// `MAJIT_BRIDGE_BAIL=<stage>` (diagnostic): resume in the blackhole from a
/// chosen point inside the guard-failure entry, so a wrong answer that appears
/// only with bridges on can be attributed to one prefix of what the attempt
/// does.  `MAJIT_NO_BRIDGE` and `MAJIT_MAX_BRIDGES` name WHICH bridge; this
/// names which STEP of it.  1 = before `decode_and_restore_guard_failure`, so
/// nothing the attempt owns has run; 2 = after it, so the resume data has been
/// decoded, its pending fields replayed and the virtualizable synchronised;
/// 3 = after that decode (and the ForeignInnermost census), so only the walk
/// is missing.  Stage 1 is the control -- it has to reproduce
/// `MAJIT_NO_BRIDGE=1` exactly, and a stage that does not is measuring the
/// build rather than the step.
fn bridge_bail_stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| {
        majit_metainterp::jit_env::env_var("MAJIT_BRIDGE_BAIL")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// `compile.py AbstractResumeGuardDescr._trace_and_compile_from_bridge`
/// constructs a fresh `MetaInterp(metainterp_sd, jitdriver_sd)` then
/// `metainterp.handle_guard_failure`. `warmstate.py bound_reached` uses
/// the same fresh-MetaInterp shape for a function-entry attempt. Pyre
/// installs the fresh value in the driver's active slot and restores the
/// suspended outer object on every return and unwind.
#[must_use = "drop the guard to restore the suspended outer MetaInterp"]
struct BridgeNestedTraceGuard {
    restore_walk: bool,
}

impl BridgeNestedTraceGuard {
    fn enter() -> Self {
        let (driver, _) = crate::eval::driver_pair();
        let restore_walk = crate::eval::park_nested_trace_if_tracing(driver);
        Self { restore_walk }
    }
}

impl Drop for BridgeNestedTraceGuard {
    fn drop(&mut self) {
        let (driver, _) = crate::eval::driver_pair();
        // SAFETY: this guard outlives every borrow of the attempt it parked
        // the outer one for.
        unsafe { driver.restore_nested_trace() };
        if self.restore_walk {
            pyre_jit_trace::trace::restore_walk_end();
            pyre_jit_trace::jitcode_dispatch::restore_walk_tls();
            self.restore_walk = false;
        }
        // The nested MetaInterp local is gone; drop the idle base the park
        // allocated underneath it (`compile.py _trace_and_compile_from_bridge`).
        // SAFETY: a caller that runs a portal looks its attempt up again
        // afterwards, because the base attempt may be gone.
        unsafe { driver.drop_idle_base_attempt() };
    }
}

/// Drain `last_quasi_immutable_deps` / `last_compiled_artifact_token`
/// before restore, which would overwrite those slots with the parked
/// outer attempt.
fn consume_bridge_attempt_state(
    descr_arc: &std::sync::Arc<dyn majit_ir::Descr>,
    resolution: &BridgeResolution,
) {
    if matches!(resolution, BridgeResolution::ResumeBlackhole) {
        let (driver, _) = crate::eval::driver_pair();
        if !driver.read_attempt().last_quasi_immutable_deps.is_empty() {
            majit_metainterp::mc_diag_bump(77);
        }
    }
    // compile.py record_loop_or_bridge registers dependencies for every
    // compiled bridge, independent of its next resolution.
    if let Some(green_key) = bridge_source_green_key_from_descr(descr_arc) {
        crate::eval::register_quasi_immutable_deps(green_key);
    }
}

/// compile.py (_trace_and_compile_from_bridge):
/// Called when a guard failure reaches the trace_eagerness threshold.
/// Traces the alternative path from the guard failure point and compiles
/// a bridge.
///
/// pyjitpl.py handle_guard_failure:
///   initialize_state_from_guard_failure(resumedescr, deadframe)
///   prepare_resume_from_failure(deadframe, inputargs, resumedescr, excdata)
///   self.interpret()
///
/// The tracing loop mirrors pyjitpl.py interpret(): execute bytecodes
/// from the guard failure PC until a Finish (return) or CloseLoop
/// (back-edge to loop header) is reached.
/// compile.py _trace_and_compile_from_bridge parity.
///
/// Returns [`BridgeResolution`]: `CompiledContinue` when the bridge was
/// compiled and attached, `ResumeBlackhole` on a trace abort / start
/// failure so the caller falls through to resume_in_blackhole (RPython
/// pyjitpl.py SwitchToBlackhole → run_blackhole_interp_to_cancel_tracing),
/// or `Finished(cv)` when a single-frame walk ran forward to a `Finish`
/// (`interpret()` raising `DoneWithThisFrame`).
///
/// `call_assembler` is set by the CALL_ASSEMBLER callback, whose blackhole hook
/// runs next and reads the `CA_WALK_*` stamps. It does not change how a
/// finished walk is reported: every caller gets `Finished` or
/// `FinishedException` as the return value. The walk state that holds the
/// concrete belongs to this attempt, and `BridgeNestedTraceGuard` puts the
/// outer attempt's state back before the caller runs.
/// The exception-table byte offset a `next_instr`-style resume coordinate
/// maps to, mirroring the live-frame form `frame.last_instr * 2` (where
/// `last_instr` is `next_instr - 1`).
fn exc_table_offset(py_pc: usize) -> u32 {
    (py_pc.saturating_sub(1) as u32) * 2
}

/// Index of the resumed frame that catches, searched INNERMOST-first by
/// asking each frame's own exception table about its own resume pc.
/// `coords` is outermost-first, so `Some(0)` means the raise unwinds clear
/// out of every inlined callee into the live frame; `None` means it
/// escapes them all.
fn resumed_catch_level(coords: &[(usize, usize, i32, i32)]) -> Option<usize> {
    for (level, &(w_code, py_pc, jitcode_index, jitcode_pc)) in coords.iter().enumerate().rev() {
        if w_code == 0 {
            // Helper section: consult that jitcode's `catch_exception`
            // at the section pc (`handle_exception_in_frame`). A
            // continuation with no helper jitcode keeps walking to the
            // Python ancestor (`finishframe_exception`).
            if pyre_jit_trace::state::jitcode_is_transparent_helper(jitcode_index)
                && pyre_jit_trace::jitcode_dispatch::helper_section_catch_target(
                    jitcode_index,
                    jitcode_pc,
                )
                .is_some()
            {
                return Some(level);
            }
            continue;
        }
        let raw = unsafe { pyre_interpreter::w_code_get_ptr(w_code as pyre_object::PyObjectRef) };
        if raw.is_null() {
            return None;
        }
        let code = unsafe { &*raw };
        if pyre_interpreter::pycode::lookup_exceptiontable(
            &code.exceptiontable,
            exc_table_offset(py_pc),
        )
        .is_some()
        {
            return Some(level);
        }
    }
    None
}

// dont_look_inside: bridge-compile machinery the tracer must not enter.
#[cfg_attr(target_arch = "wasm32", allow(unreachable_code))]
#[majit_macros::dont_look_inside]
pub fn trace_and_compile_from_bridge(
    descr_arc: &std::sync::Arc<dyn majit_ir::Descr>,
    frame: Option<&mut PyFrame>,
    raw_values: &[i64],
    guard_exc: i64,
    call_assembler: bool,
) -> BridgeResolution {
    // gct_direct_call: incoming GC refs are rooted before a collecting park.
    // The park is this outer `BridgeNestedTraceGuard` (`compile.py`
    // `_trace_and_compile_from_bridge` constructs a fresh MetaInterp).
    let mut incoming_frame_root = frame.map(FrameRoot::new);
    let nested = BridgeNestedTraceGuard::enter();
    let frame = incoming_frame_root.as_mut().map(|r| r.frame());
    let mut resolution =
        trace_and_compile_from_bridge_body(descr_arc, frame, raw_values, guard_exc, call_assembler);
    // gct_direct_call: the finish value is live across the restore.
    let finish_root = match &resolution {
        BridgeResolution::Finished(pyre_jit_trace::state::ConcreteValue::Ref(p))
        | BridgeResolution::FinishedException(pyre_jit_trace::state::ConcreteValue::Ref(p))
            if majit_gc::gc_owns_object(*p as usize) =>
        {
            Some(majit_gc::shadow_stack::OwnerRootGuard::new(GcRef(
                *p as usize,
            )))
        }
        _ => None,
    };
    consume_bridge_attempt_state(descr_arc, &resolution);
    drop(nested);
    if let Some(root) = &finish_root
        && let BridgeResolution::Finished(pyre_jit_trace::state::ConcreteValue::Ref(p))
        | BridgeResolution::FinishedException(pyre_jit_trace::state::ConcreteValue::Ref(p)) =
            &mut resolution
    {
        *p = root.get().0 as PyObjectRef;
    }
    resolution
}

// dont_look_inside: bridge-compile machinery the tracer must not enter.
#[cfg_attr(target_arch = "wasm32", allow(unreachable_code))]
#[majit_macros::dont_look_inside]
fn trace_and_compile_from_bridge_body(
    // pyjitpl.py `handle_guard_failure(self, resumedescr, deadframe)`
    // threads `resumedescr` (the descr) as the canonical identity source
    // through the entire bridge tracer.  Pyre's backend FailDescr Arc
    // plays the same role: `descr_owning_jct(arc).green_key` (mirroring
    // `pyjitpl.py MetaInterp.handle_guard_failure resumedescr.rd_loop_token.loop_token_wref()`)
    // is the green-key reader.  Both production callers — the general
    // guard path (eval.rs `handle_fail`) and the CALL_ASSEMBLER bridge
    // entry (call_jit.rs `jit_ca_handle_guard_failure`) — have an Arc
    // available before reaching this function (both backends recover it
    // from `FailDescrCell` thin pointers via
    // `Backend::fail_descr_arc_from_addr`), so this function takes only
    // the descr Arc and derives the green key itself.
    descr_arc: &std::sync::Arc<dyn majit_ir::Descr>,
    // Virtualizable live object for `pypyjit`. `None` when the failing
    // loop's `jitdriver_sd.virtualizable_info` is None
    // (`resume.py consume_vref_and_vable_boxes`).
    frame: Option<&mut PyFrame>,
    raw_values: &[i64],
    // `cpu.grab_exc_value(deadframe)` (llmodel.py): the pending
    // exception this guard failure carries, or 0. Threaded so the bridge
    // tracer can decline a pending-exception resume at a non-exception
    // guard (the `pending_exc` decline below).
    guard_exc: i64,
    // Stamp the `CA_WALK_*` cells for the blackhole hook of a CALL_ASSEMBLER.
    call_assembler: bool,
) -> BridgeResolution {
    // `compile.py _trace_and_compile_from_bridge` traces each bridge on a
    // fresh `MetaInterp`, so a guard that fails inside a residual call while
    // another trace is recording opens a second, independent session.  The
    // driver here owns a single `MetaInterp`, and its tracing session is not
    // re-entrant (`enter_profiler_tracing`), so such a failure resumes in the
    // blackhole instead; the bridge compiles on a later failure outside the
    // trace.
    //
    // `trace_attempt_in_progress` also covers the window where the walk parks
    // the recorder in `compile_tracing` (`with_trace_ctx_and_framestack`)
    // while `enter_profiler_tracing` is still open, which `is_tracing()`
    // misses. `trace_meta()` is the `active_trace_session` the outer walk
    // installed (`begin_trace_session`) before the residual.
    {
        let (driver, _) = crate::eval::driver_pair();
        if driver.trace_attempt_in_progress() || driver.has_active_trace_session() {
            return BridgeResolution::ResumeBlackhole;
        }
    }

    /// Publish the live callee frame's address to the handshake cells the CA
    /// slow path's back-to-back blackhole hook reads
    /// (`jit_blackhole_resume_from_guard`). Always re-read through
    /// `FrameRoot::frame`, i.e. off the shadow stack, and always at a return
    /// site: the walk that decides these flags runs before the bridge is
    /// optimised and compiled, and that work allocates, so an address copied
    /// while the walk was still running can name a frame the collector has
    /// since moved. The blackhole compares the adopted cell against the
    /// deadframe's slot 0, which IS forwarded across the same region, so a
    /// stale copy here misses the handshake and lets the guard-state resume
    /// re-run a region the walk already executed.
    fn stamp_ca_walk_frames(
        bridge_frame_root: &mut FrameRoot,
        stamp_resume_frame: bool,
        stamp_adopted_frame: bool,
    ) {
        if !stamp_resume_frame && !stamp_adopted_frame {
            return;
        }
        let frame = bridge_frame_root.frame() as *mut PyFrame as usize;
        if stamp_resume_frame {
            CA_WALK_RESUME_FRAME.with(|c| c.set(frame));
        }
        if stamp_adopted_frame {
            CA_WALK_ADOPTED_FRAME.with(|c| c.set(frame));
        }
    }

    // The live frame is a virtualizable GC object held by raw bridge-trace
    // locals while retracing can collect. RPython keeps the virtualizable
    // object GC-visible during retracing
    // (`rpython/jit/metainterp/pyjitpl.py` `MetaInterp.interpret`); pyre
    // roots the frame word so PyFrame's custom trace can forward
    // `locals_cells_stack_w`. Resume rebuild, `start_bridge_tracing`, and
    // `prepare_resume_from_failure` all allocate, so the root is taken
    // before those calls and every later read goes through `FrameRoot::frame`.
    let mut bridge_frame_root = frame.map(FrameRoot::new);
    let Some(green_key) = bridge_compile_preflight(descr_arc) else {
        return BridgeResolution::ResumeBlackhole;
    };
    let descr_id = majit_ir::descr_identity(descr_arc);
    // compile.py `_trace_and_compile_from_bridge`: `jitdriver_sd` is the
    // failing loop's `rd_loop_token.outermost_jitdriver_sd`.
    let jd_index = failing_loop_jitdriver_index(descr_arc);
    let has_vinfo = {
        let (driver, _) = crate::eval::driver_pair();
        jd_index.and_then(|idx| driver.shared_meta().jitdriver_has_vinfo(idx))
    };
    if has_vinfo == Some(false) {
        // compile.py `_trace_and_compile_from_bridge`: `jitdriver_sd` is the
        // failing loop's `rd_loop_token.outermost_jitdriver_sd`. A driver
        // with `virtualizable_info is None` has no PyFrame at failarg 0
        // (`resume.py consume_vref_and_vable_boxes`); `handle_guard_failure`
        // rebuilds that driver's frames and `interpret` walks
        // `jd.mainjitcode`. The pypyjit path below needs the virtualizable
        // `PyFrame`; novable drivers take `trace_*_via_interpret`.
        if majit_metainterp::majit_log_enabled() {
            eprintln!(
                "[jit][bridge-trace] novable jd={jd_index:?} key={green_key} descr=0x{descr_id:x}"
            );
        }
        if jd_index == Some(pyre_jit_trace::tuplehash_state::TUPLEHASH_JD_INDEX) {
            return trace_tuple_hash_bridge_via_interpret(
                descr_arc, green_key, raw_values, guard_exc,
            );
        }
        if jd_index == Some(pyre_jit_trace::sortkey_state::SORTKEY_JD_INDEX) {
            return trace_sortkey_bridge_via_interpret(descr_arc, green_key, raw_values, guard_exc);
        }
        let Some(portal) = jd_index.and_then(NovablePortal::of_jitdriver) else {
            return BridgeResolution::ResumeBlackhole;
        };
        return trace_bridge_via_interpret(descr_arc, green_key, raw_values, guard_exc, portal);
    }
    if bridge_bail_stage() == 1 {
        return BridgeResolution::ResumeBlackhole;
    }

    use crate::eval::build_jit_state;
    use crate::jit::state::PyreEnv;

    let info = {
        let (_, info) = crate::eval::driver_pair();
        info.clone()
    };

    let mut bridge_frame_root = bridge_frame_root
        .as_mut()
        .expect("pypyjit bridge holds the virtualizable PyFrame");

    // pyjitpl.py handle_guard_failure / compile.py _trace_and_compile_from_bridge:
    // `initialize_state_from_guard_failure(resumedescr, deadframe)` calls
    // `rebuild_from_resumedata` (resume.py). Restore uses the live frame's
    // jit state (`JitState::build_meta`).
    // This restores the complete frame stack INSIDE the bridge function.
    let mut jit_state_local = build_jit_state(bridge_frame_root.frame(), &info);
    // `num_resume_frames > 1` marks a multi-frame (inlined-callee) guard:
    // the guard fired inside a callee inlined into the trace, so the resume
    // pc is the INNERMOST frame's bytecode pc, which does not address the
    // live (outer) frame `eval_loop_jit` runs. Such a resume cannot be
    // completed by interpreting the live frame forward — see the
    // blackhole routing at the handoff below.
    let decoded_resume = crate::eval::decode_and_restore_guard_failure(
        &mut jit_state_local,
        raw_values,
        descr_arc
            .as_fail_descr()
            .expect("a bridge resume carries a FailDescr"),
    );
    if bridge_bail_stage() == 2 {
        return BridgeResolution::ResumeBlackhole;
    }
    let Some(decoded_resume) = decoded_resume else {
        return BridgeResolution::ResumeBlackhole;
    };
    // Keep `virtuals_cache` rooted across the rest of this function:
    // `start_bridge_tracing` calls `ensure_type_registry_closed` before
    // `BridgeVirtualCache::recording` takes the seed (`getvirtual_ptr`).
    let resume_pc = decoded_resume.resume_pc;
    let num_resume_frames = decoded_resume.num_resume_frames;
    let resume_coords = &decoded_resume.coords;
    let is_multiframe_resume = num_resume_frames > 1;
    // `resume_pc` addresses the INNERMOST resumed section, so for a
    // multi-frame guard it is a pc in an inlined callee's own code object.
    // The frame image comes from resume data as it stands
    // (`write_from_resume_data_partial`); the blackhole resumes at the
    // guard's jitcode pc (`resume.py blackhole_from_resumedata`). Every
    // hand-off back to the interpreter carries its own next pc — the
    // `ContinueRunningNormally` green (`apply_blackhole_crn_handoff`) or
    // the coordinate `abort_permanent` stamped
    // (`BlackholeResult::BailToInterpreter`). A foreign innermost pc does
    // not address this frame — keep the vable-derived position
    // (`Resume::ForeignInnermostLastInstr`).
    let frame_code = bridge_frame_root.frame().pycode as usize;
    let foreign_innermost = is_multiframe_resume
        && resume_coords.last().map(|&(code, _, _, _)| code) != Some(frame_code);
    if foreign_innermost {
        pyre_jit_trace::jitcode_dispatch::census_record_frame_shape_decline(
            frame_code,
            "Resume::ForeignInnermostLastInstr",
        );
    }
    // A helper innermost has no Python code object (`py_pc == usize::MAX`).
    // The carrier drain walks that jitcode from the guard
    // (`drive_innermost_helper_subwalk`). Reconstruct failure still
    // leaves an empty carrier (`P2Drain::NoRecipes`) and blackholes.
    let code = unsafe { &*pyre_interpreter::pyframe_get_pycode(bridge_frame_root.frame()) };
    let env = PyreEnv;
    let mut jit_state = build_jit_state(bridge_frame_root.frame(), &info);

    // A resume_pc on LOAD_CONST + RETURN_VALUE (or `n<=0` RETURN) is still
    // a live `handle_guard_failure` walk. RPython's `interpret()` records
    // through that return and `compile_done_with_this_frame` attaches a
    // DoneWithThisFrame FINISH bridge (`compile.compile_trace` with
    // `ends_with_jump=False`). Blackhole-only is the SwitchToBlackhole
    // fallback, not the success path.
    // RPython rebuild_from_resumedata (pyjitpl.py)
    // restores the complete frame stack before bridge tracing.
    // Bridge tracing sees the full frame layout — no truncation.
    if majit_metainterp::majit_log_enabled() {
        eprintln!(
            "[jit][bridge-trace] start key={} descr=0x{:x} resume_pc={}",
            green_key, descr_id, resume_pc
        );
    }

    if bridge_bail_stage() == 3 {
        return BridgeResolution::ResumeBlackhole;
    }
    // compile.py:714: start_retrace_from_guard + set bridge_info.
    // `build_meta` reads nlocals / valuestackdepth / slot types off this
    // host word. It is not the bridge write-back dest: `setup_bridge_sym`
    // uses `boxes.live_vable(0)` (`resume.py consume_vable_info`
    // `next_ref()`). Re-read `FrameRoot` after `decode_and_restore`
    // allocations so those field reads see a live object.
    jit_state.set_frame(bridge_frame_root.frame() as *const PyFrame as usize);
    let started = {
        let (driver, _) = crate::eval::driver_pair();
        driver.start_bridge_tracing(
            descr_arc,
            &mut jit_state,
            &env,
            raw_values,
            resume_pc,
            // `decode_and_restore_guard_failure` has already walked this
            // guard's resume data applying every write — `replay_pending_fields`
            // for the deferred stores, `ResumeVableMode::GuardFailureSync` for
            // the virtualizable — so the replay owes recording only, seeded
            // with the objects that reader allocated.
            false,
            &decoded_resume.all_virtuals(),
        )
    };
    if !started {
        if majit_metainterp::majit_log_enabled() {
            eprintln!(
                "[jit][bridge-trace] start_bridge_tracing failed key={} descr=0x{:x}",
                green_key, descr_id
            );
        }
        return BridgeResolution::ResumeBlackhole;
    }
    // `setup_bridge_sym` published the consume identity. Copy it onto the
    // host state word so later readers during this function see the live
    // frame, not the pre-`start_bridge_tracing` snapshot.
    refresh_host_vable_frame(&mut jit_state, bridge_frame_root);
    // resume.py `rebuild_from_resumedata` ran once, inside
    // `start_bridge_tracing` (`rebuild_state_after_failure`); the portal's
    // `jd.mainjitcode` seats the frames (`call.py grab_initial_jitcodes`).
    // `pyjitpl.py _handle_guard_failure` calls `prepare_resume_from_failure`
    // once, after `rebuild_from_resumedata`. The same call covers the path
    // with no portal jitcode: there is no framestack to rebuild, and the
    // exception resume still has to run before the walk.
    // `finishframe_exception` drained the framestack.
    // `compile_exit_frame_with_exception` either attached the
    // exit-with-exception bridge or raised `SwitchToBlackhole` (that
    // raise already ran `aborted_tracing`). `_handle_guard_failure`
    // then calls `interpret`, which always raises
    // `jitexc.ExitFrameWithExceptionRef` — the frame is not resumed.
    // A still-open trace is the case whose cleanup stopped at
    // `aborted_tracing`; `abort_trace` finishes it, and the exception
    // still leaves.
    let resume = {
        let (driver, _) = crate::eval::driver_pair();
        driver
            .tracing_session()
            .meta_mut()
            .prepare_resume_from_failure()
    };
    if let majit_metainterp::PrepareResumeFromFailure::ExitFrameWithExceptionRef(exc) = resume {
        let (driver, _) = crate::eval::driver_pair();
        if driver.is_tracing() {
            driver.tracing_session().meta_mut().abort_trace(false);
        }
        return finished_exception_after_abort(exc.0);
    }
    // `_prepare_exception_resumption` (pyjitpl.py) +
    // `prepare_resume_from_failure` (pyjitpl.py) parity: for exception
    // guard bridges (GUARD_EXCEPTION / GUARD_NO_EXCEPTION), SAVE_EXC_CLASS +
    // SAVE_EXCEPTION at trace start, then RESTORE_EXCEPTION before the guard.
    // The walker owns that whole sequence — it emits it at the bridge-entry
    // frame state, which is where the guard can capture resume data — so this
    // site only consumes the flag.
    let last_bridge_is_exception_guard = {
        let (driver, _) = crate::eval::driver_pair();
        driver.take_last_bridge_is_exception_guard()
    };

    // `pyjitpl.py _prepare_exception_resumption`: `exception` is
    // `cpu.grab_exc_value(deadframe)`, and only a `ResumeGuardExcDescr` /
    // `ResumeGuardCopiedExcDescr` failure may carry one (`assert not
    // exception` otherwise). `prepare_resume_from_failure` then branches on
    // that grab alone and records GUARD_NO_EXCEPTION when it is null, so a
    // GUARD_EXCEPTION whose call did not raise is not a pending exception.
    // The backend `pos_exception` cell is not consulted: the failure stub
    // of every `must_save_exception` guard already moved it into
    // `jf_guard_exc`, and a GUARD_NOT_FORCED failure returned above.
    debug_assert!(last_bridge_is_exception_guard || guard_exc == 0);
    let pending_exc = guard_exc != 0;
    // A pending exception at an EXCEPTION guard (GUARD_NO_EXCEPTION /
    // GUARD_EXCEPTION) whose raising op sits inside an in-frame try is the
    // bridge-side analogue of the same fallthrough-not-catch resume gap.
    // pyre encodes the guard's resume_pc as the no-exception semantic
    // fallthrough (the next opcode after the call), NOT the `except`
    // handler.  `finishframe_exception` (`pyjitpl.py`) looks up
    // `catch_exception` on the resumed framestack innermost-first and
    // jumps there; the walker's `find_catch_for_exc_resume` is that
    // lookup.  Route any catching frame — live or inlined — onto that
    // handler.  An uncaught raise closes with
    // `compile_exit_frame_with_exception` (`last_exc_box` from
    // `handle_possible_exception`).

    // `start_bridge_tracing` and `rebuild_portal_framestack_from_resumedata`
    // allocate. `set_valuestackdepth` writes through `live_frame()` (the
    // identity `set_frame` / `publish_frame` plants on `frame` and
    // `frame_root`).
    refresh_host_vable_frame(&mut jit_state, bridge_frame_root);
    let catch_level = if pending_exc && last_bridge_is_exception_guard {
        if is_multiframe_resume {
            // `resume_pc` addresses the INNERMOST inlined frame while `code`
            // is the live OUTER frame, so
            // the single-frame lookup below would consult the wrong code object.
            // Ask each resumed frame about its OWN pc instead.
            // `finishframe_exception` walks `framestack` innermost-first and
            // jumps to whichever frame's `catch_exception` answers; a catch
            // inside an inlined callee is a real bridge, not a decline.
            resumed_catch_level(&resume_coords)
        } else {
            let off = exc_table_offset(resume_pc);
            pyre_interpreter::pycode::lookup_exceptiontable(&code.exceptiontable, off)
                .map(|_| 0usize)
        }
    } else {
        None
    };
    let caught_in_frame = catch_level == Some(0);
    // `finishframe_exception` (`pyjitpl.py`) jumps to the first catching
    // frame, live or inlined.  Route whenever any resumed frame catches.
    // An unwind that lands in the live frame discards the callee frames
    // (no inlined framestack left).  A catch inside a callee keeps the
    // carrier walk so the handler is recorded there.
    let frame_pycode = bridge_frame_root.frame().pycode as usize;
    let unwind_to_live_frame = is_multiframe_resume
        && caught_in_frame
        && resume_coords
            .first()
            .is_some_and(|&(outer_w_code, _, _, _)| outer_w_code == frame_pycode);
    let route_exc_edge = catch_level.is_some();
    // Discard inlined levels only when the raise unwinds *to* the live
    // frame.  A catch inside a callee still needs those levels as the
    // carrier recipes.
    let discarded_levels: Vec<(usize, usize)> = if unwind_to_live_frame {
        resume_coords
            .iter()
            .skip(1)
            .map(|&(w_code, py_pc, _, _)| (w_code, py_pc))
            .collect()
    } else {
        Vec::new()
    };
    pyre_jit_trace::jitcode_dispatch::set_exc_edge_discarded_levels(&discarded_levels);
    if route_exc_edge && guard_exc != 0 {
        // Residual-call cell starts as this failure's grab
        // (`cpu.grab_exc_value`). Walker `last_exc_value` is seeded once
        // from `GUARD_EXC_VALUE` (`prepare_resume_from_failure`); residuals
        // write this cell during the trace.
        // Re-read `GUARD_EXC_VALUE`: `guard_exc` is the pre-move copy, and
        // resume rebuild above allocates.
        let guard_exc = majit_metainterp::blackhole::GUARD_EXC_VALUE.with(|c| c.get());
        majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(guard_exc));
    } else if !pending_exc {
        // No standing exception at this bridge's source guard (e.g. a
        // GUARD_NOT_FORCED that fails every iteration because the may-force
        // residual forced the frame). A prior residual-call raise may have
        // left a stale non-null value in `BH_LAST_EXC_VALUE`.
        majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(0));
    }
    let exception_resume_prepared = {
        let (driver, _) = crate::eval::driver_pair();
        driver.read_attempt().exception_resume_was_prepared()
    };
    if pending_exc && !route_exc_edge && !exception_resume_prepared {
        // Uncaught: `finishframe_exception` calls
        // `compile_exit_frame_with_exception(self.last_exc_box)`.
        // Record `GUARD_EXCEPTION` as `handle_possible_exception` does
        // (`execute_ll_raised` with `constant=False` so `last_exc_box` is
        // the guard result, not `ConstPtr` of this instance) and close
        // with that symbolic box.
        let live_exc = majit_metainterp::blackhole::GUARD_EXC_VALUE.with(|c| c.get());
        let exc_box = if live_exc != 0 {
            let (driver, _) = crate::eval::driver_pair();
            let mut tracing_session = driver.tracing_session();
            let meta = tracing_session.meta_mut();
            meta.execute_ll_raised(live_exc, false);
            let _ = meta.handle_possible_exception();
            meta.last_exc_box.filter(|b| *b != majit_ir::OpRef::NONE)
        } else {
            None
        };
        if let Some(exc_box) = exc_box {
            let (driver, _) = crate::eval::driver_pair();
            let _ = driver
                .tracing_session()
                .meta_mut()
                .compile_exit_frame_with_exception(Some(exc_box));
            if driver.is_tracing() {
                driver.tracing_session().meta_mut().abort_trace(false);
            }
            let live_exc = majit_metainterp::blackhole::GUARD_EXC_VALUE.with(|c| c.get());
            return BridgeResolution::FinishedException(pyre_jit_trace::state::ConcreteValue::Ref(
                live_exc as PyObjectRef,
            ));
        }
        // No symbolic box (no live exception, or tracing already gone):
        // `AbstractResumeGuardDescr.done_compiling` clears `ST_BUSY_FLAG`;
        // `jitcounter.tick` already reset the counter, so the next failure
        // ticks again.
        if majit_metainterp::majit_log_enabled() {
            eprintln!(
                "[jit][bridge-trace] uncaught pending exc → blackhole key={} descr=0x{:x} resume_pc={}",
                green_key, descr_id, resume_pc
            );
        }
        let (driver, _) = crate::eval::driver_pair();
        if driver.is_tracing() {
            driver.tracing_session().meta_mut().abort_trace(false);
        }
        return BridgeResolution::ResumeBlackhole;
    }

    // The unwind discards every inlined callee, so the state the walk must
    // start from is the LIVE frame at its own call site — not the innermost
    // callee coordinate `decode_and_restore_guard_failure` installed for the
    // blackhole (its `resume_pc` override plus the matching innermost
    // `depth_based_vsd_for_wcode` correction).  Re-point the frame to the
    // outermost section before anything below reads it: `PyreJitState` holds
    // only the frame pointer, so the `jit_state` built above picks this up,
    // and `snapshot_for_tracing` then captures the coordinate the post-bridge
    // interpreter should resume at.  Only reachable where this function used
    // to decline outright, so no existing resume changes shape.
    let resume_pc = match resume_coords.first() {
        Some(&(outer_w_code, outer_py_pc, _, _)) if unwind_to_live_frame => {
            bridge_frame_root
                .frame()
                .set_last_instr_from_next_instr(outer_py_pc);
            if let Some(vsd) =
                pyre_jit_trace::state::depth_based_vsd_for_wcode(outer_w_code, outer_py_pc)
            {
                jit_state.set_valuestackdepth(vsd);
                jit_state.clear_stack_above(vsd);
            }
            outer_py_pc
        }
        _ => resume_pc,
    };

    // pyjitpl.py interpret(): after start_retrace_from_guard, RPython
    // runs a single interpret() over the resumed frame state until the
    // bridge closes or aborts. `trace_bytecode` is the pyre equivalent of
    // that whole-loop interpreter; calling it once preserves the concrete PC
    // updates across branches/back-edges. Re-invoking it in a synthetic
    // `pc + 1` loop diverges from RPython and corrupts nested-loop bridges.
    // `pyjitpl.py` `handle_guard_failure` traces the bridge over the same
    // live virtualizable (`virtualizable.py` `write_boxes` / `write_box_at`).
    // Pin that frame the way the portal walk does; a bootstrap frame the
    // collector does not own cannot move, so `FrameBox::non_owning` names
    // it without a copy. An uncommitted walk still restores this pre-walk
    // `resume_state` so a declined retrace replays from the guard
    // coordinate (today's decline/replay contract).
    let resume_state = match bridge_frame_root.frame().snapshot_for_tracing() {
        Ok(frame) => frame,
        Err(err) => {
            return BridgeResolution::FinishedException(pyre_jit_trace::state::ConcreteValue::Ref(
                error_carrier_for_publication(err),
            ));
        }
    };
    let mut adopted_walk_end_state = false;
    // Arm the bridge `Terminate` no-replay shortcut for this walk.  The walk
    // epilogue (`run_perfn_walk` in trace.rs) reads this flag: only when armed
    // does a bridge `Terminate` walk keep its finish-concrete stash + commit
    // the store journal, so the three decisions (epilogue predicate, journal
    // commit, the consume-vs-rewind branch below) stay in agreement and a
    // committed journal never strands into a blackhole re-run.
    //
    // `pyjitpl.py` `interpret()` "should always raise": a resumed trace
    // that runs its frames forward to a return raises `DoneWithThisFrame`
    // from the POST-walk state, whatever the resume's frame count — there is
    // no rewind-to-the-deadframe re-run upstream.  A multi-frame resume walks
    // the inlined callees to `SubReturn` and only the LIVE frame's return
    // raises `Terminate`, so its finish-concrete is that frame's result, the
    // same value the blackhole rebuild would produce.  Replaying instead
    // re-executes every residual the walk already ran concretely and
    // double-applies its callee-internal side effects (`Counter.bump()`'s
    // `self.pos += 1` counted twice in
    // `bench/synth/nested_callee_chain_mutation_abort.py`).
    pyre_jit_trace::jitcode_dispatch::fbw_bridge_noreplay_arm(true);
    // `pyjitpl.py handle_guard_failure` walks from the guard, so
    // `SwitchToBlackhole` converts the live framestack
    // (`run_blackhole_interp_to_cancel_tracing`). `start_bridge_tracing`
    // does not raise this flag; raise it only for this walk.
    {
        let (driver, _) = crate::eval::driver_pair();
        driver.set_bridge_entered_at_guard_resume(true);
    }
    let first_segment = std::cell::Cell::new(true);
    let outcome = {
        let (driver, _) = crate::eval::driver_pair();
        driver.jit_merge_point_keyed(
            green_key,
            resume_pc,
            &mut jit_state,
            &env,
            || {},
            |meta, sym| {
                // `pyjitpl.py` `handle_guard_failure`: a merge point that
                // only appends to `current_merge_points` restores `self.pc`
                // and continues `interpret()`, so the driver re-enters this
                // walk. Each entry pins (or borrows) the live frame as the
                // previous segment left it — `FrameBox` owns a shadow-stack
                // root guard and cannot be cloned.
                let frame_ptr = bridge_frame_root.frame() as *mut PyFrame;
                let trace_frame = FrameBox::pin_existing(frame_ptr)
                    .unwrap_or_else(|| FrameBox::non_owning(frame_ptr));
                // `sym.set_live_vable_frame_addr` records this word as the
                // virtualizable identity. Re-read it from the root: the
                // driver re-enters per merge point and a collection can
                // have moved the frame.
                let live_frame_addr = bridge_frame_root.frame() as *const PyFrame as usize;
                let (action, walk_end_flushed) = trace_bytecode(
                    meta,
                    sym,
                    code,
                    resume_pc,
                    trace_frame,
                    live_frame_addr,
                    false,
                    first_segment.replace(false),
                );
                // `pyjitpl.py` `raise_continue_running_normally` /
                // `virtualizable.py` `write_boxes`: a committed walk already
                // wrote the live object. Uncommitted → fall through to the
                // guard-state restore below (legacy replay).
                if walk_end_flushed {
                    adopted_walk_end_state = true;
                }
                action
            },
        )
    };
    {
        let (driver, _) = crate::eval::driver_pair();
        driver.set_bridge_entered_at_guard_resume(false);
    }
    // Disarm so the flag cannot leak into a later (non-bridge) walk on this
    // thread; the epilogue has already consumed it.
    pyre_jit_trace::jitcode_dispatch::fbw_bridge_noreplay_arm(false);

    if let Some(err) = pyre_jit_trace::trace::take_walk_end_propagated_exception() {
        let (driver, _) = crate::eval::driver_pair();
        if driver.is_tracing() {
            driver.tracing_session().meta_mut().abort_trace(false);
        }
        return BridgeResolution::FinishedException(pyre_jit_trace::state::ConcreteValue::Ref(
            error_carrier_for_publication(err),
        ));
    }

    // #177 bridge `Terminate` no-replay: consume any finish-concrete the walk
    // kept.  A stash survives the epilogue only when `bridge_noreplay_armed`
    // held AND the walk reached `Terminate` with a materialized concrete and
    // no unjournaled effect — the epilogue then committed the store journal,
    // so the walked region's eager side effects (including callee-internal
    // `SetfieldGc`s like `self.pos += 1`) stand exactly once.  Rewinding the
    // live frame to the guard pc and re-running the region — via the
    // `ContinueRunningNormally` re-entry — would apply them a second time.
    // Hand the concrete result forward as `DoneWithThisFrame` instead,
    // mirroring the top-level portal (eval.rs `maybe_compile_and_run`) and
    // `pyjitpl.py` `interpret()` raising `DoneWithThisFrame` from the
    // post-walk state.  Always take (not peek) so a kept stash cannot leak
    // into a later top-level portal `fbw_finish_concrete_take`.
    //
    // The CALL_ASSEMBLER callback takes the same return value. A stash left in
    // the cell would not reach it: when this guard failed inside a residual
    // call of another recording walk, `BridgeNestedTraceGuard` restores that
    // walk's cell on the way out.
    match pyre_jit_trace::jitcode_dispatch::fbw_finish_concrete_peek() {
        Some(pyre_jit_trace::jitcode_dispatch::FinishConcrete::Return(cv)) => {
            // `Terminate` is the LIVE frame's function return, about to be
            // popped by its caller with `cv`; any inlined callee the resume
            // reconstructed already returned inside the walk.  No rewind, no
            // blackhole.
            let _ = pyre_jit_trace::jitcode_dispatch::fbw_finish_concrete_take();
            if majit_metainterp::majit_log_enabled() {
                eprintln!(
                    "[jit][bridge-trace] finish-noreplay at resume_pc={} key={}",
                    resume_pc, green_key
                );
            }
            return BridgeResolution::Finished(cv);
        }
        Some(pyre_jit_trace::jitcode_dispatch::FinishConcrete::Raise(cv)) => {
            // `jitexc.py ExitFrameWithExceptionRef`: the resolution carries
            // the exception; the caller roots it across the MetaInterp restore.
            let _ = pyre_jit_trace::jitcode_dispatch::fbw_finish_concrete_take();
            return BridgeResolution::FinishedException(cv);
        }
        None => {}
    }
    // `pyjitpl.py handle_guard_failure` `except SwitchToBlackhole`:
    // `run_blackhole_interp_to_cancel_tracing` then
    // `convert_and_run_from_pyjitpl` on the live framestack. Restore
    // would rewind `last_instr` to the guard (the snapshot taken
    // before the walk) while residual calls have already mutated the
    // failarg objects — `resume_in_blackhole` from that deadframe then
    // rebuilds the innermost frame on the mutated heap. Convert first
    // and skip the rewind; `compile.py handle_fail`'s must_compile arm
    // never falls through to that deadframe path.
    //
    // A walk that already adopted (`try_adopt_blackhole`) ran that
    // convert during the epilogue. Staging leftover portal frames
    // and converting again would re-execute the abort chain.
    // `pyjitpl.py handle_guard_failure` converts once; drop a pending
    // convert when the live frame already holds the walk-end state.
    if adopted_walk_end_state {
        let (driver, _) = crate::eval::driver_pair();
        driver.discard_pending_abort_blackhole();
    } else {
        jit_state.set_frame(bridge_frame_root.frame() as *const PyFrame as usize);
        let (driver, _) = crate::eval::driver_pair();
        if let Some(resume) = run_python_portal_abort_blackhole(driver, &mut jit_state, &env) {
            return bridge_resolution_from_abort_blackhole(
                resume,
                driver,
                bridge_frame_root.frame(),
            );
        }
    }
    if !adopted_walk_end_state {
        let frame = bridge_frame_root.frame();
        frame.restore_resume_state_from(&resume_state);
    }
    // A multi-frame (inlined-callee) guard restored on the non-flush path
    // leaves the live OUTER frame at the INNERMOST frame's resume pc with the
    // inlined call's result unmaterialized — the inlined callee frame exists
    // only in the bridge/blackhole reconstruction, never in the live frame's
    // operand stack, so the live stack carries a stale NULL where the callee
    // result belongs. `eval_loop_jit` cannot resume the live frame there
    // (it would store the NULL through the post-call ops). The freshly
    // compiled bridge stays attached for subsequent guard failures; complete
    // THIS iteration through the blackhole, which rebuilds the full inlined
    // framestack and runs it — exactly as a cold multi-frame guard does.
    // Signalled by returning `false` (→ `handle_fail` ResumeInBlackhole) even
    // though the bridge compiled. The walk took the non-flush path, so its
    // store journal was rolled back; a residual it executed concretely is not
    // in that journal, so the blackhole re-run applies such an effect twice —
    // the `Terminate` no-replay shortcut above is what keeps a returning walk
    // off this path.
    // The non-flush path applies to single-frame guards too: without the
    // committed walk-end state the live frame's last_instr / operand stack
    // were never advanced through the guard's resume region (only the
    // blackhole syncs them), so "continue running normally" resumes at the
    // enclosing loop header and silently skips the region between the guard
    // and the header — the deopt iteration's remaining inner-loop work.
    // Complete this iteration through the blackhole exactly like the
    // multi-frame case above; the compiled bridge stays attached for
    // subsequent failures.
    let resume_via_blackhole = !adopted_walk_end_state;

    // merge_point handles Finish/CloseLoop via bridge_info.
    if outcome.is_some() {
        if majit_metainterp::majit_log_enabled() {
            eprintln!(
                "[jit][bridge-trace] compiled at resume_pc={} key={} blackhole_current={}",
                resume_pc, green_key, resume_via_blackhole
            );
        }
        stamp_ca_walk_frames(
            bridge_frame_root,
            call_assembler && resume_via_blackhole,
            call_assembler && adopted_walk_end_state,
        );
        return bridge_resolution_from_bool(!resume_via_blackhole);
    }

    // compile_trace() "raises in case it works". In pyre the bridge can
    // already be attached during this step even if jit_merge_point_keyed()
    // did not surface DetailedDriverRunOutcome::Jump yet. Stop tracing as
    // soon as `assembler.py patch_jump_for_descr` has marked the guard.
    let compiled = {
        let (driver, _) = crate::eval::driver_pair();
        use majit_backend::Backend;
        descr_arc
            .as_fail_descr()
            .is_some_and(|fd| driver.shared_meta().backend().bridge_attached(fd))
    };
    if compiled {
        let (driver, _) = crate::eval::driver_pair();
        if driver.is_tracing() {
            driver.tracing_session().meta_mut().abort_trace(false);
        }
        if majit_metainterp::majit_log_enabled() {
            eprintln!(
                "[jit][bridge-trace] compiled at resume_pc={} key={} (attached) blackhole_current={}",
                resume_pc, green_key, resume_via_blackhole
            );
        }
        stamp_ca_walk_frames(
            bridge_frame_root,
            call_assembler && resume_via_blackhole,
            call_assembler && adopted_walk_end_state,
        );
        return bridge_resolution_from_bool(!resume_via_blackhole);
    }

    // If the driver is no longer tracing, the bridge was compiled
    // (or aborted) inside merge_point. Check whether a bridge was
    // actually attached to distinguish success from abort.
    //
    // pyjitpl.py raise_continue_running_normally: a trace that
    // reached a merge point exits with ContinueRunningNormally from the
    // CURRENT state — never through the blackhole-from-guard path. A
    // committed walk already executed the region and the live frame
    // adopted its end state above, so the caller must continue running
    // normally even when the trace closed as a new loop at an inner
    // header instead of attaching a bridge to this guard; resuming in
    // the blackhole would re-apply every walked side effect from the
    // guard-time values.
    let tracing_active = {
        let (driver, _) = crate::eval::driver_pair();
        driver.is_tracing()
    };
    if !tracing_active {
        if majit_metainterp::majit_log_enabled() {
            eprintln!(
                "[jit][bridge-trace] trace ended at resume_pc={} key={} compiled={} adopted={}",
                resume_pc, green_key, compiled, adopted_walk_end_state
            );
        }
        let continue_compiled = compiled || adopted_walk_end_state;
        stamp_ca_walk_frames(
            bridge_frame_root,
            call_assembler && !continue_compiled,
            call_assembler && adopted_walk_end_state,
        );
        return bridge_resolution_from_bool(continue_compiled);
    }

    // Trace did not converge into a bridge. Abort like RPython's
    // run_blackhole_interp_to_cancel_tracing fallback path.
    if tracing_active {
        if majit_metainterp::majit_log_enabled() {
            eprintln!(
                "[jit][bridge-trace] abort: no-bridge key={} descr=0x{:x} resume_pc={}",
                green_key, descr_id, resume_pc
            );
        }
        let (driver, _) = crate::eval::driver_pair();
        driver.tracing_session().meta_mut().abort_trace(false);
    }
    // A committed walk has already executed the region into the live
    // frame; the blackhole replay must not run even on this abort path.
    stamp_ca_walk_frames(
        bridge_frame_root,
        call_assembler && !adopted_walk_end_state,
        call_assembler && adopted_walk_end_state,
    );
    bridge_resolution_from_bool(adopted_walk_end_state)
}

/// compile.py `ResumeGuardForcedDescr.handle_fail` / `giveup` / `no_bridge`
/// / `MAJIT_MAX_BRIDGES`. Shared by every jitdriver.
fn bridge_compile_preflight(descr_arc: &std::sync::Arc<dyn majit_ir::Descr>) -> Option<u64> {
    {
        let (driver, _) = crate::eval::driver_pair();
        driver.clear_last_compiled_artifact_token();
    }
    if descr_arc.is_guard_forced() {
        return None;
    }
    if majit_metainterp::no_bridge_enabled() {
        return None;
    }
    let green_key = bridge_source_green_key_from_descr(descr_arc)?;
    if !majit_metainterp::bridge_fuel_take() {
        return None;
    }
    Some(green_key)
}

fn failing_loop_jitdriver_index(descr_arc: &std::sync::Arc<dyn majit_ir::Descr>) -> Option<usize> {
    descr_arc
        .as_fail_descr()
        .and_then(majit_backend::descr_owning_jct)
        .and_then(|token| token.outermost_jitdriver_index)
}

/// Portal-frame merge-point boxes after `rebuild_from_resumedata`.
/// `consume_boxes` fills resume-PC liveness, so the merge-point banks
/// (`green_r` pycode, `red_r` gen / w_arg) may be empty or reused.
struct GenentryPortalBoxes {
    pycode_op: Option<majit_ir::OpRef>,
    w_gen: Option<majit_ir::OpRef>,
    w_arg: Option<majit_ir::OpRef>,
}

fn genentry_boxes_from_rebuilt_portal(
    mainjitcode: &majit_metainterp::JitCode,
    portal_pc: usize,
) -> Option<GenentryPortalBoxes> {
    if portal_pc + 2 >= mainjitcode.code.len() {
        return None;
    }
    let banks = majit_metainterp::decode_jit_merge_point_banks(&mainjitcode.code, portal_pc);
    let (driver, _) = crate::eval::driver_pair();
    let meta = driver.read_attempt();
    let framestack = meta.framestack.borrow();
    let frame = framestack
        .frames
        .iter()
        .find(|frame| frame.jitcode.try_index() == mainjitcode.try_index())?;
    let pycode_op = banks
        .green_r
        .first()
        .and_then(|&reg| frame.ref_regs.get(reg).copied().flatten());
    let w_gen = banks
        .red_r
        .first()
        .and_then(|&reg| frame.ref_regs.get(reg).copied().flatten());
    let w_arg = banks
        .red_r
        .get(1)
        .and_then(|&reg| frame.ref_regs.get(reg).copied().flatten());
    Some(GenentryPortalBoxes {
        pycode_op,
        w_gen,
        w_arg,
    })
}

/// The portal frame's reds in `jit_merge_point` bank order
/// (`jtransform.py` `sort_vars`: ints, refs, floats).
fn portal_red_jump_args(
    mainjitcode: &majit_metainterp::JitCode,
    portal_pc: usize,
) -> Option<Vec<majit_ir::OpRef>> {
    if portal_pc + 2 >= mainjitcode.code.len() {
        return None;
    }
    let banks = majit_metainterp::decode_jit_merge_point_banks(&mainjitcode.code, portal_pc);
    let (driver, _) = crate::eval::driver_pair();
    let meta = driver.read_attempt();
    let framestack = meta.framestack.borrow();
    let frame = framestack
        .frames
        .iter()
        .find(|frame| frame.jitcode.try_index() == mainjitcode.try_index())?;
    let mut reds = Vec::with_capacity(banks.red_i.len() + banks.red_r.len() + banks.red_f.len());
    for &reg in &banks.red_i {
        reds.push(frame.int_regs.get(reg).copied().flatten()?);
    }
    for &reg in &banks.red_r {
        reds.push(frame.ref_regs.get(reg).copied().flatten()?);
    }
    for &reg in &banks.red_f {
        reds.push(frame.float_regs.get(reg).copied().flatten()?);
    }
    Some(reds)
}

/// The no-virtualizable portal a bridge walk runs on.
#[derive(Clone, Copy)]
enum NovablePortal {
    /// `generatorentry_driver`: reds `(gen, w_arg)`, green `pycode`.
    GenEntry,
    /// `_do_extend_jitdriver`.
    ListExtend,
    /// `filter_jitdriver`.
    Filter,
    /// `unpack_into` driver.
    UnpackInto,
}

impl NovablePortal {
    fn of_jitdriver(jd_index: usize) -> Option<Self> {
        match jd_index {
            pyre_jit_trace::genentry_state::GENERATORENTRY_JD_INDEX => Some(Self::GenEntry),
            pyre_jit_trace::extend_state::LIST_EXTEND_JD_INDEX => Some(Self::ListExtend),
            pyre_jit_trace::filter_state::FILTER_JD_INDEX => Some(Self::Filter),
            pyre_jit_trace::unpack_into_state::UNPACK_INTO_JD_INDEX => Some(Self::UnpackInto),
            _ => None,
        }
    }

    fn jd_index(self) -> usize {
        match self {
            Self::GenEntry => pyre_jit_trace::genentry_state::GENERATORENTRY_JD_INDEX,
            Self::ListExtend => pyre_jit_trace::extend_state::LIST_EXTEND_JD_INDEX,
            Self::Filter => pyre_jit_trace::filter_state::FILTER_JD_INDEX,
            Self::UnpackInto => pyre_jit_trace::unpack_into_state::UNPACK_INTO_JD_INDEX,
        }
    }
}

/// What `raise_continue_running_normally(live_arg_boxes, loop_token)`
/// carries back to the driver's `execute_assembler` loop.
#[derive(Clone, Copy)]
enum ContinueArgs {
    /// `(pycode, gen, w_arg)`.
    GenEntry { pycode: PyObjectRef },
    /// The reds in merge-point bank order.
    Reds,
}

/// Concretes of the merge-point reds a bridge closed on. A missing
/// concrete → `None` (caller resumes in the blackhole).
fn live_red_values(jump_args: &[majit_ir::OpRef]) -> Option<Vec<majit_ir::Value>> {
    let (driver, _) = crate::eval::driver_pair();
    let meta = driver.read_attempt();
    let ctx = meta.trace_ctx_ref()?;
    jump_args
        .iter()
        .map(|&op| ctx.concrete_of_opref(op))
        .collect()
}

fn continue_live_args(
    jump_args: &[majit_ir::OpRef],
    args: ContinueArgs,
) -> Option<Vec<majit_ir::Value>> {
    match args {
        ContinueArgs::GenEntry { pycode } => live_merge_point_args(jump_args, pycode),
        ContinueArgs::Reds => live_red_values(jump_args),
    }
}

fn framestack_ref_ops() -> Vec<majit_ir::OpRef> {
    let (driver, _) = crate::eval::driver_pair();
    let meta = driver.read_attempt();
    meta.framestack
        .borrow()
        .frames
        .iter()
        .flat_map(|frame| frame.ref_regs.iter().copied().flatten())
        .collect()
}

fn generator_op_in_framestack() -> Option<majit_ir::OpRef> {
    framestack_ref_ops()
        .into_iter()
        .find(|&op| concrete_ref_of(op).is_some_and(is_live_generator))
}

fn generator_from_failargs(
    raw_values: &[i64],
    fail_types: &[majit_ir::Type],
) -> Option<PyObjectRef> {
    raw_values
        .iter()
        .zip(fail_types.iter())
        .find_map(|(&word, ty)| {
            if *ty != majit_ir::Type::Ref {
                return None;
            }
            let ptr = word as PyObjectRef;
            is_live_generator(ptr).then_some(ptr)
        })
}

fn pycode_of_generator(w_gen: PyObjectRef) -> Option<PyObjectRef> {
    let pycode = unsafe { pyre_object::generator::w_generator_get_pycode(w_gen) };
    is_live_code(pycode).then_some(pycode)
}

fn value_as_ref(value: &majit_ir::Value) -> Option<PyObjectRef> {
    match value {
        majit_ir::Value::Ref(majit_ir::GcRef(ptr)) if *ptr != 0 => Some(*ptr as PyObjectRef),
        _ => None,
    }
}

fn live_heap_ref(ptr: PyObjectRef) -> Option<PyObjectRef> {
    if ptr.is_null() || (ptr as usize) < 0x1000 || !majit_gc::gc_owns_object(ptr as usize) {
        None
    } else {
        Some(ptr)
    }
}

fn plausible_pyobject(ptr: PyObjectRef) -> Option<PyObjectRef> {
    if ptr.is_null() || (ptr as usize) < 0x1000 {
        None
    } else {
        Some(ptr)
    }
}

fn concrete_ref_of(op: majit_ir::OpRef) -> Option<PyObjectRef> {
    let (driver, _) = crate::eval::driver_pair();
    driver
        .tracing_session()
        .meta_mut()
        .trace_ctx()
        .and_then(|ctx| ctx.concrete_of_opref(op))
        .as_ref()
        .and_then(value_as_ref)
        .and_then(live_heap_ref)
}

fn is_live_code(ptr: PyObjectRef) -> bool {
    live_heap_ref(ptr).is_some_and(|p| unsafe { pyre_interpreter::pycode::is_code(p) })
}

fn is_live_generator(ptr: PyObjectRef) -> bool {
    live_heap_ref(ptr)
        .is_some_and(|p| unsafe { pyre_object::generator::is_generator_or_coroutine(p) })
}

/// Concrete merge-point args (`pycode`, `gen`, `w_arg`) of a compiled
/// generatorentry bridge, read off the jump args before the session is
/// cleared. Missing concretes → `None` (caller resumes in the blackhole).
fn live_merge_point_args(
    jump_args: &[majit_ir::OpRef],
    pycode: PyObjectRef,
) -> Option<Vec<majit_ir::Value>> {
    if !is_live_code(pycode) || jump_args.len() < 2 {
        return None;
    }
    let (driver, _) = crate::eval::driver_pair();
    let meta = driver.read_attempt();
    let ctx = meta.trace_ctx_ref()?;
    let mut live = Vec::with_capacity(1 + jump_args.len());
    live.push(majit_ir::Value::Ref(majit_ir::GcRef(pycode as usize)));
    for (i, &op) in jump_args.iter().enumerate() {
        match ctx.concrete_of_opref(op) {
            Some(majit_ir::Value::Ref(majit_ir::GcRef(ptr))) if ptr != 0 => {
                let ptr = ptr as PyObjectRef;
                if i == 0 && !is_live_generator(ptr) {
                    return None;
                }
                if i != 0 && plausible_pyobject(ptr).is_none() {
                    return None;
                }
                live.push(majit_ir::Value::Ref(majit_ir::GcRef(ptr as usize)));
            }
            Some(majit_ir::Value::Ref(majit_ir::GcRef(0))) if i == 1 => {
                live.push(majit_ir::Value::Ref(majit_ir::GcRef(
                    pyre_object::w_none() as usize
                )));
            }
            _ => return None,
        }
    }
    Some(live)
}

/// Green (`pycode`) and reds (`gen`, `w_arg`) of a generatorentry
/// merge-point live bank: the `*args` `pyjitpl.py
/// raise_continue_running_normally` hands to `portal_ptr`.
pub(crate) fn genentry_continue_args(
    live_args: &[majit_ir::Value],
) -> Option<(PyObjectRef, PyObjectRef, PyObjectRef)> {
    let pycode = value_as_ref(live_args.first()?)?;
    let w_gen = value_as_ref(live_args.get(1)?)?;
    if !is_live_generator(w_gen) {
        return None;
    }
    let w_arg = match live_args.get(2) {
        Some(majit_ir::Value::Ref(majit_ir::GcRef(ptr))) if *ptr != 0 => {
            plausible_pyobject(*ptr as PyObjectRef)?
        }
        Some(_) => pyre_object::w_none(),
        None => return None,
    };
    Some((pycode, w_gen, w_arg))
}

/// `jitexc.py ContinueRunningNormally` / `warmspot.py handle_jitexception`
/// for `generatorentry_driver`: `portal_ptr(pycode, gen, w_arg)`.
fn continue_generatorentry_portal(
    live_args: &[majit_ir::Value],
) -> Option<Result<PyObjectRef, pyre_interpreter::error::PyError>> {
    let pycode = value_as_ref(live_args.first()?)?;
    let w_gen = value_as_ref(live_args.get(1)?)?;
    if !is_live_code(pycode) || !is_live_generator(w_gen) {
        return None;
    }
    let w_arg = match live_args.get(2) {
        Some(majit_ir::Value::Ref(majit_ir::GcRef(ptr))) if *ptr != 0 => {
            plausible_pyobject(*ptr as PyObjectRef)?
        }
        _ => pyre_object::w_none(),
    };
    let _pycode_root = majit_gc::shadow_stack::OwnerRootGuard::new(GcRef(pycode as usize));
    let _gen_root = majit_gc::shadow_stack::OwnerRootGuard::new(GcRef(w_gen as usize));
    let _arg_root = majit_gc::shadow_stack::OwnerRootGuard::new(GcRef(w_arg as usize));
    Some(pyre_interpreter::generatorentry_portal(
        pycode, w_gen, w_arg,
    ))
}

fn abort_active_bridge_trace(reason: &str) {
    if majit_metainterp::majit_log_enabled() {
        eprintln!("[jit][bridge-trace] abort: {reason}");
    }
    let (driver, _) = crate::eval::driver_pair();
    if driver.is_tracing() {
        driver.tracing_session().meta_mut().abort_trace(false);
    }
}

/// Shared preamble of a novable `_trace_and_compile_from_bridge`.
///
/// `cpu.grab_exc_value(deadframe)` is parked so
/// `_prepare_exception_resumption` / `prepare_resume_from_failure` read
/// `GUARD_EXC_VALUE`. Frames come from resume data
/// (`resume.py consume_vref_and_vable_boxes`: vinfo is None). The
/// caller's `interpret` walks `jd.mainjitcode`.
struct NovableBridgeSession {
    _guard_exc_root: Option<majit_metainterp::blackhole::GuardExcRoot>,
    _plain: pyre_interpreter::call::ForcePlainEvalGuard,
    mainjitcode: std::sync::Arc<majit_metainterp::JitCode>,
    fail_types: Vec<majit_ir::Type>,
}

fn start_novable_bridge_session(
    descr_arc: &std::sync::Arc<dyn majit_ir::Descr>,
    green_key: u64,
    raw_values: &[i64],
    guard_exc: i64,
    jd_index: usize,
) -> Option<NovableBridgeSession> {
    // `cpu.grab_exc_value(deadframe)` parked so `_prepare_exception_resumption`
    // / `prepare_resume_from_failure` read `GUARD_EXC_VALUE` the way the
    // pypyjit path does (`handle_fail` / `jit_ca_handle_guard_failure`).
    // A non-object word (a leftover `jf_guard_exc` on a non-exception
    // guard) is not parked: the extra-root walker would treat it as a
    // PyObject. `jitdriver.rs` skips a zero cell for the same reason.
    let _guard_exc_root = (guard_exc != 0 && majit_gc::gc_owns_object(guard_exc as usize))
        .then(|| majit_metainterp::blackhole::GuardExcRoot::park(guard_exc));
    // `assembler.py patch_jump_for_descr` marks the guard once a bridge
    // is attached; skip a second walk of the same source.
    {
        let (driver, _) = crate::eval::driver_pair();
        use majit_backend::Backend;
        if descr_arc
            .as_fail_descr()
            .is_some_and(|fd| driver.shared_meta().backend().bridge_attached(fd))
        {
            return None;
        }
    }

    let _plain = pyre_interpreter::call::force_plain_eval();
    use majit_ir::FailDescr;
    let descr_fd = descr_arc.as_fail_descr()?;
    let source_jct = majit_backend::descr_owning_jct(descr_fd)?;
    let fail_arg_count = descr_fd.fail_arg_types().len();
    let frontend_fail_values = raw_values.get(..fail_arg_count)?;

    let retrace = {
        let (driver, _) = crate::eval::driver_pair();
        driver.tracing_session().meta_mut().handle_guard_failure(
            descr_arc.clone(),
            descr_fd,
            source_jct,
            green_key,
            frontend_fail_values,
        )
    };
    let retrace = retrace?;

    let Some(storage) = retrace.storage.clone() else {
        abort_active_bridge_trace("no resume storage");
        return None;
    };
    let Some(rd_numb) = storage.rd_numb() else {
        abort_active_bridge_trace("no rd_numb");
        return None;
    };
    let rd_consts = storage.rd_consts().unwrap_or(&[]);
    let cb = pyre_jit_trace::state::frame_value_count_at;
    // resume.py consume_vref_and_vable_boxes: vinfo is None →
    // virtualizable_boxes = None. rebuild_from_numbering still consumes the
    // vable_len word (0 for a novable driver).
    let (num_failargs, _vable_values, vref_values, frames) =
        majit_ir::resumedata::rebuild_from_numbering(
            rd_numb,
            rd_consts,
            &retrace.fail_types,
            Some(&cb),
            storage.rd_virtuals().map_or(0, <[_]>::len),
        );
    let resume_result = majit_metainterp::ResumeDataResult {
        frames: ::std::rc::Rc::from(frames),
        virtualizable_boxes: Vec::new().into(),
        virtualref_values: ::std::rc::Rc::from(vref_values),
        storage: Some(storage.clone()),
        num_failargs,
        fail_arg_types: ::std::rc::Rc::from(retrace.fail_types.as_slice()),
    };

    let Some(mainjitcode) = ({
        let (driver, _) = crate::eval::driver_pair();
        driver.shared_meta().mainjitcode_of(jd_index)
    }) else {
        abort_active_bridge_trace("no mainjitcode");
        return None;
    };

    let materialized: Vec<Option<std::sync::Arc<majit_metainterp::JitCode>>> = {
        let (driver, _) = crate::eval::driver_pair();
        let meta = driver.shared_meta();
        resume_result
            .frames
            .iter()
            .map(|section| {
                usize::try_from(section.jitcode_index).ok().and_then(|pos| {
                    <pyre_jit_trace::state::PyreJitState as majit_metainterp::JitState>::resolve_resume_jitcode(
                        pos,
                    )
                    .or_else(|| meta.staticdata.jitcode(pos))
                })
            })
            .collect()
    };

    let rebuilt = {
        let (driver, _) = crate::eval::driver_pair();
        {
            let mut tracing_session = driver.tracing_session();
            let meta = tracing_session.meta_mut();
            if let Some(ctx) = meta.trace_ctx() {
                ctx.is_bridge_trace = true;
                ctx.clear_merge_points();
                ctx.set_bridge_resume_data(resume_result.clone());
                ctx.set_bridge_source_is_exception_guard(retrace.is_exception_guard);
            }
        }
        // Novable drivers have no direct reader in front
        // (`start_bridge_tracing(..., execute_replay = true)`).
        driver.resume_bridge_from_executing_reader(
            descr_arc,
            &resume_result,
            frontend_fail_values,
            &retrace.fail_types,
            &materialized,
        )
    };
    if !rebuilt {
        abort_active_bridge_trace("framestack not rebuilt");
        return None;
    }
    {
        let (driver, _) = crate::eval::driver_pair();
        // resume.py `rebuild_from_resumedata` does not restore the
        // suspended call; `pyjitpl.py make_result_of_lastop` does at
        // return. `interpret` writes through `return_*`, so copy a
        // matching `BC_INLINE_CALL` here — pypyjit's bytecode walk
        // never reaches this.
        let wired = driver
            .tracing_session()
            .meta_mut()
            .wire_rebuilt_inline_framestack();
        if !wired {
            abort_active_bridge_trace("inline framestack not wired");
            return None;
        }
    }
    Some(NovableBridgeSession {
        _guard_exc_root,
        _plain,
        mainjitcode,
        fail_types: retrace.fail_types,
    })
}

/// `compile.py _trace_and_compile_from_bridge` + `pyjitpl.py
/// MetaInterp.handle_guard_failure` for a driver whose
/// `virtualizable_info is None`. Frames come from resume data;
/// `interpret` runs `GenEntrySym` on `jd.mainjitcode`.
fn trace_bridge_via_interpret(
    descr_arc: &std::sync::Arc<dyn majit_ir::Descr>,
    green_key: u64,
    raw_values: &[i64],
    guard_exc: i64,
    portal: NovablePortal,
) -> BridgeResolution {
    let Some(session) = start_novable_bridge_session(
        descr_arc,
        green_key,
        raw_values,
        guard_exc,
        portal.jd_index(),
    ) else {
        return BridgeResolution::ResumeBlackhole;
    };
    let mainjitcode = &session.mainjitcode;

    match portal {
        NovablePortal::GenEntry => {}
        NovablePortal::ListExtend => {
            return walk_int_red_bridge(
                pyre_jit_trace::extend_state::ExtendJitState {
                    strategy_type: 0,
                    greenkey: PY_NULL,
                },
                green_key,
                &mainjitcode,
            );
        }
        NovablePortal::Filter => {
            return walk_int_red_bridge(
                pyre_jit_trace::filter_state::FilterJitState {
                    reverse: 0,
                    callable_greenkey: PY_NULL,
                    greenkey: PY_NULL,
                },
                green_key,
                &mainjitcode,
            );
        }
        NovablePortal::UnpackInto => {
            return walk_int_red_bridge(
                pyre_jit_trace::unpack_into_state::UnpackIntoJitState { pycode: PY_NULL },
                green_key,
                &mainjitcode,
            );
        }
    }

    let portal_pc = {
        use majit_metainterp::JitCodeSym;
        pyre_jit_trace::genentry_state::GenEntrySym {
            pycode: PY_NULL,
            r#gen: majit_ir::OpRef::NONE,
            w_arg: majit_ir::OpRef::NONE,
        }
        .loop_header_pc()
    };
    let Some(boxes) = genentry_boxes_from_rebuilt_portal(mainjitcode, portal_pc) else {
        abort_active_bridge_trace("no portal boxes");
        return BridgeResolution::ResumeBlackhole;
    };
    // `consume_boxes` fills resume-PC liveness, so merge-point reds may
    // be empty here. The walk starts at that PC and
    // `opimpl_jit_merge_point` reads the banks after they are produced.
    // pycode is `self.pycode` (`generator.py` `jit_merge_point`).
    let gen_box = boxes
        .w_gen
        .filter(|&op| concrete_ref_of(op).is_some_and(is_live_generator))
        .or_else(generator_op_in_framestack);
    let pycode_from_gen = gen_box
        .and_then(concrete_ref_of)
        .and_then(pycode_of_generator);
    let pycode_from_green = boxes
        .pycode_op
        .and_then(concrete_ref_of)
        .filter(|&p| is_live_code(p));
    let pycode_from_failargs =
        generator_from_failargs(raw_values, &session.fail_types).and_then(pycode_of_generator);
    let pycode = pycode_from_gen
        .or(pycode_from_green)
        .or(pycode_from_failargs);
    let Some(pycode) = pycode else {
        abort_active_bridge_trace("no pycode");
        return BridgeResolution::ResumeBlackhole;
    };

    {
        use majit_metainterp::JitState;
        let (driver, _) = crate::eval::driver_pair();
        let mut tracing_session = driver.tracing_session();
        let meta = tracing_session.meta_mut();
        let trace_meta = pyre_jit_trace::genentry_state::GenEntryJitState { pycode }
            .build_meta(0, &pyre_jit_trace::state::PyreEnv);
        meta.begin_trace_session(trace_meta);
    }

    let resume = {
        let (driver, _) = crate::eval::driver_pair();
        driver
            .tracing_session()
            .meta_mut()
            .prepare_resume_from_failure()
    };
    if let majit_metainterp::PrepareResumeFromFailure::ExitFrameWithExceptionRef(exc) = resume {
        abort_active_bridge_trace("resume exits the frame with an exception");
        return finished_exception_after_abort(exc.0);
    }

    let mut sym = pyre_jit_trace::genentry_state::GenEntrySym {
        pycode,
        r#gen: gen_box.or(boxes.w_gen).unwrap_or(majit_ir::OpRef::NONE),
        w_arg: boxes.w_arg.unwrap_or(majit_ir::OpRef::NONE),
    };
    let action = {
        let (driver, _) = crate::eval::driver_pair();
        driver
            .tracing_session()
            .meta_mut()
            .interpret(&mut sym, portal_pc)
    };
    let sym_jump_args = {
        use majit_metainterp::JitState;
        pyre_jit_trace::genentry_state::GenEntryJitState::collect_jump_args(&sym)
    };
    apply_bridge_interpret_action(
        action,
        green_key,
        sym_jump_args,
        ContinueArgs::GenEntry { pycode: sym.pycode },
        &mainjitcode,
        portal_pc,
    )
}

/// The walk of a portal whose reds are all Ints (shadow-stack slots and
/// counters): `_do_extend_jitdriver`, `filter_jitdriver`, `unpack_into`.
/// The framestack is already rebuilt from the guard's resume data.
fn walk_int_red_bridge<S>(
    state: S,
    green_key: u64,
    mainjitcode: &majit_metainterp::JitCode,
) -> BridgeResolution
where
    S: majit_metainterp::JitState<
            Meta = pyre_jit_trace::state::PyreMeta,
            Env = pyre_jit_trace::state::PyreEnv,
        >,
    S::Sym: majit_metainterp::JitCodeSym,
{
    use majit_metainterp::JitCodeSym;
    let trace_meta = state.build_meta(0, &pyre_jit_trace::state::PyreEnv);
    let mut sym = S::create_sym(&trace_meta, 0);
    let portal_pc = sym.loop_header_pc();
    // `consume_boxes` fills resume-PC liveness; the merge-point reds that
    // are live there seed the sym, and `opimpl_jit_merge_point` rewrites
    // all of them when the walk reaches the header.
    if let Some(reds) = portal_red_jump_args(mainjitcode, portal_pc) {
        let redboxes: Vec<_> = reds
            .into_iter()
            .map(|op| (op, majit_ir::Type::Int))
            .collect();
        sym.set_redboxes(&redboxes);
    }
    {
        let (driver, _) = crate::eval::driver_pair();
        driver
            .tracing_session()
            .meta_mut()
            .begin_trace_session(trace_meta);
    }
    let resume = {
        let (driver, _) = crate::eval::driver_pair();
        driver
            .tracing_session()
            .meta_mut()
            .prepare_resume_from_failure()
    };
    if let majit_metainterp::PrepareResumeFromFailure::ExitFrameWithExceptionRef(exc) = resume {
        abort_active_bridge_trace("resume exits the frame with an exception");
        return finished_exception_after_abort(exc.0);
    }
    let action = {
        let (driver, _) = crate::eval::driver_pair();
        driver
            .tracing_session()
            .meta_mut()
            .interpret(&mut sym, portal_pc)
    };
    let sym_jump_args = S::collect_jump_args(&sym);
    apply_bridge_interpret_action(
        action,
        green_key,
        sym_jump_args,
        ContinueArgs::Reds,
        mainjitcode,
        portal_pc,
    )
}

/// `compile.py _trace_and_compile_from_bridge` + `pyjitpl.py
/// MetaInterp.handle_guard_failure` for `hash_driver`.
///
/// `jitdriver_sd` is `TUPLEHASH_JD_INDEX`. The loop-exit guard (`i == len`)
/// walks the remaining portal body to `int_return`; `compile_done_with_this_frame`
/// records FINISH with `done_with_this_frame_descr_int` and
/// `compile.compile_trace` attaches the bridge.
fn trace_tuple_hash_bridge_via_interpret(
    descr_arc: &std::sync::Arc<dyn majit_ir::Descr>,
    green_key: u64,
    raw_values: &[i64],
    guard_exc: i64,
) -> BridgeResolution {
    let Some(session) = start_novable_bridge_session(
        descr_arc,
        green_key,
        raw_values,
        guard_exc,
        pyre_jit_trace::tuplehash_state::TUPLEHASH_JD_INDEX,
    ) else {
        return BridgeResolution::ResumeBlackhole;
    };
    let mainjitcode = &session.mainjitcode;
    let portal_pc = {
        use majit_metainterp::JitCodeSym;
        pyre_jit_trace::tuplehash_state::TupleHashSym {
            w_type: PY_NULL,
            len: majit_ir::OpRef::input_arg_typed(0, majit_ir::Type::Int),
            acc: majit_ir::OpRef::input_arg_typed(1, majit_ir::Type::Int),
            i: majit_ir::OpRef::input_arg_typed(2, majit_ir::Type::Int),
            obj: majit_ir::OpRef::input_arg_typed(3, majit_ir::Type::Ref),
        }
        .loop_header_pc()
    };
    let mut sym = tuple_hash_sym_from_rebuilt_portal(mainjitcode, portal_pc);
    {
        use majit_metainterp::JitState;
        let (driver, _) = crate::eval::driver_pair();
        let mut tracing_session = driver.tracing_session();
        let meta = tracing_session.meta_mut();
        let trace_meta = pyre_jit_trace::tuplehash_state::TupleHashJitState { w_type: sym.w_type }
            .build_meta(0, &pyre_jit_trace::state::PyreEnv);
        meta.begin_trace_session(trace_meta);
    }

    let resume = {
        let (driver, _) = crate::eval::driver_pair();
        driver
            .tracing_session()
            .meta_mut()
            .prepare_resume_from_failure()
    };
    if let majit_metainterp::PrepareResumeFromFailure::ExitFrameWithExceptionRef(exc) = resume {
        abort_active_bridge_trace("resume exits the frame with an exception");
        return finished_exception_after_abort(exc.0);
    }

    // `pyjitpl.py MetaInterp.reached_loop_header`: a CloseLoop that only
    // appends a merge point (`cancelled, tracing more...`) RETURNS and
    // `_interpret` keeps recording. Re-enter `interpret` from that merge
    // point until compile, finish, or abort.
    loop {
        let action = {
            let (driver, _) = crate::eval::driver_pair();
            driver
                .tracing_session()
                .meta_mut()
                .interpret(&mut sym, portal_pc)
        };
        if majit_metainterp::majit_log_enabled() {
            eprintln!(
                "[tuple.hash] bridge interpret action={action:?} key={green_key} descr=0x{:x}",
                majit_ir::descr_identity(descr_arc)
            );
        }
        match action {
            majit_metainterp::TraceAction::CloseLoop => {
                use majit_metainterp::JitState;
                let jump_args =
                    pyre_jit_trace::tuplehash_state::TupleHashJitState::collect_jump_args(&sym);
                if let Some(resolution) = compile_tuple_hash_bridge_close(green_key, &jump_args) {
                    return resolution;
                }
            }
            majit_metainterp::TraceAction::CloseLoopWithArgs { jump_args, .. } => {
                if let Some(resolution) = compile_tuple_hash_bridge_close(green_key, &jump_args) {
                    return resolution;
                }
            }
            other => return apply_tuple_hash_bridge_action(other, &sym),
        }
    }
}

fn tuple_hash_sym_from_rebuilt_portal(
    mainjitcode: &majit_metainterp::JitCode,
    portal_pc: usize,
) -> pyre_jit_trace::tuplehash_state::TupleHashSym {
    use pyre_jit_trace::tuplehash_state::TupleHashSym;
    let mut sym = TupleHashSym {
        w_type: PY_NULL,
        len: majit_ir::OpRef::input_arg_typed(0, majit_ir::Type::Int),
        acc: majit_ir::OpRef::input_arg_typed(1, majit_ir::Type::Int),
        i: majit_ir::OpRef::input_arg_typed(2, majit_ir::Type::Int),
        obj: majit_ir::OpRef::input_arg_typed(3, majit_ir::Type::Ref),
    };
    if portal_pc + 2 >= mainjitcode.code.len() {
        return sym;
    }
    let banks = majit_metainterp::decode_jit_merge_point_banks(&mainjitcode.code, portal_pc);
    let (w_type_op, len_op, acc_op, i_op, obj_op) = {
        let (driver, _) = crate::eval::driver_pair();
        let meta = driver.read_attempt();
        let framestack = meta.framestack.borrow();
        let Some(frame) = framestack
            .frames
            .iter()
            .find(|frame| frame.jitcode.try_index() == mainjitcode.try_index())
        else {
            return sym;
        };
        (
            banks
                .green_r
                .first()
                .and_then(|&reg| frame.ref_regs.get(reg).copied().flatten()),
            banks
                .red_i
                .first()
                .and_then(|&reg| frame.int_regs.get(reg).copied().flatten()),
            banks
                .red_i
                .get(1)
                .and_then(|&reg| frame.int_regs.get(reg).copied().flatten()),
            banks
                .red_i
                .get(2)
                .and_then(|&reg| frame.int_regs.get(reg).copied().flatten()),
            banks
                .red_r
                .first()
                .and_then(|&reg| frame.ref_regs.get(reg).copied().flatten()),
        )
    };
    if let Some(op) = w_type_op
        && let Some(ptr) = concrete_ref_of(op)
    {
        sym.w_type = ptr;
    }
    if let Some(op) = len_op {
        sym.len = op;
    }
    if let Some(op) = acc_op {
        sym.acc = op;
    }
    if let Some(op) = i_op {
        sym.i = op;
    }
    if let Some(op) = obj_op {
        sym.obj = op;
    }
    sym
}

fn apply_tuple_hash_bridge_action(
    action: majit_metainterp::TraceAction,
    sym: &pyre_jit_trace::tuplehash_state::TupleHashSym,
) -> BridgeResolution {
    use majit_metainterp::JitState;
    let jump_args_from_sym =
        || pyre_jit_trace::tuplehash_state::TupleHashJitState::collect_jump_args(sym);
    match action {
        majit_metainterp::TraceAction::CompileTrace => {
            let jump_args = jump_args_from_sym();
            let live_args = live_tuple_hash_args(&jump_args);
            let (driver, _) = crate::eval::driver_pair();
            driver.tracing_session().meta_mut().finish_trace_live();
            driver.tracing_session().meta_mut().clear_pending_abort();
            driver.tracing_session().meta_mut().clear_trace_session();
            match live_args {
                Some(args) => BridgeResolution::CompiledContinueLive(args),
                None => BridgeResolution::ResumeBlackhole,
            }
        }
        majit_metainterp::TraceAction::Finish {
            finish_args,
            finish_arg_types,
            exit_with_exception,
            exc_value,
        } => {
            // pyjitpl.py `compile_done_with_this_frame`: FINISH with
            // `done_with_this_frame_descr_int`, then `compile.compile_trace`.
            if exit_with_exception {
                drain_backend_jit_exc();
            }
            let result_int = if exit_with_exception {
                0
            } else {
                tuple_hash_finish_int(&finish_args)
            };
            let compile_result = {
                let (driver, _) = crate::eval::driver_pair();
                driver
                    .tracing_session()
                    .meta_mut()
                    .compile_finish_from_active_session(
                        &finish_args,
                        finish_arg_types,
                        exit_with_exception,
                    )
            };
            if let Err(stb) = compile_result {
                let (driver, _) = crate::eval::driver_pair();
                driver
                    .tracing_session()
                    .meta_mut()
                    .aborted_tracing(stb.reason);
            }
            if exit_with_exception {
                BridgeResolution::FinishedException(pyre_jit_trace::state::ConcreteValue::Ref(
                    exc_value as PyObjectRef,
                ))
            } else {
                BridgeResolution::Finished(pyre_jit_trace::state::ConcreteValue::Int(result_int))
            }
        }
        majit_metainterp::TraceAction::SegmentedLoop
        | majit_metainterp::TraceAction::SegmentedBridge { .. } => {
            cancel_tuple_hash_bridge_walk(majit_metainterp::SwitchToBlackhole {
                reason: majit_metainterp::counters::ABORT_SEGMENTED_TRACE,
                raising_exception: false,
            })
        }
        majit_metainterp::TraceAction::SwitchToBlackhole(stb) => cancel_tuple_hash_bridge_walk(stb),
        _ => {
            let stb = {
                let (driver, _) = crate::eval::driver_pair();
                crate::eval::interpret_abort_switch_to_blackhole(&driver.read_attempt())
            };
            cancel_tuple_hash_bridge_walk(stb)
        }
    }
}

fn tuple_hash_finish_int(finish_args: &[majit_ir::OpRef]) -> i64 {
    let (driver, _) = crate::eval::driver_pair();
    finish_args
        .first()
        .and_then(|op| {
            driver
                .tracing_session()
                .meta_mut()
                .trace_ctx()
                .and_then(|ctx| ctx.concrete_of_opref(*op))
        })
        .and_then(|value| match value {
            majit_ir::Value::Int(v) => Some(v),
            _ => None,
        })
        .unwrap_or(0)
}

fn live_tuple_hash_args(jump_args: &[majit_ir::OpRef]) -> Option<Vec<majit_ir::Value>> {
    let n = pyre_jit_trace::jitcode_runtime::compiled_jit_driver_for_key(
        pyre_jit_trace::tuplehash_state::TUPLEHASH_PORTAL_KEY,
    )?
    .red_marker_positions
    .as_ref()?
    .len();
    if jump_args.len() < n {
        return None;
    }
    let (driver, _) = crate::eval::driver_pair();
    let meta = driver.read_attempt();
    let ctx = meta.trace_ctx_ref()?;
    jump_args[..n]
        .iter()
        .map(|op| ctx.concrete_of_opref(*op))
        .collect()
}

/// `pyjitpl.py MetaInterp.reached_loop_header` for a `hash_driver` bridge
/// close (`TraceAction::CloseLoop` / `CloseLoopWithArgs`).
///
/// `if not self.partial_trace:` then
/// `has_compiled_targets(get_procedure_token(greenboxes))` →
/// `compile_trace(live_arg_boxes, ptoken)`. Success is
/// `raise_if_successful`. Failure does not give the trace up: control
/// falls into `compile_loop` while the tracer is live. A drained tracer
/// ends the walk with the reason `MetaInterp` staged.
/// `compile_loop` success is `raise_if_successful` →
/// `raise_continue_running_normally`. `CompileOutcome::Cancelled` with a
/// live tracer is `cancelled, tracing more...`
/// (`current_merge_points.append`); `None` tells the interpret loop to
/// keep recording. `Cancelled` after the tracer is taken, or `Aborted`,
/// ends the walk with the staged reason. `SwitchToBlackhole` carries its
/// reason through to `run_blackhole_interp_to_cancel_tracing`.
fn compile_tuple_hash_bridge_close(
    green_key: u64,
    jump_args: &[majit_ir::OpRef],
) -> Option<BridgeResolution> {
    let boxes: Vec<Operand> = {
        let (driver, _) = crate::eval::driver_pair();
        let mut tracing_session = driver.tracing_session();
        let meta = tracing_session.meta_mut();
        let ctx = meta.trace_ctx().expect("compile_trace: live TraceCtx");
        jump_args
            .iter()
            .copied()
            .map(|r| ctx.operand_for(r))
            .collect()
    };
    let (has_targets, has_partial_trace) = {
        let (driver, _) = crate::eval::driver_pair();
        let meta = driver.read_attempt();
        (
            meta.has_compiled_targets(green_key),
            meta.partial_trace().is_some(),
        )
    };
    if has_targets && !has_partial_trace {
        let outcome = {
            let (driver, _) = crate::eval::driver_pair();
            driver
                .tracing_session()
                .meta_mut()
                .compile_trace(green_key, &boxes, true)
        };
        match outcome {
            majit_metainterp::CompileOutcome::Compiled { .. } => {
                return Some(finish_tuple_hash_bridge_compiled(live_tuple_hash_args(
                    jump_args,
                )));
            }
            _ => {
                let still_tracing = {
                    let (driver, _) = crate::eval::driver_pair();
                    driver.is_tracing()
                };
                if !still_tracing {
                    return Some(end_tuple_hash_bridge_drained_compile());
                }
                // `reached_loop_header`: compile_trace did not raise;
                // fall through to the `current_merge_points` scan.
            }
        }
    }

    // Collect live reds before `compile_loop` takes the tracer
    // (`compile_loop_body` `self.tracing.take()`).
    let live_args = live_tuple_hash_args(jump_args);
    let outcome = {
        let (driver, _) = crate::eval::driver_pair();
        driver.tracing_session().meta_mut().compile_loop(&boxes)
    };
    if majit_metainterp::majit_log_enabled() {
        eprintln!("[tuple.hash] bridge compile_loop outcome={outcome:?} key={green_key}");
    }
    match outcome {
        majit_metainterp::CompileOutcome::Compiled { .. } => {
            Some(finish_tuple_hash_bridge_compiled(live_args))
        }
        majit_metainterp::CompileOutcome::SwitchToBlackhole { reason } => Some(
            cancel_tuple_hash_bridge_walk(majit_metainterp::SwitchToBlackhole {
                reason,
                raising_exception: false,
            }),
        ),
        majit_metainterp::CompileOutcome::Cancelled => {
            let still_tracing = {
                let (driver, _) = crate::eval::driver_pair();
                driver.is_tracing()
            };
            if still_tracing {
                if majit_metainterp::majit_log_enabled() {
                    eprintln!("[tuple.hash] cancelled, tracing more...");
                }
                let (driver, _) = crate::eval::driver_pair();
                let mut tracing_session = driver.tracing_session();
                let meta = tracing_session.meta_mut();
                let _ = meta.take_keep_tracing_after_close();
                if let Some(ctx) = meta.trace_ctx() {
                    ctx.resume_walk_after_close();
                }
                None
            } else {
                // Bridges never mark `JC_TRACING` (`handle_guard_failure`).
                Some(BridgeResolution::ResumeBlackhole)
            }
        }
        majit_metainterp::CompileOutcome::Aborted => Some(end_tuple_hash_bridge_drained_compile()),
    }
}

/// End a jd3 bridge close whose compile already drained History.
/// `MetaInterp.abort_trace` consumes the `pending_abort_reason` the
/// compile staged (`pyjitpl.py aborted_tracing(stb.reason)`).
fn end_tuple_hash_bridge_drained_compile() -> BridgeResolution {
    let (driver, _) = crate::eval::driver_pair();
    driver.tracing_session().meta_mut().abort_trace(false);
    BridgeResolution::ResumeBlackhole
}

fn finish_tuple_hash_bridge_compiled(live_args: Option<Vec<majit_ir::Value>>) -> BridgeResolution {
    let (driver, _) = crate::eval::driver_pair();
    driver.tracing_session().meta_mut().finish_trace_live();
    driver.tracing_session().meta_mut().clear_pending_abort();
    driver.tracing_session().meta_mut().clear_trace_session();
    match live_args {
        Some(args) => BridgeResolution::CompiledContinueLive(args),
        None => BridgeResolution::ResumeBlackhole,
    }
}

/// `compile.py _trace_and_compile_from_bridge` + `pyjitpl.py
/// MetaInterp.handle_guard_failure` for `sortkey_jmp`.
///
/// `jitdriver_sd` is `SORTKEY_JD_INDEX`. The loop-exit guard
/// (`GuardFalse(IntLt(i+1,len))`) walks the remaining portal body to the
/// merge point; `compile_trace` attaches the continue-bridge. A finish is
/// `compile_done_with_this_frame` with `done_with_this_frame_descr_void`.
fn trace_sortkey_bridge_via_interpret(
    descr_arc: &std::sync::Arc<dyn majit_ir::Descr>,
    green_key: u64,
    raw_values: &[i64],
    guard_exc: i64,
) -> BridgeResolution {
    let Some(session) = start_novable_bridge_session(
        descr_arc,
        green_key,
        raw_values,
        guard_exc,
        pyre_jit_trace::sortkey_state::SORTKEY_JD_INDEX,
    ) else {
        return BridgeResolution::ResumeBlackhole;
    };
    let mainjitcode = &session.mainjitcode;
    let portal_pc = {
        use majit_metainterp::{JitCodeSym, JitState};
        let meta = pyre_jit_trace::sortkey_state::SortkeyJitState {
            strategy_type: PY_NULL,
            tp: PY_NULL,
        }
        .build_meta(0, &pyre_jit_trace::state::PyreEnv);
        pyre_jit_trace::sortkey_state::SortkeyJitState::create_sym(&meta, 0).loop_header_pc()
    };
    let (strategy_type, tp, mut sym) = sortkey_sym_from_rebuilt_portal(mainjitcode, portal_pc);
    // `drive_sortkey_trace` pins the two greens and the two GC reds
    // (`list_w`, `w_callable`) across `force_start_tracing` /
    // `interpret` / `compile_loop`. The same objects are live across this
    // walk and `compile_sortkey_bridge_close`.
    let list_w = concrete_ref_of(sym.list_w).unwrap_or(PY_NULL);
    let w_callable = concrete_ref_of(sym.w_callable).unwrap_or(PY_NULL);
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[strategy_type, tp, list_w, w_callable]);
    let strategy_type = roots.get(base);
    let tp = roots.get(base + 1);
    {
        use majit_metainterp::JitState;
        let (driver, _) = crate::eval::driver_pair();
        let mut tracing_session = driver.tracing_session();
        let meta = tracing_session.meta_mut();
        let trace_meta = pyre_jit_trace::sortkey_state::SortkeyJitState { strategy_type, tp }
            .build_meta(0, &pyre_jit_trace::state::PyreEnv);
        meta.begin_trace_session(trace_meta);
    }

    let resume = {
        let (driver, _) = crate::eval::driver_pair();
        driver
            .tracing_session()
            .meta_mut()
            .prepare_resume_from_failure()
    };
    if let majit_metainterp::PrepareResumeFromFailure::ExitFrameWithExceptionRef(exc) = resume {
        abort_active_bridge_trace("resume exits the frame with an exception");
        return BridgeResolution::FinishedException(pyre_jit_trace::state::ConcreteValue::Ref(
            exc.0 as PyObjectRef,
        ));
    }

    // `pyjitpl.py MetaInterp.reached_loop_header`: a CloseLoop that only
    // appends a merge point (`cancelled, tracing more...`) RETURNS and
    // `_interpret` keeps recording. Re-enter `interpret` from that merge
    // point until compile, finish, or abort.
    loop {
        let action = {
            let (driver, _) = crate::eval::driver_pair();
            driver
                .tracing_session()
                .meta_mut()
                .interpret(&mut sym, portal_pc)
        };
        if majit_metainterp::majit_log_enabled() {
            eprintln!(
                "[sortkey] bridge interpret action={action:?} key={green_key} descr=0x{:x}",
                majit_ir::descr_identity(descr_arc)
            );
        }
        match action {
            majit_metainterp::TraceAction::CloseLoop => {
                // `jitdriver.rs` CloseLoop reads `reached_loop_header`
                // `close_jump_boxes` (`live_arg_boxes` after leftover).
                // `collect_jump_args` is the guard-fail InputArgs.
                let jump_args = {
                    let (driver, _) = crate::eval::driver_pair();
                    driver
                        .tracing_session()
                        .meta_mut()
                        .trace_ctx()
                        .and_then(|ctx| {
                            ctx.close_jump_boxes
                                .as_ref()
                                .map(|b| b.iter().map(|(op, _)| *op).collect::<Vec<_>>())
                        })
                };
                if let Some(jump_args) = jump_args {
                    if let Some(resolution) = compile_sortkey_bridge_close(green_key, &jump_args) {
                        return resolution;
                    }
                } else {
                    abort_active_bridge_trace("no close_jump_boxes");
                    return BridgeResolution::ResumeBlackhole;
                }
            }
            majit_metainterp::TraceAction::CloseLoopWithArgs { jump_args, .. } => {
                if let Some(resolution) = compile_sortkey_bridge_close(green_key, &jump_args) {
                    return resolution;
                }
            }
            other => return apply_sortkey_bridge_action(other, &sym),
        }
    }
}

/// Rebuild [`SortkeySym`] from the portal frame `rebuild_from_resumedata`
/// left on the framestack.
///
/// Greens `strategy_type`/`tp` come from `green_r`. Reds are the recorded
/// merge-point list (`jtransform.py` `autodetect_jit_markers_redvars` /
/// `red_marker_positions`): walk that list and consume `red_i`/`red_r`
/// in kind order. Marker operand `i` is live (`listobject.py`
/// `_compute_keys_for_sorting`).
fn sortkey_sym_from_rebuilt_portal(
    mainjitcode: &majit_metainterp::JitCode,
    portal_pc: usize,
) -> (
    PyObjectRef,
    PyObjectRef,
    pyre_jit_trace::sortkey_state::SortkeySym,
) {
    use majit_metainterp::JitState;
    let dummy_meta = pyre_jit_trace::sortkey_state::SortkeyJitState {
        strategy_type: PY_NULL,
        tp: PY_NULL,
    }
    .build_meta(0, &pyre_jit_trace::state::PyreEnv);
    let mut sym = pyre_jit_trace::sortkey_state::SortkeyJitState::create_sym(&dummy_meta, 0);
    if portal_pc + 2 >= mainjitcode.code.len() {
        return (PY_NULL, PY_NULL, sym);
    }
    let banks = majit_metainterp::decode_jit_merge_point_banks(&mainjitcode.code, portal_pc);
    let recorded = pyre_jit_trace::jitcode_runtime::compiled_reds(
        pyre_jit_trace::sortkey_state::SORTKEY_PORTAL_KEY,
        &pyre_jit_trace::sortkey_state::SORTKEY_MARKER_REDS,
    );
    let (strategy_type_op, tp_op, red_ops) = {
        let (driver, _) = crate::eval::driver_pair();
        let meta = driver.read_attempt();
        let framestack = meta.framestack.borrow();
        let Some(frame) = framestack
            .frames
            .iter()
            .find(|frame| frame.jitcode.try_index() == mainjitcode.try_index())
        else {
            return (PY_NULL, PY_NULL, sym);
        };
        let strategy_type_op = banks
            .green_r
            .first()
            .and_then(|&reg| frame.ref_regs.get(reg).copied().flatten());
        let tp_op = banks
            .green_r
            .get(1)
            .and_then(|&reg| frame.ref_regs.get(reg).copied().flatten());
        let mut int_i = 0usize;
        let mut ref_i = 0usize;
        let mut red_ops = Vec::with_capacity(recorded.len());
        for (_, ty) in recorded.iter() {
            let op = match *ty {
                majit_ir::Type::Int => {
                    let op = banks
                        .red_i
                        .get(int_i)
                        .and_then(|&reg| frame.int_regs.get(reg).copied().flatten());
                    int_i += 1;
                    op
                }
                majit_ir::Type::Ref => {
                    let op = banks
                        .red_r
                        .get(ref_i)
                        .and_then(|&reg| frame.ref_regs.get(reg).copied().flatten());
                    ref_i += 1;
                    op
                }
                majit_ir::Type::Float => panic!("sortkey marker red is float"),
                majit_ir::Type::Void => None,
            };
            red_ops.push(op);
        }
        (strategy_type_op, tp_op, red_ops)
    };
    for ((name, _), op) in recorded.iter().zip(red_ops) {
        let Some(op) = op else {
            continue;
        };
        match *name {
            "i" => sym.i = op,
            "list_w" => sym.list_w = op,
            "w_callable" => sym.w_callable = op,
            other => panic!("unknown sortkey marker red `{other}`"),
        }
    }
    let strategy_type = strategy_type_op
        .and_then(concrete_ref_of)
        .unwrap_or(PY_NULL);
    let tp = tp_op.and_then(concrete_ref_of).unwrap_or(PY_NULL);
    (strategy_type, tp, sym)
}

fn apply_sortkey_bridge_action(
    action: majit_metainterp::TraceAction,
    sym: &pyre_jit_trace::sortkey_state::SortkeySym,
) -> BridgeResolution {
    use majit_metainterp::JitState;
    let jump_args_from_sym =
        || pyre_jit_trace::sortkey_state::SortkeyJitState::collect_jump_args(sym);
    match action {
        majit_metainterp::TraceAction::CompileTrace => {
            let jump_args = jump_args_from_sym();
            let live_args = live_sortkey_args(&jump_args);
            let (driver, _) = crate::eval::driver_pair();
            driver.tracing_session().meta_mut().finish_trace_live();
            driver.tracing_session().meta_mut().clear_pending_abort();
            driver.tracing_session().meta_mut().clear_trace_session();
            match live_args {
                Some(args) => BridgeResolution::CompiledContinueLive(args),
                None => BridgeResolution::ResumeBlackhole,
            }
        }
        majit_metainterp::TraceAction::Finish {
            finish_args,
            finish_arg_types,
            exit_with_exception,
            exc_value,
        } => {
            // pyjitpl.py `compile_done_with_this_frame`: FINISH with
            // `done_with_this_frame_descr_void`, then `compile.compile_trace`.
            if exit_with_exception {
                drain_backend_jit_exc();
            }
            let compile_result = {
                let (driver, _) = crate::eval::driver_pair();
                driver
                    .tracing_session()
                    .meta_mut()
                    .compile_finish_from_active_session(
                        &finish_args,
                        finish_arg_types,
                        exit_with_exception,
                    )
            };
            if let Err(stb) = compile_result {
                let (driver, _) = crate::eval::driver_pair();
                driver
                    .tracing_session()
                    .meta_mut()
                    .aborted_tracing(stb.reason);
            }
            if exit_with_exception {
                BridgeResolution::FinishedException(pyre_jit_trace::state::ConcreteValue::Ref(
                    exc_value as PyObjectRef,
                ))
            } else {
                BridgeResolution::Finished(pyre_jit_trace::state::ConcreteValue::Null)
            }
        }
        majit_metainterp::TraceAction::SegmentedLoop
        | majit_metainterp::TraceAction::SegmentedBridge { .. } => {
            cancel_sortkey_bridge_walk(majit_metainterp::SwitchToBlackhole {
                reason: majit_metainterp::counters::ABORT_SEGMENTED_TRACE,
                raising_exception: false,
            })
        }
        majit_metainterp::TraceAction::SwitchToBlackhole(stb) => cancel_sortkey_bridge_walk(stb),
        _ => {
            let stb = {
                let (driver, _) = crate::eval::driver_pair();
                crate::eval::interpret_abort_switch_to_blackhole(&driver.read_attempt())
            };
            cancel_sortkey_bridge_walk(stb)
        }
    }
}

fn live_sortkey_args(jump_args: &[majit_ir::OpRef]) -> Option<Vec<majit_ir::Value>> {
    let n = pyre_jit_trace::jitcode_runtime::compiled_jit_driver_for_key(
        pyre_jit_trace::sortkey_state::SORTKEY_PORTAL_KEY,
    )?
    .red_marker_positions
    .as_ref()?
    .len();
    if jump_args.len() < n {
        return None;
    }
    let (driver, _) = crate::eval::driver_pair();
    let meta = driver.read_attempt();
    let ctx = meta.trace_ctx_ref()?;
    jump_args[..n]
        .iter()
        .map(|op| ctx.concrete_of_opref(*op))
        .collect()
}

/// `pyjitpl.py MetaInterp.reached_loop_header` for a `sortkey_jmp` bridge
/// close (`TraceAction::CloseLoop` / `CloseLoopWithArgs`).
///
/// `if not self.partial_trace:` then
/// `has_compiled_targets(get_procedure_token(greenboxes))` →
/// `compile_trace(live_arg_boxes, ptoken)`. Success is
/// `raise_if_successful`. Failure does not give the trace up: control
/// falls into `compile_loop` while the tracer is live. A drained tracer
/// ends the walk with the reason `MetaInterp` staged.
/// `compile_loop` success is `raise_if_successful` →
/// `raise_continue_running_normally`. `CompileOutcome::Cancelled` with a
/// live tracer is `cancelled, tracing more...`
/// (`current_merge_points.append`); `None` tells the interpret loop to
/// keep recording. `Cancelled` after the tracer is taken, or `Aborted`,
/// ends the walk with the staged reason. `SwitchToBlackhole` carries its
/// reason through to `run_blackhole_interp_to_cancel_tracing`.
fn compile_sortkey_bridge_close(
    green_key: u64,
    jump_args: &[majit_ir::OpRef],
) -> Option<BridgeResolution> {
    let boxes: Vec<Operand> = {
        let (driver, _) = crate::eval::driver_pair();
        let mut tracing_session = driver.tracing_session();
        let meta = tracing_session.meta_mut();
        let ctx = meta.trace_ctx().expect("compile_trace: live TraceCtx");
        jump_args
            .iter()
            .copied()
            .map(|r| ctx.operand_for(r))
            .collect()
    };
    let (has_targets, has_partial_trace) = {
        let (driver, _) = crate::eval::driver_pair();
        let meta = driver.read_attempt();
        (
            meta.has_compiled_targets(green_key),
            meta.partial_trace().is_some(),
        )
    };
    if has_targets && !has_partial_trace {
        let outcome = {
            let (driver, _) = crate::eval::driver_pair();
            driver
                .tracing_session()
                .meta_mut()
                .compile_trace(green_key, &boxes, true)
        };
        match outcome {
            majit_metainterp::CompileOutcome::Compiled { .. } => {
                return Some(finish_sortkey_bridge_compiled(live_sortkey_args(jump_args)));
            }
            _ => {
                let still_tracing = {
                    let (driver, _) = crate::eval::driver_pair();
                    driver.is_tracing()
                };
                if !still_tracing {
                    return Some(end_sortkey_bridge_drained_compile());
                }
                // `reached_loop_header`: compile_trace did not raise;
                // fall through to the `current_merge_points` scan.
            }
        }
    }

    // Collect live reds before `compile_loop` takes the tracer
    // (`compile_loop_body` `self.tracing.take()`).
    let live_args = live_sortkey_args(jump_args);
    let outcome = {
        let (driver, _) = crate::eval::driver_pair();
        driver.tracing_session().meta_mut().compile_loop(&boxes)
    };
    if majit_metainterp::majit_log_enabled() {
        eprintln!("[sortkey] bridge compile_loop outcome={outcome:?} key={green_key}");
    }
    match outcome {
        majit_metainterp::CompileOutcome::Compiled { .. } => {
            Some(finish_sortkey_bridge_compiled(live_args))
        }
        majit_metainterp::CompileOutcome::SwitchToBlackhole { reason } => Some(
            cancel_sortkey_bridge_walk(majit_metainterp::SwitchToBlackhole {
                reason,
                raising_exception: false,
            }),
        ),
        majit_metainterp::CompileOutcome::Cancelled => {
            let still_tracing = {
                let (driver, _) = crate::eval::driver_pair();
                driver.is_tracing()
            };
            if still_tracing {
                if majit_metainterp::majit_log_enabled() {
                    eprintln!("[sortkey] cancelled, tracing more...");
                }
                let (driver, _) = crate::eval::driver_pair();
                let mut tracing_session = driver.tracing_session();
                let meta = tracing_session.meta_mut();
                let _ = meta.take_keep_tracing_after_close();
                if let Some(ctx) = meta.trace_ctx() {
                    ctx.resume_walk_after_close();
                }
                None
            } else {
                // Bridges never mark `JC_TRACING` (`handle_guard_failure`).
                Some(BridgeResolution::ResumeBlackhole)
            }
        }
        majit_metainterp::CompileOutcome::Aborted => Some(end_sortkey_bridge_drained_compile()),
    }
}

/// End a jd4 bridge close whose compile already drained History.
/// `MetaInterp.abort_trace` consumes the `pending_abort_reason` the
/// compile staged (`pyjitpl.py aborted_tracing(stb.reason)`).
fn end_sortkey_bridge_drained_compile() -> BridgeResolution {
    let (driver, _) = crate::eval::driver_pair();
    driver.tracing_session().meta_mut().abort_trace(false);
    BridgeResolution::ResumeBlackhole
}

fn finish_sortkey_bridge_compiled(live_args: Option<Vec<majit_ir::Value>>) -> BridgeResolution {
    let (driver, _) = crate::eval::driver_pair();
    driver.tracing_session().meta_mut().finish_trace_live();
    driver.tracing_session().meta_mut().clear_pending_abort();
    driver.tracing_session().meta_mut().clear_trace_session();
    match live_args {
        Some(args) => BridgeResolution::CompiledContinueLive(args),
        None => BridgeResolution::ResumeBlackhole,
    }
}

fn apply_bridge_interpret_action(
    action: majit_metainterp::TraceAction,
    green_key: u64,
    sym_jump_args: Vec<majit_ir::OpRef>,
    continue_args: ContinueArgs,
    mainjitcode: &majit_metainterp::JitCode,
    portal_pc: usize,
) -> BridgeResolution {
    let jump_args_from_frame =
        || portal_red_jump_args(mainjitcode, portal_pc).unwrap_or(sym_jump_args.clone());
    match action {
        majit_metainterp::TraceAction::CompileTrace => {
            // `reached_loop_header` already compiled into an existing
            // target. Collect the merge-point live args the close sits on;
            // the action itself carries none. Prefer the portal frame's
            // reds after the walk (`opimpl_jit_merge_point` listed them).
            let jump_args = jump_args_from_frame();
            let live_args = continue_live_args(&jump_args, continue_args);
            let (driver, _) = crate::eval::driver_pair();
            driver.tracing_session().meta_mut().finish_trace_live();
            driver.tracing_session().meta_mut().clear_pending_abort();
            driver.tracing_session().meta_mut().clear_trace_session();
            match live_args {
                Some(args) => BridgeResolution::CompiledContinueLive(args),
                None => BridgeResolution::ResumeBlackhole,
            }
        }
        majit_metainterp::TraceAction::Finish {
            finish_args,
            finish_arg_types,
            exit_with_exception,
            exc_value,
        } => {
            // `pyjitpl.py MetaInterp.finishframe` compiles first, then
            // reads the result box. `listobject.py`
            // `_do_extend_from_iterable` is `DoneWithThisFrameInt`
            // (`warmspot.py` `handle_jitexception`); a Ref-only read
            // turned that integer into `Finished(Null)` and parked the
            // list by length-delta.
            if exit_with_exception {
                drain_backend_jit_exc();
            }
            let finish_ir = if exit_with_exception {
                Some(majit_ir::Value::Ref(majit_ir::GcRef(exc_value as usize)))
            } else {
                let (driver, _) = crate::eval::driver_pair();
                finish_args.first().and_then(|op| {
                    driver
                        .tracing_session()
                        .meta_mut()
                        .trace_ctx()
                        .and_then(|ctx| ctx.concrete_of_opref(*op))
                })
            };
            let mut result_obj: PyObjectRef = match finish_ir {
                Some(majit_ir::Value::Ref(majit_ir::GcRef(ptr))) if ptr != 0 => ptr as PyObjectRef,
                _ => PY_NULL,
            };
            let compile_result = if result_obj.is_null() {
                let (driver, _) = crate::eval::driver_pair();
                driver
                    .tracing_session()
                    .meta_mut()
                    .compile_finish_from_active_session(
                        &finish_args,
                        finish_arg_types,
                        exit_with_exception,
                    )
            } else {
                pyre_object::with_roots!(result_obj => {
                    let (driver, _) = crate::eval::driver_pair();
                    driver.tracing_session().meta_mut().compile_finish_from_active_session(
                        &finish_args,
                        finish_arg_types,
                        exit_with_exception,
                    )
                })
            };
            if let Err(stb) = compile_result {
                let (driver, _) = crate::eval::driver_pair();
                driver
                    .tracing_session()
                    .meta_mut()
                    .aborted_tracing(stb.reason);
            }
            if exit_with_exception {
                BridgeResolution::FinishedException(pyre_jit_trace::state::ConcreteValue::Ref(
                    result_obj,
                ))
            } else {
                BridgeResolution::Finished(novable_finish_concrete(finish_ir))
            }
        }
        majit_metainterp::TraceAction::CloseLoop => {
            let jump_args = jump_args_from_frame();
            compile_bridge_jump(green_key, &jump_args, continue_args)
        }
        majit_metainterp::TraceAction::CloseLoopWithArgs { jump_args, .. } => {
            compile_bridge_jump(green_key, &jump_args, continue_args)
        }
        // `pyjitpl.py _create_segmented_trace_and_blackhole` ends in
        // `SwitchToBlackhole(ABORT_SEGMENTED_TRACE)`.
        majit_metainterp::TraceAction::SegmentedLoop
        | majit_metainterp::TraceAction::SegmentedBridge { .. } => cancel_novable_bridge_walk(
            majit_metainterp::SwitchToBlackhole {
                reason: majit_metainterp::counters::ABORT_SEGMENTED_TRACE,
                raising_exception: false,
            },
            continue_args,
        ),
        majit_metainterp::TraceAction::SwitchToBlackhole(stb) => {
            cancel_novable_bridge_walk(stb, continue_args)
        }
        _ => {
            let stb = {
                let (driver, _) = crate::eval::driver_pair();
                crate::eval::interpret_abort_switch_to_blackhole(&driver.read_attempt())
            };
            cancel_novable_bridge_walk(stb, continue_args)
        }
    }
}

/// `pyjitpl.py MetaInterp._handle_guard_failure` catching
/// `SwitchToBlackhole`: `run_blackhole_interp_to_cancel_tracing(stb)`
/// converts the MIFrames the concrete walk reached into blackhole frames
/// (`blackhole.py convert_and_run_from_pyjitpl`) and runs them on. It does
/// not resume from the guard again, which would repeat what the walk ran.
fn cancel_novable_bridge_walk(
    stb: majit_metainterp::SwitchToBlackhole,
    continue_args: ContinueArgs,
) -> BridgeResolution {
    cancel_novable_bridge_walk_with(stb, |args| match continue_args {
        // The reds the blackhole reached the merge point with, in bank
        // order.
        ContinueArgs::Reds => {
            let reds = args
                .red_int
                .iter()
                .map(|&i| majit_ir::Value::Int(i))
                .chain(
                    args.red_ref
                        .iter()
                        .map(|&r| majit_ir::Value::Ref(majit_ir::GcRef(r as usize))),
                )
                .collect();
            BridgeResolution::CompiledContinueLive(reds)
        }
        // `warmspot.py handle_jitexception`: `generatorentry_driver` restarts
        // `portal_ptr(pycode, gen, w_arg)` from the merge point the blackhole
        // reached.
        ContinueArgs::GenEntry { .. } => {
            let w_gen = args.red_ref.first().copied().unwrap_or(0) as PyObjectRef;
            let w_arg = args.red_ref.get(1).copied().unwrap_or(0) as PyObjectRef;
            let pycode = args
                .green_ref
                .first()
                .copied()
                .map(|p| p as PyObjectRef)
                .filter(|&p| is_live_code(p))
                .or_else(|| pycode_of_generator(w_gen))
                .unwrap_or(PY_NULL);
            let w_arg = if w_arg.is_null() {
                pyre_object::w_none()
            } else {
                w_arg
            };
            BridgeResolution::CompiledContinueLive(vec![
                majit_ir::Value::Ref(majit_ir::GcRef(pycode as usize)),
                majit_ir::Value::Ref(majit_ir::GcRef(w_gen as usize)),
                majit_ir::Value::Ref(majit_ir::GcRef(w_arg as usize)),
            ])
        }
    })
}

fn cancel_tuple_hash_bridge_walk(stb: majit_metainterp::SwitchToBlackhole) -> BridgeResolution {
    cancel_novable_bridge_walk_with(stb, |args| {
        // `warmspot.py handle_jitexception`: `hash_driver` restarts
        // `portal_ptr` from the merge point the blackhole reached.
        // I/R banks are flattened through the rewritten red list.
        BridgeResolution::CompiledContinueLive(
            pyre_jit_trace::jitcode_runtime::compiled_red_values_from_kind_banks(
                pyre_jit_trace::tuplehash_state::TUPLEHASH_PORTAL_KEY,
                &args.red_int,
                &args.red_ref,
            ),
        )
    })
}

fn cancel_sortkey_bridge_walk(stb: majit_metainterp::SwitchToBlackhole) -> BridgeResolution {
    cancel_novable_bridge_walk_with(stb, |args| {
        // `warmspot.py handle_jitexception`: `sortkey_jmp` restarts
        // `portal_ptr` from the merge point the blackhole reached.
        // I/R banks are flattened through the rewritten red list.
        BridgeResolution::CompiledContinueLive(
            pyre_jit_trace::jitcode_runtime::compiled_red_values_from_kind_banks(
                pyre_jit_trace::sortkey_state::SORTKEY_PORTAL_KEY,
                &args.red_int,
                &args.red_ref,
            ),
        )
    })
}

/// `pyjitpl.py run_blackhole_interp_to_cancel_tracing` needs a live
/// portal frame. An empty stack is `finishframe` / `finishframe_exception`
/// already draining the portal (`blackhole.py convert_and_run_from_pyjitpl`).
///
/// A refused residual (`symbolic_residual_abort`) is not finishframe, but
/// `compile.py ResumeGuardDescr.handle_fail`'s else-arm must not
/// `resume_in_blackhole` from the guard deadframe after a mutating
/// residual has already run (`note_residual_committed` / `ITER_NEXT`):
/// list_extend would `space.next` again and append the collapsed
/// StopIteration as `None`.
fn cancelled_novable_portal_is_done(empty: bool, panicked: bool, residual_committed: bool) -> bool {
    empty && (!panicked || residual_committed)
}

/// `pyjitpl.py finishframe` result box as a novable portal resolution.
///
/// `warmspot.py handle_jitexception` `DoneWithThisFrameInt` carries the
/// portal integer (`listobject.py` `_do_extend_from_iterable` `return i`).
fn novable_finish_concrete(value: Option<majit_ir::Value>) -> pyre_jit_trace::state::ConcreteValue {
    match value {
        Some(majit_ir::Value::Int(i)) => pyre_jit_trace::state::ConcreteValue::Int(i),
        Some(majit_ir::Value::Float(f)) => pyre_jit_trace::state::ConcreteValue::Float(f),
        Some(majit_ir::Value::Ref(majit_ir::GcRef(ptr))) if ptr != 0 => {
            pyre_jit_trace::state::ConcreteValue::Ref(ptr as PyObjectRef)
        }
        _ => pyre_jit_trace::state::ConcreteValue::Null,
    }
}

fn cancel_novable_bridge_walk_with(
    stb: majit_metainterp::SwitchToBlackhole,
    map_crn: impl FnOnce(majit_metainterp::jitexc::ContinueRunningNormallyArgs) -> BridgeResolution,
) -> BridgeResolution {
    use majit_metainterp::jitexc::JitException;
    use pyre_jit_trace::state::ConcreteValue;

    if majit_metainterp::majit_log_enabled() {
        eprintln!(
            "[jit] bridge walk cancelled: reason={} raising_exception={}",
            stb.reason, stb.raising_exception
        );
    }
    let (no_continuation, empty, last_exc, panicked, residual_committed, finish_ir) = {
        let (driver, _) = crate::eval::driver_pair();
        let mut tracing_session = driver.tracing_session();
        let meta = tracing_session.meta_mut();
        // A failed instruction (`abort_after_panic`, a refused symbolic
        // residual) has no blackhole continuation. Missing `trace_ctx` is
        // not that: `jitdriver.rs` stages the abort handoff with
        // `is_some_and` on the same two flags, so a drained finishframe
        // whose recorder is already gone still counts as portal-done.
        let panicked = meta
            .trace_ctx()
            .is_some_and(|ctx| ctx.abort_after_panic || ctx.symbolic_residual_abort);
        let empty = meta.framestack.get_mut().frames.is_empty();
        // Empty-abort skips `publish_walk_abort_handoff`'s
        // `take_residual_committed`, so the latch is still here.
        let residual_committed = majit_metainterp::take_residual_committed();
        let finish_ir = meta
            .trace_ctx()
            .and_then(|ctx| ctx.walk_finish_values.first().copied());
        (
            empty || panicked,
            empty,
            meta.last_exc_value.get(),
            panicked,
            residual_committed,
            finish_ir,
        )
    };
    if majit_metainterp::majit_log_enabled() {
        eprintln!(
            "[jit] cancel novable empty={} panicked={} committed={} last_exc={:#x}",
            empty, panicked, residual_committed, last_exc
        );
    }
    if no_continuation {
        abort_active_bridge_trace("no blackhole continuation");
        // `pyjitpl.py run_blackhole_interp_to_cancel_tracing` converts the
        // walk's MIFrames (`blackhole.py convert_and_run_from_pyjitpl`)
        // and does not resume the guard. An empty stack is
        // `finishframe` / `finishframe_exception` already draining the
        // portal; ResumeBlackhole would repeat the walk's heap writes
        // (list_extend appending the next Ok after an exhausted iterator).
        if cancelled_novable_portal_is_done(empty, panicked, residual_committed) {
            if last_exc != 0 {
                return BridgeResolution::FinishedException(ConcreteValue::Ref(
                    last_exc as PyObjectRef,
                ));
            }
            return BridgeResolution::Finished(novable_finish_concrete(finish_ir));
        }
        return BridgeResolution::ResumeBlackhole;
    }
    let (driver, _) = crate::eval::driver_pair();
    let mut tracing_session = driver.tracing_session();
    let meta = tracing_session.meta_mut();
    match crate::eval::run_blackhole_interp_to_cancel_tracing(meta, stb) {
        JitException::DoneWithThisFrameRef(value) if value.as_usize() == 0 => {
            BridgeResolution::Finished(ConcreteValue::Null)
        }
        JitException::DoneWithThisFrameRef(value) => {
            BridgeResolution::Finished(ConcreteValue::Ref(value.as_usize() as PyObjectRef))
        }
        JitException::DoneWithThisFrameVoid => BridgeResolution::Finished(ConcreteValue::Null),
        JitException::DoneWithThisFrameInt(i) => BridgeResolution::Finished(ConcreteValue::Int(i)),
        JitException::DoneWithThisFrameFloat(f) => {
            BridgeResolution::Finished(ConcreteValue::Float(f))
        }
        JitException::ExitFrameWithExceptionRef(exc) => {
            BridgeResolution::FinishedException(ConcreteValue::Ref(exc.as_usize() as PyObjectRef))
        }
        JitException::ContinueRunningNormally(args) => map_crn(*args),
        JitException::BailToInterpreter => BridgeResolution::ResumeBlackhole,
    }
}

fn compile_bridge_jump(
    green_key: u64,
    jump_args: &[majit_ir::OpRef],
    continue_args: ContinueArgs,
) -> BridgeResolution {
    let (outcome, early_live_args) = {
        let (driver, _) = crate::eval::driver_pair();
        // recorder → compile edge (`MetaInterp.compile_trace` jumpargs).
        let boxes: Vec<Operand> = {
            let mut tracing_session = driver.tracing_session();
            let meta = tracing_session.meta_mut();
            let ctx = meta.trace_ctx().expect("compile_trace: live TraceCtx");
            jump_args
                .iter()
                .copied()
                .map(|r| ctx.operand_for(r))
                .collect()
        };
        // Target is `take_close_jump_into_key` if set, else
        // `reached_loop_header_key` (`pyjitpl.py` `reached_loop_header`
        // `get_procedure_token(greenboxes)`), falling back to the bridge's key.
        let jump_into = {
            let mut tracing_session = driver.tracing_session();
            let meta = tracing_session.meta_mut();
            let target = meta
                .trace_ctx()
                .and_then(|ctx| ctx.take_close_jump_into_key())
                .or_else(|| meta.reached_loop_header_key())
                .unwrap_or(green_key);
            Some(target).filter(|&target| {
                meta.partial_trace().is_none() && meta.has_compiled_targets(target)
            })
        };
        if let Some(target) = jump_into {
            (
                driver
                    .tracing_session()
                    .meta_mut()
                    .compile_trace(target, &boxes, true),
                None,
            )
        } else {
            // compile_loop takes the trace ctx.
            let live_args = continue_live_args(jump_args, continue_args);
            (
                driver.tracing_session().meta_mut().compile_loop(&boxes),
                Some(live_args),
            )
        }
    };
    match outcome {
        majit_metainterp::CompileOutcome::Compiled { .. } => {
            // `raise_continue_running_normally(live_arg_boxes, loop_token)`:
            // read the jump args' concretes before the session is cleared.
            let live_args =
                early_live_args.unwrap_or_else(|| continue_live_args(jump_args, continue_args));
            let (driver, _) = crate::eval::driver_pair();
            driver.tracing_session().meta_mut().finish_trace_live();
            driver.tracing_session().meta_mut().clear_pending_abort();
            driver.tracing_session().meta_mut().clear_trace_session();
            match live_args {
                Some(args) => BridgeResolution::CompiledContinueLive(args),
                None => BridgeResolution::ResumeBlackhole,
            }
        }
        _ => {
            cancel_novable_bridge_walk(majit_metainterp::SwitchToBlackhole::giveup(), continue_args)
        }
    }
}

/// compile.py handle_fail for call_assembler guard failures.
/// Checks must_compile (jitcounter.tick), and if threshold reached,
/// traces the alternate path via trace_and_compile_from_bridge.
///
/// pyjitpl.py `handle_guard_failure(self, resumedescr, deadframe)`
/// — descr identity is the only argument crossing the C-ABI boundary;
/// the receiver derives the green key from the recovered Arc, mirroring
/// `compile.py _trace_and_compile_from_bridge` which walks
/// `resumedescr.rd_loop_token.loop_token_wref()` for the owning JCT.
#[cfg(any(feature = "cranelift", feature = "dynasm"))]
fn jit_ca_handle_guard_failure(
    deadframe: *mut majit_backend::jitframe::JitFrame,
    descr_addr: usize,
    guard_value_operand: i64,
    guard_value_operand_present: bool,
) -> Option<i64> {
    // `compile.py AbstractResumeGuardDescr.handle_fail` has no live-value
    // precondition: it runs `must_compile` for every reported failure. A
    // GUARD_VALUE whose fail-argument vector is empty still has everything the
    // hotness decision needs, because the operand it hashes travels separately
    // in `guard_value_operand` (`compile.py make_a_counter_per_value` keys the
    // counter on the failing value, not on a fail argument). Bailing on
    // `num_values == 0` would leave such a guard without a counter tick, and so
    // without a bridge, forever. Only a null pointer with a non-zero length is
    // unusable — that pairing cannot be turned into a slice at all.
    // A stamp from an earlier failure is not this guard's.
    reset_ca_walk_handshake();
    if deadframe.is_null() {
        return None;
    }
    // The backend caller roots the jitframe around this callback
    // (`handle_fail_resume_guard` `OwnerRootGuard`) and reloads after
    // it returns. That cannot update this local pointer. Root here too
    // and reload after collecting calls (`llmodel.py grab_exc_value` only
    // reads; the slot is a GCREF the collector forwards on the live frame).
    // Match the option word like `FrameBox::frame_ptr`: `as_ref` on
    // `Option<OwnerRootGuard>` is residual and would pass a pointer to
    // the guard into `core::option::as_ref`.
    let deadframe_root = majit_gc::gc_owns_object(deadframe as usize)
        .then(|| majit_gc::shadow_stack::OwnerRootGuard::new(majit_ir::GcRef(deadframe as usize)));
    let mut deadframe = deadframe;
    macro_rules! reread_deadframe {
        () => {
            deadframe = match &deadframe_root {
                Some(root) => root.get().0 as *mut majit_backend::jitframe::JitFrame,
                None => deadframe,
            };
        };
    }
    // compile.py _trace_and_compile_from_bridge.  Native CA code
    // crosses the backend boundary with only the raw descr pointer; recover
    // the backend FailDescr Arc before any guard-failure routing so identity
    // is read from the descr just like PyPy reads `resumedescr`.  The
    // recovery is infallible for live JIT code —
    // `Backend::fail_descr_arc_from_addr` panics if the raw value is not
    // a live `FailDescrCell` pointer, matching RPython's
    // `cpu.get_latest_descr(deadframe)` (warmspot.py) which has no
    // failure mode.  `trace_and_compile_from_bridge` itself takes only
    // the descr Arc.
    let descr_arc: std::sync::Arc<dyn majit_ir::Descr> = {
        use majit_backend::Backend;
        let (driver, _) = crate::eval::driver_pair();
        driver
            .shared_meta()
            .backend()
            .fail_descr_arc_from_addr(descr_addr)
    };
    let Some(source_green_key) = bridge_source_green_key_from_descr(&descr_arc) else {
        return None;
    };
    let descr_fd = descr_arc
        .as_fail_descr()
        .expect("fail_descr_arc_from_addr returned non-FailDescr");
    // `compile.py handle_fail` receives the failing loop's `jitdriver_sd`
    // and `_trace_and_compile_from_bridge` rebuilds that driver's frames.
    // A driver with `virtualizable_info is None` has no PyFrame at failarg 0
    // (`resume.py consume_vref_and_vable_boxes`). Tick `must_compile`
    // regardless (`AbstractResumeGuardDescr.handle_fail`).
    let no_vinfo = {
        let (driver, _) = crate::eval::driver_pair();
        failing_loop_jitdriver_index(&descr_arc)
            .and_then(|idx| driver.shared_meta().jitdriver_has_vinfo(idx))
            == Some(false)
    };
    let n_fail_args = descr_fd.fail_arg_types().len();
    let fail_types = descr_fd.fail_arg_types();
    reread_deadframe!();
    let mut early_values: Vec<i64> = (0..n_fail_args)
        .map(|i| unsafe { majit_backend::get_int_value(deadframe, descr_fd, i) })
        .collect();
    let fail0 = early_values.first().copied().unwrap_or(0);
    let guard_value_operand = guard_value_operand_present.then_some(guard_value_operand);
    // Root every Ref failarg. `FrameRoot` only when the driver has a
    // virtualizable.
    let _early_roots = unsafe {
        majit_metainterp::resume::DeadFrameRefRoots::enter(&mut early_values, |index| {
            fail_types.get(index) == Some(&majit_ir::Type::Ref)
        })
    };
    let mut frame_root = if no_vinfo || fail0 == 0 {
        None
    } else {
        Some(FrameRoot::new(unsafe { &mut *(fail0 as *mut PyFrame) }))
    };

    // compile.py handle_fail traces exception guards the same as any other
    // (`must_compile` then `_trace_and_compile_from_bridge`). The exception
    // lives on the deadframe (`cpu.grab_exc_value`); read it here so
    // `_prepare_exception_resumption` / `prepare_resume_from_failure` see
    // the same value the general `handle_fail` path threads as `guard_exc`.
    let guard_exc = unsafe { (*deadframe).jf_guard_exc as i64 };
    let _guard_exc_root = majit_metainterp::blackhole::GuardExcRoot::park(guard_exc);

    // compile.py must_compile: jitcounter.tick(guard_hash, increment)
    // `warmspot.py assembler_call_helper` is built per jitdriver and
    // passes that `jd` to `handle_fail`. This callback is that helper;
    // the deadframe is the callee `execute_token` result, so the
    // closed-over `jd` is the callee driver's index.
    let (must_compile, _) = {
        let jitdriver_sd = failing_loop_jitdriver_index(&descr_arc)
            .unwrap_or(pyre_jit_trace::state::PyreJitState::PYPYJIT_JD_INDEX);
        let (driver, _) = crate::eval::driver_pair();
        driver.shared_meta().must_compile_with_values(
            &descr_arc,
            &[],
            guard_value_operand,
            source_green_key,
            jitdriver_sd,
        )
    };
    // compile.py: must_compile() and not stack_almost_full()
    if !must_compile || majit_metainterp::MetaInterp::<()>::stack_almost_full() {
        reread_deadframe!();
        unsafe {
            (*deadframe).jf_guard_exc = _guard_exc_root.get() as usize;
        }
        return None;
    }
    if !no_vinfo && frame_root.is_none() {
        reread_deadframe!();
        unsafe {
            (*deadframe).jf_guard_exc = _guard_exc_root.get() as usize;
        }
        return None;
    }

    if majit_metainterp::majit_log_enabled() {
        eprintln!(
            "[jit][ca-bridge] must_compile fired: key={} descr=0x{:x}",
            source_green_key, descr_fd as *const dyn majit_ir::FailDescr as *const () as usize,
        );
    }

    // compile.py try/finally: `start_compiling()` before
    // bridge, `done_compiling()` on every unwind path.  RAII guard
    // dispatches both via `descr.as_fail_descr()` (instance-method
    // dispatch per `compile.py`); drop pairs `done_compiling`
    // with the matching `start_compiling` even on panic.
    let resolution = {
        let _guard = crate::eval::GuardCompilingScope::new(&descr_arc);
        // `call_assembler = true`: a committed walk stamps the callee frame for
        // the blackhole hook. A JUMP attach returns `CompiledContinue` and
        // re-enters the portal; a finished walk returns its concrete.
        reread_deadframe!();
        let mut raw_values: Vec<i64> = (0..n_fail_args)
            .map(|i| unsafe { majit_backend::get_int_value(deadframe, descr_fd, i) })
            .collect();
        // The copy is not a JITFRAME: `jitframe_trace` cannot update it.
        // Root Ref slots for the same window `handle_fail` already covers
        // (`DeadFrameRefRoots` / `compute_gcmap`).
        // Same `compute_gcmap` rule as `handle_fail`.
        let _deadframe_roots = unsafe {
            majit_metainterp::resume::DeadFrameRefRoots::enter(&mut raw_values, |index| {
                if no_vinfo {
                    fail_types.get(index) == Some(&majit_ir::Type::Ref)
                } else {
                    // Slot 0 is the virtualizable (PyFrame). It is a GC
                    // object even when `fail_arg_types` has not yet classified
                    // it; a CA bridge walk that forces `f_locals` reads it
                    // as `live_vable_frame_addr`.
                    index == 0 || fail_types.get(index) == Some(&majit_ir::Type::Ref)
                }
            })
        };
        trace_and_compile_from_bridge(
            &descr_arc,
            frame_root.as_mut().map(|root| root.frame()),
            &raw_values,
            _guard_exc_root.get(),
            true,
        )
    };
    // The blackhole hook re-reads `jf_guard_exc` (`llmodel.py grab_exc_value`).
    // Write the forwarded word so a ResumeBlackhole fallback does not reuse
    // the pre-move address.
    reread_deadframe!();
    unsafe {
        (*deadframe).jf_guard_exc = _guard_exc_root.get() as usize;
    }

    if majit_metainterp::majit_log_enabled() {
        eprintln!(
            "[jit][ca-bridge] compiled={} key={} descr=0x{:x}",
            matches!(
                resolution,
                BridgeResolution::CompiledContinue | BridgeResolution::CompiledContinueLive(_)
            ),
            source_green_key,
            descr_fd as *const dyn majit_ir::FailDescr as *const () as usize,
        );
    }

    if !matches!(resolution, BridgeResolution::ResumeBlackhole) {
        // The callee completes here; no blackhole hook reads the stamp.
        reset_ca_walk_handshake();
    }
    match resolution {
        BridgeResolution::CompiledContinue => {
            // compile.py handle_fail must_compile arm raises
            // ContinueRunningNormally; handle_jitexception re-enters portal_ptr.
            // The bridge walk and compile allocate, so a minor collection may
            // have moved a nursery frame since `fail0` was read. The root holds
            // the forwarded address.
            if no_vinfo {
                None
            } else {
                let frame = frame_root
                    .as_mut()
                    .expect("pypyjit CA CompiledContinue holds a FrameRoot")
                    .frame() as *mut PyFrame as i64;
                Some(run_frame_through_portal(frame, PortalEntry::Resume))
            }
        }
        BridgeResolution::CompiledContinueLive(live) => {
            match continue_generatorentry_portal(&live) {
                Some(Ok(result)) => {
                    clear_residual_call_exception();
                    Some(result as i64)
                }
                Some(Err(err)) => Some(ca_finish_raise_word(
                    pyre_jit_trace::state::ConcreteValue::Ref(error_carrier_for_publication(err)),
                )),
                None => None,
            }
        }
        BridgeResolution::ResumeBlackhole => None,
        // `blackhole.py` `_exit_frame_with_exception` /
        // `jitexc.py` `ExitFrameWithExceptionRef`: the exception leaves
        // the assembler-called frame.
        BridgeResolution::FinishedException(cv) => Some(ca_finish_raise_word(cv)),
        // `interpret()` raising `DoneWithThisFrame`. The callee returned, so
        // an exception the walk published and caught is not its outcome.
        BridgeResolution::Finished(cv) => {
            clear_residual_call_exception();
            Some(ca_finish_return_word(
                cv,
                failing_loop_jitdriver_index(&descr_arc),
            ))
        }
    }
}

/// Concrete completion of the assembler-called frame:
/// `prepare_resume_from_failure` returned `ExitFrameWithExceptionRef` before
/// the walk, or the walk finished the frame (`interpret()` raising
/// `DoneWithThisFrame` or `ExitFrameWithExceptionRef`).
#[cfg(target_arch = "wasm32")]
enum CaFrameCompletion {
    Returned(pyre_jit_trace::state::ConcreteValue),
    Raised(pyre_jit_trace::state::ConcreteValue),
}

/// Feed a CALL_ASSEMBLER callee guard through the normal bridge-hotness path.
/// The caller has already recovered the live descriptor and exit values; the
/// rest is the same must-compile/bridge attachment sequence used by the native
/// CALL_ASSEMBLER guard callback above.
///
/// A bridge that does not compile takes the same resume as a guard whose
/// counter has not fired (`AbstractResumeGuardDescr.handle_fail`'s blackhole
/// arm). `done_compiling` clears `ST_BUSY_FLAG` and `jitcounter.tick` already
/// reset the counter, so a later failure ticks again.
#[cfg(target_arch = "wasm32")]
fn try_compile_ca_bridge(
    descr_arc: &std::sync::Arc<dyn majit_ir::Descr>,
    raw_values: &[i64],
    guard_value_operand: Option<i64>,
    // `cpu.grab_exc_value(deadframe)` (llmodel.py). `jit_ca_handle_guard_failure`
    // re-reads `jf_guard_exc` and threads that word; the wasm deopt has already
    // read that slot (`grab_exc_value` on the live jitframe).
    // `prepare_resume_from_failure` (pyjitpl.py) calls `execute_ll_raised` then
    // `handle_possible_exception`, so the bridge enters the handler with the
    // exception live. `0` is the no-exception resume. The caller keeps this
    // word rooted; it is rewritten to the forwarded address before return.
    guard_exc: &mut i64,
) -> Option<CaFrameCompletion> {
    let Some(source_green_key) = bridge_source_green_key_from_descr(descr_arc) else {
        return None;
    };
    let (must_compile, _) = {
        // Same `assembler_call_helper` `jd` as `jit_ca_handle_guard_failure`.
        let jitdriver_sd = failing_loop_jitdriver_index(descr_arc)
            .unwrap_or(pyre_jit_trace::state::PyreJitState::PYPYJIT_JD_INDEX);
        let (driver, _) = crate::eval::driver_pair();
        driver.shared_meta().must_compile_with_values(
            descr_arc,
            raw_values,
            guard_value_operand,
            source_green_key,
            jitdriver_sd,
        )
    };
    if !must_compile || majit_metainterp::MetaInterp::<()>::stack_almost_full() {
        return None;
    }
    let no_vinfo = guard_driver_has_no_vable(descr_arc);
    let guard_exc_root = majit_metainterp::blackhole::GuardExcRoot::park(*guard_exc);
    let resolution = {
        let _guard = crate::eval::GuardCompilingScope::new(descr_arc);
        if no_vinfo {
            trace_and_compile_from_bridge(descr_arc, None, raw_values, guard_exc_root.get(), true)
        } else {
            let frame_ptr = raw_values.first().copied().unwrap_or(0) as *mut PyFrame;
            if frame_ptr.is_null() {
                *guard_exc = guard_exc_root.get();
                return None;
            }
            let frame = unsafe { &mut *frame_ptr };
            trace_and_compile_from_bridge(
                descr_arc,
                Some(frame),
                raw_values,
                guard_exc_root.get(),
                true,
            )
        }
    };
    *guard_exc = guard_exc_root.get();
    // `blackhole.py` `_exit_frame_with_exception` /
    // `jitexc.py` `ExitFrameWithExceptionRef` leaves the assembler-called
    // frame.
    match resolution {
        BridgeResolution::FinishedException(cv) => Some(CaFrameCompletion::Raised(cv)),
        BridgeResolution::Finished(cv) => Some(CaFrameCompletion::Returned(cv)),
        BridgeResolution::CompiledContinueLive(live) if no_vinfo => {
            match continue_generatorentry_portal(&live) {
                Some(Ok(result)) => Some(CaFrameCompletion::Returned(
                    pyre_jit_trace::state::ConcreteValue::Ref(result),
                )),
                Some(Err(err)) => Some(CaFrameCompletion::Raised(
                    pyre_jit_trace::state::ConcreteValue::Ref(error_carrier_for_publication(err)),
                )),
                None => None,
            }
        }
        BridgeResolution::CompiledContinue
        | BridgeResolution::CompiledContinueLive(_)
        | BridgeResolution::ResumeBlackhole => None,
    }
}

/// Queue a deferred inline merge, called from the out-of-line bridge that
/// stands in for it once that bridge has been entered often enough to pay for
/// rebuilding its owner (`majit_backend_wasm::INLINE_TRIP_THRESHOLD`). Its
/// table slot is published through `set_inline_trip_helper_slot` during
/// `JIT_DRIVER` init, the way the CA deopt helper's is.
///
/// ⛔ This runs with the bridge on the wasm stack, inside the
/// `run_compiled` call that `execute_assembler` holds the driver mutably
/// across, so it must not reach the driver: it only records the id, and
/// `execute_assembler` installs the merge once the trace has returned.
///
/// Returns 0 because the trace drops the result.
#[cfg(target_arch = "wasm32")]
pub extern "C" fn wasm_jit_inline_trip(pending_slot: i64) -> i64 {
    majit_backend_wasm::record_inline_trip(pending_slot);
    0
}

/// Host completion for an in-guest self-recursive CALL_ASSEMBLER callee that
/// deopted (`PYRE_WASM_CA`). The wasm CA arm `call_indirect`s this through the
/// shared `__indirect_function_table` (its slot published via
/// `majit_backend_wasm::set_ca_deopt_helper_slot` during `JIT_DRIVER` init)
/// when an in-guest callee frame returns a non-finish `fail_index`.
///
/// It is the wasm analog of the dynasm/cranelift CA fast path's deopt leg
/// (`call_assembler_fast_path_heap` → `jit_blackhole_resume_from_guard`): build
/// a `DeadFrame` from the callee's already-run frame, then **blackhole-resume it
/// AT the guard PC** — so the callee's pre-guard work is not re-executed (unlike
/// a force / entry re-run) — and return the call result, a boxed Ref. A callee
/// that actually finished (a base case, or a chained-bridge finish the arm's
/// static fast-path set did not recognise) short-circuits to its output slot.
///
/// `frame_ptr` is the deopted callee frame; `compiled_ptr` is the source
/// loop's `CompiledWasmLoop`, both baked into the trace by `compile_bridge`.
#[cfg(target_arch = "wasm32")]
pub extern "C" fn wasm_ca_resume_deopt(frame_ptr: i64, compiled_ptr: i64) -> i64 {
    use majit_backend::Backend;
    let frame =
        majit_backend_wasm::dead_frame_from_ran_frame(compiled_ptr as usize, frame_ptr as usize);

    // Decode the exit through the same Backend accessors the host's outermost
    // deopt handling uses (`run_compiled_detailed_with_values`); extract owned
    // values so the driver borrow is released before the blackhole re-enters it.
    enum Outcome {
        Finished(i64),
        FinishedException(i64),
        Deopt {
            descr_arc: std::sync::Arc<dyn majit_ir::Descr>,
            raw_values: Vec<i64>,
            guard_value_operand: Option<i64>,
            guard_exc: i64,
            savedata: Option<majit_ir::GcRef>,
        },
    }
    let outcome = {
        let (driver, _) = crate::eval::driver_pair();
        let mi = driver.shared_meta();
        let backend = mi.backend();
        let descr_arc = backend.get_latest_descr_arc(&frame);
        let descr = descr_arc
            .as_fail_descr()
            .expect("CA deopt: get_latest_descr_arc returned a non-FailDescr Descr");
        if descr.is_finish() {
            let result = backend.get_ref_value(&frame, 0).as_usize() as i64;
            // compile.py ExitFrameWithExceptionDescrRef parity: a FINISH
            // descr is either DoneWithThisFrame (return the value) or
            // ExitFrameWithException (the callee raised; slot 0 holds the
            // exception). The self-recursive callee re-raised — propagate it
            // through the exception channel like the outer Finished arm
            // (`eval.rs`'s `handle_fail`) instead of banking it as the
            // recursive-call return, which would surface as `int + <exc>`.
            if descr.is_exit_frame_with_exception() {
                Outcome::FinishedException(result)
            } else {
                Outcome::Finished(result)
            }
        } else if let Some(value) = majit_backend::propagate_exception_handle_fail(
            descr,
            backend.grab_exc_value(&frame).0 as i64,
        ) {
            // `compile.py` `PropagateExceptionDescr.handle_fail`. Same
            // reader as the host exit: `grab_exc_value`, then
            // `memory_error` when the cell is null. Publish it the way
            // the ExitFrameWithException arm does.
            Outcome::FinishedException(value)
        } else {
            // compile.py `AbstractResumeGuardDescr.must_compile` reads a
            // GUARD_VALUE's actual operand directly from the deadframe before
            // hashing `(descr, value)`.  It need not be one of the guard's
            // fail arguments: wasm codegen parks that case in the trailing
            // `counter_value_spill` slot specifically for this read.  Keep it
            // while the in-guest CA frame is live, just as
            // `jit_ca_handle_guard_failure`'s native callback does; falling
            // back to `raw_values[index]` below turns an out-of-vector slot
            // into zero and merges every failing value into one hot counter.
            let guard_value_operand = majit_backend::guard_value_counter_slot(descr)
                .map(|slot| backend.get_value_direct(&frame, slot));
            let raw_values: Vec<i64> = descr
                .fail_arg_types()
                .iter()
                .enumerate()
                .map(|(i, &tp)| match tp {
                    majit_ir::Type::Int => backend.get_int_value(&frame, i),
                    majit_ir::Type::Ref => backend.get_ref_value(&frame, i).as_usize() as i64,
                    majit_ir::Type::Float => backend.get_float_value(&frame, i).to_bits() as i64,
                    majit_ir::Type::Void => 0,
                })
                .collect();
            let guard_exc = backend.grab_exc_value(&frame).0 as i64;
            let savedata = backend.get_savedata_ref(&frame);
            Outcome::Deopt {
                descr_arc,
                raw_values,
                guard_value_operand,
                guard_exc,
                savedata,
            }
        }
    };

    match outcome {
        Outcome::Finished(r) => r,
        // warmspot.py:998-1005 ExitFrameWithExceptionRef: the callee raised.
        // Publish the exception so the caller's GUARD_NO_EXCEPTION (after the
        // CALL_ASSEMBLER) fires, and return garbage — parity with
        // `handle_blackhole_result`'s ExitFrameWithExceptionRef arm.
        Outcome::FinishedException(exc) => {
            if exc != 0 {
                publish_residual_call_exception(exc as PyObjectRef);
            }
            0
        }
        Outcome::Deopt {
            descr_arc,
            mut raw_values,
            guard_value_operand,
            mut guard_exc,
            savedata,
        } => {
            // This `guard_exc` is a copy of `grab_exc_value` (`llmodel.py`).
            // Park it in `GUARD_EXC_VALUE` so `_prepare_exception_resumption`
            // reads the forwarded address, and keep the local rooted for the
            // blackhole resume after the bridge attempt.
            let _parked_guard_exc = majit_metainterp::blackhole::GuardExcRoot::park(guard_exc);
            let _guard_exc_root = BareRefRoot::register(&mut guard_exc);
            let no_vinfo = guard_driver_has_no_vable(&descr_arc);
            let fail_types: Vec<majit_ir::Type> = descr_arc
                .as_fail_descr()
                .map(|fd| fd.fail_arg_types().to_vec())
                .unwrap_or_default();
            // Same `compute_gcmap` rule as `handle_fail`.
            let _deadframe_roots = unsafe {
                majit_metainterp::resume::DeadFrameRefRoots::enter(&mut raw_values, |index| {
                    fail_types.get(index) == Some(&majit_ir::Type::Ref)
                })
            };
            // compile.py ResumeGuardForcedDescr.handle_fail reads
            // `cpu.get_savedata_ref(deadframe)` after the bridge attempt.
            // `dead_frame_from_ran_frame` already copied `jf_savedata`;
            // root that copy across the same window.
            let mut savedata_slot = [savedata.map_or(0, majit_ir::GcRef::as_usize) as i64];
            let _savedata_root = unsafe {
                majit_metainterp::resume::DeadFrameRefRoots::enter(&mut savedata_slot, |_| {
                    savedata.is_some()
                })
            };
            if let Some(completion) =
                try_compile_ca_bridge(&descr_arc, &raw_values, guard_value_operand, &mut guard_exc)
            {
                // The callee is complete. `blackhole.py` `_exit_frame_with_exception` /
                // `jitexc.py` `ExitFrameWithExceptionRef`: deliver it
                // ahead of the guard-state blackhole, which would resume
                // the frame the exception already left.
                reset_ca_walk_handshake();
                pyre_jit_trace::jitcode_dispatch::fbw_finish_concrete_reset();
                return match completion {
                    CaFrameCompletion::Raised(cv) => ca_finish_raise_word(cv),
                    // The callee returned, so an exception the walk published
                    // and caught is not its outcome.
                    CaFrameCompletion::Returned(cv) => {
                        clear_residual_call_exception();
                        ca_finish_return_word(cv, failing_loop_jitdriver_index(&descr_arc))
                    }
                };
            }
            // The walk above may have carried the callee past the guard —
            // running the resumed region to the callee's return, or committing
            // its end-of-walk state into the live frame — executing every
            // residual in it concretely.  Take the same completion the native
            // CA hook takes; the guard-state resume below would re-run that
            // region and apply its side effects a second time (#177).  This is
            // the wasm side of the `CA_WALK_*` handshake: nothing else on this
            // target reads those cells, so an unconsumed completion is silently
            // dropped into a replay.
            let ca_adopted_frame = CA_WALK_ADOPTED_FRAME.with(|c| c.replace(0));
            let callee_frame = if no_vinfo {
                0
            } else {
                raw_values.first().copied().unwrap_or(0) as usize
            };
            if let Some(result) = ca_complete_after_bridge_walk(ca_adopted_frame, callee_frame) {
                return result;
            }
            let savedata = savedata.map(|_| majit_ir::GcRef(savedata_slot[0] as usize));
            guard_exc = _parked_guard_exc.get();
            // The CALL_ASSEMBLER door owns `execute_frame`'s exit hooks, as in
            // `jit_blackhole_resume_from_guard`.
            let bh = crate::eval::resume_in_blackhole(
                &mut raw_values,
                &descr_arc,
                guard_exc,
                guard_driver_has_no_vable(&descr_arc),
                savedata,
                None,
                true,
            );
            handle_blackhole_result(bh, failing_loop_jitdriver_index(&descr_arc)).unwrap_or(0)
        }
    }
}

// ── Callee frame creation for call_assembler ─────────────────────

/// Public wrapper for trace-through inlining.
pub fn create_callee_frame_impl_pub(caller_frame: i64, callable: i64, args: &[PyObjectRef]) -> i64 {
    create_callee_frame_impl(caller_frame, callable, args)
}

fn fill_positional_defaults_for_jit_call<'a>(
    callable: PyObjectRef,
    w_code: PyObjectRef,
    args: &'a [PyObjectRef],
) -> Cow<'a, [PyObjectRef]> {
    let defaults = unsafe { function_get_defaults(callable) };
    let ndefaults = unsafe { pyre_interpreter::function::function_list_len(defaults) };
    if ndefaults == 0 {
        return Cow::Borrowed(args);
    }

    let code = unsafe { &*(pyre_interpreter::w_code_get_ptr(w_code)) };
    let nparams = code.arg_count as usize;
    if args.len() >= nparams {
        return Cow::Borrowed(args);
    }
    let first_default = nparams.saturating_sub(ndefaults);
    if args.len() < first_default {
        // function.py:_flat_pycall_defaults is entered only after argument
        // matching proves that all required positional parameters are present.
        // Do not synthesize PY_NULL for missing required args here; callers
        // that reach this helper without enough args must keep the original
        // frame shape and let the normal call/resume path handle the error.
        return Cow::Borrowed(args);
    }

    let defaults_to_load = nparams - first_default;
    let default_start = ndefaults - defaults_to_load;
    let mut full = Vec::with_capacity(nparams);
    full.extend_from_slice(args);
    for i in args.len()..nparams {
        if i >= first_default {
            let default_idx = default_start + (i - first_default);
            let default =
                unsafe { pyre_interpreter::function::function_list_getitem(defaults, default_idx) };
            if default.is_null() {
                if majit_metainterp::majit_log_enabled() {
                    eprintln!(
                        "[jit][defaults] list access failed default_idx={default_idx} defaults={defaults:p}"
                    );
                }
                return Cow::Borrowed(args);
            }
            full.push(default);
        } else {
            full.push(PY_NULL);
        }
    }
    Cow::Owned(full)
}

/// Locals `createframe` stores, matched the way `funccall` matches them.
///
/// `def f(*args)` has one local, and that local is the packed tuple.
/// Copying the raw positional into it makes `len(args)` raise
/// `TypeError` on the int. A mismatch still uses the defaults-only
/// slice: the assembler entry has no error return, and the previous
/// frame shape is what that path already ran. A refused allocation is
/// returned instead, and the frame creator publishes it.
fn scope_args_for_jit_callee(
    callable: PyObjectRef,
    w_code: PyObjectRef,
    args: &[PyObjectRef],
) -> Result<Vec<PyObjectRef>, pyre_interpreter::PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let mut live = Vec::with_capacity(2 + args.len());
    live.push(callable);
    live.push(w_code);
    live.extend_from_slice(args);
    let base = roots.pin_roots(&live);
    let callable = roots.get(base);
    let w_code = roots.get(base + 1);
    let mut positional = Vec::with_capacity(args.len());
    for i in 0..args.len() {
        positional.push(roots.get(base + 2 + i));
    }
    let code_ref = unsafe { &*(pyre_interpreter::w_code_get_ptr(w_code)) };
    match pyre_interpreter::call::fill_user_function_args(callable, code_ref, &positional, false) {
        Ok(filled) => return Ok(unsafe { (*filled).as_slice().to_vec() }),
        Err(e) if e.kind == pyre_interpreter::PyErrorKind::MemoryError => return Err(e),
        Err(_) => {}
    }
    let callable = roots.get(base);
    let w_code = roots.get(base + 1);
    positional.clear();
    for i in 0..args.len() {
        positional.push(roots.get(base + 2 + i));
    }
    Ok(fill_positional_defaults_for_jit_call(callable, w_code, &positional).into_owned())
}

/// Self-recursive entries have the caller's code and no function object,
/// so defaults stay unbound here. `pack_varargs` still builds the
/// `*args` / `**kwargs` locals `createframe` writes.
fn scope_args_for_jit_code(
    code: *const (),
    args: &[PyObjectRef],
) -> Result<Vec<PyObjectRef>, pyre_interpreter::PyError> {
    let code_ref = unsafe { &*(pyre_interpreter::w_code_get_ptr(code as PyObjectRef)) };
    let n = args.len();
    let roots = pyre_object::gc_roots::push_roots();
    let args_base = roots.pin_roots(args);
    let arr = pyre_interpreter::argument::alloc_args_array(n)?;
    let arr_slot = roots.pin_roots(&[arr as PyObjectRef]);
    let arr = roots.get(arr_slot) as *mut pyre_object::FixedObjectArray;
    for i in 0..n {
        unsafe { (*arr).set_ref(i, roots.get(args_base + i)) }
    }
    let packed = pyre_interpreter::call::pack_varargs(code_ref, roots.get(arr_slot) as *mut _)?;
    Ok(unsafe { (*packed).as_slice().to_vec() })
}

fn create_callee_frame_impl_1_boxed(
    caller_frame: i64,
    callable: PyObjectRef,
    boxed_arg: PyObjectRef,
) -> i64 {
    create_callee_frame_impl(caller_frame, callable as i64, &[boxed_arg])
}

fn create_self_recursive_callee_frame_impl_1_boxed(
    caller_frame: i64,
    boxed_arg: PyObjectRef,
) -> i64 {
    let caller = unsafe { &*(caller_frame as *const PyFrame) };
    let func_code = caller.pycode;
    let w_globals = caller.get_w_globals();
    // Read before the call: `alloc_callee_frame` resolves `__builtins__`, which
    // can run a user `__getitem__` and so collect.  What this line reports is
    // the operand the trace passed; `locals` below is the frame's own.
    let passed_arg = boxed_arg as usize;
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[func_code as PyObjectRef, w_globals, boxed_arg]);
    let execution_context = pyre_interpreter::call::getexecutioncontext();
    let func_code = roots.get(base) as *const ();
    let w_globals = roots.get(base + 1);
    let boxed_arg = roots.get(base + 2);
    let frame_ptr =
        alloc_matched_self_recursive_frame(func_code, w_globals, &[boxed_arg], execution_context);
    if !frame_ptr.is_null() && majit_metainterp::majit_log_enabled() {
        let f = unsafe { &*frame_ptr };
        eprintln!(
            "[jit][ca-frame] ptr={frame_ptr:p} locals=0x{:x} vsd={} boxed_arg=0x{passed_arg:x}",
            f.locals_cells_stack_w as usize, f.valuestackdepth,
        );
    }
    frame_ptr as i64
}

fn create_callee_frame_impl(_caller_frame: i64, callable: i64, args: &[PyObjectRef]) -> i64 {
    // `getexecutioncontext` can allocate the thread's first context. Pin
    // first, or that allocation forwards `callable` and the positionals
    // before the match below sees them.
    let roots = pyre_object::gc_roots::push_roots();
    let mut live = Vec::with_capacity(1 + args.len());
    live.push(callable as PyObjectRef);
    live.extend_from_slice(args);
    let base = roots.pin_roots(&live);
    let execution_context = pyre_interpreter::call::getexecutioncontext();
    let callable = roots.get(base);
    let mut positional = Vec::with_capacity(args.len());
    for i in 0..args.len() {
        positional.push(roots.get(base + 1 + i));
    }
    create_callee_frame_in_ctx(execution_context, callable, &positional)
}

/// [`create_callee_frame_impl`] with the execution context passed directly.
///
/// The caller frame contributes nothing else here — `function.py funccall`
/// builds the callee frame out of the *callee's* code, globals and closure,
/// and takes the execution context from the space.  A residual helper that
/// already holds `space.getexecutioncontext()` therefore has no reason to
/// resolve a caller frame for this.
fn create_callee_frame_in_ctx(
    execution_context: *const pyre_interpreter::PyExecutionContext,
    callable: PyObjectRef,
    args: &[PyObjectRef],
) -> i64 {
    // `fill_user_function_args` allocates the `*args` tuple. The code and
    // globals `createframe` stores are reloaded from these pins: the words
    // captured before that allocation are not live across it.
    let roots = pyre_object::gc_roots::push_roots();
    let mut live = Vec::with_capacity(1 + args.len());
    live.push(callable);
    live.extend_from_slice(args);
    let base = roots.pin_roots(&live);
    let callable = roots.get(base);
    let mut positional = Vec::with_capacity(args.len());
    for i in 0..args.len() {
        positional.push(roots.get(base + 1 + i));
    }
    let w_code = unsafe { pyre_interpreter::getcode(callable) };
    let filled = match scope_args_for_jit_callee(callable, w_code, &positional) {
        Ok(filled) => filled,
        Err(e) => {
            publish_residual_call_error(e);
            return 0;
        }
    };
    let callable = roots.get(base);
    let w_code = unsafe { pyre_interpreter::getcode(callable) };
    let w_globals = unsafe { function_get_globals_obj(callable) };
    alloc_callee_frame(w_code as *const (), &filled, w_globals, execution_context) as i64
}

/// Self-recursive entries carry code and globals as raw words. Pin them
/// across `pack_varargs` and reread, same as [`create_callee_frame_in_ctx`].
fn alloc_matched_self_recursive_frame(
    func_code: *const (),
    w_globals: PyObjectRef,
    args: &[PyObjectRef],
    execution_context: *const pyre_interpreter::PyExecutionContext,
) -> *mut PyFrame {
    let roots = pyre_object::gc_roots::push_roots();
    let mut live = Vec::with_capacity(2 + args.len());
    live.push(func_code as PyObjectRef);
    live.push(w_globals);
    live.extend_from_slice(args);
    let base = roots.pin_roots(&live);
    let mut positional = Vec::with_capacity(args.len());
    for i in 0..args.len() {
        positional.push(roots.get(base + 2 + i));
    }
    let func_code = roots.get(base) as *const ();
    let filled = match scope_args_for_jit_code(func_code, &positional) {
        Ok(filled) => filled,
        Err(e) => {
            publish_residual_call_error(e);
            return std::ptr::null_mut();
        }
    };
    let func_code = roots.get(base) as *const ();
    let w_globals = roots.get(base + 1);
    alloc_callee_frame(func_code, &filled, w_globals, execution_context)
}

#[majit_macros::dont_look_inside]
pub extern "C" fn jit_create_callee_frame_0(caller_frame: i64, callable: i64) -> i64 {
    create_callee_frame_impl(caller_frame, callable, &[])
}

#[majit_macros::dont_look_inside]
pub extern "C" fn jit_create_callee_frame_1(
    caller_frame: i64,
    callable: PyObjectRef,
    arg0: PyObjectRef,
) -> i64 {
    create_callee_frame_impl_1_boxed(caller_frame, callable, arg0)
}

/// Self-recursive single-arg variant.
///
/// This skips rediscovering code/globals from a function object and reuses the
/// caller frame's code/namespace/execution_context directly, which matches the
/// existing self-recursive raw helper path more closely.
#[majit_macros::dont_look_inside]
pub extern "C" fn jit_create_self_recursive_callee_frame_1(
    caller_frame: i64,
    arg0: PyObjectRef,
) -> i64 {
    debug_assert!(
        caller_frame != 0,
        "jit_create_self_recursive_callee_frame_1: caller_frame is null"
    );
    if caller_frame == 0 {
        // Invariant violation: fall back to heap allocation with a
        // minimal frame. RPython never aborts the process for JIT
        // invariant failures — it falls back to tracing abort or
        // blackhole resume.
        return 0;
    }
    create_self_recursive_callee_frame_impl_1_boxed(caller_frame, arg0)
}

/// Self-recursive raw-int variant: creates the frame WITHOUT boxing
/// the argument. The raw int is passed directly to compiled code via
/// CallAssemblerI inputargs. Boxing only happens on guard failure
/// (in force_fn / jit_force_self_recursive_call_raw_1).
///
/// RPython parity: compiled code uses jitframe slots, not PyFrame
/// locals. Frame locals are only needed for interpreter fallback.
#[majit_macros::dont_look_inside]
pub extern "C" fn jit_create_self_recursive_callee_frame_1_raw_int(
    caller_frame: *const PyFrame,
    raw_int_arg: i64,
) -> i64 {
    let caller = unsafe { &*(caller_frame) };
    let func_code = caller.pycode;
    let w_globals = caller.get_w_globals();
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[func_code as PyObjectRef, w_globals]);
    let boxed_at = roots.pin_roots(&[pyre_object::intobject::w_int_new(raw_int_arg)]);
    let execution_context = pyre_interpreter::call::getexecutioncontext();
    let func_code = roots.get(base) as *const ();
    let w_globals = roots.get(base + 1);
    let boxed = roots.get(boxed_at);

    let frame_ptr =
        alloc_matched_self_recursive_frame(func_code, w_globals, &[boxed], execution_context);
    if !frame_ptr.is_null() && majit_metainterp::majit_log_enabled() {
        let f = unsafe { &*frame_ptr };
        eprintln!(
            "[jit][ca-frame-raw] ptr={frame_ptr:p} locals=0x{:x} local0=0x{:x} vsd={} raw_arg={}",
            f.locals_cells_stack_w as usize,
            locals_w!(f)[0] as usize,
            f.valuestackdepth,
            raw_int_arg,
        );
    }
    frame_ptr as i64
}

/// Raw-int variant: accepts a raw int and boxes it internally.
/// Eliminates trace_box_int CallI from the trace (boxing folded into frame creation).
#[majit_macros::dont_look_inside]
pub extern "C" fn jit_create_callee_frame_1_raw_int(
    caller_frame: i64,
    callable: PyObjectRef,
    raw_int_arg: i64,
) -> i64 {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[callable]);
    let boxed_at = roots.pin_roots(&[pyre_object::intobject::w_int_new(raw_int_arg)]);
    let callable = roots.get(base);
    let boxed = roots.get(boxed_at);
    create_callee_frame_impl_1_boxed(caller_frame, callable, boxed)
}

#[majit_macros::dont_look_inside]
pub extern "C" fn jit_create_callee_frame_2(
    caller_frame: i64,
    callable: i64,
    arg0: PyObjectRef,
    arg1: PyObjectRef,
) -> i64 {
    create_callee_frame_impl(caller_frame, callable, &[arg0, arg1])
}

#[majit_macros::dont_look_inside]
pub extern "C" fn jit_create_callee_frame_3(
    caller_frame: i64,
    callable: i64,
    arg0: PyObjectRef,
    arg1: PyObjectRef,
    arg2: PyObjectRef,
) -> i64 {
    create_callee_frame_impl(caller_frame, callable, &[arg0, arg1, arg2])
}

#[majit_macros::dont_look_inside]
pub extern "C" fn jit_create_callee_frame_4(
    caller_frame: i64,
    callable: i64,
    arg0: PyObjectRef,
    arg1: PyObjectRef,
    arg2: PyObjectRef,
    arg3: PyObjectRef,
) -> i64 {
    create_callee_frame_impl(caller_frame, callable, &[arg0, arg1, arg2, arg3])
}

pub fn callee_frame_helper(nargs: usize) -> Option<*const ()> {
    match nargs {
        0 => Some(pyre_interpreter::residual_word_addr!(
            2,
            jit_create_callee_frame_0,
        )),
        1 => Some(pyre_interpreter::residual_word_addr!(
            3,
            jit_create_callee_frame_1,
        )),
        2 => Some(pyre_interpreter::residual_word_addr!(
            4,
            jit_create_callee_frame_2,
        )),
        3 => Some(pyre_interpreter::residual_word_addr!(
            5,
            jit_create_callee_frame_3,
        )),
        4 => Some(pyre_interpreter::residual_word_addr!(
            6,
            jit_create_callee_frame_4,
        )),
        _ => None,
    }
}

/// Force callee and return BOXED result for the retired inline-call path.
/// warmspot.py:449 result_type=REF: jit_force_callee_frame already
/// returns boxed Ref, so this is just a pass-through.
#[majit_macros::jit_may_force]
pub extern "C" fn jit_force_callee_frame_boxed(frame_ptr: i64) -> i64 {
    jit_force_callee_frame(frame_ptr)
}

#[majit_macros::dont_look_inside]
pub extern "C" fn jit_drop_callee_frame(frame_ptr: i64) {
    if frame_ptr & 1 != 0 {
        return;
    }
    let ptr = frame_ptr as *mut PyFrame;
    if majit_metainterp::majit_log_enabled() {
        eprintln!("[jit][ca-drop] ptr={ptr:p}");
    }
    unroot_callee_frame(ptr);
}

// Blackhole helper functions
//
// RPython blackhole.py: bhimpl_recursive_call_i, bhimpl_residual_call_*
//
// These are called by the BlackholeInterpreter through JitCode.fn_ptrs.
// Residual calls execute without accidental JIT re-entry; recursive portal
// calls are routed explicitly through the jitdriver's portal runner.

fn bh_call_self_recursive_portal(
    ec: *const pyre_interpreter::PyExecutionContext,
    callable: PyObjectRef,
    args: &[PyObjectRef],
) -> Option<i64> {
    // "Is the caller running this same code object?" is an identity test on
    // the chain slot, which is what `vref_referent` exists for: it returns
    // what `topframeref` NAMES, without forcing.  `gettopframe_raw` forces,
    // and a force while the trace records clears the
    // `TOKEN_TRACING_RESCALL` marker (`virtualref.py:161-167`) that
    // `tracing_after_residual_call` reads back as "the callee escaped this
    // vref" — the probe would report its own read as an escape, and the
    // recorded `VIRTUAL_REF_FINISH` then materializes the caller frame on
    // every execution of the compiled trace.
    //
    // A null referent names no reachable frame (a caller that is still
    // virtual), so there is nothing to compare: decline, and the generic
    // residual below runs the call.
    let parent_frame_ptr =
        unsafe { pyre_interpreter::executioncontext::vref_referent((*ec).topframeref()) };
    if parent_frame_ptr.is_null() {
        return None;
    }
    let parent_frame = unsafe { &*parent_frame_ptr };
    let callable_code = unsafe { pyre_interpreter::getcode(callable) };
    if parent_frame.pycode != callable_code as *const () {
        return None;
    }
    if !recursive_force_cache_safe(callable) {
        return None;
    }

    // blackhole.py get_portal_runner bhimpl_recursive_call_* reaches the
    // jitdriver's portal runner.  This branch narrows pyre's generic
    // Python CALL helper back to that shape for self-recursive portal
    // calls; non-recursive residual calls below remain opaque plain calls.
    let frame_ptr = create_callee_frame_in_ctx(ec, callable, args);
    if frame_ptr == 0 {
        return Some(0);
    }
    let frame_roots = pyre_object::gc_roots::push_roots();
    let frame_slot = frame_roots.pin_roots(&[frame_ptr as PyObjectRef]);
    let result = {
        let frame = unsafe { &mut *(frame_ptr as *mut PyFrame) };
        // The frame was built on the line above, so this entry is the callee's
        // activation and owes `execute_frame`'s hook bracket.
        crate::eval::portal_activation_result(frame)
    };
    let live_frame_ptr = frame_roots.get(frame_slot) as i64;
    jit_drop_callee_frame(live_frame_ptr);
    Some(match result {
        Ok(result) => result as i64,
        Err(err) => {
            publish_residual_call_error(err);
            0
        }
    })
}

/// RPython: bhimpl_recursive_call_i — call a Python function in blackhole mode.
///
/// The blackhole pops callable and args into registers before calling this.
/// blackhole.py bhimpl_residual_call parity: variable-arity call helper.
///
/// Convention: residual_call_r_r dispatches with
/// args=[callable, null_or_self, arg0, ..., argN].  RPython
/// `bhimpl_residual_call_r_r` (blackhole.py) carries no frame —
/// `cpu.bh_call_r(func, None, args_r, ...)` — and `bh_call_fn_impl` carries
/// none either: it takes `space.getexecutioncontext()` and threads that
/// through the dispatch, so no branch resolves a caller frame out of
/// `topframeref`.  `null_or_self` is the CALL opcode's self slot
/// (`eval.rs`'s `PyFrame::call`): non-null means a method receiver to prepend as
/// arg0, NULL means a plain call.
///
/// For nargs=0: fn(callable, null_or_self) → 2 args
/// For nargs=1: fn(callable, null_or_self, arg0) → 3 args
/// For nargs=2: fn(callable, null_or_self, arg0, arg1) → 4 args
/// etc.
pub extern "C" fn bh_call_fn(
    callable: PyObjectRef,
    null_or_self: PyObjectRef,
    arg0: PyObjectRef,
) -> i64 {
    bh_call_fn_impl(callable, null_or_self, &[arg0])
}

pub extern "C" fn bh_call_fn_0(callable: PyObjectRef, null_or_self: PyObjectRef) -> i64 {
    bh_call_fn_impl(callable, null_or_self, &[])
}

pub extern "C" fn bh_call_fn_2(
    callable: PyObjectRef,
    null_or_self: PyObjectRef,
    arg0: PyObjectRef,
    arg1: PyObjectRef,
) -> i64 {
    bh_call_fn_impl(callable, null_or_self, &[arg0, arg1])
}

pub extern "C" fn bh_call_fn_3(
    callable: PyObjectRef,
    null_or_self: PyObjectRef,
    a0: PyObjectRef,
    a1: PyObjectRef,
    a2: PyObjectRef,
) -> i64 {
    bh_call_fn_impl(callable, null_or_self, &[a0, a1, a2])
}

pub extern "C" fn bh_call_fn_4(
    callable: PyObjectRef,
    null_or_self: PyObjectRef,
    a0: PyObjectRef,
    a1: PyObjectRef,
    a2: PyObjectRef,
    a3: PyObjectRef,
) -> i64 {
    bh_call_fn_impl(callable, null_or_self, &[a0, a1, a2, a3])
}

pub extern "C" fn bh_call_fn_5(
    callable: PyObjectRef,
    null_or_self: PyObjectRef,
    a0: PyObjectRef,
    a1: PyObjectRef,
    a2: PyObjectRef,
    a3: PyObjectRef,
    a4: PyObjectRef,
) -> i64 {
    bh_call_fn_impl(callable, null_or_self, &[a0, a1, a2, a3, a4])
}

pub extern "C" fn bh_call_fn_6(
    callable: PyObjectRef,
    null_or_self: PyObjectRef,
    a0: PyObjectRef,
    a1: PyObjectRef,
    a2: PyObjectRef,
    a3: PyObjectRef,
    a4: PyObjectRef,
    a5: PyObjectRef,
) -> i64 {
    bh_call_fn_impl(callable, null_or_self, &[a0, a1, a2, a3, a4, a5])
}

pub extern "C" fn bh_call_fn_7(
    callable: PyObjectRef,
    null_or_self: PyObjectRef,
    a0: PyObjectRef,
    a1: PyObjectRef,
    a2: PyObjectRef,
    a3: PyObjectRef,
    a4: PyObjectRef,
    a5: PyObjectRef,
    a6: PyObjectRef,
) -> i64 {
    bh_call_fn_impl(callable, null_or_self, &[a0, a1, a2, a3, a4, a5, a6])
}

pub extern "C" fn bh_call_fn_8(
    callable: PyObjectRef,
    null_or_self: PyObjectRef,
    a0: PyObjectRef,
    a1: PyObjectRef,
    a2: PyObjectRef,
    a3: PyObjectRef,
    a4: PyObjectRef,
    a5: PyObjectRef,
    a6: PyObjectRef,
    a7: PyObjectRef,
) -> i64 {
    bh_call_fn_impl(callable, null_or_self, &[a0, a1, a2, a3, a4, a5, a6, a7])
}

/// Per-arity `bh_call_fn_<n>` thunks for nargs 9..=14, sharing the
/// `(callable, null_or_self, arg0..arg{n-1})` ABI of the explicit
/// `bh_call_fn_0..8` above.  nargs=14 (16 i64 params) is the ceiling
/// the backend dispatch table (`call_stub.rs::dispatch_arity_body!`,
/// `MAX_HOST_CALL_ARITY` = 16) supports; CALL with nargs > 14 falls
/// through to `emit_abort_permanent!`.
macro_rules! bh_call_fn_arity {
    ($name:ident; $($arg:ident),+ $(,)?) => {
        pub extern "C" fn $name(
            callable: PyObjectRef,
            null_or_self: PyObjectRef,
            $($arg: PyObjectRef),+
        ) -> i64 {
            bh_call_fn_impl(callable, null_or_self, &[$($arg),+])
        }
    };
}
bh_call_fn_arity!(bh_call_fn_9; a0, a1, a2, a3, a4, a5, a6, a7, a8);
bh_call_fn_arity!(bh_call_fn_10; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9);
bh_call_fn_arity!(bh_call_fn_11; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10);
bh_call_fn_arity!(bh_call_fn_12; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11);
bh_call_fn_arity!(bh_call_fn_13; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12);
bh_call_fn_arity!(bh_call_fn_14; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13);

/// CALL_KW residual shared body (`call_kw(callable, self_or_null,
/// positional, kwnames)` HLOp → per-arity `residual_call_r_r`).  Carries no
/// frame, like [`bh_call_fn_impl`]: `pyopcode.py CALL_FUNCTION_KW`
/// settles the C-profile question against its own frame and then calls the
/// frameless `space.call_args(w_function, args)`, which is what a residual
/// reaches.  The dispatched call may enter the JIT, as in [`bh_call_fn_impl`];
/// the caller's exception pair is parked across it.
/// `positional` is `arg0..argN-1` in positional order (keyword tail
/// included); `kwnames` is the constant kwnames tuple.  MayForce: keyword
/// binding and the dispatched call may run Python.
fn bh_call_kw_impl(
    callable: PyObjectRef,
    null_or_self: PyObjectRef,
    kwnames: PyObjectRef,
    positional: &[PyObjectRef],
) -> i64 {
    // Same ABI-root as [`bh_call_fn_impl`]: native copies are not rewritten
    // by a moving collection, and [`park_residual_call_exception`] may
    // `normalize` when the caller's exception pair is live.
    let npos = positional.len();
    let _roots = pyre_object::gc_roots::push_roots();
    let root_base = _roots.publish(&[callable, null_or_self, kwnames]);
    _roots.publish(positional);
    _roots.normalize(root_base, 3 + npos);
    let ec = pyre_interpreter::call::getexecutioncontext();
    assert!(
        !ec.is_null(),
        "bh_call_kw_impl requires a pinned execution context from \
         getexecutioncontext(); the eval loop must pin the execution context \
         before any residual call"
    );
    // `pyopcode.py CALL_FUNCTION_KW`'s C-profile diversion — see
    // [`residual_call_c_profile_frame`].  `call_kw` is `call_kw_in_ctx` with
    // the frame that settles it, plus the caller `FrameLocalsRoot` the
    // interpreter's own CALL_KW installs.
    let profile_frame = residual_call_c_profile_frame(ec, _roots.get(root_base));
    let profile_slot = if profile_frame.is_null() {
        None
    } else {
        let slot = _roots.publish(&[profile_frame as PyObjectRef]);
        _roots.normalize(slot, 1);
        Some(slot)
    };
    let saved_ctx = pyre_interpreter::call::take_last_exec_ctx();
    if !saved_ctx.is_null() {
        let _ = _roots.pin_root(saved_ctx as PyObjectRef);
    }
    pyre_interpreter::call::set_last_exec_ctx(ec);
    let parked = park_residual_call_exception();
    let callable = _roots.get(root_base);
    let null_or_self = _roots.get(root_base + 1);
    let kwnames = _roots.get(root_base + 2);
    let positional: Vec<PyObjectRef> = (0..npos).map(|i| _roots.get(root_base + 3 + i)).collect();
    let result = {
        match profile_slot {
            None => pyre_interpreter::call::call_kw_in_ctx(
                ec,
                callable,
                null_or_self,
                &positional,
                kwnames,
            ),
            Some(slot) => pyre_interpreter::call::call_kw(
                unsafe { &mut *(_roots.get(slot) as *mut pyre_interpreter::PyFrame) },
                callable,
                null_or_self,
                &positional,
                kwnames,
            ),
        }
    };
    unpark_residual_call_exception(parked);
    pyre_interpreter::call::set_last_exec_ctx(saved_ctx);
    match result {
        Ok(result) => result as i64,
        Err(mut err) => {
            publish_residual_call_error(err);
            0
        }
    }
}

/// Per-arity `bh_call_kw_<n>` thunks for the CALL_KW residual, ABI
/// `(callable, null_or_self, kwnames, arg0..arg{n-1})` = 3 + n i64 params.
/// The backend dispatch tops out at `MAX_HOST_CALL_ARITY` = 16 i64 args, so
/// the kwnames slot leaves room for nargs 0..=13; CALL_KW with nargs > 13
/// falls through to `emit_abort_permanent!`.
macro_rules! bh_call_kw_arity {
    ($name:ident; $($arg:ident),* $(,)?) => {
        pub extern "C" fn $name(
            callable: PyObjectRef,
            null_or_self: PyObjectRef,
            kwnames: PyObjectRef,
            $($arg: PyObjectRef),*
        ) -> i64 {
            bh_call_kw_impl(callable, null_or_self, kwnames, &[$($arg),*])
        }
    };
}
bh_call_kw_arity!(bh_call_kw_0;);
bh_call_kw_arity!(bh_call_kw_1; a0);
bh_call_kw_arity!(bh_call_kw_2; a0, a1);
bh_call_kw_arity!(bh_call_kw_3; a0, a1, a2);
bh_call_kw_arity!(bh_call_kw_4; a0, a1, a2, a3);
bh_call_kw_arity!(bh_call_kw_5; a0, a1, a2, a3, a4);
bh_call_kw_arity!(bh_call_kw_6; a0, a1, a2, a3, a4, a5);
bh_call_kw_arity!(bh_call_kw_7; a0, a1, a2, a3, a4, a5, a6);
bh_call_kw_arity!(bh_call_kw_8; a0, a1, a2, a3, a4, a5, a6, a7);
bh_call_kw_arity!(bh_call_kw_9; a0, a1, a2, a3, a4, a5, a6, a7, a8);
bh_call_kw_arity!(bh_call_kw_10; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9);
bh_call_kw_arity!(bh_call_kw_11; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10);
bh_call_kw_arity!(bh_call_kw_12; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11);
bh_call_kw_arity!(bh_call_kw_13; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12);

/// blackhole.py:1224 bhimpl_residual_call: cpu.bh_call_r.
/// RPython: cpu.bh_call_r (llmodel.py) invokes calldescr.call_stub_r
/// directly — a plain function-pointer call, no portal_runner indirection.
/// Only bhimpl_recursive_call_* (blackhole.py get_portal_runner) uses the portal
/// runner to re-enter JIT.
///
/// RPython `bhimpl_residual_call_r_r` (blackhole.py) carries no
/// frame: `cpu.bh_call_r(func, None, args_r, ...)`.  The user-function
/// dispatch below reads `execution_context` and the recursive-portal probe
/// walks the caller chain, so the parent frame is resolved here from the
/// execution context's top frame (`space.getexecutioncontext()
/// .gettopframe()`), matching the upstream frame-less ABI.
/// Whether the `PYRE_BH_NULL_ARG` residual-argument diagnostic is armed.
fn bh_null_arg_diag() -> bool {
    static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ARMED.get_or_init(|| std::env::var_os("PYRE_BH_NULL_ARG").is_some())
}

/// The frame a CALL-family residual owes `c_call` / `c_return` to, or null.
///
/// `baseobjspace.py call_valuestack` diverts to `call_args_and_c_profile` when
/// the executing frame is profiled AND the callable wraps a builtin code;
/// `pyopcode.py` CALL_FUNCTION_KW and CALL_FUNCTION_EX take the same diversion
/// with their own frame.  `eval.rs`'s own CALL asks it at the same point, on
/// the RAW callable before the `_Method` unwrap, which is where `w_func` is
/// read upstream — `function.py is_builtin_code` does that unwrap itself.
///
/// A residual of one of those three helpers IS the bytecode's own dispatch:
/// the codewriter emits one only for the CALL family.  So the frame the events
/// belong to is this context's top frame, and the distinction `call.rs
/// c_profile_frame` draws — the bytecode's dispatch reports, one made from
/// inside `descr_call` does not — is settled here by construction rather than
/// by a test.  Without this the residuals reach the builtin through the
/// frameless `space.call_args`, where the reporting arm does not exist.
///
/// `profilefunc` is read before the frame because `gettopframe_raw` is
/// `force_vref`: asking the frame first would materialize the virtualizable on
/// every residual call a compiled loop makes.  It cannot change the answer,
/// since `executioncontext.py call_trace` sets `is_being_profiled` only while
/// `profilefunc is not None`.  It can leave a frame whose profiler was
/// uninstalled mid-loop carrying a stale flag one entry longer than the plain
/// interpreter would, which costs that frame the profiled green key until its
/// next interpreted call clears it, and reports nothing either way.
///
/// Reading the top frame is only correct while no walker-inlined callee can be
/// executing under a profiler, because an inlined callee has no frame on
/// `topframeref` / `f_backref` — a builtin residual firing inside one would
/// report the inliner's frame. Two independent guards close that: at record
/// time `inline_call.rs` declines on `ec_hook_installed()`, so a trace recorded
/// under a hook inlines nothing; at execute time `is_being_profiled` is a
/// portal green, so a profiled frame cannot enter a trace compiled under the
/// unprofiled key, and a frame that predates the hook keeps the flag false and
/// is declined by the test below — which is what `call_valuestack` does
/// upstream, gating on the same per-frame flag.
/// `c_call_reports_the_callee_frame_not_the_inliners` pins both arms against
/// cpython and pypy3. Relaxing the inline decline breaks the first guard.
fn residual_call_c_profile_frame(
    ec: *const pyre_interpreter::PyExecutionContext,
    callable: PyObjectRef,
) -> *mut pyre_interpreter::PyFrame {
    if ec.is_null() || unsafe { (*ec).profilefunc.is_none() } {
        return std::ptr::null_mut();
    }
    if !pyre_interpreter::function::is_builtin_code(callable) {
        return std::ptr::null_mut();
    }
    let frame = unsafe { (*ec).gettopframe_raw() };
    if frame.is_null() || !unsafe { (*frame).get_is_being_profiled() } {
        return std::ptr::null_mut();
    }
    frame
}

fn bh_call_fn_impl(callable: PyObjectRef, null_or_self: PyObjectRef, args: &[PyObjectRef]) -> i64 {
    // RPython's blackhole residual-call thunk is itself translated, so its
    // incoming GCREF arguments are shadowstack roots for the whole helper
    // call.  This Rust ABI boundary is outside that transform: the backend
    // gcmap keeps the caller objects alive, but a moving collection cannot
    // rewrite these copied native parameters.  Root them immediately and
    // dispatch only values reloaded from the forwarded slots.
    //
    // Both runs are published before the one normalize, so no argument is
    // still unpublished when a foreign collector can first run, and the
    // arguments land contiguously after the two leading slots.
    let _roots = pyre_object::gc_roots::push_roots();
    let root_base = _roots.publish(&[callable, null_or_self]);
    _roots.publish(args);
    _roots.normalize(root_base, 2 + args.len());
    // Bound METHOD_TYPE already holds self. CALL's `null_or_self` is
    // PUSH_NULL (`compute_load_method_bound`); a leftover in that slot
    // is not a receiver (`list.append() 2 given`). Zero it so
    // `reload_args` and the `is_method` unwrap see the sentinel.
    // Method-form `[Function, receiver]` is `is_function`, not this.
    if unsafe { pyre_object::is_method(_roots.get(root_base)) }
        && !_roots.get(root_base + 1).is_null()
    {
        _roots.set(root_base + 1, pyre_object::PY_NULL);
    }
    // `eval.rs`'s `PyFrame::call` — a non-null null_or_self is the method receiver
    // (load_method_fast_path pushes `[w_descr, w_obj]`); the call proceeds
    // as `callable(null_or_self, *args)`.
    let reload_args = || {
        let null_or_self = _roots.get(root_base + 1);
        let mut values = Vec::with_capacity(args.len() + usize::from(!null_or_self.is_null()));
        if !null_or_self.is_null() {
            values.push(null_or_self);
        }
        values.extend((0..args.len()).map(|i| _roots.get(root_base + 2 + i)));
        values
    };
    // `space.getexecutioncontext()` (`call.rs`'s `getexecutioncontext` →
    // TLS-pinned EC the eval loop stamps on entry).  This is the whole of the
    // caller-side state the residual needs: `bhimpl_residual_call_r_r` takes no
    // frame, and every
    // frame the dispatch below builds takes its execution context from the
    // space rather than from a caller frame.  A null here means the EC was
    // never pinned before a residual call, which is a wiring bug, so
    // fail-fast rather than building callee frames against a null context.
    let ec = pyre_interpreter::call::getexecutioncontext();
    assert!(
        !ec.is_null(),
        "bh_call_fn_impl requires a pinned execution context from \
         getexecutioncontext(); the eval loop must pin the execution context \
         before any residual call"
    );
    if _roots.get(root_base).is_null() {
        let mut err = pyre_interpreter::PyError::new(
            pyre_interpreter::PyErrorKind::TypeError,
            "call on null callable".to_string(),
        );
        publish_residual_call_error(err);
        return 0;
    }
    // Diagnostic (`PYRE_BH_NULL_ARG`): only `null_or_self` carries a checked
    // `PY_NULL` sentinel here (`bh_call_fn_impl` prepends it as arg0 only when
    // non-null).  A NULL in a real argument slot means the operand
    // stack the blackhole read was never published, so the callee dereferences
    // it — report the Python coordinate before that happens instead of leaving
    // a SIGSEGV inside the callee as the only evidence.
    if bh_null_arg_diag() {
        // The Python coordinate comes off the caller frame, which the dispatch
        // itself never resolves — force it here, inside the diagnostic, so an
        // unarmed run leaves the frame virtual.
        // `descr_repr` fsdecodes the code filename, and a filename that fails
        // to decode reaches a registered decode error handler — Python, and so
        // a collection.  The next iteration reads the frame again, so hold it
        // on the shadow stack and re-read rather than carry the pointer.
        let frame_anchor =
            unsafe { pyre_interpreter::eval::FrameAnchor::from_raw((*ec).gettopframe_raw()) };
        for i in 0..args.len() {
            let parent_frame_ptr = frame_anchor.live();
            if !parent_frame_ptr.is_null() && _roots.get(root_base + 2 + i).is_null() {
                let frame = unsafe { &*parent_frame_ptr };
                // A NULL here with a live fastlocal is an unbound blackhole
                // register (the resume never seeded the slot); a NULL fastlocal
                // means the frame itself lost the binding.
                let locals_w = locals_w!(frame);
                let shown = locals_w.len().min(8);
                let locals: Vec<Option<usize>> = (0..shown)
                    .map(|i| {
                        let v = locals_w[i];
                        (!v.is_null()).then_some(v as usize)
                    })
                    .collect();
                eprintln!(
                    "[bh-null-arg] arg[{i}]/{} NULL vsd={} base={} locals={locals:?} at {}",
                    args.len(),
                    frame.valuestackdepth,
                    frame.stack_base(),
                    frame.descr_repr(),
                );
            }
        }
    }
    // `call_valuestack`'s C-profile diversion, ahead of every fast path below:
    // each of them reaches the builtin through an entry that takes no frame
    // (`builtin_code_call`, `builtin_code_call_positional`), so the arm that
    // reports would never run.  [`residual_call_c_profile_frame`] carries the
    // whole rule; `call_callable` is the same door the plain interpreter's
    // CALL takes for this shape, receiver-prefixed argument vector included.
    let profile_frame = residual_call_c_profile_frame(ec, _roots.get(root_base));
    if !profile_frame.is_null() {
        let profile_slot = _roots.publish(&[profile_frame as PyObjectRef]);
        _roots.normalize(profile_slot, 1);
        // The two hooks are application-level Python and can enter compiled
        // code, which writes the very cells this helper publishes to — the
        // same nesting the user-function arm below parks across, and for the
        // same reason: a raise the hook handled internally would otherwise be
        // read by this call's `GUARD_NO_EXCEPTION` as a pending exception.
        let parked = park_residual_call_exception();
        let call_args = reload_args();
        let callable = _roots.get(root_base);
        let result = pyre_interpreter::call::call_callable(
            unsafe { &mut *(_roots.get(profile_slot) as *mut pyre_interpreter::PyFrame) },
            callable,
            &call_args,
        );
        unpark_residual_call_exception(parked);
        return match result {
            Ok(result) => result as i64,
            Err(mut err) => {
                publish_residual_call_error(err);
                0
            }
        };
    }
    // A materialized bound Method normally reaches the generic callable
    // dispatcher, which unwraps it, allocates a receiver-prefixed argument
    // vector, and dispatches the underlying Function a second time.  The
    // method fields are immutable, so an exact fixed-arity BuiltinCode can
    // take the same gateway call directly.  Keep every signature-dependent
    // shape on the generic path: only a natural arity in the fixed range with
    // an exact argument count is equivalent to the positional fast path.
    let rooted_callable = _roots.get(root_base);
    let rooted_null_or_self = _roots.get(root_base + 1);
    let bound_builtin = unsafe {
        if !rooted_null_or_self.is_null() && pyre_interpreter::is_function(rooted_callable) {
            Some((rooted_callable, rooted_null_or_self))
        } else if rooted_null_or_self.is_null() && pyre_object::is_method(rooted_callable) {
            let function = pyre_object::w_method_get_func(rooted_callable);
            let receiver = pyre_object::w_method_get_self(rooted_callable);
            (!function.is_null() && !receiver.is_null()).then_some((function, receiver))
        } else {
            None
        }
    };
    if let Some((function, receiver)) = bound_builtin {
        let code = unsafe { pyre_interpreter::getcode(function) } as PyObjectRef;
        let positional_count = args.len() + 1;
        let exact_fixed_arity = !code.is_null()
            && unsafe { pyre_interpreter::is_builtin_code(code) }
            && positional_count <= 4
            && unsafe { pyre_interpreter::builtin_code_get_fast_natural_arity(code) as usize }
                == positional_count;
        if exact_fixed_arity {
            // Replicates `function.py Function.funccall_valuestack` Method
            // unwrap (`OpcodeStepExecutor::call`): `code.fastcall_N`.
            let extra = _roots.publish(&[code, function, receiver]);
            _roots.normalize(extra, 3);
            let code_slot = extra;
            let function_slot = extra + 1;
            let receiver_slot = extra + 2;
            let mut call_args = [pyre_object::PY_NULL; 4];
            call_args[0] = _roots.get(receiver_slot);
            for (index, slot) in call_args[1..positional_count].iter_mut().enumerate() {
                *slot = _roots.get(root_base + 2 + index);
            }
            let code = _roots.get(code_slot);
            let w_func = _roots.get(function_slot);
            return match unsafe {
                match positional_count {
                    1 => pyre_interpreter::builtin_code_fastcall_1(code, w_func, call_args[0]),
                    2 => pyre_interpreter::builtin_code_fastcall_2(
                        code,
                        w_func,
                        call_args[0],
                        call_args[1],
                    ),
                    3 => pyre_interpreter::builtin_code_fastcall_3(
                        code,
                        w_func,
                        call_args[0],
                        call_args[1],
                        call_args[2],
                    ),
                    4 => pyre_interpreter::builtin_code_fastcall_4(
                        code,
                        w_func,
                        call_args[0],
                        call_args[1],
                        call_args[2],
                        call_args[3],
                    ),
                    _ => unreachable!(),
                }
            } {
                Ok(result) if !result.is_null() => result as i64,
                Ok(_) => 0,
                Err(mut err) => {
                    publish_residual_call_error(err);
                    0
                }
            };
        }
    }
    // llmodel.py bh_call_r — calldescr.call_stub_r is callable-type-agnostic.
    // Function callables are dispatched directly here (builtin code, or user
    // code with the callee free to enter the JIT); type/method/staticmethod/
    // classmethod/callable-instance are delegated to
    // `call_function_impl_result`, which mirrors baseobjspace.py dispatch.
    let callable = _roots.get(root_base);
    if unsafe { is_function(callable) } {
        let code = unsafe { pyre_interpreter::getcode(callable) };
        if unsafe { pyre_interpreter::is_builtin_code(code as pyre_object::PyObjectRef) } {
            // `reload_args` allocates a vector per residual builtin call.  A
            // call with no bound receiver and at most four positionals reads
            // them straight out of the shadow slots instead — the same
            // allocation-free shape the bound-receiver arm above takes.  The
            // slice contents are identical either way, so the dispatch below
            // is unchanged.
            let mut inline_args = [pyre_object::PY_NULL; 4];
            let spilled_args;
            let call_args: &[pyre_object::PyObjectRef] =
                if args.len() <= inline_args.len() && _roots.get(root_base + 1).is_null() {
                    for (index, slot) in inline_args[..args.len()].iter_mut().enumerate() {
                        *slot = _roots.get(root_base + 2 + index);
                    }
                    &inline_args[..args.len()]
                } else {
                    spilled_args = reload_args();
                    &spilled_args
                };
            // `call_args` are raw positionals; a HOPELESS-arity Signature
            // (`*args`, optional positional) needs `_match_signature` binding
            // before the body reads its slots.  `builtin_code_call` never binds,
            // so route through the positional entry that does.
            return match pyre_interpreter::call::builtin_code_call_positional(callable, call_args) {
                Ok(result) if !result.is_null() => result as i64,
                Ok(_) => 0,
                Err(mut err) => {
                    publish_residual_call_error(err);
                    0
                }
            };
        }
        let call_args = reload_args();
        if let Some(result) = bh_call_self_recursive_portal(ec, callable, &call_args) {
            return result;
        }
        let saved_ctx = pyre_interpreter::call::take_last_exec_ctx();
        let _root = pyre_object::gc_roots::push_roots();
        if !saved_ctx.is_null() {
            let _ = pyre_object::gc_roots::pin_root(saved_ctx as PyObjectRef);
        }
        // `set_last_exec_ctx` mirrors what the portal runner does on frame
        // re-entry so user functions invoked from the residual path observe
        // the caller's execution context.  That is `ec` itself: a frame's
        // `execution_context` is the context it was built under, and the top
        // frame of this EC was built under this EC.
        pyre_interpreter::call::set_last_exec_ctx(ec);
        // `blackhole.py bhimpl_residual_call_r_i bhimpl_residual_call_*` is opaque to the TRACE,
        // not to the JIT: `cpu.bh_call_*(func, ...)` runs the translated
        // callee, and a callee whose graph reaches a `jit_merge_point`
        // (`execute_frame` does) enters the JIT normally.  Pinning the callee
        // and its whole subtree to `eval_frame_plain` here left a hot inner
        // loop interpreted for as long as its caller's loop was compiled.
        // `bhimpl_recursive_call_*` (`blackhole.py get_portal_runner`) is not the
        // only way back to the portal — it is the form the codewriter emits
        // when the callee is *statically* the portal graph.
        //
        // Re-entrant TRACING stays blocked where upstream blocks it, on the
        // green key (`warmstate.py` `maybe_compile_and_run` `JC_TRACING` on
        // the matched cell).
        //
        // Letting the callee re-enter the JIT also lets a nested compiled /
        // blackhole execution run inside this helper, and that nesting writes
        // the very cells this helper publishes to: `BH_LAST_EXC_VALUE` and the
        // backend `_store_exception` pair. Upstream cannot alias them — the
        // raise lives in `metainterp.last_exc_value`, a field of the
        // MetaInterp instance that owns the call, and `llmodel.py
        // _store_exception` is read back by the same `bh_call_*` that armed
        // it. Park the caller's pair across the nested run so this helper's
        // own outcome is the only thing it publishes; a nested raise the
        // callee handled internally would otherwise be read by the caller's
        // `GUARD_NO_EXCEPTION` as a spurious pending exception (the failure
        // `drain_backend_jit_exc` names for the walker's snapshot side).
        let parked = park_residual_call_exception();
        let callable = _roots.get(root_base);
        let call_args = reload_args();
        let result =
            pyre_interpreter::call::call_user_function_with_ctx(ec, callable, &call_args, false);
        unpark_residual_call_exception(parked);
        pyre_interpreter::call::set_last_exec_ctx(saved_ctx);
        return match result {
            Ok(result) => result as i64,
            Err(mut err) => {
                publish_residual_call_error(err);
                0
            }
        };
    }
    // Cold path: type/method/staticmethod/classmethod/callable-instance.
    // The delegated call may re-enter the JIT the same way the Function path
    // does (see the comment on that path), so the caller's exception pair is
    // parked across it.
    // Ensure LAST_EXEC_CTX reflects the calling context before delegating to
    // `call_function_impl_result`. `type_descr_call_impl` →
    // `call_user_function_with_args` reads LAST_EXEC_CTX as the fallback
    // execution context for `__new__`/`__init__` (call.rs);
    // without this pin it would use whatever frame last entered
    // `eval_frame_*`, which is not guaranteed to be the blackhole caller.
    let saved_ctx = pyre_interpreter::call::take_last_exec_ctx();
    let _root = pyre_object::gc_roots::push_roots();
    if !saved_ctx.is_null() {
        let _ = pyre_object::gc_roots::pin_root(saved_ctx as PyObjectRef);
    }
    pyre_interpreter::call::set_last_exec_ctx(ec);
    let parked = park_residual_call_exception();
    let callable = _roots.get(root_base);
    let call_args = reload_args();
    let result = pyre_interpreter::call::call_function_impl_result(callable, &call_args);
    unpark_residual_call_exception(parked);
    pyre_interpreter::call::set_last_exec_ctx(saved_ctx);
    match result {
        Ok(result) => result as i64,
        Err(mut err) => {
            publish_residual_call_error(err);
            0
        }
    }
}

/// CALL_FUNCTION_EX residual (`call_function_ex(callable, self_or_null,
/// starargs, kwargs_or_null)` HLOp → `residual_call_r_r`).  Unpacks the
/// `*` iterable and merges the `**` mapping through the shared
/// `call::call_function_ex`, then dispatches.  Carries no frame, like
/// [`bh_call_fn_impl`]: `pyopcode.py CALL_FUNCTION_EX` settles the
/// C-profile question against its own frame and then calls the frameless
/// `space.call_args(w_function, args)`, which is what a residual reaches.
/// The nested Python call may enter the JIT, as in [`bh_call_fn_impl`]; the
/// caller's exception pair is parked across it.
/// MayForce: unpacking an arbitrary iterable / mapping and the dispatched
/// call may run Python.
pub extern "C" fn bh_call_function_ex_fn(
    callable: PyObjectRef,
    self_or_null: PyObjectRef,
    starargs: PyObjectRef,
    kwargs_or_null: PyObjectRef,
) -> PyObjectRef {
    let _roots = pyre_object::gc_roots::push_roots();
    let root_base = _roots.publish(&[callable, self_or_null, starargs, kwargs_or_null]);
    _roots.normalize(root_base, 4);
    let ec = pyre_interpreter::call::getexecutioncontext();
    assert!(
        !ec.is_null(),
        "bh_call_function_ex_fn requires a pinned execution context from \
         getexecutioncontext(); the eval loop must pin the execution context \
         before any residual call"
    );
    // `pyopcode.py CALL_FUNCTION_EX`'s C-profile diversion — see
    // [`residual_call_c_profile_frame`].
    let profile_frame = residual_call_c_profile_frame(ec, _roots.get(root_base));
    let profile_slot = if profile_frame.is_null() {
        None
    } else {
        let slot = _roots.publish(&[profile_frame as PyObjectRef]);
        _roots.normalize(slot, 1);
        Some(slot)
    };
    let saved_ctx = pyre_interpreter::call::take_last_exec_ctx();
    if !saved_ctx.is_null() {
        let _ = _roots.pin_root(saved_ctx as PyObjectRef);
    }
    pyre_interpreter::call::set_last_exec_ctx(ec);
    let parked = park_residual_call_exception();
    let callable = _roots.get(root_base);
    let self_or_null = _roots.get(root_base + 1);
    let starargs = _roots.get(root_base + 2);
    let kwargs_or_null = _roots.get(root_base + 3);
    let result = {
        match profile_slot {
            None => pyre_interpreter::call::call_function_ex_in_ctx(
                ec,
                callable,
                self_or_null,
                starargs,
                kwargs_or_null,
            ),
            Some(slot) => pyre_interpreter::call::call_function_ex(
                unsafe { &mut *(_roots.get(slot) as *mut pyre_interpreter::PyFrame) },
                callable,
                self_or_null,
                starargs,
                kwargs_or_null,
            ),
        }
    };
    unpark_residual_call_exception(parked);
    pyre_interpreter::call::set_last_exec_ctx(saved_ctx);
    match result {
        Ok(result) => result,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// `_load_global` residual (pyopcode.py). Resolves the namespace via
/// this jitcode's own frame (`portal_frame_reg`): `pyframe.py
/// get_w_globals` answers `debugdata.w_globals` for `exec(code, ns)` and
/// `promote(pycode).w_globals` otherwise. The `namespace_ptr` operand is
/// the cell-fold recogniser's hint; the residual re-resolves from the
/// live frame. `self.get_builtin()` uses the same frame. namei is the
/// raw oparg from LOAD_GLOBAL: name_idx = namei >> 1.
pub extern "C" fn bh_load_global_fn(
    namespace_ptr: PyObjectRef,
    w_code_ptr: PyObjectRef,
    frame_ptr: *mut PyFrame,
    namei: i64,
) -> PyObjectRef {
    let code = unsafe { &*(pyre_interpreter::w_code_get_ptr(w_code_ptr)) };
    let raw = namei as usize;
    let idx = raw >> 1;

    if idx >= code.names.len() {
        return PY_NULL;
    }

    let varname = code.names.as_slice()[idx].as_ref();
    let _ = namespace_ptr;
    // The builtins leg reads the frame again after the globals lookup, and
    // `finditem_str` reaches a user `__getitem__` on a non-dict mapping.  A
    // frame the JIT built lives in the nursery, so hold it on the shadow stack
    // and re-read at each use instead of carrying the operand across.
    let frame_anchor = unsafe { pyre_interpreter::eval::FrameAnchor::from_raw(frame_ptr) };
    // `pyopcode.py getname_w` / `_load_global` keep the name's identity;
    // `rstr.py LLHelpers.ll_strhash` reuses its cached hash. Match the
    // interpreter's `load_global_value` by passing the code/name slot to
    // `finditem_str_named`, including on the builtins leg after a miss.
    // A globals probe can run Python and collect, so root the code wrapper
    // and reload it before each lookup.
    let code_roots = pyre_object::gc_roots::push_roots();
    let code_slot = code_roots.base();
    let _ = code_roots.pin_root(w_code_ptr);
    let parent_frame_ptr = frame_anchor.live();
    // pyopcode.py `_load_global`:
    //   w_value = self.space.finditem_str(self.get_w_globals_storage(), varname)
    //   if w_value is None:
    //       w_value = self.get_builtin().getdictvalue(self.space, varname)
    //       if w_value is None:
    //           self._load_global_failed(w_varname)
    //
    // `get_w_globals` (pyframe.py) on this jitcode's own frame.
    let w_globals = if !parent_frame_ptr.is_null() {
        unsafe { (*parent_frame_ptr).get_w_globals() }
    } else {
        unsafe { pyre_interpreter::w_code_get_w_globals(code_roots.get(code_slot)) }
    };
    if !w_globals.is_null() {
        match pyre_interpreter::baseobjspace::finditem_str_named(
            w_globals,
            varname,
            code_roots.get(code_slot),
            idx,
        ) {
            Ok(Some(w_value)) => return w_value,
            Ok(None) => {}
            Err(mut err) => {
                publish_residual_call_error(err);
                return PY_NULL;
            }
        }
    }

    // Residual helper: `self` is this jitcode's own frame, passed as an
    // explicit Ref argument, so `self.get_builtin()` maps to
    // PyFrame::get_builtin() without relying on blackhole-only TLS.
    let parent_frame_ptr = frame_anchor.live();
    if !parent_frame_ptr.is_null() {
        let w_builtin = unsafe { (*parent_frame_ptr).get_builtin() };
        if !w_builtin.is_null() && unsafe { pyre_object::is_module(w_builtin) } {
            let w_dict = unsafe { pyre_object::w_module_get_w_dict(w_builtin) };
            if !w_dict.is_null() {
                match pyre_interpreter::baseobjspace::finditem_str_named(
                    w_dict,
                    varname,
                    code_roots.get(code_slot),
                    idx,
                ) {
                    Ok(Some(w_value)) => return w_value,
                    Ok(None) => {}
                    Err(mut err) => {
                        publish_residual_call_error(err);
                        return PY_NULL;
                    }
                }
            }
        }
    }

    // pyopcode.py `_load_global_failed`: raise NameError.
    let err = pyre_interpreter::PyError::oefmt_name_error_text(
        format!("name '{varname}' is not defined"),
        varname,
    );
    publish_residual_call_error(err);
    PY_NULL
}

#[cfg(test)]
mod tests_bh_load_global {
    use super::*;
    #[test]
    fn bh_load_global_reuses_name_hash_and_observes_rebinding() {
        let _test_gil = crate::TestGilGuard::acquire();
        // pyopcode.py getname_w / rstr.py LLHelpers.ll_strhash: changing a
        // value requires a new dict probe, but never a new hash of its name.
        pyre_interpreter::typedef::init_typeobjects();
        let expected_hash = pyre_interpreter::builtins::hash_str_bytes(b"issue2506_global");
        let roots = pyre_object::gc_roots::push_roots();
        let base = roots.base();
        let code = pyre_interpreter::compile_exec("issue2506_global").unwrap();
        let _ = roots.pin_root(pyre_interpreter::box_code_object(code).unwrap());
        let _ = roots.pin_root(pyre_object::w_dict_new());
        unsafe {
            pyre_interpreter::w_code_set_w_globals(roots.get(base), roots.get(base + 1));
            pyre_object::dictmultiobject::w_dict_setitem_str_no_proxy(
                roots.get(base + 1),
                "issue2506_global",
                pyre_object::w_none(),
            );
            let name = pyre_interpreter::pycode::w_code_getname_w(roots.get(base), 0);
            assert!(!name.is_null());
            let _ = roots.pin_root(name);
            pyre_object::unicodeobject::w_str_set_hash(roots.get(base + 2), 0);
        }
        for _ in 0..2 {
            assert_eq!(
                bh_load_global_fn(PY_NULL, roots.get(base), std::ptr::null_mut(), 0),
                pyre_object::w_none()
            );
        }
        assert_eq!(
            unsafe { pyre_object::unicodeobject::w_str_get_hash(roots.get(base + 2)) },
            expected_hash,
            "the residual must memoize the code object's name, not a temporary key"
        );

        unsafe {
            pyre_object::dictmultiobject::w_dict_setitem_str_no_proxy(
                roots.get(base + 1),
                "issue2506_global",
                pyre_object::w_bool_from(true),
            );
        }
        assert_eq!(
            bh_load_global_fn(PY_NULL, roots.get(base), std::ptr::null_mut(), 0),
            pyre_object::w_bool_from(true)
        );
        assert_eq!(
            unsafe { pyre_object::unicodeobject::w_str_get_hash(roots.get(base + 2)) },
            expected_hash
        );
    }
}

/// LOAD_FROM_DICT_OR_GLOBALS residual (`load_from_dict_or_globals` HLOp →
/// `residual_call_ir_r`).  Mirrors `eval.rs::load_from_dict_or_globals`:
/// try `getitem(dict, name)` on the popped mapping first, then fall
/// back to the live frame's globals, else NameError.  `namei` is a direct
/// `code.names` index (no LOAD_GLOBAL push-null low-bit shift).
///
/// GC-safety: the globals are `get_w_globals()` on this jitcode's own
/// frame (`portal_frame_reg`), matching `bh_load_global_fn`, so a
/// relocated module dict is followed rather than a const-folded dangling
/// pointer.  A user `__getattr__`/`__getitem__` on the mapping may run
/// Python (`MayForce`).
pub extern "C" fn bh_load_from_dict_or_globals_fn(
    dict: PyObjectRef,
    w_code_ptr: PyObjectRef,
    frame_ptr: *mut PyFrame,
    namei: i64,
) -> PyObjectRef {
    // The wrapper is a nursery `W_Root`; pin it across `w_code_get_ptr` /
    // `w_code_getname_w_or_new` / `getitem` (`gctransform/shadowstack.py`).
    let code_roots = pyre_object::gc_roots::push_roots();
    let code_slot = code_roots.base();
    let _ = code_roots.pin_root(w_code_ptr);
    let w_code_ptr = code_roots.get(code_slot);
    let code = unsafe {
        &*(pyre_interpreter::w_code_get_ptr(w_code_ptr) as *const pyre_interpreter::CodeObject)
    };
    let idx = namei as usize;
    if idx >= code.names.len() {
        return PY_NULL;
    }
    let varname = code.names.as_slice()[idx].as_ref();

    // CPython/PyPy LOAD_FROM_DICT_OR_GLOBALS uses mapping subscription, not
    // attribute lookup.  Preserve __getitem__/__missing__ and propagate every
    // exception except the KeyError that selects the globals fallback.
    // `pycode.py:127-129 co_names_w[idx]` — this residual already resolved the
    // name through `code.names[idx]`, so it names the key from the same index
    // instead of minting an immortal `w_str` on every execution.
    let key = unsafe {
        pyre_interpreter::pycode::w_code_getname_w_or_new(code_roots.get(code_slot), idx, varname)
    };
    match pyre_interpreter::baseobjspace::getitem(dict, key) {
        Ok(val) => return val,
        Err(err) if matches!(err.kind, pyre_interpreter::PyErrorKind::KeyError) => {}
        Err(mut err) => {
            publish_residual_call_error(err);
            return PY_NULL;
        }
    }

    // Fall back to this jitcode's own frame (`get_w_globals`).
    //
    // The globals lookup below reaches a user `__getitem__` on a non-dict
    // mapping, and the builtins leg after it reads both the frame and the
    // globals again.  The frame is held on the shadow stack and the globals
    // re-derived from it. A dict and the nursery `W_Code` wrapper both move,
    // so neither is carried across the lookup: re-read the wrapper from its
    // shadow slot (`gctransform/shadowstack.py`).
    let frame_anchor = unsafe { pyre_interpreter::eval::FrameAnchor::from_raw(frame_ptr) };
    let live_globals = |frame: *mut PyFrame| unsafe {
        if !frame.is_null() {
            (*frame).get_w_globals()
        } else {
            pyre_interpreter::w_code_get_w_globals(code_roots.get(code_slot))
        }
    };
    let w_globals = live_globals(frame_anchor.live());
    if !w_globals.is_null() {
        match pyre_interpreter::baseobjspace::finditem_str(w_globals, varname) {
            Ok(Some(val)) => return val,
            Ok(None) => {}
            Err(mut err) => {
                publish_residual_call_error(err);
                return PY_NULL;
            }
        }
    }

    // `load_from_dict_or_globals` (eval.rs) finishes through
    // `load_global_value`, whose second leg is
    // `self.get_builtin().getdictvalue(space, varname)` (`pyopcode.py:979`).
    // This residual stopped after the globals leg, so a builtin name reached
    // here as a bogus `NameError`.
    //
    // A null frame is an anticipated input — the globals leg above already
    // treats it as one — so the builtin namespace is resolved from the globals
    // through `pick_builtin_obj_checked`, the same resolver whose result
    // `frame.get_builtin()` caches. Reading `globals["__builtins__"]` raw is
    // not equivalent: `exec`/`eval` plant the builtins *dict* rather than the
    // module (3.14 `PyEval_GetBuiltins`), and the `is_module` test below would
    // reject that spelling and report a bogus `NameError` for every builtin
    // name seen by a function created under an exec'd namespace.
    // `try_walker_load_global_cell_fold` declines the fold in that case and
    // leaves the name to this residual, so the handling has to live here.
    let parent_frame_ptr = frame_anchor.live();
    let w_builtin = if !parent_frame_ptr.is_null() {
        unsafe { (*parent_frame_ptr).get_builtin() }
    } else {
        match pyre_interpreter::baseobjspace::pick_builtin_obj_checked(
            live_globals(parent_frame_ptr),
            pyre_interpreter::call::take_last_exec_ctx(),
        ) {
            Ok(w_builtin) => w_builtin,
            Err(mut err) => {
                publish_residual_call_error(err);
                return PY_NULL;
            }
        }
    };
    if !w_builtin.is_null() && unsafe { pyre_object::is_module(w_builtin) } {
        let w_dict = unsafe { pyre_object::w_module_get_w_dict(w_builtin) };
        if !w_dict.is_null() {
            match pyre_interpreter::baseobjspace::finditem_str(w_dict, varname) {
                Ok(Some(val)) => return val,
                Ok(None) => {}
                Err(mut err) => {
                    publish_residual_call_error(err);
                    return PY_NULL;
                }
            }
        }
    }

    let mut err = pyre_interpreter::PyError::oefmt_name_error_text(
        format!("name '{varname}' is not defined"),
        varname,
    );
    publish_residual_call_error(err);
    PY_NULL
}

/// `LOAD_ATTR` / method-form `LOAD_ATTR` residual for the standalone
/// (blackhole / deopt) per-CodeObject jitcode.  pyre's codewriter cannot
/// rtype `getattr` into `getfield_gc` (`rclass.py rtype_getattr`
/// rewrites `getattr` → `getfield_gc` after rtyping; pyre has no rtyper),
/// so the per-CodeObject jitcode lowers `LOAD_ATTR` to this residual call
/// rather than `abort_permanent`. The full-body walker traces the emitted
/// residual call.
///
/// Mirrors the interpreter `eval.rs` `load_attr` / `load_method` getattr
/// fallback (`baseobjspace::getattr_str`): returns the (possibly bound)
/// attribute.  For the method form the codewriter pushes the result plus
/// a `PY_NULL` self-slot; the bound method already carries `self`, so the
/// following `CALL` (`eval.rs`'s `PyFrame::call`) invokes it with
/// `null_or_self == NULL`, producing the same call as the unbound
/// `[w_descr, self]` fast path.  On `AttributeError` it sets
/// `BH_LAST_EXC_VALUE` and returns 0,
/// matching `bh_load_global_fn`'s NameError path.  `w_name` is the
/// interned immortal str constant the flatten driver lowers the getattr
/// HLOp's name operand to (`flatten_constant_operand` → `box_str_constant`),
/// the same interned-name ABI as `_pure_lookup_where_with_method_cache`.
pub extern "C" fn bh_getattr_fn(obj: PyObjectRef, w_name: PyObjectRef) -> PyObjectRef {
    // A lone surrogate is not a `&str` key. `getattr` is the existing
    // object-name path, which already declines to the surrogate lookup.
    let res = match unsafe { pyre_object::unicodeobject::w_str_get_value_opt(w_name) } {
        Some(name) => pyre_interpreter::baseobjspace::getattr_str(obj, name),
        None => pyre_interpreter::baseobjspace::getattr(obj, w_name),
    };
    match res {
        Ok(w_value) => w_value,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// Resolve `getattr(obj, code.names[name_idx])` for blackhole LOAD_ATTR
/// resume — the attribute / unbound-method half of LOOKUP_METHOD.  Mirrors
/// `PyFrame::load_method`'s `getattr` call so the blackhole reproduces the
/// interpreter's attribute lookup exactly (descriptor `__get__`, super
/// proxies, weakref forcing).  On error stashes the exception in
/// `BH_LAST_EXC_VALUE` and returns 0 (the trailing `-live-` lets the
/// blackhole route it through the except handler), matching
/// [`bh_load_global_fn`].
pub extern "C" fn bh_load_attr_fn(
    obj: PyObjectRef,
    w_code_ptr: PyObjectRef,
    name_idx: i64,
) -> PyObjectRef {
    let code = unsafe { &*(pyre_interpreter::w_code_get_ptr(w_code_ptr)) };
    // `name_idx` is a `co_names` index baked into the residual call by the
    // codewriter from the originating LOAD_ATTR oparg, so it is in range for
    // the code object loaded out of the resume frame.  The bound is a codegen
    // invariant rather than a runtime-reachable error (a negative index would
    // wrap to a huge `usize` and trip the same check), so assert it in debug
    // and degrade to a null result in release.
    let idx = name_idx as usize;
    debug_assert!(
        idx < code.names.len(),
        "bh_load_attr_fn name_idx {idx} out of range ({} names) — codegen invariant",
        code.names.len()
    );
    if idx >= code.names.len() {
        return PY_NULL;
    }
    let name = code.names.as_slice()[idx].as_ref();
    match pyre_interpreter::baseobjspace::getattr_str(obj, name) {
        Ok(attr) => attr,
        Err(mut err) => {
            // Publish the raise into BOTH the blackhole `BH_LAST_EXC_VALUE` and
            // the backend `_store_exception` cells (`publish_residual_call_exception`).
            // The LOAD_ATTR residual runs under the blackhole interpreter AND
            // inside a compiled trace; writing only `BH_LAST_EXC_VALUE` leaves a
            // compiled trace's `GUARD_NO_EXCEPTION` reading a stale 0, so the
            // guard wrongly passes and the NULL result flows to the consumer (a
            // raising property getter in a compiled loop is silently swallowed).
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// STORE_ATTR residual (`store_attr` HLOp → `residual_call_ir_v`).  The
/// symmetric counterpart of [`bh_load_attr_fn`]: resolves the attribute
/// name from the resume frame's code object via `name_idx` and runs the
/// generic `setattr_str` (may invoke user `__setattr__` → `MayForce`).
/// Void result; an exception is published through
/// `BH_LAST_EXC_VALUE` for the trailing `GuardNoException`.
pub extern "C" fn bh_store_attr_fn(
    obj: PyObjectRef,
    value: PyObjectRef,
    w_code_ptr: PyObjectRef,
    name_idx: i64,
) {
    let code = unsafe { &*(pyre_interpreter::w_code_get_ptr(w_code_ptr)) };
    // Same `co_names`-index codegen invariant as `bh_load_attr_fn`.
    let idx = name_idx as usize;
    debug_assert!(
        idx < code.names.len(),
        "bh_store_attr_fn name_idx {idx} out of range ({} names) — codegen invariant",
        code.names.len()
    );
    if idx >= code.names.len() {
        return;
    }
    let name = code.names.as_slice()[idx].as_ref();
    if let Err(mut err) = pyre_interpreter::baseobjspace::setattr_str(obj, name, value) {
        publish_residual_call_error(err);
    }
}

/// DELETE_ATTR residual (`delete_attr` HLOp → `residual_call_ir_v`).
/// Resolves the `co_names` name through the jitcode's own code object
/// (same invariant as `bh_store_attr_fn`) and runs `del obj.name` through
/// `baseobjspace::delattr_str`.  A user `__delattr__` may run Python
/// (`MayForce`); on error the exception is published through
/// `BH_LAST_EXC_VALUE` for the trailing `GuardNoException`.
pub extern "C" fn bh_delete_attr_fn(obj: PyObjectRef, w_code_ptr: PyObjectRef, name_idx: i64) {
    let code = unsafe { &*(pyre_interpreter::w_code_get_ptr(w_code_ptr)) };
    let idx = name_idx as usize;
    debug_assert!(
        idx < code.names.len(),
        "bh_delete_attr_fn name_idx {idx} out of range ({} names) — codegen invariant",
        code.names.len()
    );
    if idx >= code.names.len() {
        return;
    }
    let name = code.names.as_slice()[idx].as_ref();
    if let Err(mut err) = pyre_interpreter::baseobjspace::delattr_str(obj, name) {
        publish_residual_call_error(err);
    }
}

/// IMPORT_FROM residual (`import_from` HLOp → `residual_call_ir_r`).
/// Resolves the attribute name from the jitcode's own code object via
/// `name_idx` (same `co_names` invariant as `bh_load_attr_fn`) and runs
/// `eval.rs import_from`: a lazy placeholder takes `lazy_import_from`,
/// otherwise `importing::import_from` (getattr then a `sys.modules`
/// lookup).  Both can run a user `__getattribute__` / `__getattr__` →
/// `MayForce`.  `module` is the peeked TOS (IMPORT_FROM does not pop it).
/// On error the exception is published through `BH_LAST_EXC_VALUE` for
/// the trailing `GuardNoException` and the call returns 0.
pub extern "C" fn bh_import_from_fn(
    module: PyObjectRef,
    w_code: PyObjectRef,
    name_idx: i64,
) -> PyObjectRef {
    let code = unsafe { &*(pyre_interpreter::w_code_get_ptr(w_code)) };
    let idx = name_idx as usize;
    debug_assert!(
        idx < code.names.len(),
        "bh_import_from_fn name_idx {idx} out of range ({} names) — codegen invariant",
        code.names.len()
    );
    if idx >= code.names.len() {
        return PY_NULL;
    }
    let name = code.names.as_slice()[idx].as_ref();
    // `pyopcode.py IMPORT_FROM` / `eval.rs import_from`: a lazy placeholder
    // module is a projection (`_PyEval_LazyImportFrom`), not a getattr.
    let result = if unsafe { pyre_object::is_lazy_import(module) } {
        pyre_interpreter::lazyimport::lazy_import_from(module, name)
    } else {
        pyre_interpreter::importing::import_from(module, name)
    };
    match result {
        Ok(attr) => attr,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// LOAD_SUPER_ATTR residual (`load_super_attr` HLOp → `residual_call_ir_r`).
///
/// The codewriter emits this HLOp for the ZERO-argument oparg form only, so
/// `is_two_arg` arrives 0; the two-argument form is lowered to `simple_call`
/// plus `getattr` instead, which is the same two steps spelled as two ops.
/// The two-argument arm below is kept because it is what the operand means,
/// and because dropping it would leave the helper's shape disagreeing with the
/// HLOp's.
///
/// Resolves the attribute name from the jitcode's code object via `name_idx`
/// (same `co_names` invariant as `bh_load_attr_fn`), calls the actual global
/// `super` value with zero or two arguments, and runs `getattr` (both calls may
/// run Python → `MayForce`).  The zero-argument builtin path reads the
/// explicitly threaded red `frame`, matching PyPy's traced
/// `ec.gettopframe()` dependency. Returns the raw resolved attribute; the
/// `is_method` form
/// post-processes it through [`bh_super_attr_unwrap_fn`].  On error the
/// exception is published through `BH_LAST_EXC_VALUE` for the trailing
/// `GuardNoException` and the call returns 0.
pub extern "C" fn bh_load_super_attr_fn(
    global_super: PyObjectRef,
    self_obj: PyObjectRef,
    cls: PyObjectRef,
    frame: *mut pyre_interpreter::PyFrame,
    w_code_ptr: PyObjectRef,
    name_idx: i64,
    is_two_arg: i64,
) -> PyObjectRef {
    let idx = name_idx as usize;
    let result = pyre_interpreter::eval::load_super_attr_value(
        global_super,
        self_obj,
        cls,
        frame,
        w_code_ptr,
        idx,
        is_two_arg != 0,
    );
    match result {
        Ok(result) => result,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// LOAD_SUPER_ATTR method-form unwrap (`super_attr_unwrap` HLOp →
/// `residual_call_ir_r`).  Pure function of the raw attribute resolved by
/// [`bh_load_super_attr_fn`] — `which == 0` yields the func slot, `which ==
/// 1` the self slot.  When the attribute is a bound method, unwraps it to
/// `(func, receiver)`; otherwise (staticmethod / classmethod) yields
/// `(result, NULL)`.  Infallible and idempotent, so safe under the walk /
/// replay double-execution seam.
pub extern "C" fn bh_super_attr_unwrap_fn(result: PyObjectRef, which: i64) -> PyObjectRef {
    if unsafe { pyre_object::is_method(result) } {
        if which == 0 {
            unsafe { pyre_object::w_method_get_func(result) }
        } else {
            unsafe { pyre_object::w_method_get_self(result) }
        }
    } else if which == 0 {
        result
    } else {
        pyre_object::PY_NULL
    }
}

/// BINARY_SLICE residual (`binary_slice` HLOp → `residual_call_r_r`).
/// Computes `obj[start:stop]` through the shared
/// `runtime_ops::binary_slice_values` (the same code the interpreter's
/// `binary_slice` runs).  A `__getitem__` on a user object may run Python
/// (`MayForce`); on error the exception is published through
/// `BH_LAST_EXC_VALUE` for the trailing `GuardNoException` and the call
/// returns 0, matching [`bh_load_attr_fn`].
pub extern "C" fn bh_binary_slice_fn(
    obj: PyObjectRef,
    start: PyObjectRef,
    stop: PyObjectRef,
) -> PyObjectRef {
    match pyre_interpreter::runtime_ops::binary_slice_values(obj, start, stop) {
        Ok(result) => result,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// STORE_SLICE residual (`store_slice` HLOp → `residual_call_r_v`).
/// Runs `obj[start:stop] = value` through the shared
/// `runtime_ops::store_slice_values` (the same code the interpreter's
/// `store_slice` runs — builds a `slice(start, stop, None)` and dispatches
/// `setitem`).  A user `__setitem__` or slice-bound `__index__` may run
/// Python and force virtualizables (`MayForce`).  Void result; on error the
/// exception is published through
/// `BH_LAST_EXC_VALUE` for the trailing `GuardNoException`, matching
/// `bh_delete_subscr_fn`.
pub extern "C" fn bh_store_slice_fn(
    obj: PyObjectRef,
    start: PyObjectRef,
    stop: PyObjectRef,
    value: PyObjectRef,
) {
    if let Err(mut err) = pyre_interpreter::runtime_ops::store_slice_values(obj, start, stop, value)
    {
        publish_residual_call_error(err);
    }
}

/// DELETE_SUBSCR residual (`delete_subscr` HLOp → `residual_call_r_v`).
/// Runs `del obj[index]` through the shared `baseobjspace::delitem` (the
/// same code the interpreter's `delete_subscript` runs).  A `__delitem__`
/// on a user object may run Python (`MayForce`).  Void result; on error the
/// exception is published through
/// `BH_LAST_EXC_VALUE` for the trailing `GuardNoException`, matching
/// `bh_store_subscr_fn`.
pub extern "C" fn bh_delete_subscr_fn(obj: PyObjectRef, index: PyObjectRef) {
    // Diagnostic (#24 wasm-Linux miscompile): the delete target and index Refs
    // must be non-null at the residual boundary. A null `items` on the wasm
    // resume path would silently mis-route — `is_list(null)` is false without a
    // deref, so the slice branch is skipped and the operand reads guest offset 0.
    // Trap loudly to pin a null `items`/`index` at the residual entry.
    assert!(
        !obj.is_null() && !index.is_null(),
        "bh_delete_subscr_fn: null residual operand (#24 wasm): obj={obj:p} index={index:p}"
    );
    if let Err(mut err) = pyre_interpreter::baseobjspace::delitem(obj, index) {
        publish_residual_call_error(err);
    }
}

/// LIST_EXTEND residual (`list_extend` HLOp → `residual_call_r_v`).
/// Runs `list.extend(iterable)` through the shared
/// `opcode_ops::list_extend_value` (the same code the interpreter's
/// `list_extend` runs); `list` is peeked and mutated in place.  A
/// non-iterable operand or a user iterator running Python can raise
/// (`MayForce`).  Void result; on error the
/// exception is published through `BH_LAST_EXC_VALUE` for the trailing
/// `GuardNoException`, matching `bh_delete_subscr_fn`.
pub extern "C" fn bh_list_extend_fn(list: PyObjectRef, iterable: PyObjectRef) {
    if let Err(mut err) = pyre_interpreter::opcode_ops::list_extend_value(list, iterable) {
        publish_residual_call_error(err);
    }
}

/// SET_ADD residual (`set_add` HLOp → `residual_call_r_v`).  Runs
/// `set_add_via_call_method` (`pyopcode.py` `SET_ADD` / `BUILD_SET`);
/// `set` is peeked and mutated in place. A user `__hash__`/`__eq__` can
/// run Python (`MayForce`). Void result.
pub extern "C" fn bh_set_add_fn(set: PyObjectRef, value: PyObjectRef) {
    if let Err(mut err) = pyre_interpreter::baseobjspace::set_add_via_call_method(set, value) {
        publish_residual_call_error(err);
    }
}

/// SET_UPDATE residual (`set_update` HLOp → `residual_call_r_v`).  Runs
/// `set.update(iterable)` (or `list.extend`) through the shared
/// `opcode_ops::set_update_value`; `set` is peeked and mutated in place.
/// A user iterator / `__hash__` can run Python (`MayForce`).  Void result.
pub extern "C" fn bh_set_update_fn(set: PyObjectRef, iterable: PyObjectRef) {
    if let Err(mut err) = pyre_interpreter::opcode_ops::set_update_value(set, iterable) {
        publish_residual_call_error(err);
    }
}

/// DICT_UPDATE residual (`dict_update` HLOp → `residual_call_r_v`).  Runs
/// `PyDict_Update` and the handler's own non-mapping rewrite through the
/// shared `opcode_ops::dict_update_value`; `dict` is peeked and mutated in
/// place.  A `keys()`/`__getitem__`/`__hash__` can run Python
/// (`MayForce`).  Void result.
pub extern "C" fn bh_dict_update_fn(dict: PyObjectRef, source: PyObjectRef) {
    if let Err(mut err) = pyre_interpreter::opcode_ops::dict_update_value(dict, source) {
        publish_residual_call_error(err);
    }
}

/// MAP_ADD residual (`map_add` HLOp → `residual_call_r_v`).  Runs
/// `dict[key] = value` through the shared `opcode_ops::map_add_value`;
/// `dict` is peeked and mutated in place.  A user key `__hash__`/`__eq__`
/// can run Python (`MayForce`).  Void result.
pub extern "C" fn bh_map_add_fn(dict: PyObjectRef, key: PyObjectRef, value: PyObjectRef) {
    if let Err(mut err) = pyre_interpreter::opcode_ops::map_add_value(dict, key, value) {
        publish_residual_call_error(err);
    }
}

/// DICT_MERGE residual (`dict_merge` HLOp → `residual_call_r_v`).  Runs
/// `dict.update(source)` with duplicate-key checks through the shared
/// `opcode_ops::dict_merge_value`; `dict` is peeked and mutated in place.
/// `w_callable` is the peeked callable used only for error-message
/// prefixes.  A `keys()`/`__getitem__`/`__hash__` can run Python
/// (`MayForce`).  Void result.
pub extern "C" fn bh_dict_merge_fn(
    dict: PyObjectRef,
    source: PyObjectRef,
    w_callable: PyObjectRef,
) {
    if let Err(mut err) = pyre_interpreter::opcode_ops::dict_merge_value(dict, source, w_callable) {
        publish_residual_call_error(err);
    }
}

/// Compute the LOOKUP_METHOD `null_or_self` for blackhole LOAD_ATTR resume,
/// given the already-resolved `attr` from [`bh_load_attr_fn`].  Delegates to
/// the shared `compute_load_method_bound`, a pure MRO inspection that never
/// re-invokes a descriptor, so it cannot raise (returns `PY_NULL` when no
/// receiver should be prepended).
pub extern "C" fn bh_load_method_self_fn(
    obj: PyObjectRef,
    attr: PyObjectRef,
    w_code_ptr: PyObjectRef,
    name_idx: i64,
) -> PyObjectRef {
    let code = unsafe { &*(pyre_interpreter::w_code_get_ptr(w_code_ptr)) };
    // Same `co_names`-index codegen invariant as `bh_load_attr_fn`; the
    // release-path `PY_NULL` is also the legitimate "no self prepended"
    // result, so the debug assert is what catches an invalid index.
    let idx = name_idx as usize;
    debug_assert!(
        idx < code.names.len(),
        "bh_load_method_self_fn name_idx {idx} out of range ({} names) — codegen invariant",
        code.names.len()
    );
    if idx >= code.names.len() {
        return pyre_object::PY_NULL;
    }
    let name = code.names.as_slice()[idx].as_ref();
    pyre_interpreter::eval::compute_load_method_bound(obj, attr, name)
}

#[inline]
fn load_special_method_name(method_kind: i64) -> &'static str {
    match method_kind {
        0 => "__enter__",
        1 => "__exit__",
        2 => "__aenter__",
        _ => "__aexit__",
    }
}

/// Resolve the LOAD_SPECIAL method named by `method_kind`.  Mirrors the
/// interpreter's `load_special` through the shared `load_special_resolve`:
/// `_PyObject_LookupSpecial` looks the method up on the type only, bypassing
/// the instance dict and any `__getattribute__` override, so a traced
/// `with`/`async with` calls the same method the interpreter would.  Returns
/// the bound method, so LOAD_SPECIAL's `null_or_self` half is the constant NULL
/// the codewriter pushes without a call.
pub extern "C" fn bh_load_special_fn(obj: PyObjectRef, method_kind: i64) -> PyObjectRef {
    let name = load_special_method_name(method_kind);
    match pyre_interpreter::baseobjspace::load_special_resolve(obj, name) {
        Ok(bound) => bound,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// WITH_EXCEPT_START residual.  The generated JitCode carries the five
/// handler-stack values, and this helper performs the same `__exit__` call as
/// `PyFrame::with_except_start` from the three semantic operands.
pub extern "C" fn bh_with_except_start_fn(
    exit_func: PyObjectRef,
    exit_self: PyObjectRef,
    val: PyObjectRef,
) -> PyObjectRef {
    let result = pyre_interpreter::eval::with_except_start_values(exit_func, exit_self, val);
    if result.is_null() {
        let mut err = pyre_interpreter::call::take_call_error()
            .unwrap_or_else(|| pyre_interpreter::PyError::type_error("__exit__ failed"));
        publish_residual_call_error(err);
    }
    result
}

/// `LOAD_NAME` residual for the standalone (blackhole / deopt)
/// per-CodeObject jitcode.  `pyopcode.py LOAD_NAME` — when
/// `getorcreatedebug().w_locals is not get_w_globals_storage()` the lookup
/// tries `finditem_str(w_locals, varname)` first, then falls through
/// to the `LOAD_GLOBAL` globals → builtins chain.  Delegates to the
/// interpreter trait impl (`eval.rs load_name_checked_value`) so the
/// blackhole re-execution and the interpreter share one lookup order.
/// The full-body walker traces the emitted residual call. `w_name` is the
/// interned immortal str constant the flatten driver lowers the
/// `load_name` HLOp's name operand to (`box_str_constant`); `namei`
/// feeds the `pycode._globals_caches[nameindex]` global cache
/// (`celldict.py:292`).  On error it sets `BH_LAST_EXC_VALUE` and
/// returns 0, matching `bh_load_global_fn`'s NameError path.
pub extern "C" fn bh_load_name_fn(
    frame_ptr: *mut PyFrame,
    w_name: PyObjectRef,
    namei: i64,
) -> PyObjectRef {
    use pyre_interpreter::pyopcode::NamespaceOpcodeHandler;
    assert!(
        !frame_ptr.is_null(),
        "bh_load_name_fn requires a non-null PyFrame; every LOAD_NAME emit \
         site must thread portal_frame_reg as the leading ref operand"
    );
    let frame = unsafe { &mut *frame_ptr };
    // `&str` namespace tables cannot hold a lone surrogate, so this is the
    // same miss `load_name_checked_value` reports for an unknown name.
    let Some(name) = (unsafe { pyre_object::unicodeobject::w_str_get_value_opt(w_name) }) else {
        let text = unsafe { pyre_object::unicodeobject::w_str_get_wtf8(w_name) };
        let mut msg = rustpython_wtf8::Wtf8Buf::from("name '");
        msg.push_wtf8(text);
        msg.push_str("' is not defined");
        let mut err = pyre_interpreter::PyError::new(pyre_interpreter::PyErrorKind::NameError, msg);
        err.set_w_name_context(w_name);
        publish_residual_call_error(err);
        return PY_NULL;
    };
    match frame.load_name_checked_value(name, namei as usize) {
        Ok(w_value) => w_value,
        Err(mut err) => {
            // Publish into BOTH the blackhole `BH_LAST_EXC_VALUE` and the
            // backend `_store_exception` cells: an unfoldable LOAD_NAME
            // (non-module locals) stays residual in the full-body-walk
            // compiled trace, where the following `GUARD_NO_EXCEPTION` reads
            // the backend cells — writing only `BH_LAST_EXC_VALUE` lets the
            // guard pass on a stale 0 and a raising LOAD_NAME is silently
            // swallowed.
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// `STORE_NAME` residual for the standalone (blackhole / deopt)
/// per-CodeObject jitcode.  `pyopcode.py STORE_NAME` —
/// `setitem_str(getorcreatedebug().w_locals, varname, w_newvalue)`.
/// Delegates to the interpreter trait impl (`eval.rs
/// store_name_value`), which routes non-dict mapping locals through
/// `space.setitem` and module/class namespaces through the dict
/// strategy.  Same blackhole-only execution contract and `w_name` ABI
/// as `bh_load_name_fn`.  `STORE_NAME` carries no nameindex-keyed
/// cache upstream and this residual is handed the wrapped name rather than an
/// index, so it enters through `store_name_value_w`, which names the key from
/// that `w_name` instead of resolving a `co_names_w` slot.
/// On error it sets `BH_LAST_EXC_VALUE`.
pub extern "C" fn bh_store_name_fn(
    frame_ptr: *mut PyFrame,
    w_name: PyObjectRef,
    value: PyObjectRef,
) {
    use pyre_interpreter::pyopcode::NamespaceOpcodeHandler;
    assert!(
        !frame_ptr.is_null(),
        "bh_store_name_fn requires a non-null PyFrame; every STORE_NAME emit \
         site must thread portal_frame_reg as the leading ref operand"
    );
    let frame = unsafe { &mut *frame_ptr };
    if let Err(mut err) =
        unsafe { pyre_interpreter::eval::store_name_value_w(frame, w_name, value) }
    {
        // Publish into both exception cells: STORE_NAME lowers into the
        // full-body-walk compiled trace, whose `GUARD_NO_EXCEPTION` reads
        // the backend `_store_exception` cells; writing only
        // `BH_LAST_EXC_VALUE` would let a raising `__setitem__` on a
        // mapping-locals namespace be silently swallowed.
        publish_residual_call_error(err);
    }
}

/// `STORE_GLOBAL` residual for the standalone (blackhole / deopt)
/// per-CodeObject jitcode.  `pyopcode.py STORE_GLOBAL` writes the
/// value directly into `w_globals`, bypassing `w_locals`.  Delegates to
/// the interpreter trait impl (`eval.rs store_global_value`), which
/// routes through `w_dict_setitem_str` on the eagerly-resolved
/// `w_globals` (or the back-mirror dict storage when null).  Same
/// blackhole-only execution contract and `w_name` ABI as
/// `bh_store_name_fn`.  `STORE_GLOBAL` carries no nameindex-keyed cache
/// and this residual is handed the wrapped name rather than an index, so it
/// enters through `store_global_value_w`.  On error it sets
/// `BH_LAST_EXC_VALUE`.
pub extern "C" fn bh_store_global_fn(
    frame_ptr: *mut PyFrame,
    w_name: PyObjectRef,
    value: PyObjectRef,
) {
    use pyre_interpreter::pyopcode::NamespaceOpcodeHandler;
    assert!(
        !frame_ptr.is_null(),
        "bh_store_global_fn requires a non-null PyFrame; every STORE_GLOBAL emit \
         site must thread portal_frame_reg as the leading ref operand"
    );
    let frame = unsafe { &mut *frame_ptr };
    if let Err(mut err) =
        unsafe { pyre_interpreter::eval::store_global_value_w(frame, w_name, value) }
    {
        // Publish into both exception cells, matching the STORE_NAME arm.
        // `store_global_value` is infallible today (this arm is dead), but
        // STORE_GLOBAL lowers into the compiled trace with a following
        // `GUARD_NO_EXCEPTION` that reads the backend cells, so should a
        // fallible path appear the raise must not be swallowed.
        publish_residual_call_error(err);
    }
}

/// DELETE_NAME residual using the frame receiver and interned-name ABI.
/// pyopcode.py DELETE_NAME deletes from `w_locals` and raises `NameError`
/// when the binding is absent.  The trace carries no `co_names` index, so it
/// enters through `delete_name_w`, which deletes through the key object the
/// trace already holds.
pub extern "C" fn bh_delete_name_fn(frame_ptr: *mut PyFrame, w_name: PyObjectRef) {
    assert!(
        !frame_ptr.is_null(),
        "bh_delete_name_fn requires a non-null PyFrame; every DELETE_NAME emit \
         site must thread portal_frame_reg as the leading ref operand"
    );
    let frame = unsafe { &mut *frame_ptr };
    if let Err(mut err) = unsafe { pyre_interpreter::eval::delete_name_w(frame, w_name) } {
        publish_residual_call_error(err);
    }
}

/// `LOAD_LOCALS` residual using the frame receiver.
/// `pyopcode.py` — `pushvalue(getorcreatedebug().w_locals)`, which
/// must hand back the frame's own mapping so a metaclass `__prepare__` result
/// keeps its type. A refused mapping is published through the residual
/// exception cells so `GUARD_NO_EXCEPTION` takes the handler.
pub extern "C" fn bh_load_locals_fn(frame_ptr: *mut PyFrame) -> PyObjectRef {
    assert!(
        !frame_ptr.is_null(),
        "bh_load_locals_fn requires a non-null PyFrame; every LOAD_LOCALS emit \
         site must thread portal_frame_reg as its ref operand"
    );
    let frame = unsafe { &mut *frame_ptr };
    match frame.get_or_create_w_locals() {
        Ok(value) => value,
        Err(mut err) => {
            publish_residual_call_error(err);
            pyre_object::PY_NULL
        }
    }
}

/// `LOAD_BUILD_CLASS` residual using the frame receiver.
/// `pyopcode.py` — `get_builtin().getdictvalue('__build_class__')`,
/// a NameError when the selected builtin mapping has no entry. Delegates to
/// `eval.rs load_build_class_value` so the interpreter and the residual share
/// one lookup, the same contract `bh_load_name_fn` documents. On error it
/// publishes through both exception cells and returns 0.
pub extern "C" fn bh_load_build_class_fn(frame_ptr: *mut PyFrame) -> PyObjectRef {
    use pyre_interpreter::pyopcode::OpcodeStepExecutor;
    assert!(
        !frame_ptr.is_null(),
        "bh_load_build_class_fn requires a non-null PyFrame; every \
         LOAD_BUILD_CLASS emit site must thread portal_frame_reg as its ref operand"
    );
    let frame = unsafe { &mut *frame_ptr };
    match frame.load_build_class_value() {
        Ok(w_value) => w_value,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// IMPORT_NAME's builtin lookup, split from the subsequent Python call just
/// like PyPy's `pyopcode.py:IMPORT_NAME` (`get_builtin().__import__`, then
/// `space.call_function`).  Keeping this lookup as a small residual lets the
/// ordinary `CallFn` path descend through a gateway `BuiltinCode.func` rather
/// than hiding the whole importer behind one opaque residual.
pub extern "C" fn bh_load_import_fn(frame: *mut PyFrame) -> PyObjectRef {
    debug_assert!(
        !frame.is_null(),
        "bh_load_import_fn requires a non-null PyFrame"
    );
    if frame.is_null() {
        let mut err = pyre_interpreter::PyError::new(
            pyre_interpreter::PyErrorKind::SystemError,
            "IMPORT_NAME received a null frame",
        );
        publish_residual_call_error(err);
        return PY_NULL;
    }
    match pyre_interpreter::importing::lookup_dunder_import(unsafe { &*frame }) {
        Ok(w_import) => w_import,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// IMPORT_NAME's locals argument, split from the call for the same reason as
/// [`bh_load_import_fn`].  Infallible — it peeks the debug slot rather than
/// creating one — so like `bh_load_locals_fn` it has no exception-publishing
/// arm.
///
/// The asymmetry with [`bh_load_import_fn`] is deliberate rather than an
/// oversight. That one resolves `__import__` and genuinely raises ImportError
/// when the name is absent, so it carries the publish-and-return-0 machinery.
/// This one reads a slot that is either populated or absent, and answers
/// `None` for absent, so it has no failure to report. A null frame is a wiring
/// bug in an emit site, not a runtime condition, and takes the same assert
/// `bh_load_locals_fn` uses for the same reason -- publishing an exception for
/// it would convert a miswired emit site into a `SystemError` raised at some
/// unrelated Python line.
pub extern "C" fn bh_load_import_locals_fn(frame_ptr: *mut PyFrame) -> PyObjectRef {
    assert!(
        !frame_ptr.is_null(),
        "bh_load_import_locals_fn requires a non-null PyFrame; every IMPORT_NAME \
         emit site must thread portal_frame_reg as its ref operand"
    );
    let frame = unsafe { &*frame_ptr };
    pyre_interpreter::importing::import_locals(frame)
}

/// IMPORT_NAME and MAKE_FUNCTION's globals argument — `pyopcode.py`'s
/// `self.get_w_globals()`.
///
/// `w_globals` stopped being a `PyFrame` field, so the namespace is no longer
/// readable as a virtualizable slot: `get_w_globals` answers from
/// `debugdata.w_globals` when the frame carries a payload and from
/// `promote(pycode).w_globals` when it does not. Asking the live frame is what
/// keeps an inlined callee on its own namespace.
pub extern "C" fn bh_load_import_globals_fn(frame_ptr: *mut PyFrame) -> PyObjectRef {
    assert!(
        !frame_ptr.is_null(),
        "bh_load_import_globals_fn requires a non-null PyFrame; every IMPORT_NAME \
         and MAKE_FUNCTION emit site must thread portal_frame_reg as its ref operand"
    );
    let frame = unsafe { &*frame_ptr };
    frame.get_w_globals()
}

/// DELETE_GLOBAL residual using the frame receiver and interned-name ABI.
/// pyopcode.py DELETE_GLOBAL deletes directly from `w_globals`.
pub extern "C" fn bh_delete_global_fn(frame_ptr: *mut PyFrame, w_name: PyObjectRef) {
    use pyre_interpreter::pyopcode::OpcodeStepExecutor;
    assert!(
        !frame_ptr.is_null(),
        "bh_delete_global_fn requires a non-null PyFrame; every DELETE_GLOBAL emit \
         site must thread portal_frame_reg as the leading ref operand"
    );
    let frame = unsafe { &mut *frame_ptr };
    // Same miss as `delete_global` for a name the `&str` dict cannot hold.
    let Some(name) = (unsafe { pyre_object::unicodeobject::w_str_get_value_opt(w_name) }) else {
        let text = unsafe { pyre_object::unicodeobject::w_str_get_wtf8(w_name) };
        let mut msg = rustpython_wtf8::Wtf8Buf::from("'");
        msg.push_wtf8(text);
        msg.push_str("'");
        let mut err = pyre_interpreter::PyError::key_error(msg);
        publish_residual_call_error(err);
        return;
    };
    if let Err(mut err) = frame.delete_global(name) {
        publish_residual_call_error(err);
    }
}

/// Load a constant from the code object.
/// jtransform.py parity: code comes from getfield_vable_r(frame, pycode).
pub extern "C" fn bh_load_const_fn(w_code_ptr: PyObjectRef, consti: i64) -> PyObjectRef {
    // `getconstant_w(index) -> co_consts_w[index]`: read the one shared object
    // off the virtualizable `pycode`, exactly as the interpreter does.
    let w_const = unsafe { pyre_interpreter::pycode::w_code_const(w_code_ptr, consti as usize) };
    w_const
}

/// Box a raw integer into a PyObject (w_int_new wrapper).
pub extern "C" fn bh_box_int_fn(value: i64) -> PyObjectRef {
    w_int_new(value)
}

/// `eval.rs`'s `raise_varargs` (RAISE_VARARGS) normalization for
/// blackhole/JitCode.
///
/// `pyopcode.py RAISE_VARARGS` raises `OperationError(w_type, w_value)`.
/// The portal except already has that carrier (`handle_bytecode`
/// `except OperationError`). This helper returns the same cell.
fn raise_varargs_operation_error_cell(obj: PyObjectRef) -> PyObjectRef {
    if pyre_interpreter::error::is_pyerror_object(obj) {
        obj
    } else {
        unsafe { pyre_interpreter::error::PyError::from_exc_object(obj).as_raw() as PyObjectRef }
    }
}

/// JitCode's `raise/r` bytecode carries only the final exception object, so
/// callers normalize `raise Type` and `raise X from Y` through this helper
/// before emitting `raise/r`.
///
/// `(frame: Ref, exc: Ref, cause: Ref) → Ref`.  The frame pointer is
/// emitted explicitly by `Instruction::RaiseVarargs` (codewriter.rs)
/// via `portal_frame_reg`, mirroring `bh_load_global_fn`'s frame-as-arg
/// ABI. `pyopcode.py RAISE_VARARGS` runs inside an opcode
/// dispatch where `frame` and the current execution context are always
/// valid, so `frame_ptr == 0` here signals a wiring bug — fail fast
/// at entry rather than degrade silently to a `RuntimeError`.
pub extern "C" fn bh_normalize_raise_varargs_with_frame(
    parent_frame_ptr: *const PyFrame,
    exc: PyObjectRef,
    raw_cause: PyObjectRef,
) -> PyObjectRef {
    assert!(
        !parent_frame_ptr.is_null(),
        "bh_normalize_raise_varargs_with_frame requires a non-null parent \
         PyFrame; every RAISE_VARARGS emit site must thread portal_frame_reg \
         as the leading ref operand"
    );
    let mut exc = exc;

    // pyopcode.py:704-722 — cause and exc normalization share
    // `self.space.getexecutioncontext()`. Pin the current activation for the
    // whole body so the cause-class-call and exc-class-call observe the same
    // thread state.
    let frame_ctx = pyre_interpreter::call::getexecutioncontext();
    let saved_ctx = pyre_interpreter::call::take_last_exec_ctx();
    let _root = pyre_object::gc_roots::push_roots();
    if !saved_ctx.is_null() {
        let _ = pyre_object::gc_roots::pin_root(saved_ctx as PyObjectRef);
    }
    if !frame_ctx.is_null() {
        pyre_interpreter::call::set_last_exec_ctx(frame_ctx);
    }

    let mut cause = if raw_cause.is_null() {
        None
    } else {
        // pyopcode.py:706-707 — cause class-call must mirror the exc
        // class-call (pyopcode.py:711-713) on blackhole re-entry.
        // Force both onto the plain interpreter path so the constructor
        // cannot re-enter the tracer.
        //
        // That class call runs Python.  `exc` arrives as a bare operand out of
        // compiled code and holds no root of its own, so bracket the call the
        // way `framework.py get_livevars_for_roots` does — around the
        // operation, not the function — and read the forwarded value back.
        let roots = pyre_object::gc_roots::push_roots();
        let exc_slot = roots.publish(&[exc]);
        roots.normalize(exc_slot, 1);
        let result = {
            let _plain_guard = pyre_interpreter::call::force_plain_eval();
            pyre_interpreter::eval::normalize_raise_cause(raw_cause)
        };
        exc = roots.get(exc_slot);
        match result {
            Ok(cause) => Some(cause),
            Err(err) => {
                pyre_interpreter::call::set_last_exec_ctx(saved_ctx);
                return error_carrier_for_publication(err);
            }
        }
    };

    let mut final_exc: PyObjectRef = unsafe {
        if pyre_object::is_exception(exc) {
            exc
        } else if pyre_interpreter::baseobjspace::exception_is_valid_obj_as_class_w(exc) {
            // pyopcode.py RAISE_VARARGS — `space.call_function(w_type)` does
            // not depend on frame-owned context state.
            //
            // It runs the exception's `__init__`.  `exc` is still unrooted and
            // the cause normalized above is a fresh nursery object, so both
            // ride the bracket across the call — including the invalid
            // `OperationError` whose `message` rstr wrap_display later shares.
            let roots = pyre_object::gc_roots::push_roots();
            let base = roots.publish(&[
                exc,
                cause.map_or(std::ptr::null_mut(), |c| c.as_pyobject_ref()),
            ]);
            roots.normalize(base, 2);
            let result = {
                let _plain_guard = pyre_interpreter::call::force_plain_eval();
                pyre_interpreter::call::call_function_impl_result(roots.get(base), &[])
            };
            exc = roots.get(base);
            if cause.is_some() {
                let forwarded = roots.get(base + 1);
                cause = if forwarded.is_null() {
                    None
                } else {
                    Some(pyre_interpreter::eval::RaiseCauseRef::from_pyobject_ref(
                        forwarded,
                    ))
                };
            }
            match result {
                Ok(obj) if pyre_object::is_exception(obj) => obj,
                Ok(obj) => error_carrier_for_publication(
                    pyre_interpreter::error::exception_from_call_type_error(exc, obj),
                ),
                Err(err) => error_carrier_for_publication(err),
            }
        } else {
            error_carrier_for_publication(pyre_interpreter::PyError::type_error(
                "exceptions must derive from BaseException",
            ))
        }
    };

    pyre_interpreter::call::set_last_exec_ctx(saved_ctx);

    if let Err(err) = pyre_interpreter::eval::attach_raise_cause(final_exc, cause) {
        return error_carrier_for_publication(err);
    }
    raise_varargs_operation_error_cell(final_exc)
}

/// Truthiness check: PyObjectRef → raw 0 or 1.
pub extern "C" fn bh_truth_fn(obj: PyObjectRef) -> i64 {
    if obj.is_null() {
        return 0;
    }
    match pyre_interpreter::opcode_ops::truth_value(obj) {
        Ok(truth) => truth as i64,
        Err(mut err) => {
            // A raising `__bool__` / `__len__` publishes for the trailing
            // GuardNoException, then returns 0.
            publish_residual_call_error(err);
            0
        }
    }
}

/// BUILD_TUPLE: `space.newtuple(list_w)` (`objspace.py:332` →
/// `tupleobject.py` wraptuple) consuming a length-prefixed
/// `GcTypedArray` of refs — the forced `popvalues` list
/// (`pyframe.py`).  Length travels inside the array (offset-0
/// prefix), so there is no arity cap.  Allocation-only; the items are
/// pre-existing heap refs, no user code runs.
pub extern "C" fn bh_newtuple_from_array(
    arr: *const pyre_object::object_array::GcTypedArray,
) -> PyObjectRef {
    let len = pyre_object::object_array::gcarray_len(arr);
    let mut items: Vec<pyre_object::PyObjectRef> = Vec::with_capacity(len);
    for i in 0..len {
        items.push(pyre_object::object_array::getarrayitem_ref(arr, i));
    }
    pyre_interpreter::runtime_ops::build_tuple_from_refs(&items)
}

/// BUILD_LIST arbitrary-arity residual: `space.newlist(items_w)`.  The
/// arity-`> 3` form of BUILD_LIST that the fixed `build_list_fn` (three
/// item slots) cannot cover; the items travel inside a length-prefixed
/// forced array exactly like [`bh_newtuple_from_array`].  Allocation-only
/// (`build_list_from_refs` = `w_list_new`), so `CallFlavor::Plain` with
/// no trailing `GuardNoException`.
pub extern "C" fn bh_newlist_from_array(
    arr: *const pyre_object::object_array::GcTypedArray,
) -> PyObjectRef {
    let len = pyre_object::object_array::gcarray_len(arr);
    let mut items: Vec<pyre_object::PyObjectRef> = Vec::with_capacity(len);
    for i in 0..len {
        items.push(pyre_object::object_array::getarrayitem_ref(arr, i));
    }
    pyre_interpreter::runtime_ops::build_list_from_refs(&items)
}

/// BUILD_MAP residual — the dict counterpart of [`bh_newtuple_from_array`].
/// The length-prefixed array holds the interleaved `[k0, v0, k1, v1, ...]`
/// pairs the codewriter unrolled via `setarrayitem_gc_r`;
/// `build_map_from_refs` consumes them in `chunks_exact(2)`.  Keys are
/// hashed (may run user `__hash__` / `__eq__`) and an unhashable key raises
/// (`MayForce`, fallible); on error the exception is published through
/// `BH_LAST_EXC_VALUE` for the trailing `GuardNoException` and the call
/// returns 0.
pub extern "C" fn bh_build_map_from_array(
    arr: *const pyre_object::object_array::GcTypedArray,
) -> PyObjectRef {
    let len = pyre_object::object_array::gcarray_len(arr);
    let mut items: Vec<pyre_object::PyObjectRef> = Vec::with_capacity(len);
    for i in 0..len {
        items.push(pyre_object::object_array::getarrayitem_ref(arr, i));
    }
    match pyre_interpreter::runtime_ops::build_map_from_refs(&items) {
        Ok(dict) => dict,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// BUILD_SET residual — the set counterpart of [`bh_build_map_from_array`].
/// The length-prefixed array holds the `count` set elements the codewriter
/// unrolled via `setarrayitem_gc_r`.  Element hashing may run user `__hash__`
/// and a non-hashable element raises (`MayForce`, fallible); on error the
/// exception is published through `BH_LAST_EXC_VALUE` for the trailing
/// `GuardNoException` and the call returns 0.
pub extern "C" fn bh_build_set_from_array(
    arr: *const pyre_object::object_array::GcTypedArray,
) -> PyObjectRef {
    let len = pyre_object::object_array::gcarray_len(arr);
    let mut items: Vec<pyre_object::PyObjectRef> = Vec::with_capacity(len);
    for i in 0..len {
        items.push(pyre_object::object_array::getarrayitem_ref(arr, i));
    }
    match pyre_interpreter::runtime_ops::build_set_from_refs(&items) {
        Ok(set) => set,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// BUILD_STRING residual (`build_string_from_array` HLOp →
/// `residual_call_r_r`).  Concatenates the forced fragment array into a
/// single `str` through the shared `runtime_ops::build_string_from_refs`.
/// A non-`str` fragment raises `TypeError` (`CanRaise`, no user code); on
/// error the exception is published through `BH_LAST_EXC_VALUE` for the
/// trailing `GuardNoException` and the call returns 0.
pub extern "C" fn bh_build_string_from_array(
    arr: *const pyre_object::object_array::GcTypedArray,
) -> PyObjectRef {
    let len = pyre_object::object_array::gcarray_len(arr);
    let mut items: Vec<pyre_object::PyObjectRef> = Vec::with_capacity(len);
    for i in 0..len {
        items.push(pyre_object::object_array::getarrayitem_ref(arr, i));
    }
    match pyre_interpreter::runtime_ops::build_string_from_refs(&items) {
        Ok(s) => s,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// FORMAT_SIMPLE residual (`format_simple` HLOp → `residual_call_r_r`).
/// Formats `value` with the empty spec (`f"{x}"` → `str(value)`) through the
/// shared `runtime_ops::format_value`.  A user `__format__` may run Python
/// (`MayForce`); on error the exception is published through
/// `BH_LAST_EXC_VALUE` for the trailing `GuardNoException` and the call
/// returns 0.
pub extern "C" fn bh_format_simple_fn(value: PyObjectRef) -> PyObjectRef {
    match pyre_interpreter::runtime_ops::format_value(value, pyre_object::PY_NULL) {
        Ok(s) => s,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// CONVERT_VALUE residual (`convert_value` HLOp → `residual_call_ir_r`).
/// Converts `value` per `conv` (`0=Str/3=None → str`, `1=Repr → repr`,
/// `2=Ascii → ascii`) through the shared `runtime_ops::convert_value`.  A
/// user `__str__` / `__repr__` may run Python (`MayForce`); on error the
/// exception is published through `BH_LAST_EXC_VALUE` for the trailing
/// `GuardNoException` and the call returns 0.
pub extern "C" fn bh_convert_value_fn(value: PyObjectRef, conv: i64) -> PyObjectRef {
    match pyre_interpreter::runtime_ops::convert_value(value, conv) {
        Ok(s) => s,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// FORMAT_WITH_SPEC residual (`format_with_spec` HLOp → `residual_call_r_r`).
/// Formats `value` with `spec` (`f"{x:.2f}"`) through the shared
/// `runtime_ops::format_value`.  A user `__format__` may run Python
/// (`MayForce`); on error the exception is published through
/// `BH_LAST_EXC_VALUE` for the trailing `GuardNoException` and the call
/// returns 0.
pub extern "C" fn bh_format_with_spec_fn(value: PyObjectRef, spec: PyObjectRef) -> PyObjectRef {
    match pyre_interpreter::runtime_ops::format_value(value, spec) {
        Ok(s) => s,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// LOAD_DEREF residual (`load_deref_value` HLOp → `residual_call_ir_r`).
/// `cell` is the slot read from `locals_cells_stack_w`: a cell object whose
/// contents are the free/cell variable's value, or the raw value for a slot
/// that is not a cell.  Mirrors `load_deref` — dereference the cell and
/// raise if the result is empty.  `code` + `deref_idx` resolve the variable
/// name for the unbound-variable `NameError` (`deref_unbound_error`).  Runs no
/// user code but reads mutable heap (`CallFlavor::Plain`); on the
/// unbound-variable error the exception is published through
/// `BH_LAST_EXC_VALUE` for the trailing `GuardNoException` and the call
/// returns 0.
pub extern "C" fn bh_load_deref_value_fn(
    slot: PyObjectRef,
    w_code_ptr: PyObjectRef,
    deref_idx: i64,
) -> PyObjectRef {
    let value = if !slot.is_null() && unsafe { pyre_object::is_cell(slot) } {
        unsafe { pyre_object::w_cell_get(slot) }
    } else {
        slot
    };
    if value == pyre_object::PY_NULL {
        let code = unsafe { &*(pyre_interpreter::w_code_get_ptr(w_code_ptr)) };
        let err = pyre_interpreter::pyframe::deref_unbound_error(code, deref_idx as usize);
        publish_residual_call_error(err);
        return PY_NULL;
    }
    value
}

/// STORE_DEREF residual (`store_deref_value` HLOp → `residual_call_r_r`).
/// `cell` is the slot read from `locals_cells_stack_w`; `value` is the
/// popped stack operand.  Mirrors `store_deref`: when the slot holds a
/// cell, mutate the cell's contents in place (`w_cell_set`, incminimark
/// write barrier inside) and return the unchanged cell so the caller
/// re-stores the same pointer into the slot; otherwise return the raw
/// `value` so the caller writes it into the slot directly.  Runs no user
/// code and never raises (`CallFlavor::PlainCannotRaise`).
pub extern "C" fn bh_store_deref_value_fn(cell: PyObjectRef, value: PyObjectRef) -> PyObjectRef {
    if !cell.is_null() && unsafe { pyre_object::is_cell(cell) } {
        unsafe { pyre_object::w_cell_set(cell, value) };
        cell
    } else {
        value
    }
}

/// MAKE_CELL residual (`make_cell_value` HLOp → `residual_call_ir_r`).
/// `current` is the slot read from `locals_cells_stack_w`.  Mirrors
/// `make_cell`: wrap the value in a fresh cell when the slot does not
/// already hold one (`initialize_frame_scopes` installs cells for pure
/// cellvars, so only an argument slot promoted to a cellvar still holds a
/// raw value here), and return the cell the caller stores back into the
/// slot.  A slot already holding a cell is returned unchanged so a
/// never-reassigned cellvar does not become a cell wrapping a cell.
/// `code` + `slot` name the cell family (`pycode.py` `PyCode._initialize`)
/// the new cell joins
/// (`pyframe.py` `PyFrame.initialize_frame_scopes`).
/// Allocates (may trigger a minor GC) but runs no user code and never
/// raises (`CallFlavor::Plain`).
pub extern "C" fn bh_make_cell_fn(
    current: PyObjectRef,
    code: PyObjectRef,
    slot: i64,
) -> PyObjectRef {
    if current.is_null() || !unsafe { pyre_object::is_cell(current) } {
        let family = unsafe { pyre_interpreter::pycode::w_code_cell_family(code, slot as usize) };
        pyre_object::w_cell_new(current, family)
    } else {
        current
    }
}

/// UNARY_NEGATIVE residual (`unary_negative` HLOp → `residual_call_r_r`).
/// Computes `-value` through `opcode_ops::unary_negative_value` (`neg`); a
/// user `__neg__` may run Python (`MayForce`).  On error the exception
/// is published through `BH_LAST_EXC_VALUE` for the trailing
/// `GuardNoException` and the call returns 0.
pub extern "C" fn bh_unary_negative_fn(value: PyObjectRef) -> PyObjectRef {
    match pyre_interpreter::opcode_ops::unary_negative_value(value) {
        Ok(result) => result,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// GET_ITER residual (`residual_call_r_r`).  Computes `iter(obj)` through
/// `baseobjspace::iter`; a user `__iter__` may run Python (`MayForce`).  On
/// error the exception is published through `BH_LAST_EXC_VALUE` for the
/// trailing `GuardNoException` and the call returns 0.
pub extern "C" fn bh_get_iter_fn(obj: PyObjectRef) -> PyObjectRef {
    match pyre_interpreter::baseobjspace::iter(obj) {
        Ok(result) => result,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// Residual callee for the jitted `jump_absolute` slow path:
/// `ec.bytecode_trace(frame, 0)`.
///
/// The hot jitcode owns the one `ActionFlag.decrement_ticker` subtraction
/// (`interp_jit.py` `jump_absolute`). This zero-decrement call observes the
/// resulting ticker: a negative value runs `action_dispatcher` /
/// `gil.py` `GILReleaseAction` once, and a breaker-only exit leaves those
/// bits armed for `eval_loop_jit`.
///
/// Void result (`residual_call_r_v`), matching `bh_delete_subscr_fn`:
/// an exception is published through `BH_LAST_EXC_VALUE`
/// for the trailing `GuardNoException`.
pub extern "C" fn bh_bytecode_trace_jitted_slow(
    ec: *mut pyre_interpreter::PyExecutionContext,
    frame_ptr: *mut PyFrame,
) {
    if ec.is_null() {
        return;
    }
    match unsafe { (*ec).bytecode_trace(frame_ptr, 0) } {
        Ok(()) => {}
        Err(mut err) => {
            publish_residual_call_error(err);
        }
    }
}

/// UNARY_INVERT residual (`unary_invert` HLOp → `residual_call_r_r`).
/// Computes `~value` through `opcode_ops::unary_invert_value` (`invert`); a
/// user `__invert__` may run Python (`MayForce`).  On error the exception
/// is published through `BH_LAST_EXC_VALUE` for the trailing
/// `GuardNoException` and the call returns 0.
pub extern "C" fn bh_unary_invert_fn(value: PyObjectRef) -> PyObjectRef {
    match pyre_interpreter::opcode_ops::unary_invert_value(value) {
        Ok(result) => result,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// UNARY_POSITIVE residual (`pos` HLOp → `residual_call_r_r`).  Computes
/// `+value` through `opcode_ops::unary_positive_value` (`pos`); a user
/// `__pos__` may run Python (`MayForce`).  On error the exception is
/// published through `BH_LAST_EXC_VALUE` for the trailing
/// `GuardNoException` and the call returns 0.
pub extern "C" fn bh_unary_positive_fn(value: PyObjectRef) -> PyObjectRef {
    match pyre_interpreter::opcode_ops::unary_positive_value(value) {
        Ok(result) => result,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// CALL_INTRINSIC_1 ListToTuple residual (`list_to_tuple` HLOp →
/// `residual_call_r_r`).  Converts a list to a tuple through the shared
/// `opcode_ops::list_to_tuple_value`; allocates a fresh tuple, and a
/// non-list operand raises TypeError (`MayForce`).  On error the
/// exception is published through `BH_LAST_EXC_VALUE` for the trailing
/// `GuardNoException` and the call returns 0.
pub extern "C" fn bh_list_to_tuple_fn(value: PyObjectRef) -> PyObjectRef {
    match pyre_interpreter::opcode_ops::list_to_tuple_value(value) {
        Ok(result) => result,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// GET_LEN residual (`get_len` HLOp → `residual_call_r_r`).  Pushes
/// `len(subject)` without consuming the subject.  Runs the type's
/// `__len__` (`MayForce`).
pub extern "C" fn bh_get_len_fn(subject: PyObjectRef) -> PyObjectRef {
    match pyre_interpreter::baseobjspace::len(subject) {
        Ok(result) => result,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// MATCH_SEQUENCE residual (`match_sequence` HLOp → `residual_call_r_r`).
/// Reads the subject type's PATMA marker; runs no user code and never
/// raises (`Plain`).
pub extern "C" fn bh_match_sequence_fn(subject: PyObjectRef) -> PyObjectRef {
    pyre_interpreter::opcode_ops::match_sequence_value(subject)
}

/// MATCH_MAPPING residual (`match_mapping` HLOp → `residual_call_r_r`).
/// Mirrors [`bh_match_sequence_fn`].
pub extern "C" fn bh_match_mapping_fn(subject: PyObjectRef) -> PyObjectRef {
    pyre_interpreter::opcode_ops::match_mapping_value(subject)
}

/// MATCH_KEYS residual (`match_keys` HLOp → `residual_call_r_r`).  Looks
/// each pattern key up in the subject via `get`, so it runs user code
/// (`MayForce`) and can raise on a duplicate key.
pub extern "C" fn bh_match_keys_fn(subject: PyObjectRef, keys: PyObjectRef) -> PyObjectRef {
    match pyre_interpreter::opcode_ops::match_keys_value(subject, keys) {
        Ok(result) => result,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// MATCH_CLASS residual (`match_class` HLOp → `residual_call_ir_r`).
/// `count` is the number of positional sub-patterns.  Runs `isinstance`
/// and attribute lookups, so user code (`MayForce`).
pub extern "C" fn bh_match_class_fn(
    subject: PyObjectRef,
    cls: PyObjectRef,
    kwd_attrs: PyObjectRef,
    count: i64,
) -> PyObjectRef {
    match pyre_interpreter::opcode_ops::match_class_value(subject, cls, kwd_attrs, count as usize) {
        Ok(result) => result,
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// UNARY_NOT residual (`unary_not` HLOp → `residual_call_r_r`).  Returns
/// `not value` as a bool object via `opcode_ops::truth_value`.  A user
/// `__bool__` / `__len__` may run Python (`MayForce`), matching the
/// interpreter's UNARY_NOT truth path; a raising `__bool__` publishes
/// through `BH_LAST_EXC_VALUE` for the trailing `GuardNoException` and the
/// call returns 0.
pub extern "C" fn bh_unary_not_fn(value: PyObjectRef) -> PyObjectRef {
    match pyre_interpreter::opcode_ops::truth_value(value) {
        Ok(truth) => pyre_object::w_bool_from(!truth),
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// TO_BOOL `newbool` residual (`baseobjspace.py newbool` /
/// `opcode_ops::bool_value_from_truth`).
///
/// `eval.rs` `to_bool` is `is_true` then this box. The codewriter emits
/// `truth_fn` (MayForce Int) then this helper (CannotRaise Ref) so a
/// blackhole that finishes `truth_value` (`blackhole.py
/// _setup_return_value_i`) still boxes before `push_and_bump`.
pub extern "C" fn bh_to_bool_fn(truth: i64) -> PyObjectRef {
    pyre_object::w_bool_from(truth != 0)
}

#[cfg(test)]
mod tests_bh_newtuple_from_array {
    use super::bh_newtuple_from_array;
    use pyre_object::object_array::{ArrayKind, allocate_array, setarrayitem_ref};

    #[test]
    fn builds_tuple_of_any_arity_from_ref_array() {
        let _test_gil = crate::TestGilGuard::acquire();
        // The length travels inside the length-prefixed array, so any
        // arity fits without fixed argument slots.
        let arr = allocate_array(5, ArrayKind::Ref, true);
        let items: Vec<pyre_object::PyObjectRef> = (0..5)
            .map(|i| pyre_object::w_int_new(i as i64 * 7))
            .collect();
        for (i, &w) in items.iter().enumerate() {
            setarrayitem_ref(arr, i, w);
        }
        let tup = bh_newtuple_from_array(arr as *const pyre_object::object_array::GcTypedArray);
        unsafe {
            assert_eq!(pyre_object::w_tuple_len(tup), 5);
            for (i, &w) in items.iter().enumerate() {
                let got =
                    pyre_object::w_tuple_getitem(tup, i as i64).expect("tuple item within range");
                assert_eq!(got, w);
            }
        }
    }
}

/// BUILD_SLICE: `space.newslice(w_start, w_end, w_step)`.
/// `argc` is 2 or 3; for argc=2 the CPython/PyPy opcode semantics use None
/// for `w_step` (`pypy/interpreter/pyopcode.py`).
pub extern "C" fn bh_build_slice_fn(
    argc: i64,
    start: PyObjectRef,
    stop: PyObjectRef,
    step: PyObjectRef,
) -> PyObjectRef {
    let step = if argc == 2 {
        pyre_object::w_none()
    } else {
        step
    };
    pyre_object::w_slice_new(start, stop, step)
}

/// UNPACK_SEQUENCE: validate that `seq` has exactly `count` elements and
/// return a tuple of those items, raising ValueError/TypeError on a length
/// mismatch or non-sequence the same way the interpreter does. The portal
/// reads the items back out with `bh_unpack_item_fn`; producing the
/// validated tuple once keeps the iteration-protocol fallback single-pass.
pub extern "C" fn bh_unpack_sequence_fn(count: i64, seq: PyObjectRef) -> PyObjectRef {
    match pyre_interpreter::runtime_ops::unpack_sequence_exact(seq, count as usize) {
        Ok(items) => pyre_interpreter::runtime_ops::build_tuple_from_refs(&items),
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// Read item `index` out of the validated tuple produced by
/// `bh_unpack_sequence_fn`.
pub extern "C" fn bh_unpack_item_fn(index: i64, seq: PyObjectRef) -> PyObjectRef {
    match pyre_interpreter::runtime_ops::sequence_getitem(seq, index as usize) {
        Ok(item) => item,
        Err(err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// UNPACK_EX: split `seq` for `a, *b, c = seq` into `before` head items, a
/// starred middle list, and `after` tail items, returning the
/// `before + 1 + after` slots in TOS order as a tuple (raising ValueError on
/// too few values, or any iteration error from a non-sequence source). The
/// portal reads each slot back out with `bh_unpack_item_fn`, mirroring
/// `bh_unpack_sequence_fn`.
pub extern "C" fn bh_unpack_ex_fn(before: i64, after: i64, seq: PyObjectRef) -> PyObjectRef {
    match pyre_interpreter::runtime_ops::unpack_ex_slots(before as usize, after as usize, seq) {
        Ok(slots) => pyre_interpreter::runtime_ops::build_tuple_from_refs(&slots),
        Err(mut err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// Read the current (per-thread) exception saved in
/// `pyre_interpreter::eval::CURRENT_EXCEPTION`: the value a catch-covered
/// bare `raise` re-raises.
pub extern "C" fn bh_get_current_exception() -> PyObjectRef {
    pyre_interpreter::eval::get_current_exception()
}

/// The value `pyopcode.py PUSH_EXC_INFO` saves below the caught exception:
/// the exception being handled, or `None` when there is none.
pub extern "C" fn bh_current_exception_or_none() -> PyObjectRef {
    pyre_interpreter::eval::current_exception_or_none()
}

/// `eval.rs`'s `raise_varargs(0)` — the value a bare `raise` re-raises.
///
/// Returns the active exception when `sys_exc_value` holds a live
/// `BaseException`; otherwise (null / `None` / non-exception) returns a fresh
/// `RuntimeError("No active exception to reraise")` instance.  The codewriter
/// emits this for a bare `RAISE_VARARGS(0)` whose FrameState carries no
/// `last_exception` pair — where the runtime current-exception may be absent —
/// so the following `raise/r` always receives a non-null value
/// (`blackhole.py:1002` asserts non-null).  Unlike raw `get_current_exception`,
/// this can allocate (the `RuntimeError`), so it is registered `Plain`, not
/// `PlainCannotRaiseNoHeap`.
pub extern "C" fn bh_reraise_varargs_zero() -> PyObjectRef {
    let exc = pyre_interpreter::eval::get_current_exception();
    unsafe {
        if !exc.is_null() && pyre_object::is_exception(exc) {
            exc
        } else {
            pyre_interpreter::PyError::runtime_error("No active exception to reraise")
                .to_exc_object()
        }
    }
}

/// Store `exc` into the per-thread `CURRENT_EXCEPTION` slot. Matches
/// the write at `pyopcode.py PUSH_EXC_INFO` (`ec.set_sys_exc_info`):
/// the caught exception becomes current.
pub extern "C" fn bh_set_current_exception(exc: PyObjectRef) {
    pyre_interpreter::eval::set_current_exception(exc);
}

/// Restore the saved prev into the per-thread `CURRENT_EXCEPTION` slot.
/// Matches `pyframe.py _restore_exc_info` → `set_sys_exc_info3`; `None`
/// clears the slot.
pub extern "C" fn bh_restore_exc_info(w_prev: PyObjectRef) {
    pyre_interpreter::eval::restore_exc_info(w_prev);
}

/// Complete the `PUSH_EXC_INFO` ownership transfer after the caught exception
/// has become the execution context's current exception.  The interpreter's
/// `push_exc_info` clears this propagation carrier at the same point; leaving
/// it populated roots the handled exception (and its traceback/frame) after
/// the handler returns.
pub extern "C" fn bh_clear_in_flight_exception() {
    pyre_interpreter::eval::set_in_flight_exception(pyre_object::PY_NULL);
}

/// On-demand resume callback (pyre-jit side).  Registered into cranelift
/// via `register_resumedata_deopt` (eval.rs:init_callbacks).
///
/// PyPy parity target: `pyjitpl.py rebuild_state_after_failure
/// MetaInterp.rebuild_state_after_failure(resumedescr, deadframe)`
/// drives `resume.rebuild_from_resumedata` to materialise virtuals +
/// replay pending fields from `rd_numb` / `rd_consts` / `rd_virtuals` /
/// `rd_pendingfields` carried on the `ResumeGuardDescr`.
///
/// `outputs` enters carrying the failing-guard fail_args (the JITed
/// exit code stored them).  We treat that as the `deadframe` input to
/// the decoder and replace `*outputs` with the per-section
/// concatenation that the recovery_layout walker produced before
/// (innermost-first per `compiler.rs`'s `recovery.frames` reverse walk).
///
/// Implementation lives in `call_jit.rs` rather than `eval.rs` because
/// `pyre-jit-trace`'s build.rs reads `eval.rs` through the JIT
/// translator's RPython subset, which rejects the trait-object
/// downcast pattern used here.
#[cfg(feature = "cranelift")]
pub fn cranelift_resumedata_deopt(
    descr_addr: usize,
    outputs: &mut Vec<i64>,
    types: &[majit_ir::Type],
    _bridge_num_inputs: usize,
) -> bool {
    use majit_backend::Backend;
    use majit_ir::FailDescr;
    use majit_metainterp::resume;

    if std::env::var_os("PYRE_DEOPT_PROBE").is_some() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static ENTRIES: AtomicU64 = AtomicU64::new(0);
        let n = ENTRIES.fetch_add(1, Ordering::Relaxed);
        eprintln!("[deopt-probe] entry #{n} descr_addr={descr_addr:#x}");
    }

    // 1. Recover descr Arc.
    let (driver, driver_vinfo) = crate::eval::driver_pair();
    let backend = driver.shared_meta().backend();
    let descr = backend.fail_descr_arc_from_addr(descr_addr);

    // 2. Unwrap to ResumeGuardDescr. Forced/exc wrappers return themselves
    //    from `as_any` so subtype downcasts work; the resume payload lives
    //    on the inner base (`resume_guard_descr`). Synthetic FINISH /
    //    ExitFrameWithException / external-JUMP descrs have no `rd_*`
    //    payload upstream (compile.py:624-662) — they short-circuit
    //    here.  Callers fall back to the recovery_layout walker for
    //    these until the synthetic construction path is restructured.
    let Some(rgd) = majit_metainterp::resume_guard_descr(&descr) else {
        return false;
    };

    // A novable driver's resume data has no virtualizable section. Derive the
    // owning driver from the guard descr, matching the blackhole path's
    // caller-supplied distinction, rather than guessing from this callback's
    // backend registration.
    let novable = match majit_backend::descr_owning_jct(rgd)
        .and_then(|token| token.outermost_jitdriver_index)
        .and_then(|idx| driver.shared_meta().jitdriver_has_vinfo(idx))
    {
        Some(has_vinfo) => !has_vinfo,
        // Synthetic descr, evicted token, or stale driver slot: decline to the
        // existing recovery-layout fallback instead of choosing the wrong
        // resume-data shape for one of the two driver kinds.
        None => return false,
    };

    // 3. Extract resume payload.  Empty rd_numb → nothing to decode.
    // Keep the `NumberingRef`. The payload slice is taken immediately
    // before the reader is built so the header and `Reader.code` name
    // the same `NUMBERING` (`resumecode.py` `numb_next_item`).
    let Some(numb) = rgd.payload.rd_numb_ref() else {
        return false;
    };
    if numb.as_slice().is_empty() {
        return false;
    }
    let rd_consts = rgd.payload.rd_consts().unwrap_or(&[]);
    let rd_virtuals_rcs = rgd.payload.rd_virtuals();
    let rd_pendingfields = rgd.payload.rd_pendingfields();

    // 4. resume.py _prepare_virtuals — convert RdVirtualInfo →
    //    VirtualInfo so the decoder can materialise lazily.
    let count = outputs.len() as i32;
    let rd_virtuals_converted: Option<Vec<resume::VirtualInfo>> = rd_virtuals_rcs.map(|rcs| {
        let num_virtuals = rcs.len();
        rcs.iter()
            .map(|rd| resume::rd_virtual_to_virtual_info(rd, rd_consts, count, num_virtuals))
            .collect()
    });
    let rd_virtuals_slice = rd_virtuals_converted.as_deref();

    // 5. Construct ResumeDataDirectReader.  `outputs` enters as the
    //    deadframe (the JITed exit code stored fail_args here).
    //    Snapshot all_liveness once so the slice outlives the reader.
    let all_liveness = pyre_jit_trace::state::liveness_info_snapshot();
    let mut deadframe: Vec<i64> = outputs.clone();
    // `cpu.get_ref_value(deadframe, num)` reads a GC-traced frame; this copy
    // is not one, so root its Ref slots for as long as the reader decodes
    // them. Materializing a virtual below can collect.
    let _deadframe_roots = unsafe {
        resume::DeadFrameRefRoots::enter(&mut deadframe, |index| {
            types.get(index) == Some(&majit_ir::Type::Ref)
        })
    };
    let allocator = crate::eval::PyreBlackholeAllocator;
    let mut reader = resume::ResumeDataDirectReader::new(
        numb.as_slice(),
        rd_consts,
        &all_liveness,
        majit_backend::FailArgSource::Slice(&deadframe),
        None,
        &allocator,
    );
    // `resumecode.py` `Reader.__init__` stores `storage.rd_numb` before
    // `_prepare`. `bind_deadframe_root` then traces `Reader.code` so
    // `prepare_resume_heap_with_roots` can collect.
    reader.resumecodereader.bind_numbering(numb);
    let mut reader = reader.bind_deadframe_root();

    // 6. resume.py:1324-1325 — prepare virtuals/pendingfields, then
    //    consume the vref + vable sections that precede the per-frame
    //    sections.
    let _resume_roots =
        resume::prepare_resume_heap_with_roots(&mut *reader, rd_virtuals_slice, rd_pendingfields);
    let vinfo_dyn: &dyn resume::VirtualizableInfo = driver_vinfo.as_ref();
    let vrefinfo = driver.shared_meta().virtualref_info();
    let vrefinfo_dyn: &dyn resume::VRefInfo = &vrefinfo;
    if std::env::var_os("PYRE_DEOPT_PROBE").is_some() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static HITS: AtomicU64 = AtomicU64::new(0);
        let n = HITS.fetch_add(1, Ordering::Relaxed);
        eprintln!(
            "[deopt-probe] cranelift vinfo hand-off #{n} descr_addr={descr_addr:#x} novable={novable}"
        );
    }
    let vinfo_arg: Option<&dyn resume::VirtualizableInfo> =
        if novable { None } else { Some(vinfo_dyn) };
    reader.consume_vref_and_vable(Some(vrefinfo_dyn), vinfo_arg, None);

    // 7. resume.py:1339 jitcodes[jitcode_pos] lookup — same shape as
    //    blackhole_resume_via_rd_numb's resolve_jitcode,
    //    but returns the (jitcode, pc, op_live) triple
    //    consume_all_sections_into_vec needs to compute the per-section
    //    liveness offset.
    let (op_live_i32, _op_catch_exception, _op_rvmprof_code) =
        pyre_jit_trace::state::blackhole_control_opcodes();
    // op_live is the `-live-` opcode byte that JitCode::get_live_vars_info
    // (translate/codewriter/jitcode.rs) uses to skip past the
    // op header.  state.rs returns it as i32 for the
    // `setup_cached_control_opcodes` API; we narrow here.  A negative
    // or out-of-range value means the control opcodes were not set up,
    // which would break the per-section walk — short-circuit to the
    // recovery_layout fallback instead.
    if !(0..=255).contains(&op_live_i32) {
        return false;
    }
    let op_live = op_live_i32 as u8;
    let resolve_jitcode = |jitcode_index: i32,
                           pc: i32|
     -> Option<(
        std::sync::Arc<majit_metainterp::jitcode::JitCode>,
        usize,
        u8,
    )> {
        if pc < 0 {
            return None;
        }
        let pyjitcode = pyre_jit_trace::state::pyjitcode_for_jitcode_index(jitcode_index)?;
        // Capture-time `helper_resume_reaches_blocker` treats a reachable
        // `abort` as a blocker, so a numbered helper section never resumes
        // at a pc that can reach one. Refusing the whole helper section here
        // would collapse deopt onto the caller's CALL and re-run the helper.
        if pyjitcode.has_abort_opcode()
            && !pyre_jit_trace::state::jitcode_is_transparent_helper(jitcode_index)
        {
            return None;
        }
        let resolved_pc = if pyjitcode.jitcode.can_decode_live_vars(pc as usize, op_live) {
            pc as usize
        } else {
            return None;
        };
        Some((pyjitcode.jitcode.clone(), resolved_pc, op_live))
    };

    // 8. Drive the per-section consume loop, appending decoded values
    //    into a fresh rebuilt vec.  Mirrors the
    //    `rebuild_state_after_failure(outputs, types, recovery)` walker:
    //    innermost-first concatenation of (i, r, f) sections.
    let mut rebuilt: Vec<i64> = Vec::with_capacity(outputs.len());
    if !reader.consume_all_sections_into_vec(&resolve_jitcode, &mut rebuilt) {
        // resolve_jitcode failure — leave outputs as-is so the
        // recovery_layout fallback path can take over.
        return false;
    }

    // 9. Replace outputs with rebuilt.
    *outputs = rebuilt;
    true
}

/// SETUP_ANNOTATIONS residual (`pyopcode.py SETUP_ANNOTATIONS`).
/// Delegates directly to `OpcodeStepExecutor::setup_annotations` on the live
/// frame, which never touches the virtualizable value stack.
pub extern "C" fn bh_setup_annotations_fn(frame_ptr: *mut PyFrame) {
    assert!(
        !frame_ptr.is_null(),
        "bh_setup_annotations_fn requires a non-null PyFrame"
    );
    let res = unsafe {
        <PyFrame as pyre_interpreter::OpcodeStepExecutor>::setup_annotations(&mut *frame_ptr)
    };
    if let Err(err) = res {
        publish_residual_call_error(err);
    }
}

/// LOAD_FROM_DICT_OR_DEREF residual. Delegates to
/// `PyFrame::load_from_dict_or_deref_value`, passing the virtualizable cell/
/// freevar slot read by `getarrayitem_vable_r` when `has_slot != 0`.
pub extern "C" fn bh_load_from_dict_or_deref_fn(
    idx: i64,
    has_slot: i64,
    mapping: PyObjectRef,
    slot: PyObjectRef,
    frame_ptr: *mut PyFrame,
) -> PyObjectRef {
    assert!(
        !frame_ptr.is_null(),
        "bh_load_from_dict_or_deref_fn requires a non-null PyFrame"
    );
    let idx_usize = idx as usize;
    let frame = unsafe { &mut *frame_ptr };
    let code_ptr = unsafe { pyre_interpreter::w_code_get_ptr(frame.getcode_w()) };
    let name = unsafe { pyre_interpreter::pyframe::deref_name_and_kind(&*code_ptr, idx_usize).0 };
    let has_slot_override = has_slot != 0;
    match frame.load_from_dict_or_deref_value(mapping, has_slot_override, slot, idx_usize, name) {
        Ok(val) => val,
        Err(err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// BUILD_TEMPLATE residual (PEP 750). Delegates to
/// `PyFrame::call_module_helper_value("_template", "_build_template", ...)`.
pub extern "C" fn bh_build_template_fn(
    strings: PyObjectRef,
    interpolations: PyObjectRef,
    frame_ptr: *mut PyFrame,
) -> PyObjectRef {
    assert!(
        !frame_ptr.is_null(),
        "bh_build_template_fn requires a non-null PyFrame"
    );
    let frame = unsafe { &mut *frame_ptr };
    match frame.call_module_helper_value("_template", "_build_template", &[strings, interpolations])
    {
        Ok(val) => val,
        Err(err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// BUILD_INTERPOLATION residual (PEP 750). Decodes `(has_format_spec,
/// conversion)` from `oparg_val` and delegates to
/// `PyFrame::build_interpolation_values`.
pub extern "C" fn bh_build_interpolation_fn(
    oparg_val: i64,
    value: PyObjectRef,
    expression: PyObjectRef,
    format_spec: PyObjectRef,
    frame_ptr: *mut PyFrame,
) -> PyObjectRef {
    assert!(
        !frame_ptr.is_null(),
        "bh_build_interpolation_fn requires a non-null PyFrame"
    );
    let raw = oparg_val as u32;
    let has_format_spec = (raw & 1) != 0;
    let conversion = raw >> 2;
    let frame = unsafe { &mut *frame_ptr };
    match frame.build_interpolation_values(
        value,
        expression,
        format_spec,
        conversion,
        has_format_spec,
    ) {
        Ok(val) => val,
        Err(err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// CALL_INTRINSIC_1 residual for variants without a dedicated fast op
/// (`ImportStar`, `Print`, `AsyncGenWrap`, PEP 695 typing intrinsics).
pub extern "C" fn bh_call_intrinsic_1_fn(
    func_id: i64,
    arg: PyObjectRef,
    frame_ptr: *mut PyFrame,
) -> PyObjectRef {
    assert!(
        !frame_ptr.is_null(),
        "bh_call_intrinsic_1_fn requires a non-null PyFrame"
    );
    let func = pyre_interpreter::bytecode::IntrinsicFunction1::try_from(func_id as u8)
        .unwrap_or(pyre_interpreter::bytecode::IntrinsicFunction1::Invalid);
    let frame = unsafe { &mut *frame_ptr };
    match frame.call_intrinsic_1_value(func, arg) {
        Ok(val) => val,
        Err(err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// CALL_INTRINSIC_2 residual (`PrepReraiseStar`, `SetFunctionTypeParams`,
/// PEP 695 two-operand typing intrinsics).
pub extern "C" fn bh_call_intrinsic_2_fn(
    func_id: i64,
    arg1: PyObjectRef,
    arg2: PyObjectRef,
    frame_ptr: *mut PyFrame,
) -> PyObjectRef {
    assert!(
        !frame_ptr.is_null(),
        "bh_call_intrinsic_2_fn requires a non-null PyFrame"
    );
    let func = pyre_interpreter::bytecode::IntrinsicFunction2::try_from(func_id as u8)
        .unwrap_or(pyre_interpreter::bytecode::IntrinsicFunction2::Invalid);
    let frame = unsafe { &mut *frame_ptr };
    match frame.call_intrinsic_2_value(func, arg1, arg2) {
        Ok(val) => val,
        Err(err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

/// CHECK_EG_MATCH residual (PEP 654). Delegates to
/// `PyFrame::check_eg_match_values` and returns a 2-tuple `(new_tos1, matching)`
/// that the codewriter unpacks onto the stack with `unpack_item_fn`.
pub extern "C" fn bh_check_eg_match_fn(
    last_instr: i64,
    exc: PyObjectRef,
    match_type: PyObjectRef,
    frame_ptr: *mut PyFrame,
) -> PyObjectRef {
    assert!(
        !frame_ptr.is_null(),
        "bh_check_eg_match_fn requires a non-null PyFrame"
    );
    let frame = unsafe { &mut *frame_ptr };
    match frame.check_eg_match_values(exc, match_type, last_instr) {
        Ok((new_tos1, matching)) => {
            pyre_interpreter::runtime_ops::build_tuple_from_refs(&[new_tos1, matching])
        }
        Err(err) => {
            publish_residual_call_error(err);
            PY_NULL
        }
    }
}

#[cfg(test)]
mod tests_bh_normalize_raise {
    use super::*;
    use pyre_interpreter::{PyErrorKind, compile_exec};

    #[test]
    fn bh_normalize_raise_varargs_rejects_builtin_callables_that_are_not_exception_classes() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::test_hooks::install_hash_hook();
        let callable = pyre_interpreter::make_builtin_function(
            "len",
            pyre_interpreter::builtins::__majit_wrap_builtin_len,
        );
        let code = compile_exec("").expect("empty module should compile");
        let frame = pyre_interpreter::PyFrame::new(code).expect("frame allocation");

        let frame_ptr = &*frame as *const pyre_interpreter::PyFrame;
        let result =
            bh_normalize_raise_varargs_with_frame(frame_ptr, callable, pyre_object::PY_NULL);
        let err = unsafe { pyre_interpreter::PyError::from_exc_object(result) };
        assert_eq!(err.kind, PyErrorKind::TypeError);
        assert_eq!(
            err.message_text(),
            "exceptions must derive from BaseException"
        );
    }
}
