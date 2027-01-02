//! Exercise `blackhole.py _done_with_this_frame` without a merge-point exit.
//! A Python loop-exit fixture can return ContinueRunningNormally before its
//! RETURN_VALUE, so construct the actual one-frame resume stream here.

use std::sync::Arc;

use majit_ir::{Const, GcRef, Type};
use majit_metainterp::jitcode::JitCodeBuilder;
use majit_metainterp::resume::{NumberingState, TAGBOX, TAGCONST, tag};
use pyre_interpreter::pyframe::PyFrame;
use pyre_interpreter::{Mode, alloc_execution_context, compile_source_with_filename};
use pyre_jit::call_jit::{BlackholeResult, blackhole_resume_via_rd_numb};

#[test]
fn terminal_ref_return_leaves_its_execution_scope() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            // As a launcher does: the module GC types join the collector
            // `init_jit_hooks` builds.
            pyre_module::register();
            pyre_jit::eval::init_jit_hooks();
            let vinfo = pyre_jit::eval::driver_pair().1.clone();
            let ec = alloc_execution_context();
            let ec_ptr = ec.as_mut_ptr();
            pyre_interpreter::call::set_last_exec_ctx(ec_ptr);

            let live = pyre_jit_trace::state::intern_liveness(&[], &[0], &[]).unwrap();
            let op_live = pyre_jit_trace::state::op_live();
            let op_return = pyre_jit_trace::jitcode_runtime::insns_opname_to_byte()["ref_return/r"];
            let mut code = JitCodeBuilder::default().finish();
            code.body_mut().code = vec![op_live, live as u8, (live >> 8) as u8, op_return, 0];
            code.body_mut().c_num_regs_r = 1;
            code.body_mut().startpoints = Some([0_usize, 3].into_iter().collect());
            code.set_jitdriver_sd(0);
            let mut payload = pyre_jit_trace::PyJitCode::from_core_degenerate(
                Arc::new(code),
                std::ptr::null(),
                false,
            );
            // This stream stands in for a portal Python frame's
            // `_done_with_this_frame` (`blackhole.py`). Stamp the portal
            // frame red so `leave_resumed_blackhole_frame` still sees the
            // virtualizable; a helper jitcode (`portal_red_regs_at` →
            // `u16::MAX`) must not own that pointer.
            payload.metadata.portal_frame_reg = 0;
            let index = pyre_jit_trace::state::install_codeless_jitcode(Arc::new(payload));

            // Run twice through the same builder, including its release/reuse
            // path, with a distinct live application frame each time.
            for _ in 0..2 {
                let code =
                    compile_source_with_filename("pass\n", Mode::Exec, "terminal.py").unwrap();
                let mut frame = PyFrame::new_with_context(code, ec.clone()).unwrap();
                let frame_ptr = frame.as_mut_ptr();
                assert!(!frame.frame_finished_execution());
                unsafe { (*ec_ptr).enter(frame_ptr) };

                // `opencoder.Trace._list_of_boxes_virtualizable`: identity
                // first, then the static and array payload read from the frame.
                let (values, lengths) = unsafe { vinfo.load_list_of_boxes(frame_ptr.cast()) };
                let mut kinds: Vec<Type> =
                    vinfo.static_fields.iter().map(|f| f.field_type).collect();
                for (field, length) in vinfo.array_fields.iter().zip(lengths) {
                    kinds.extend(std::iter::repeat_n(field.item_type, length));
                }
                assert_eq!(values.len(), kinds.len());
                let constants: Vec<Const> = values
                    .into_iter()
                    .zip(kinds)
                    .map(|(value, kind)| match kind {
                        Type::Int => Const::Int(value),
                        Type::Ref => Const::from_gcref(GcRef(value as usize)),
                        Type::Float => Const::Float(f64::from_bits(value as u64)),
                        Type::Void => unreachable!(),
                    })
                    .collect();
                let mut writer = NumberingState::new(constants.len() + 9);
                writer.append_int(0); // patched section size
                writer.append_int(1); // one failarg: the live frame
                writer.append_int((constants.len() + 1) as i64);
                writer.append_int(tag(0, TAGBOX).unwrap() as i64);
                for slot in 0..constants.len() {
                    writer.append_int(tag(slot as i32, TAGCONST).unwrap() as i64);
                }
                writer.append_int(0); // no virtualrefs
                writer.append_int(index as i64);
                writer.append_int(0); // -live- position (`ResumeDataLoopMemo.number`)
                writer.append_int(tag(0, TAGBOX).unwrap() as i64); // ref register 0
                writer.patch_current_size(0);

                let result = blackhole_resume_via_rd_numb(
                    &writer.create_numbering(),
                    &constants,
                    majit_backend::FailArgSource::from(&[frame_ptr as i64][..]),
                    None,
                    None,
                    0,
                    false,
                    None,
                    None,
                    None,
                    true,
                );
                let BlackholeResult::DoneWithThisFrameRef(returned) = result else {
                    panic!("one ref_return must complete, not resume at a merge point");
                };
                assert_eq!(returned, frame_ptr.cast());
                // The stream has no RETURN_VALUE flags store, and `_done_with_this_frame` stores nothing.
                assert!(!frame.frame_finished_execution());
                assert!(unsafe { (*ec_ptr).topframeref().is_null() });
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

fn build_vable_constants(
    vinfo: &majit_metainterp::virtualizable::VirtualizableInfo,
    frame_ptr: *mut PyFrame,
) -> Vec<Const> {
    let (values, lengths) = unsafe { vinfo.load_list_of_boxes(frame_ptr.cast()) };
    let mut kinds: Vec<Type> = vinfo.static_fields.iter().map(|f| f.field_type).collect();
    for (field, length) in vinfo.array_fields.iter().zip(lengths) {
        kinds.extend(std::iter::repeat_n(field.item_type, length));
    }
    assert_eq!(values.len(), kinds.len());
    values
        .into_iter()
        .zip(kinds)
        .map(|(value, kind)| match kind {
            Type::Int => Const::Int(value),
            Type::Ref => Const::from_gcref(GcRef(value as usize)),
            Type::Float => Const::Float(f64::from_bits(value as u64)),
            Type::Void => unreachable!(),
        })
        .collect()
}

fn install_two_frame_chain() -> (i32, i32) {
    let live = pyre_jit_trace::state::intern_liveness(&[], &[0], &[]).unwrap();
    let op_live = pyre_jit_trace::state::op_live();
    let op_return = pyre_jit_trace::jitcode_runtime::insns_opname_to_byte()["ref_return/r"];

    // Caller (bottommost portal): resume at pos 4 (`op_live`), preceded by
    // destination register byte `0` for `setup_return_value_r`.
    let mut caller_code = JitCodeBuilder::default().finish();
    caller_code.body_mut().code = vec![
        op_live,
        live as u8,
        (live >> 8) as u8,
        0,
        op_live,
        live as u8,
        (live >> 8) as u8,
        op_return,
        0,
    ];
    caller_code.body_mut().c_num_regs_r = 1;
    caller_code.body_mut().startpoints = Some([0_usize, 4, 7].into_iter().collect());
    caller_code.set_jitdriver_sd(0);
    let mut caller_payload = pyre_jit_trace::PyJitCode::from_core_degenerate(
        Arc::new(caller_code),
        std::ptr::null(),
        false,
    );
    caller_payload.metadata.portal_frame_reg = 0;
    let caller_index = pyre_jit_trace::state::install_codeless_jitcode(Arc::new(caller_payload));

    // Inner (non-portal callee): resume at pos 0 (`op_live`), returns r0.
    let mut inner_code = JitCodeBuilder::default().finish();
    inner_code.body_mut().code = vec![op_live, live as u8, (live >> 8) as u8, op_return, 0];
    inner_code.body_mut().c_num_regs_r = 1;
    inner_code.body_mut().startpoints = Some([0_usize, 3].into_iter().collect());
    let mut inner_payload = pyre_jit_trace::PyJitCode::from_core_degenerate(
        Arc::new(inner_code),
        std::ptr::null(),
        false,
    );
    inner_payload.metadata.portal_frame_reg = 0;
    let inner_index = pyre_jit_trace::state::install_codeless_jitcode(Arc::new(inner_payload));

    (caller_index, inner_index)
}

fn encode_two_frame_rd_numb(
    constants_len: usize,
    caller_index: i32,
    inner_index: i32,
) -> majit_ir::NumberingRef {
    let mut writer = NumberingState::new(constants_len + 12);
    writer.append_int(0); // patched section size
    writer.append_int(2); // two failargs: caller frame (0), inner frame (1)
    writer.append_int((constants_len + 1) as i64);
    writer.append_int(tag(0, TAGBOX).unwrap() as i64);
    for slot in 0..constants_len {
        writer.append_int(tag(slot as i32, TAGCONST).unwrap() as i64);
    }
    writer.append_int(0); // no virtualrefs
    // Outermost (caller) section first (`rebuild_bh_frames`).
    writer.append_int(caller_index as i64);
    writer.append_int(4); // caller resume -live- position
    writer.append_int(tag(0, TAGBOX).unwrap() as i64); // caller r0
    // Inner section next.
    writer.append_int(inner_index as i64);
    writer.append_int(0); // inner resume -live- position
    writer.append_int(tag(1, TAGBOX).unwrap() as i64); // inner r0
    writer.patch_current_size(0);
    writer.create_numbering()
}

#[test]
fn multi_frame_ref_return_leaves_both_execution_scopes() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            pyre_module::register();
            pyre_jit::eval::init_jit_hooks();
            let vinfo = pyre_jit::eval::driver_pair().1.clone();
            let ec = alloc_execution_context();
            let ec_ptr = ec.as_mut_ptr();
            pyre_interpreter::call::set_last_exec_ctx(ec_ptr);

            let (caller_index, inner_index) = install_two_frame_chain();
            let caller_code =
                compile_source_with_filename("pass\n", Mode::Exec, "caller.py").unwrap();
            let inner_code =
                compile_source_with_filename("pass\n", Mode::Exec, "inner.py").unwrap();
            let mut caller = PyFrame::new_with_context(caller_code, ec.clone()).unwrap();
            let mut inner = PyFrame::new_with_context(inner_code, ec.clone()).unwrap();
            let caller_ptr = caller.as_mut_ptr();
            let inner_ptr = inner.as_mut_ptr();
            unsafe {
                (*ec_ptr).enter(caller_ptr);
                (*ec_ptr).enter(inner_ptr);
            }

            let constants = build_vable_constants(&vinfo, caller_ptr);
            let rd_numb = encode_two_frame_rd_numb(constants.len(), caller_index, inner_index);
            let deadframe = [caller_ptr as i64, inner_ptr as i64];

            let result = blackhole_resume_via_rd_numb(
                &rd_numb,
                &constants,
                majit_backend::FailArgSource::from(&deadframe[..]),
                None,
                None,
                0,
                false,
                None,
                None,
                None,
                true,
            );
            let BlackholeResult::DoneWithThisFrameRef(returned) = result else {
                panic!("two-frame ref_return must complete with DoneWithThisFrameRef");
            };
            assert_eq!(returned, inner_ptr.cast());
            assert!(!caller.frame_finished_execution());
            assert!(!inner.frame_finished_execution());
            assert!(unsafe { (*ec_ptr).topframeref().is_null() });
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn multi_frame_guard_exc_marks_and_leaves_both_frames() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            pyre_module::register();
            pyre_jit::eval::init_jit_hooks();
            let vinfo = pyre_jit::eval::driver_pair().1.clone();
            let ec = alloc_execution_context();
            let ec_ptr = ec.as_mut_ptr();
            pyre_interpreter::call::set_last_exec_ctx(ec_ptr);

            let (caller_index, inner_index) = install_two_frame_chain();
            let caller_code =
                compile_source_with_filename("pass\n", Mode::Exec, "caller_exc.py").unwrap();
            let inner_code =
                compile_source_with_filename("pass\n", Mode::Exec, "inner_exc.py").unwrap();
            let mut caller = PyFrame::new_with_context(caller_code, ec.clone()).unwrap();
            let mut inner = PyFrame::new_with_context(inner_code, ec.clone()).unwrap();
            let caller_ptr = caller.as_mut_ptr();
            let inner_ptr = inner.as_mut_ptr();
            unsafe {
                (*ec_ptr).enter(caller_ptr);
                (*ec_ptr).enter(inner_ptr);
            }

            let exc = pyre_object::interp_exceptions::w_exception_new(
                pyre_object::interp_exceptions::ExcKind::ValueError,
                "boom",
            );
            let constants = build_vable_constants(&vinfo, caller_ptr);
            let rd_numb = encode_two_frame_rd_numb(constants.len(), caller_index, inner_index);
            let deadframe = [caller_ptr as i64, inner_ptr as i64];

            let result = blackhole_resume_via_rd_numb(
                &rd_numb,
                &constants,
                majit_backend::FailArgSource::from(&deadframe[..]),
                None,
                None,
                exc as i64,
                false,
                None,
                None,
                None,
                true,
            );
            let BlackholeResult::ExitFrameWithExceptionRef(err) = result else {
                panic!("two-frame guard_exc must exit with ExitFrameWithExceptionRef");
            };
            assert_eq!(err.kind, pyre_interpreter::PyErrorKind::ValueError);
            assert!(
                err.message_text().contains("boom"),
                "unexpected error message: {}",
                err.message_text()
            );
            assert!(caller.frame_finished_execution());
            assert!(inner.frame_finished_execution());
            assert!(unsafe { (*ec_ptr).topframeref().is_null() });
        })
        .unwrap()
        .join()
        .unwrap();
}
