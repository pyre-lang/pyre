use majit_backend::Backend;

use crate::jitexc::{ContinueRunningNormallyArgs, PortalResume};

/// Return-value spelling of `warmspot.py handle_jitexception`'s `raise`.
///
/// The blackhole path carries the original `JitException`. The bottom-frame
/// image stays in `MetaInterp::blackhole_terminal_scratch` when `terminal`
/// is set (`BlackholeTerminalImage::store_into`). `ResumeAt` is a compiled
/// JUMP / tracing start / tick. `Legacy` is every assembler FINISH / Exit
/// that never built an image (`consume_compiled_entry_result`) and every
/// public-API `PortalResume` that `finish_portal_control` already consumed.
pub enum PortalControl {
    JitException {
        exception: crate::jitexc::JitException,
        terminal: bool,
    },
    ResumeAt(usize),
    Legacy(PortalResume),
}

impl PortalControl {
    pub fn resume_pc(&self) -> Option<usize> {
        match self {
            Self::JitException {
                exception: crate::jitexc::JitException::ContinueRunningNormally(args),
                ..
            } => {
                let pc = args.portal_pc();
                (pc != usize::MAX).then_some(pc)
            }
            Self::ResumeAt(pc) => (*pc != usize::MAX).then_some(*pc),
            Self::Legacy(resume) => resume.resume_pc(),
            Self::JitException { .. } => None,
        }
    }
}

/// `compile.py` `ResumeGuardDescr` field reads (`rd_numb`, `rd_consts`,
/// `rd_virtuals`, `rd_pendingfields`, `types`, `rd_locs`) without going
/// through `FailDescr`.
#[inline]
fn resume_guard_descr_fields(
    d: &crate::compile::ResumeGuardDescr,
) -> (
    Option<&majit_ir::NumberingRef>,
    &[majit_ir::Const],
    Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    &[majit_ir::Type],
    &[majit_ir::GuardPendingFieldEntry],
    &[u16],
) {
    (
        d.payload.rd_numb_ref(),
        d.payload.rd_consts().unwrap_or(&[]),
        d.payload.rd_virtuals(),
        unsafe { (*d.types.get()).as_slice() },
        d.payload.rd_pendingfields().unwrap_or(&[]),
        unsafe { (*d.rd_locs.get()).as_slice() },
    )
}

/// `ResumeGuardCopiedDescr.get_resumestorage` chases `prev` through
/// `FailDescr`; `resume_guard_from_fail` does not unwrap it.
#[cold]
#[inline(never)]
fn fail_descr_resume_fields(
    fd: &dyn majit_ir::FailDescr,
) -> (
    Option<&majit_ir::NumberingRef>,
    &[majit_ir::Const],
    Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    &[majit_ir::Type],
    &[majit_ir::GuardPendingFieldEntry],
    &[u16],
) {
    (
        fd.rd_numb_ref(),
        fd.rd_consts().unwrap_or(&[]),
        fd.rd_virtuals(),
        fd.fail_arg_types(),
        fd.rd_pendingfields().unwrap_or(&[]),
        fd.rd_locs(),
    )
}

/// Terminal state from a single-frame tracing-abort blackhole run.
///
/// The register banks stay on the interpreter, which goes back to the pool
/// with them (`blackhole.py` `release_interp`).
pub struct SingleFrameBlackholeResult {
    pub outcome: crate::jitexc::JitException,
    pub position: usize,
    pub last_opcode_position: usize,
    /// The drive's virtualizable, forwarded across every collection the run
    /// performed. The register banks above cannot answer this: a `-live-`
    /// marker clears each Ref the live set omits, so the frame red reads 0
    /// whenever the run stopped past that register's last use.
    pub virtualizable_ptr: i64,
    /// [`crate::blackhole::BlackholeInterpreter::abort_permanent_bail`] of the
    /// frame the run stopped in, carried for the same reason
    /// [`crate::blackhole::BlackholeTerminalImage`] carries it: `outcome`
    /// alone cannot tell a bail that stamped a resume coordinate from one that
    /// stopped mid-instruction.
    pub abort_permanent_bail: bool,
}

/// The blackhole's view of `metainterp_sd.jitdrivers_sd`, cast once and shared.
///
/// `bhimpl_jit_merge_point` indexes the prebuilt `jitdrivers_sd` directly, so
/// nothing about this table is per-resume; the rows only need re-casting
/// because the blackhole names the result kind, the portal runner and the
/// portal calldescr in its own types.  The cast is memoised on the static data
/// that owns the rows and invalidated by `finish_setup_descrs_for_jitdrivers`,
/// so a resume pays one `Arc` clone rather than one `BhCallDescr` per driver.
fn bh_jitdrivers_sd(
    metainterp_sd: &crate::pyjitpl::MetaInterpStaticData,
) -> std::sync::Arc<[crate::blackhole::BhJitDriverSd]> {
    metainterp_sd.bh_jitdrivers_sd()
}

impl crate::pyjitpl::MetaInterpStaticData {
    /// `metainterp_sd.jitdrivers_sd` in the blackhole's row type, indexed by
    /// `jdindex` like the static data it is cast from.
    /// GilCell borrow ends before return; the caller must not run Python, release the GIL, or re-enter the JIT while using the copy.
    pub fn bh_jitdrivers_sd(&self) -> std::sync::Arc<[crate::blackhole::BhJitDriverSd]> {
        let existing = {
            let cell = unsafe { &*self.bh_jitdrivers_sd.get() };
            cell.clone()
        };
        if let Some(table) = existing {
            debug_assert!(
                self.with_jitdrivers_sd(|jds| {
                    table.len() == jds.len()
                        && table.iter().zip(jds.iter()).all(|(bh, jd)| {
                            bh.portal_runner_ptr.map_or(0, |f| f as usize as i64)
                                == jd.portal_runner_adr
                                && bh.result_type as u8 == bh_return_type(jd.result_type) as u8
                        })
                }),
                "bh_jitdrivers_sd outlived a `jitdrivers_sd` write that did not run \
                 `finish_setup_descrs_for_jitdrivers`"
            );
            return table;
        }
        let built = build_bh_jitdrivers_sd(self);
        unsafe {
            *self.bh_jitdrivers_sd.get() = Some(std::sync::Arc::clone(&built));
        }
        built
    }
}

/// `warmspot.py:449` `jd.result_type` projected to the blackhole dispatch char.
fn bh_return_type(result_type: majit_ir::Type) -> crate::blackhole::BhReturnType {
    match result_type {
        majit_ir::Type::Int => crate::blackhole::BhReturnType::Int,
        majit_ir::Type::Ref => crate::blackhole::BhReturnType::Ref,
        majit_ir::Type::Float => crate::blackhole::BhReturnType::Float,
        majit_ir::Type::Void => crate::blackhole::BhReturnType::Void,
    }
}

fn build_bh_jitdrivers_sd(
    metainterp_sd: &crate::pyjitpl::MetaInterpStaticData,
) -> std::sync::Arc<[crate::blackhole::BhJitDriverSd]> {
    // GilCell borrow ends before return; this map must not run Python, release the GIL, or re-enter the JIT.
    metainterp_sd.with_jitdrivers_sd(|jds| {
        jds.iter()
            .map(|jd| {
                let result_type = bh_return_type(jd.result_type);
                let portal_runner_ptr = (jd.portal_runner_adr != 0).then(|| unsafe {
                    std::mem::transmute::<usize, extern "C" fn(i64, i64, i64, i64, i64) -> i64>(
                        jd.portal_runner_adr as usize,
                    )
                });
                let mainjitcode_calldescr = jd
                    .portal_calldescr
                    .as_ref()
                    .and_then(|descr| descr.as_call_descr())
                    .map(majit_jitcode::jitcode::BhCallDescr::from_call_descr)
                    .unwrap_or_default();
                crate::blackhole::BhJitDriverSd {
                    result_type,
                    portal_runner_ptr,
                    mainjitcode_calldescr,
                    handle_jitexc_from_bh: jd.handle_jitexc_from_bh,
                    virtualizable_info: jd
                        .virtualizable_info
                        .as_ref()
                        .map_or(std::ptr::null(), std::sync::Arc::as_ptr),
                }
            })
            .collect()
    })
}

/// Pick the `bh.virtualizable_info` pointer to seed at a guard-failure deopt, or
/// null to leave it unset. A non-null vinfo lets the blackhole run a mid-body
/// vable op (`getfield_vable_*`, or the `int_*_jump_if_ovf` overflow guard on
/// a `[int; virt]` state field). `blackhole.py` `clear_vable_token` is a no-op
/// while the token word is zero, and forces the frame when a compiled loop
/// left one, which is what a deopt of that loop has to do before it reads
/// the fields.
fn seed_deopt_vinfo_ptr(
    vinfo: Option<&std::sync::Arc<crate::virtualizable::VirtualizableInfo>>,
) -> *const crate::virtualizable::VirtualizableInfo {
    match vinfo {
        Some(info) => std::sync::Arc::as_ptr(info),
        None => std::ptr::null(),
    }
}

/// Resume-stream virtualizable identity (`resume.py consume_vable_info`
/// `virtualizable = self.next_ref()`), before `VrefVableBoxes` exists.
///
/// Consume layout is `[vable, statics, array...]`, so the first stream
/// entry is the object. `seed_bridge_virtualizable_boxes` (jit_interp
/// consume) compares `TraceCtx::virtualizable_heap_ptr` to this word.
fn resume_stream_vable_ptr(
    resume_data: &crate::ResumeDataResult,
    fail_values: &[i64],
) -> Option<*const u8> {
    use majit_ir::resumedata::RebuiltValue;
    use majit_ir::{Const, Type};
    let identity = resume_data.virtualizable_boxes.first()?;
    let rd_consts = resume_data
        .storage
        .as_ref()
        .and_then(|s| s.rd_consts())
        .unwrap_or(&[]);
    let addr = match identity {
        RebuiltValue::Box(n, Type::Ref) => fail_values.get(*n).map(|&bits| bits as usize)?,
        RebuiltValue::Const(_) | RebuiltValue::ConstRef(_) => {
            match identity.const_at_use(rd_consts) {
                Const::Ref(r) => r.as_usize(),
                _ => return None,
            }
        }
        _ => return None,
    };
    (addr != 0).then_some(addr as *const u8)
}

/// Pinned consume identity (`VrefVableBoxes::live_vable(0)`).
///
/// `virtualizable.py load_list_of_boxes` appends the vable last for the
/// seeded shadow (`virtualizable_boxes[-1]`); the consume stream still
/// stores it at index 0. Re-reads the `OwnerRootGuard`; a copied `Value`
/// is not a root.
fn consume_vable_identity_addr(boxes: &crate::VrefVableBoxes) -> Option<usize> {
    let fallback = boxes
        .virtualizable_boxes
        .first()
        .map(|&(_, v)| v)
        .unwrap_or(majit_ir::Value::Void);
    match boxes.live_vable(0, fallback) {
        majit_ir::Value::Ref(g) => {
            let addr = g.as_usize();
            (addr != 0).then_some(addr)
        }
        _ => None,
    }
}

/// Consume-decoded box address: a `Value::Ref` pointer, an `Int` word,
/// otherwise 0. `pyjitpl.py rebuild_state_after_failure` reads
/// `getref_base()` off each virtualref box.
fn value_to_usize(value: &majit_ir::Value) -> usize {
    match value {
        majit_ir::Value::Ref(r) => r.as_usize(),
        majit_ir::Value::Int(n) => *n as usize,
        _ => 0,
    }
}

/// `MAJIT_BH_ENTRY_EXC`: report a `BH_LAST_EXC_VALUE` that survived into a
/// blackhole drive the caller did not describe as raising.
///
/// The clear-before / check-after protocol brackets every call-shaped opcode
/// inside a drive, so within one drive the channel cannot go stale.  What no
/// bracket covers is the window between phases: the value a residual raise left
/// behind is still in TLS when the next drive starts, and a drive entered with
/// `raising_exception == false` seeds `exception_last_value` from its own
/// `last_exc_value` argument instead.  The two can disagree.
///
/// Clearing the channel unconditionally on entry is NOT the fix — `call_jit.rs`
/// deliberately keeps a pending value across its decline path so the blackhole
/// can deliver it — so this reports the disagreement rather than repairing it,
/// and stays off unless armed.  What it is for: deciding whether the window is
/// ever actually observed, which no reading of the code settles.
fn bh_entry_stale_exc_report(last_exc_value: i64, raising_exception: bool, arm: &str) {
    static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ARMED.get_or_init(|| std::env::var_os("MAJIT_BH_ENTRY_EXC").is_some()) {
        return;
    }
    let live = crate::blackhole::BH_LAST_EXC_VALUE.with(|cell| cell.get());
    if live != 0 && live != last_exc_value {
        eprintln!(
            "[bh-entry-exc] {arm}: BH_LAST_EXC_VALUE={live:#x} survives into a \
             drive carrying last_exc_value={last_exc_value:#x} \
             (raising_exception={raising_exception})"
        );
    }
}

/// Run one tracing MIFrame forward in the already-ported blackhole.
///
/// This is the single-frame counterpart of the structured back-edge template
/// at the call site below.  `copy_data_from_miframe` deliberately copies only
/// the typed register values and pc, so all interpreter-global / frame-global
/// state is supplied explicitly here.
#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython metainterpreter routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and frame ownership"
)]
pub fn drive_single_frame_blackhole(
    miframe: &mut crate::pyjitpl::MIFrame,
    cpu: &dyn majit_backend::Backend,
    state_field_layout: crate::blackhole::StateFieldLayout,
    virtualizable_info: *const crate::virtualizable::VirtualizableInfo,
    mut virtualizable_ptr: i64,
    virtualizable_stack_base: usize,
    metainterp_sd: &crate::pyjitpl::MetaInterpStaticData,
    mut last_exc_value: i64,
    raising_exception: bool,
    mut abort_banks: Option<&mut crate::blackhole::BlackholeAbortBanks>,
) -> SingleFrameBlackholeResult {
    bh_entry_stale_exc_report(last_exc_value, raising_exception, "single-frame");
    // The MIFrame is handed here from a force-time TLS latch.  Publish its Ref
    // values before leasing/building the interpreter because first use of the
    // pooled builder may allocate.  Option<i64> is not a contiguous root area,
    // so keep an index-parallel packed root vector and copy forwarding updates
    // back into the abort banks (FBW) or ConstPtr table (MetaInterp freeze).
    let mut ref_roots: Vec<(usize, i64)> = if let Some(banks) = abort_banks.as_ref() {
        banks
            .registers_r
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| slot.map(|value| (index, value)))
            .collect()
    } else {
        (0..miframe.ref_regs.len())
            .filter_map(|index| {
                miframe
                    .ref_value_for_blackhole(index)
                    .map(|value| (index, value))
            })
            .collect()
    };
    let root_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
    let mut packed_ref_roots: Vec<i64> = ref_roots.iter().map(|(_, value)| *value).collect();
    // `MetaInterp.last_exc_value` is not necessarily present in an MIFrame
    // Ref register (e.g. between `last_exception` and `last_exc_value/>r`).
    // Root it beside the bank for the full drive, matching the multi-frame
    // driver's explicit exception root.
    let exception_root = (last_exc_value != 0).then(|| {
        let index = packed_ref_roots.len();
        packed_ref_roots.push(last_exc_value);
        index
    });
    // The virtualizable is reachable from the Ref bank only while a `-live-`
    // marker still names its register. The marker hook clears every Ref the
    // live set omits, so a run that stops past the frame red's last use leaves
    // that slot at 0 and the bank can no longer answer where the frame moved.
    // Root the address beside the bank, the same way the exception value above
    // is rooted, so the identity survives independently of the liveness set.
    let virtualizable_root = (virtualizable_ptr != 0).then(|| {
        let index = packed_ref_roots.len();
        packed_ref_roots.push(virtualizable_ptr);
        index
    });
    unsafe {
        majit_gc::shadow_stack::push_resume_ref_roots(packed_ref_roots.as_mut_slice());
    }

    let mut bh = {
        let mut builder = metainterp_sd.blackholeinterpbuilder.borrow_mut();
        builder.debug_assert_cpu(cpu);
        for ((index, value), forwarded) in ref_roots.iter_mut().zip(&packed_ref_roots) {
            *value = *forwarded;
            if let Some(banks) = abort_banks.as_mut() {
                banks.registers_r[*index] = Some(*forwarded);
            } else {
                miframe.set_forwarded_ref_value(*index, *forwarded);
            }
        }
        if let Some(index) = exception_root {
            last_exc_value = packed_ref_roots[index];
        }
        if let Some(index) = virtualizable_root {
            virtualizable_ptr = packed_ref_roots[index];
        }

        builder.setup_jitdrivers_sd(bh_jitdrivers_sd(metainterp_sd));
        builder.acquire_interp()
    };
    if let Some(banks) = abort_banks.as_ref() {
        bh.copy_data_from_abort_banks(miframe, banks);
    } else {
        bh.copy_data_from_miframe(miframe);
    }
    bh.state_field_layout = state_field_layout;
    bh.virtualizable_info = virtualizable_info;
    bh.virtualizable_ptr = virtualizable_ptr;
    bh.virtualizable_stack_base = virtualizable_stack_base;

    // `acquire_interp` registered the live Vec
    // (`register_bh_interp_with_live`). Do not also capture
    // `registers_r.as_mut_slice()`: `setposition` may grow the bank and
    // the captured data pointer would dangle.
    debug_assert!(bh.rooted);
    let current_exc = if raising_exception {
        last_exc_value
    } else {
        bh.exception_last_value = last_exc_value;
        0
    };
    let outcome = match bh.resume_mainloop(current_exc) {
        Err(jit_exc) => jit_exc,
        Ok(propagated) => {
            debug_assert!(
                bh.nextblackholeinterp.is_some(),
                "single-frame bottom blackhole returned to a missing caller"
            );
            crate::jitexc::JitException::ExitFrameWithExceptionRef(majit_ir::GcRef(
                propagated as usize,
            ))
        }
    };
    // Read the forwarded frame address out of the root area before dropping it.
    if let Some(index) = virtualizable_root {
        virtualizable_ptr = packed_ref_roots[index];
    }
    majit_gc::shadow_stack::pop_resume_ref_roots_to(root_depth);

    let result = SingleFrameBlackholeResult {
        outcome,
        position: bh.position,
        last_opcode_position: bh.last_opcode_position,
        virtualizable_ptr,
        abort_permanent_bail: bh.abort_permanent_bail,
    };
    metainterp_sd
        .blackholeinterpbuilder
        .borrow_mut()
        .release_interp(bh);
    result
}

/// Terminal state from a multi-frame tracing-abort blackhole run.
///
/// `terminal` is the bottommost (portal-level) frame's register image, present
/// whenever its exception propagated out of `_run_forever`.  A
/// ContinueRunningNormally handoff needs it to materialize that frame's live
/// operand-stack slots, exactly as the single-frame path uses
/// [`SingleFrameBlackholeResult`].
pub struct MultiFrameBlackholeResult {
    pub outcome: crate::jitexc::JitException,
    pub terminal: Option<crate::blackhole::BlackholeTerminalImage>,
}

/// `pyjitpl.py run_blackhole_interp_to_cancel_tracing` input, captured at
/// the abort and cashed in one step later.
///
/// RPython runs the conversion inline in the abort handler because
/// `metainterp.framestack` and the interpreter state are both reachable there.
/// Pyre's abort handler (`merge_point`'s `TraceAction::Abort` arm) sees the
/// framestack and the live sym but not native `state`, and the blackhole needs
/// `JitState::state_field_layout` to know which registers the `state_field`
/// handlers read.  So the arm records both halves here and the
/// `jit_merge_point!` hook — the first point that holds `state` — runs
/// [`JitDriver::run_pending_abort_blackhole`].
pub struct PendingAbortBlackhole {
    /// The aborting walk's frames, outermost first, each already carrying its
    /// own resume `pc` (`blackhole.py _copy_data_from_miframe`).
    pub framestack: crate::pyjitpl::MIFrameStack,
    /// `JitState::collect_scalar_state_field_values` — int scalars followed by
    /// float scalars, read off the sym while it was still live.
    pub scalar_values: Vec<i64>,
    /// `JitState::collect_ref_scalar_state_field_values`.
    pub ref_scalar_values: Vec<i64>,
    /// The walk's `[.. ; virt]` array elements
    /// (`TraceCtx::collect_virtualizable_element_values`).  The walk mutates
    /// the array on the trace-ctx shadow, never on the live struct, so these
    /// have to be pushed into native `state` before the chain runs — the
    /// blackhole's `getarrayitem_vable_*` read the real object.  `None` when
    /// the state has no virtualizable array.
    pub virt_array_values: Option<Vec<majit_ir::Value>>,
    /// The trace's virtualizable identity (`initialize_virtualizable` writes
    /// it onto the ctx; `set_vable_ptr` only seeds `pending_vable_ptr`).
    /// `0` when the state has none.
    pub virtualizable_ptr: i64,
    /// `metainterp.last_exc_value` as `blackhole.py:1811-1814` reads it —
    /// snapshotted at the abort because the accounting that follows clears the
    /// tracing state it lives on.  `0` for a null exception.
    pub last_exc_value: i64,
    /// `SwitchToBlackhole.raising_exception` (`history.py`): true when the
    /// abort was raised at a point where `last_exc_value` is still *supposed to
    /// be raised*, so the conversion hands it to the chain instead of merely
    /// copying it into the first frame's `exception_last_value`.
    pub raising_exception: bool,
    /// Register words of a walker-published framestack; `None` when the frames
    /// carry Const boxes.
    pub abort_banks: Option<Vec<crate::blackhole::BlackholeAbortBanks>>,
}

/// Run a tracing MIFrame chain through the structured multi-frame blackhole
/// conversion.  Every frame shares the portal-level virtualizable layout, but
/// retains its own jitcode, register banks, and blackhole interpreter.
#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython metainterpreter routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and frame ownership"
)]
pub fn drive_multi_frame_blackhole<P: crate::blackhole::BlackholeInterpPool>(
    builder: &mut P,
    framestack: &mut crate::pyjitpl::MIFrameStack,
    state_field_layout: crate::blackhole::StateFieldLayout,
    virtualizable_info: *const crate::virtualizable::VirtualizableInfo,
    virtualizable_ptr: i64,
    virtualizable_stack_base: usize,
    metainterp_sd: &crate::pyjitpl::MetaInterpStaticData,
    mut last_exc_value: i64,
    raising_exception: bool,
    per_frame: Option<&[(i64, usize)]>,
    on_enter_level: Option<&dyn Fn(i64)>,
    on_leave_level: Option<&dyn Fn(i64, crate::blackhole::LevelExit) -> Option<i64>>,
    jitdrivers_sd: Option<std::sync::Arc<[crate::blackhole::BhJitDriverSd]>>,
    mut abort_banks: Option<&mut [crate::blackhole::BlackholeAbortBanks]>,
) -> MultiFrameBlackholeResult {
    bh_entry_stale_exc_report(last_exc_value, raising_exception, "multi-frame");
    let mut ref_locations = Vec::new();
    let mut packed_ref_roots = Vec::new();
    if let Some(banks) = abort_banks.as_ref() {
        debug_assert_eq!(banks.len(), framestack.frames.len());
        for (frame_index, frame_banks) in banks.iter().enumerate() {
            for (color, slot) in frame_banks.registers_r.iter().enumerate() {
                if let Some(value) = *slot {
                    ref_locations.push((frame_index, color));
                    packed_ref_roots.push(value);
                }
            }
        }
    } else {
        for (frame_index, frame) in framestack.frames.iter().enumerate() {
            for color in 0..frame.ref_regs.len() {
                if let Some(value) = frame.ref_value_for_blackhole(color) {
                    ref_locations.push((frame_index, color));
                    packed_ref_roots.push(value);
                }
            }
        }
    }
    let exception_root = (last_exc_value != 0).then(|| {
        let index = packed_ref_roots.len();
        packed_ref_roots.push(last_exc_value);
        index
    });
    let root_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
    unsafe {
        majit_gc::shadow_stack::push_resume_ref_roots(packed_ref_roots.as_mut_slice());
    }

    builder.with_builder(|builder| {
        builder.setup_cached_control_opcodes(
            metainterp_sd.op_live(),
            metainterp_sd.op_catch_exception(),
            metainterp_sd.op_rvmprof_code(),
        );
        if let Some(banks) = abort_banks.as_mut() {
            for ((frame_index, color), forwarded) in ref_locations
                .iter()
                .copied()
                .zip(packed_ref_roots.iter().copied())
            {
                banks[frame_index].registers_r[color] = Some(forwarded);
            }
        } else {
            for ((frame_index, color), forwarded) in ref_locations
                .iter()
                .copied()
                .zip(packed_ref_roots.iter().copied())
            {
                framestack.frames[frame_index].set_forwarded_ref_value(color, forwarded);
            }
        }
        if let Some(index) = exception_root {
            last_exc_value = packed_ref_roots[index];
        }

        builder
            .setup_jitdrivers_sd(jitdrivers_sd.unwrap_or_else(|| bh_jitdrivers_sd(metainterp_sd)));
    });

    let abort_banks_shared = abort_banks.as_deref();
    let mut terminal = None;
    let outcome = crate::blackhole::convert_and_run_from_pyjitpl(
        builder,
        framestack,
        last_exc_value,
        raising_exception,
        Some(crate::blackhole::PyjitplBlackholeFrameConfig {
            state_field_layout,
            virtualizable_info,
            virtualizable_ptr,
            virtualizable_stack_base,
            per_frame,
            on_enter_level,
            on_leave_level,
            abort_banks: abort_banks_shared,
        }),
        Some(&mut terminal),
    );
    majit_gc::shadow_stack::pop_resume_ref_roots_to(root_depth);
    MultiFrameBlackholeResult { outcome, terminal }
}

fn restore_banked3_from_terminal<S: crate::JitState>(
    state: &mut S,
    compiled_meta: &S::Meta,
    terminal: &crate::blackhole::BlackholeTerminalImage,
) {
    let layout = state.state_field_layout();
    let (ints, refs, floats) = abort_blackhole_restore_banks(&layout, terminal);
    state.restore_banked3(compiled_meta, ints, refs, floats);
}

fn writeback_live_state_scalars_from_blackhole<S: crate::JitState>(
    state: &mut S,
    layout: &crate::blackhole::StateFieldLayout,
    jitcode: &crate::jitcode::JitCode,
    position: usize,
    op_live: u8,
    registers_i: &[i64],
    registers_r: &[i64],
    registers_f: &[i64],
    all_liveness: &[u8],
) {
    use majit_jitcode::liveness::LivenessIterator;

    let info = jitcode.get_live_vars_info(position, op_live);
    if info + 3 > all_liveness.len() {
        return;
    }
    let length_i = all_liveness[info] as u32;
    let length_r = all_liveness[info + 1] as u32;
    let length_f = all_liveness[info + 2] as u32;
    let mut offset = info + 3;

    if length_i != 0 {
        // SAFETY: `all_liveness` bank at `offset` is a complete
        // `encode_liveness` record (`liveness.py` `LivenessIterator.__init__`).
        let mut it = unsafe { LivenessIterator::new(offset, length_i, all_liveness) };
        for reg_idx in &mut it {
            let reg_idx = reg_idx as usize;
            let scalars_end = layout.int_scalar_base + layout.num_scalars;
            if (layout.int_scalar_base..scalars_end).contains(&reg_idx)
                && let Some(value) = registers_i.get(reg_idx).copied()
            {
                state.writeback_live_scalar_state_field(reg_idx - layout.int_scalar_base, value);
            }
        }
        offset = it.offset();
    }

    if length_r != 0 {
        // SAFETY: complete `all_liveness` bank (`LivenessIterator.__init__`).
        let mut it = unsafe { LivenessIterator::new(offset, length_r, all_liveness) };
        for reg_idx in &mut it {
            let reg_idx = reg_idx as usize;
            let scalars_end = layout.ref_scalar_base + layout.num_ref_scalars;
            if (layout.ref_scalar_base..scalars_end).contains(&reg_idx)
                && let Some(value) = registers_r.get(reg_idx).copied()
            {
                state
                    .writeback_live_ref_scalar_state_field(reg_idx - layout.ref_scalar_base, value);
            }
        }
        offset = it.offset();
    }

    if length_f != 0 {
        // SAFETY: complete `all_liveness` bank (`LivenessIterator.__init__`).
        let mut it = unsafe { LivenessIterator::new(offset, length_f, all_liveness) };
        for reg_idx in &mut it {
            let reg_idx = reg_idx as usize;
            let scalars_end = layout.float_scalar_base + layout.num_float_scalars;
            if (layout.float_scalar_base..scalars_end).contains(&reg_idx)
                && let Some(value) = registers_f.get(reg_idx).copied()
            {
                state.writeback_live_float_scalar_state_field(
                    reg_idx - layout.float_scalar_base,
                    value,
                );
            }
        }
    }
}

/// RAII guard that suspends re-entrant trace continuation on the owning
/// `TraceCtx` for its lifetime, restoring the previous state on drop
/// (nesting-safe).
#[must_use = "the guard suspends trace continuation only while held; a bare \
              `TraceContinuationSuspendGuard::enter(ctx);` drops it immediately"]
pub struct TraceContinuationSuspendGuard<'a> {
    cell: &'a std::cell::Cell<bool>,
    prev: bool,
}

impl<'a> TraceContinuationSuspendGuard<'a> {
    pub fn enter(ctx: &'a crate::trace_ctx::TraceCtx) -> Self {
        Self {
            prev: ctx.trace_continuation_suspended.replace(true),
            cell: &ctx.trace_continuation_suspended,
        }
    }
}

impl Drop for TraceContinuationSuspendGuard<'_> {
    fn drop(&mut self) {
        self.cell.set(self.prev);
    }
}

/// Diagnostic env gates read once and cached — these are checked on the hot
/// back-edge / guard-failure paths that run every loop iteration, so re-reading
/// the environment per call would add a syscall to each iteration.
///
/// `MAJIT_SPDIAG`: trace the stack-pointer bookkeeping. Public for the same
/// reason [`no_bridge_enabled`] is — a frontend that owns state the diagnostic
/// is about has to report it from its own side, and a variable that only the
/// metainterp honours reads as broken when a frontend's half stays silent.
static SPDIAG_FLAG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline]
pub fn spdiag_enabled() -> bool {
    crate::env_presence_flag(&SPDIAG_FLAG, spdiag_enabled_init)
}

fn spdiag_enabled_init() -> bool {
    std::env::var_os("MAJIT_SPDIAG").is_some()
}
/// `MAJIT_NO_BRIDGE`: suppress bridge recording so every guard failure resumes
/// through the blackhole.  Public because a frontend that owns its own
/// guard-failure entry point has to honour it there too — gating only the
/// jitdriver-internal paths leaves the variable set but inert, which reads as
/// "bridges are off" while they keep recording.
static NO_BRIDGE_FLAG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline]
pub fn no_bridge_enabled() -> bool {
    crate::env_presence_flag(&NO_BRIDGE_FLAG, no_bridge_enabled_init)
}

fn no_bridge_enabled_init() -> bool {
    crate::jit_env::env_var_os("MAJIT_NO_BRIDGE").is_some()
}
/// `MAJIT_SKIP_BRIDGES=a,b,...` (diagnostic): decline exactly the listed
/// `MAJIT_MAX_BRIDGES` sequence numbers and take every other one.  Where the
/// fuel limit answers "the first N are sound", this answers "is number N the
/// one that corrupts, or is the corruption cumulative" — a distinction the
/// limit cannot draw, because declining N also declines everything after it.
/// Off by default; an unparsable entry is ignored rather than reported, since
/// the variable exists only for a bisect the operator is reading anyway.
fn bridge_fuel_skip_set() -> &'static [u64] {
    static SET: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    SET.get_or_init(|| {
        crate::jit_env::env_var("MAJIT_SKIP_BRIDGES")
            .map(|v| v.split(',').filter_map(|p| p.trim().parse().ok()).collect())
            .unwrap_or_default()
    })
}

fn bridge_fuel_skipped(n: u64) -> bool {
    bridge_fuel_skip_set().contains(&n)
}
/// `MAJIT_MAX_BRIDGES=N` (diagnostic): allow the first N bridge compilations
/// and behave as `MAJIT_NO_BRIDGE` from then on.  Bisecting N names the bridge
/// whose compilation first produces a wrong value, at seconds per run rather
/// than a rebuild per arm.  Consumes fuel only when the rest of `should_bridge`
/// already held, so the count is bridges actually taken — place it last in the
/// `&&` chain.  `MAJIT_BRIDGE_FUEL_LOG` reports each one taken.
///
/// `MAJIT_SKIP_BRIDGES` names positions in this same sequence, so either gate
/// alone starts the count: numbering only when a limit is set would leave the
/// skip list naming positions nothing ever allocates.
///
/// Public for the same reason `no_bridge_enabled` is: a frontend with its own
/// guard-failure entry point spends fuel there too, and a counter that only
/// half the bridges draw from makes `MAJIT_MAX_BRIDGES=0` disagree with
/// `MAJIT_NO_BRIDGE=1` — the arm that reads as "no bridges" still compiles
/// every bridge that entry point reaches.
pub fn bridge_fuel_take() -> bool {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let limit = *LIMIT
        .get_or_init(|| crate::jit_env::env_var("MAJIT_MAX_BRIDGES").and_then(|v| v.parse().ok()));
    // The sequence number belongs to the pair, not to the limit: the skip list
    // names positions in this same count, so a run that configures only the
    // skip list still has to number the bridges it takes. Numbering only when a
    // limit is set would leave the skip list naming positions nothing allocates.
    if limit.is_none() && bridge_fuel_skip_set().is_empty() {
        return true;
    }
    static USED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = USED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if limit.is_some_and(|limit| n >= limit) {
        return false;
    }
    if bridge_fuel_skipped(n) {
        if std::env::var_os("MAJIT_BRIDGE_FUEL_LOG").is_some() {
            eprintln!("@@@FUEL bridge #{n} SKIPPED");
        }
        return false;
    }
    if std::env::var_os("MAJIT_BRIDGE_FUEL_LOG").is_some() {
        eprintln!("@@@FUEL bridge #{n}");
    }
    true
}
/// `MAJIT_NO_GUARD_RESUME_BRIDGE`: decline every bridge entry taken directly
/// from a guard failure. A decline means the blackhole resumes with no
/// bridge.  Narrower than `MAJIT_NO_BRIDGE` only in which entry it declines:
/// this flag returns before `start_bridge_tracing` inside
/// `bridge_from_guard_resume_position`, and that failure records nothing.
/// Costly — the blackhole arm reaches the merge point by interpreting — so
/// it is a bisection tool, not a policy.  Off by default.
fn no_guard_resume_bridge_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("MAJIT_NO_GUARD_RESUME_BRIDGE").is_some())
}
/// Restores the refusal of a guard-resume bridge for a guard whose deferred
/// writes span more than one virtual.
///
/// Off by default, because upstream has no such refusal —
/// `compile.py ResumeGuardDescr.handle_fail` bridges whenever `must_compile`
/// fires. The cut decides a large share of every bridge opportunity, so the
/// two answers have to stay comparable inside ONE binary; a second build is
/// not a control for that question.
fn guard_resume_refuse_pending_fields() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("MAJIT_GUARD_RESUME_REFUSE_PENDING_FIELDS").is_some())
}
fn guardlog_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("MAJIT_GUARDLOG").is_some())
}
static PORTAL_RCA_FLAG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline]
fn portal_rca_enabled() -> bool {
    crate::env_presence_flag(&PORTAL_RCA_FLAG, portal_rca_enabled_init)
}

fn portal_rca_enabled_init() -> bool {
    std::env::var_os("MAJIT_PORTAL_RCA").is_some()
}

// ── warm-entry stage probe ───────────────────────────────────────────────
//
// A measurement arm, never a shipping one, and behind a cargo feature for that
// reason: a default build has neither the load below nor the loops it feeds.
// Inside the feature the arms are selected at RUN time, because what one stage
// costs against another is a difference that has to be taken inside ONE binary
// — two `cargo build` invocations admit compile drift and stale binaries, and
// neither is visible in the numbers they produce.

/// Extra passes of one stage of a warm compiled entry.
///
/// A compiled entry that finds its artifact already there spends ~100 ns
/// arriving, and four fifths of that is inside [`JitDriver::back_edge_internal`]
/// below. No clock can be put inside it: `Instant::now()` costs a fifth of the
/// budget on the box these were taken on, so five of them would report the
/// clock. Each stage is timed by REPETITION instead — the same entry with every
/// count at zero, then again with one count at `k`, and the difference over `k`
/// is that stage. Everything the two arms share cancels out of it.
///
/// Only stages that are IDEMPOTENT under repetition can be read this way, and
/// the warm entry has one that is emphatically not: **the call**.
/// `execute_assembler_at_dispatch_key` builds the frame, enters the compiled
/// trace and decodes the deadframe it returns (`get_latest_descr_arc` and
/// `decode_exit_slots` are inside it, not after it). It RUNS THE PROGRAM: a
/// second pass would execute the trace again from state the first one already
/// advanced, and would leave through a different exit. There is no honest
/// repeatable form of it, so none is offered — the call is what the residual
/// is, together with the handful of one-shot moves named on the fields below.
#[cfg(feature = "__back-edge-stage-probe")]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct BackEdgeStageRepeats {
    /// Extra gate consultations: `entry_procedure_token` (only for a caller
    /// that did not arrive carrying one, which is the shape the gate itself
    /// takes), live `state.build_meta` when fill declined,
    /// [`JitDriver::driver_descriptor_for`] and `is_compatible`. All four
    /// answer the same thing every time they are asked on one entry, which
    /// is what makes them repeatable.
    ///
    /// NOT in this stage, and left in the residual: `resolve_cell_key`, which a
    /// carrying caller skips altogether.
    pub gate: u16,
    /// Extra refills of the entry-argument buffers: `sync_before`,
    /// `extract_live_values_into`, `live_values_match_descriptor`,
    /// `extend_compiled_live_values_into`, and the buffer clears.
    ///
    /// The clears belong to the stage rather than to the machinery:
    /// [`JitDriver::take_entry_scratch`] does exactly them once per entry, and
    /// a refill that skipped them would append to the previous pass instead of
    /// repeating it. What is NOT in the stage is that function's own
    /// `mem::take` — a second take hands back the defaulted struct.
    ///
    /// Armed only for an entry that extracted its arguments from state. One
    /// that arrived with `direct_live_values` ran none of this.
    pub marshal_in: u16,
    /// Extra `restore_values` + `sync_after` on the values a completed run left
    /// behind.
    ///
    /// Armed only on the arms that reach them — a FINISH or a normal back-edge
    /// JUMP. A guard failure goes to `handle_fail` and reaches neither.
    /// `restore_values` is skipped for a FINISH exactly as the shipping arm
    /// skips it: those exit slots are the portal's return value and not the
    /// loop-carried state.
    ///
    /// NOT in this stage: `entry_scratch_out`, which moves the buffers back
    /// into the driver, and the `drop(result)` on the guard-failure path. Both
    /// run once by construction.
    pub marshal_out: u16,
    /// Extra passes of the same loop with NO stage in it: the counter, and the
    /// one optimization barrier every stage's loop also carries. Subtracting it
    /// is what leaves a stage's own cost rather than its cost plus the
    /// machinery that made it repeat.
    pub barrier: u16,
}

#[cfg(feature = "__back-edge-stage-probe")]
impl BackEdgeStageRepeats {
    fn pack(self) -> u64 {
        (self.gate as u64)
            | (self.marshal_in as u64) << 16
            | (self.marshal_out as u64) << 32
            | (self.barrier as u64) << 48
    }

    fn unpack(packed: u64) -> Self {
        Self {
            gate: packed as u16,
            marshal_in: (packed >> 16) as u16,
            marshal_out: (packed >> 32) as u16,
            barrier: (packed >> 48) as u16,
        }
    }
}

/// The counts the next warm entry runs with, on every thread.
///
/// Process-wide rather than thread-local, for the reason the jitframe pool's
/// arm is (`set_jitframe_pool`): what it selects is a strategy, not a state, and
/// a harness flipping arms between two timed batches wants the flip to hold for
/// whichever thread the next entry runs on.
///
/// Four counts packed into one word so the entry path takes exactly ONE relaxed
/// load, which every arm pays and which therefore cancels out of the difference
/// between two of them. There is no unseeded state and no environment gate to
/// seed one from: all-zero is the shipping shape, and
/// [`set_back_edge_stage_repeats`] is the only way out of it.
#[cfg(feature = "__back-edge-stage-probe")]
static BACK_EDGE_STAGE_REPEATS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A stage of the warm compiled entry that the probe can amplify.
///
/// The variants are the field order of [`BackEdgeStageRepeats`], and each one's
/// discriminant is its slot in [`BACK_EDGE_STAGE_PASSES`]. `Barrier` is the arm
/// the other three are differenced against.
#[cfg(feature = "__back-edge-stage-probe")]
#[derive(Clone, Copy)]
#[repr(usize)]
enum BackEdgeStage {
    Gate = 0,
    MarshalIn = 1,
    MarshalOut = 2,
    Barrier = 3,
}

#[cfg(feature = "__back-edge-stage-probe")]
impl BackEdgeStage {
    const COUNT: usize = 4;
}

/// Amplified passes actually executed, one slot per [`BackEdgeStage`].
#[cfg(feature = "__back-edge-stage-probe")]
static BACK_EDGE_STAGE_PASSES: [std::sync::atomic::AtomicU64; BackEdgeStage::COUNT] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Set the repeat counts for subsequent warm entries, answering what they were.
///
/// A setter and not a wrapper around one entry: the entry's whole cost is read
/// through the frontend's own door, so the stages have to be read through it
/// too, or the parts and the whole are about different doors.
#[cfg(feature = "__back-edge-stage-probe")]
pub fn set_back_edge_stage_repeats(repeats: BackEdgeStageRepeats) -> BackEdgeStageRepeats {
    BackEdgeStageRepeats::unpack(
        BACK_EDGE_STAGE_REPEATS.swap(repeats.pack(), std::sync::atomic::Ordering::Relaxed),
    )
}

/// Amplified passes since the process started, as
/// `[gate, marshal_in, marshal_out, barrier]` — the field order of
/// [`BackEdgeStageRepeats`].
///
/// The witness that an arm was REACHED. Two arms that ran the same code differ
/// by nothing but the box, and a stage figure taken off such a pair describes
/// the box; these counts are what tells the two cases apart without a clock.
#[cfg(feature = "__back-edge-stage-probe")]
pub fn back_edge_stage_passes() -> [u64; BackEdgeStage::COUNT] {
    let read = |stage: BackEdgeStage| {
        BACK_EDGE_STAGE_PASSES[stage as usize].load(std::sync::atomic::Ordering::Relaxed)
    };
    [
        read(BackEdgeStage::Gate),
        read(BackEdgeStage::MarshalIn),
        read(BackEdgeStage::MarshalOut),
        read(BackEdgeStage::Barrier),
    ]
}

/// One relaxed load per warm entry. Both arms pay it.
#[cfg(feature = "__back-edge-stage-probe")]
#[inline]
fn back_edge_stage_repeats() -> BackEdgeStageRepeats {
    BackEdgeStageRepeats::unpack(BACK_EDGE_STAGE_REPEATS.load(std::sync::atomic::Ordering::Relaxed))
}

/// Tally one call's worth of amplified passes for a stage.
///
/// Once per call rather than once per pass, and the barrier arm pays it too, so
/// the read-modify-write cancels out of every stage's difference instead of
/// being amplified `k`-fold into it.
#[cfg(feature = "__back-edge-stage-probe")]
#[inline]
fn count_back_edge_stage_passes(stage: BackEdgeStage, repeats: u16) {
    if repeats != 0 {
        BACK_EDGE_STAGE_PASSES[stage as usize]
            .fetch_add(repeats as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

fn format_rca_live_values(labels: Option<&[String]>, values: &[Value]) -> String {
    let mut out = String::new();
    for (idx, value) in values.iter().enumerate() {
        let label = labels
            .and_then(|labels| labels.get(idx).map(String::as_str))
            .map(str::to_string)
            .unwrap_or_else(|| format!("virtualizable_payload[{}]", idx));
        let raw = match value {
            Value::Int(v) => *v,
            Value::Ref(r) => r.as_usize() as i64,
            Value::Float(v) => v.to_bits() as i64,
            Value::Void => 0,
        };
        let _ = std::fmt::Write::write_fmt(
            &mut out,
            format_args!("  live[{idx:02}] {label}: {:?} raw={raw}\n", value),
        );
    }
    out
}

use crate::TraceAction;
use crate::jit_state::JitState;
use crate::pyjitpl::{
    AbortReason, BackEdgeAction, DetailedDriverRunOutcome, InlineDecision, JitStats, MetaInterp,
};
use crate::virtualizable::VirtualizableInfo;
use crate::warmstate::{
    BaseJitCell, DoorCell, FunctionEntryStep, HotResult, JcFlags, ResolvedJitCell, WarmEnterState,
};
use majit_gc::GcAllocator;
use majit_ir::OpRef;
use majit_ir::descr::DescrRef;
use majit_ir::operand::Operand;
use majit_ir::{GreenKey, GreenType, JitDriverVar, Type, Value, VarKind, green_type_to_ir};

/// Bucket the variables of a given kind by IR `Type`, returning
/// `(num_int, num_ref, num_float)`. `Type::Void` is skipped per
/// upstream — `bhimpl_jit_merge_point` only encodes `i / R / F` slots.
fn kind_counts(vars: &[JitDriverVar], kind: VarKind) -> (usize, usize, usize) {
    let mut counts = (0usize, 0usize, 0usize);
    for v in vars.iter().filter(|v| v.kind == kind) {
        match v.tp {
            Type::Int => counts.0 += 1,
            Type::Ref => counts.1 += 1,
            Type::Float => counts.2 += 1,
            Type::Void => {}
        }
    }
    counts
}

/// Slice (audit Issue #5) — production dispatch JitCode payload
/// schema cross-check.  Called from `register_dispatch_jitcode` just
/// before the JitCode is stashed as the driver's singleton.
///
/// Walks the body bytes from offset 0 looking for the first
/// `BC_JIT_MERGE_POINT` / `BC_JIT_MERGE_POINT_C` byte; when found,
/// reads the 1-byte jdindex + six [I, R, F, I, R, F] length bytes
/// and compares them to `green_kind_counts` / `red_kind_counts`.
///
/// The walk is structural (peek for the merge-point byte) rather
/// than a full bytecode iterator — false positives are tolerated
/// because pyre's lowerer always emits the merge-point near the
/// start of the dispatch body, and the count check would only
/// false-pass when the body coincidentally starts with a
/// well-formed-looking 7-byte sequence at the same offset.  The
/// check fires in release builds — `warmspot.py
/// make_args_specification` runs at translation time and asserts
/// the marker op's args match the driver schema; the runtime
/// version stays active in production for the same reason
/// (codegen / `declare_schema` drift would otherwise silently
/// install a misshaped dispatch JitCode).
///
/// Translation-time assertion surface — `pyjitpl.py verify_green_args
/// verify_green_args` + `warmspot.py make_args_specification`
/// fail loudly when the dispatch JitCode's `BC_JIT_MERGE_POINT`
/// payload disagrees with the driver schema.  Pyre keeps the same
/// fail-loud contract here: every malformed shape (no descriptor,
/// missing merge offset, truncated payload) is a codegen /
/// `declare_schema` lifecycle bug, not a runtime data condition.
fn validate_dispatch_jitcode_payload<S>(driver: &JitDriver<S>, jc: &crate::jitcode::JitCode)
where
    S: crate::JitState,
{
    let descriptor = driver.descriptor.as_ref().unwrap_or_else(|| {
        panic!(
            "register_dispatch_jitcode: JitDriver has no descriptor — \
             `declare_schema` / `declare_schema_typed` must run before \
             registration (warmspot.py:660-666 make_args_specification \
             parity)",
        )
    });
    use majit_jitcode::codewriter::insns::{BC_JIT_MERGE_POINT, BC_JIT_MERGE_POINT_C};
    let body = &jc.code;
    // Read the opcode byte directly from the captured offset.  Both routes
    // into a body record it at the position they reserve for the opcode:
    // `JitCodeBuilder::jit_merge_point` on the proc-macro route, and
    // `Assembler::encode_op`'s `JitMergePoint` arm on the LLBC one.  No
    // byte-stream scan — mirrors RPython `blackhole.py handler` argcode-based
    // decode (operand bytes that happen to equal `BC_JIT_MERGE_POINT(_C)`
    // cannot trigger a false-positive payload validation).  Pre-Merge-
    // Point body-local lets and other lowerer-emitted prefix opcodes
    // (`bind_pre_merge_point_stmts` in `jitcode_lower/api.rs`) are
    // therefore irrelevant to the validator's correctness.
    let merge_offset = jc.exec.jit_merge_point_offset.unwrap_or_else(|| {
        panic!(
            "register_dispatch_jitcode: dispatch JitCode `{}` has no \
             jit_merge_point_offset — the body was assembled without a \
             `jit_merge_point`, or it came through a route that does not \
             record the offset (`JitCodeBuilder::jit_merge_point` on the \
             proc-macro route, `Assembler::encode_op` then \
             `JitCode::from_canonical` on the LLBC one)",
            jc.name(),
        )
    });
    let opcode = body
        .get(merge_offset)
        .copied()
        .expect("jit_merge_point_offset out of bounds — JitCodeBuilder invariant violated");
    assert!(
        opcode == BC_JIT_MERGE_POINT || opcode == BC_JIT_MERGE_POINT_C,
        "jit_merge_point_offset {merge_offset} does not point at \
         BC_JIT_MERGE_POINT(_C); JitCodeBuilder::jit_merge_point invariant",
    );
    let payload_start = merge_offset + 1;
    let body_len = body.len();
    assert!(
        payload_start + 7 <= body_len,
        "register_dispatch_jitcode: dispatch JitCode `{}` body has \
         {body_len} bytes but BC_JIT_MERGE_POINT(_C) at offset \
         {merge_offset} requires at least 8 (jdindex + 6 list-len bytes). \
         pyjitpl.py:1530 verify_green_args parity surface — payload \
         truncation indicates a codegen lifecycle bug.",
        jc.name(),
    );
    let _jdindex = body[payload_start];
    let mut q = payload_start + 1;
    let (gi, gr, gf) = descriptor.green_kind_counts();
    let (ri, rr, rf) = descriptor.red_kind_counts();
    let (ei, er, ef) = driver.merge_point_identity_reds;
    // Greens are the portal-runner arguments. Reds on the marker are
    // those plus the identity registers `resolve_reds` lists
    // (`identity_slot_registers`). A plain `[int]` is ptr then len,
    // not a cell per element.
    let expected = [gi, gr, gf, ri + ei, rr + er, rf + ef];
    for (slot, expect) in expected.iter().enumerate() {
        assert!(
            q < body_len,
            "register_dispatch_jitcode: dispatch JitCode `{}` body \
             truncated at slot {slot} — header byte beyond body length \
             {body_len} (codegen / declare_schema mismatch).",
            jc.name(),
        );
        let count = body[q] as usize;
        assert_eq!(
            count, *expect,
            "register_dispatch_jitcode: BC_JIT_MERGE_POINT payload \
             slot {slot} count {count} disagrees with expected {expect} \
             (greens=({gi}, {gr}, {gf}) reds=({ri}, {rr}, {rf}) \
             identity=({ei}, {er}, {ef})). \
             Codegen / declare_schema mismatch.",
        );
        q += 1 + count;
        assert!(
            q <= body_len,
            "register_dispatch_jitcode: dispatch JitCode `{}` body \
             truncated reading slot {slot} register bytes — payload \
             tail at offset {q} exceeds body length {body_len}.",
            jc.name(),
        );
    }
}

/// The seed's entry for a dispatch JitCode that already names its own index.
///
/// Split out so the two numbering authorities read as the two cases they are:
/// this one checks that the seed really is the table the dispatch came from,
/// and returns its entry; the caller's copy is dropped.
fn adopt_seeded_dispatch(
    registry: &[std::sync::Arc<crate::jitcode::JitCode>],
    index: usize,
    dispatch: &crate::jitcode::JitCode,
) -> std::sync::Arc<crate::jitcode::JitCode> {
    let seeded = registry.get(index).unwrap_or_else(|| {
        panic!(
            "dispatch jitcode {:?} names index {index}, which the registry seed \
             does not reach — it holds {} entries. A build-time table that \
             numbers the portal has to hand it over through \
             `RuntimeDescrTable::jitcodes()`, or the portal is registered \
             against a list that is not the one its `j` operands index",
            dispatch.name(),
            registry.len(),
        )
    });
    assert_eq!(
        seeded.name(),
        dispatch.name(),
        "dispatch jitcode {:?} names index {index}, which the seed fills with \
         {:?} — two graphs claim one slot, so the `j` operands written against \
         it resolve to whichever of them the registry happens to hold",
        dispatch.name(),
        seeded.name(),
    );
    // A build-time shell resolves its `j` operands through the shared pool and
    // carries no per-jitcode descrs, so there is nothing here for the walk to
    // reach. A caller that has some is one whose callees were emitted at run
    // time, and adopting would drop them unnumbered.
    assert!(
        dispatch.exec.descrs.is_empty(),
        "dispatch jitcode {:?} is seeded at index {index} but carries {} \
         run-time descrs; adopting the seed's entry would leave them out of \
         the registry",
        dispatch.name(),
        dispatch.exec.descrs.len(),
    );
    assert_eq!(
        seeded.exec.jit_merge_point_offset,
        dispatch.exec.jit_merge_point_offset,
        "dispatch jitcode {:?} is seeded at index {index} but its merge-point \
         offset {:?} disagrees with the seed's {:?}; adopting the seed's entry \
         would install a different body",
        dispatch.name(),
        dispatch.exec.jit_merge_point_offset,
        seeded.exec.jit_merge_point_offset,
    );
    std::sync::Arc::clone(seeded)
}

/// Flatten a dispatch JitCode and everything it can inline-call into the one
/// flat `all_jitcodes` registry, returning it with the dispatch JitCode's
/// `Arc`.
///
/// `codewriter.py make_jitcodes` numbers a single list — `jitcode.index =
/// index` as each is appended — and `resume.py:1338-1340 jitcode =
/// jitcodes[jitcode_pos]` reads that same list back. So the registry has one
/// property to keep: `registry[jitcode.index()]` is that jitcode.
///
/// `seed` is the part of the list a host already numbered at build time, which
/// its own `j` operands are written against. Those indices are not this
/// function's to assign — `JitCode::set_index` is set-once and asserts on a
/// second value, so overwriting one is not even a silent renumbering, it is a
/// panic. Numbering therefore CONTINUES above the seed rather than restarting,
/// which is the same thing upstream does by appending to `all_jitcodes` in one
/// pass.
///
/// The walk starts at the dispatch JitCode, not at the seed: every seeded entry
/// is already present, so its callees are too. It is depth-agnostic, so a
/// nested inline helper stays correctly indexed without a parent-relative walk.
///
/// A dispatch JitCode the seed *already holds* is adopted at the index it
/// names rather than appended. `codewriter.py make_jitcodes` numbers the
/// portal graph in the same pass as every other graph, and `warmspot.py` reads
/// it back as `metainterp_sd.jitcodes[portal_jd.index]` — upstream's portal is
/// a seeded entry. A host that lowers its whole interpreter ahead of time
/// hands over that shape; only one that mints the dispatch body at run time
/// (`JitCodeBuilder`, the `#[jit_interp]` route) has an unnumbered portal to
/// append.
/// The registry for a dispatch jitcode the seed already numbers, or `None` when
/// it carries no index and has to be appended instead.
///
/// Split out because it reads the dispatch and never takes it: a consumer whose
/// table is a build artefact holds every body behind an `Arc` and has no owned
/// copy to give, and the arm it needs is exactly this one.
fn build_seeded_jitcode_registry(
    seed: &[std::sync::Arc<crate::jitcode::JitCode>],
    dispatch: &crate::jitcode::JitCode,
) -> Option<(
    Vec<std::sync::Arc<crate::jitcode::JitCode>>,
    std::sync::Arc<crate::jitcode::JitCode>,
)> {
    let index = dispatch.try_index()?;
    let registry = seed.to_vec();
    // The seed's own `Arc`, never the caller's copy: `codewriter.py:80
    // all_jitcodes[jitcode.index] is jitcode` is the identity every `j` operand
    // at `index` resolves through, and the driver's `mainjitcode` has to be that
    // same object. Nothing is appended, so the registry is the seed — which the
    // build-time table already numbered end to end.
    let seeded = adopt_seeded_dispatch(&registry, index, dispatch);
    Some((registry, seeded))
}

fn build_jitcode_registry(
    seed: &[std::sync::Arc<crate::jitcode::JitCode>],
    dispatch: crate::jitcode::JitCode,
) -> (
    Vec<std::sync::Arc<crate::jitcode::JitCode>>,
    std::sync::Arc<crate::jitcode::JitCode>,
) {
    if let Some(seeded) = build_seeded_jitcode_registry(seed, &dispatch) {
        return seeded;
    }
    let mut registry = seed.to_vec();
    let dispatch_position = registry.len();
    dispatch.set_index(dispatch_position);
    let dispatch_arc = std::sync::Arc::new(dispatch);
    registry.push(dispatch_arc.clone());
    let mut cursor = dispatch_position;
    while cursor < registry.len() {
        let current = registry[cursor].clone();
        cursor += 1;
        for descr in &current.exec.descrs {
            if let Some(sub) = descr.as_jitcode() {
                if registry.iter().any(|j| std::sync::Arc::ptr_eq(j, sub)) {
                    continue;
                }
                // A jitcode the seed does not hold has to be one built at run
                // time, which carries no index yet. One that already names an
                // index came from a build-time table this registry never saw,
                // so the seed is incomplete — and renumbering it is not a
                // recoverable error: it either aborts in `set_index`, or, when
                // the walk order happens to reproduce the build-time position,
                // silently yields a registry whose slots are not the objects a
                // callee's nested frame indices resolve against. Fail at the
                // point that names the cause instead.
                assert!(
                    sub.try_index().is_none(),
                    "jitcode {:?} already names index {:?} but the registry seed does not hold it; \
                     a `RuntimeDescrTable` that hands out `JitCode` entries must implement \
                     `jitcodes()` so the seed covers them",
                    sub.name(),
                    sub.try_index(),
                );
                let idx = registry.len();
                sub.set_index(idx);
                registry.push(sub.clone());
            }
        }
    }
    (registry, dispatch_arc)
}

/// The width of a compiled loop's entry contract, and where the
/// virtualizable sits inside it, for a driver whose entry is NOT a red list.
///
/// `compile.py:431` truncates `loop.inputargs` to `jitdriver_sd.num_red_args`
/// and `compile.py:429` reads the virtualizable out of that prefix by
/// `index_of_virtualizable`. Both spellings work upstream because the compiled
/// entry is invoked with exactly the jitdriver's reds (`warmstate.py execute_assembler
/// execute_assembler`) and the virtualizable is one of them
/// (`warmspot.py jd.index_of_virtualizable = jitdriver.reds.index(vname)`).
///
/// A driver that declares its runtime state as flat fields presents a
/// different entry: one slot per declared field, in the order the state's live
/// values are emitted, with the virtualizable occupying a single slot among
/// them rather than being one of N reds. Its logical red list still exists —
/// it is the merge-point payload schema, in which the whole state is one red —
/// so the red count and the entry width are counts of different things and
/// neither can be derived from the other. Such a driver states both numbers
/// here instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlatEntryContract {
    /// Number of leading inputargs that form the entry contract — the
    /// `compile.py:431 i` the loop's inputargs are truncated to.
    pub len: usize,
    /// Index, within that prefix, of the slot holding the virtualizable
    /// pointer (`compile.py:429 inputargs[index_of_virtualizable]`).
    pub index_of_virtualizable: usize,
}

/// Descriptor for a JitDriver's variable layout.
///
/// Mirrors RPython's `JitDriver(greens=[...], reds=[...])`:
/// - `greens` are compile-time constants identifying the loop header
/// - `reds` are runtime values carried as InputArgs
///
/// The interpreter declares this once per JitDriver and passes it to
/// MetaInterp for structured green/red handling.
#[derive(Clone, Debug)]
pub struct JitDriverStaticData {
    /// warmspot.py / pyjitpl.py parity: registered driver slot index.
    ///
    /// RPython stores this on `jitdriver_sd.index` and threads it
    /// through portal-frame bookkeeping plus `JitCellToken` ownership.
    /// It stays `None` until `register_jitdriver_sd` assigns the slot.
    pub index: Option<usize>,
    /// `rlib/jit.py JitDriver.name`. `compile.py compile_trace` writes
    /// this as `jd_name` on `MARK_START_TRACE`. Default is the upstream
    /// constructor default `'jitdriver'`.
    pub name: String,
    /// All variables in declaration order.
    pub vars: Vec<JitDriverVar>,
    /// Optional name of the virtualizable red variable.
    pub virtualizable: Option<String>,
    /// Set when this driver's compiled entry contract is a flat state-field
    /// prefix rather than the red list. See [`FlatEntryContract`]; `None`
    /// keeps the upstream red-list spelling.
    pub flat_entry: Option<FlatEntryContract>,
    /// warmspot.py:449 jd.result_type — portal function return type.
    /// Determined once at driver setup from the portal's return signature.
    pub result_type: Type,
    /// rpython/rlib/jit.py JitDriver(is_recursive=True) parity.
    /// Mirrors RPython's `jitcode.jitdriver_sd.jitdriver.is_recursive`
    /// access — see pyjitpl.py `is_main_jitcode`.  Pyre stores
    /// the flag directly on the static data so MetaInterp can decide
    /// without touching the runtime `JitDriver` object.
    pub is_recursive: bool,
    /// Set by a driver whose red arguments live on the thread stack and
    /// change address per evaluation (Grain's `Vm`, frame, `Scope`); a
    /// Ref red at such an address must not fold to `ConstPtr`, because
    /// resume would number it TAGCONST and the next evaluation has no
    /// live box to rebind. Upstream drivers have heap reds with stable
    /// GC identity; leaving this `false` keeps `optimizer.py
    /// make_constant` / `resume.py _number_boxes` unchanged.
    pub stack_resident_reds: bool,
    /// warmspot.py:921 `jd.mainjitcode = pyjitpl_class(jd, mainjitcode)`.
    ///
    /// The portal jitcode for this driver — the entry point of the
    /// recursive function being JITed.  Read by
    /// `MetaInterp.do_recursive_call` (pyjitpl.py) to set
    /// `portal_code.calldescr` for the residual CALL_ASSEMBLER op.
    pub mainjitcode: Option<std::sync::Arc<crate::jitcode::JitCode>>,
    /// Deferred source for [`Self::mainjitcode`]. `call.py grab_initial_jitcodes`
    /// binds `jd.mainjitcode` during translation; pyre keeps that binding at
    /// driver build and runs the decode on the first `mainjitcode_of` read.
    /// `None` when the eager field is the only source.
    ///
    /// The loader must return one process-wide `Arc`: this struct is `Clone`,
    /// and each clone has its own [`Self::mainjitcode_loaded`] cell.
    pub mainjitcode_loader: Option<fn() -> Option<std::sync::Arc<crate::jitcode::JitCode>>>,
    /// Jitcode produced by [`Self::mainjitcode_loader`] on this clone.
    pub mainjitcode_loaded: std::sync::OnceLock<std::sync::Arc<crate::jitcode::JitCode>>,
    /// warmspot.py:946 `jd.portal_runner_adr = adr_of(portal_runner)`.
    ///
    /// Address of the portal_runner C function — the funcbox for
    /// `do_recursive_call`'s residual CALL_ASSEMBLER op
    /// (pyjitpl.py).
    pub portal_runner_adr: i64,
    /// warmspot.py `jd.handle_jitexc_from_bh`.
    /// Copied onto [`crate::blackhole::BhJitDriverSd`] for
    /// `_handle_jitexception_in_portal`.
    pub handle_jitexc_from_bh: Option<crate::blackhole::PortalRunnerHook>,
    /// jitdriver.py:16 + warmspot.py:520-545 `jd.virtualizable_info`.
    ///
    /// Per-driver `VirtualizableInfo` populated during warmspot setup
    /// (`make_virtualizable_infos`).  Read by
    /// `MIFrame._do_jit_force_virtual` (pyjitpl.py),
    /// `vable_and_vrefs_before_residual_call` (pyjitpl.py), and
    /// peers that consult `self.metainterp.jitdriver_sd.virtualizable_info`.
    /// Pyre keeps a duplicate single-slot on `MetaInterp` for the
    /// production path that hasn't yet rerouted through this slot —
    /// `MetaInterp::register_jitdriver_sd` propagates from MetaInterp
    /// to here when both are present so per-driver readers stay in
    /// sync without forcing the production registration refactor.
    pub virtualizable_info: Option<std::sync::Arc<crate::virtualizable::VirtualizableInfo>>,
    /// jitdriver.py:17 + warmspot.py:520-525 `jd.greenfield_info`.
    ///
    /// Per-driver `GreenFieldInfo` populated when `jd.jitdriver.greens`
    /// contains a dotted name.  Read by `_do_jit_force_virtual`
    /// (pyjitpl.py) — the bail check fires when both this slot
    /// and `virtualizable_info` are None.
    pub greenfield_info: Option<crate::greenfield::GreenFieldInfo>,
    /// jitdriver.py:28 + warmspot.py:529/538 `jd.index_of_virtualizable`.
    ///
    /// Index inside the red-arg list pointing to the virtualizable
    /// argument; -1 when the driver has no virtualizable.  Mirrored
    /// by `virtualizable_arg_index()` so legacy callers keep
    /// returning `Option<usize>`.
    pub index_of_virtualizable: i32,
    /// jitdriver.py:11 `self.portal_calldescr ... rpython.jit.metainterp.warmspot`.
    ///
    /// `warmspot.py:1013` `jd.portal_calldescr = self.cpu.calldescrof(...)`.
    /// The `CallDescr` describing the portal_runner signature; read by
    /// `compile_tmp_callback` (`compile.py`) to pick the
    /// `CALL_*` opcode and attach as the residual call's descr.
    pub portal_calldescr: Option<majit_ir::DescrRef>,
    /// jitdriver.py:21 `self.portal_finishtoken ... rpython.jit.metainterp.pyjitpl`.
    ///
    /// `pyjitpl.py:2279-2280` sets this to the type-appropriate
    /// `MetaInterpStaticData.done_with_this_frame_descr_{int,ref,float,void}`
    /// singleton.  Used as the `FINISH` descr emitted by
    /// `compile_tmp_callback` (`compile.py`).
    pub portal_finishtoken: Option<majit_ir::DescrRef>,
    /// jitdriver.py:22 `self.propagate_exc_descr .. rpython.jit.metainterp.pyjitpl`.
    ///
    /// `pyjitpl.py` shares a single `PropagateExceptionDescr`
    /// instance across all jitdrivers.  Used as the `GUARD_NO_EXCEPTION`
    /// descr emitted by `compile_tmp_callback` (`compile.py`).
    pub propagate_exc_descr: Option<majit_ir::DescrRef>,
    /// jitdriver.py:14 `self.red_args_types ... rpython.jit.metainterp.warmspot`.
    ///
    /// `warmspot.py:664` `red_args_types = [history.getkind(TYPE)[0] for
    /// TYPE in jd._JIT_ENTER_FUNCTYPE.ARGS[jd.num_green_args:]]`.
    /// One char per red arg: 'i' / 'r' / 'f'. Consumed by
    /// `compile_tmp_callback` (`compile.py`) to decide the
    /// `CALL_*` opcode for each red and to size `rd_consts` /
    /// `rd_unicodes` arrays.
    ///
    /// Populated at construction from `vars[red].tp.to_char()`.
    pub red_args_types: Vec<char>,
    /// jitdriver.py:20 `self.no_loop_header ... rpython.jit.metainterp.warmspot`.
    ///
    /// `warmspot.py:558` sets True when the codewriter has not emitted a
    /// `loop_header` op for this driver — read by `MIFrame.opimpl_jit_
    /// merge_point` (`pyjitpl.py`) to skip the implicit
    /// `can_enter_jit` check at the merge point.
    ///
    /// Default `false` matches upstream's "attribute absent until
    /// warmspot decides otherwise" state.
    pub no_loop_header: bool,
    /// jitdriver.py `self.assembler_helper_adr` (CALL_ASSEMBLER).
    ///
    /// `warmspot.py:1031-1035` `jd.assembler_helper_adr =
    /// llmemory.cast_ptr_to_adr(self.cpu.cast_ptr_to_int(
    /// assembler_helper_ptr))`. Address of the per-driver
    /// `assembler_helper` callable invoked by the backend's
    /// `CALL_ASSEMBLER` op to handle the `done_with_this_frame_*` /
    /// `propagate_exception` post-loop branch.
    ///
    /// Stays `0`: the backends reach the same post-loop branch through a
    /// registration API instead of a per-driver address, so nothing ever
    /// populates this field. Cranelift and dynasm both call
    /// `register_call_assembler_{blackhole,bridge,force,unbox_int}`
    /// (`majit-backend-dynasm/src/lib.rs:192-198`), which `pyre-jit`
    /// fills in at boot (`call_jit.rs`). The field is kept because
    /// `jitdriver.py` names it; it is not "not yet wired".
    pub assembler_helper_adr: i64,
    /// jitdriver.py `self.vable_token_descr` (CALL_ASSEMBLER).
    ///
    /// `warmspot.py:546` `jd.vable_token_descr = self.cpu.fielddescrof(
    /// VABLERTI, 'vable_token')`. Used by the backend's `CALL_ASSEMBLER`
    /// op to load / clear the virtualizable's `vable_token` slot when
    /// crossing the assembler-helper boundary.
    ///
    /// `None` until the per-driver virtualizable layout is known —
    /// populated alongside `virtualizable_info` once the host runtime
    /// supplies the field descriptor.
    pub vable_token_descr: Option<majit_ir::DescrRef>,
    /// Per-driver override for the `jitcode.py enumerate_vars` frame box
    /// count (`length_i + length_r + length_f`) that `rebuild_from_numbering`
    /// asks for while building guard metadata.
    ///
    /// Upstream needs no such thing: one codewriter run numbers every jitcode
    /// and interns every `-live-` triple into the single
    /// `metainterp_sd.liveness_info` pool (`pyjitpl.py:2264`), so the global
    /// decode is unambiguous. pyre has **two** numbering spaces — the runtime
    /// CodeObject-keyed store jd0 grows via `intern_liveness`, and the
    /// build-time `jitcode_runtime` artifacts a driver over an extracted
    /// interpreter body (jd1 `unpackiterable_driver`) numbers against. A frame
    /// numbered in one space and decoded against the other reads an unrelated
    /// frame's liveness triple.
    ///
    /// Selecting the store therefore has to be keyed on the driver, which is
    /// what this field does: `None` keeps the process-global callback
    /// (`majit_ir::resumedata::set_frame_value_count_fn`), and a driver whose
    /// frames are numbered elsewhere installs its own decoder here.
    ///
    /// A "try the global store, fall back on failure" scheme cannot replace
    /// this. The wrong store frequently *succeeds*: its low indices hold
    /// unrelated jitcodes that decode at the same pc and silently return a
    /// mistyped count. A successful decode is not evidence of the right store.
    pub frame_value_count_fn: Option<fn(i32, i32) -> usize>,
    /// warmstate.py `WarmEnterState.get_unique_id(greenkey)`.
    ///
    /// `newframe` records `ENTER_PORTAL_FRAME(jd_no, unique_id)` from this
    /// hook when a greenkey is present. The greens are the typed key's
    /// values in declaration order — `interp_jit.py get_unique_id(next_instr,
    /// is_being_profiled, bytecode)`. `None` leaves the portal-frame unique
    /// id as the greenkey hash, the previous fallback.
    pub get_unique_id: Option<fn(&[i64]) -> i64>,
    /// warmspot.py `jd._should_unroll_one_iteration_ptr`.
    ///
    /// Raw callable `make_driverhook_graphs` installs on the driver.
    /// `warmstate.py WarmEnterState.__init__` wraps it as
    /// `self.should_unroll_one_iteration(greenkey)` (False when the ptr is
    /// None). Callers use `jitdriver_sd.warmstate.should_unroll_one_iteration`.
    pub should_unroll_one_iteration_ptr: Option<fn(&[i64]) -> bool>,
    /// warmspot.py `make_enter_function`: `jd.warmstate = WarmEnterState(self, jd)`.
    ///
    /// Absent until `MetaInterp::make_enter_function` runs for this slot.
    /// Clones of the descriptor share the one state.
    pub warmstate: Option<std::rc::Rc<std::cell::RefCell<crate::warmstate::WarmEnterState>>>,
}

impl JitDriverStaticData {
    /// Create a descriptor from green and red variable lists.
    pub fn new(greens: Vec<(&str, Type)>, reds: Vec<(&str, Type)>) -> Self {
        Self::with_virtualizable(greens, reds, None)
    }

    /// Create a descriptor where greens carry a full [`GreenType`]
    /// (preserving STR/UNICODE subtypes) instead of the IR-collapsed
    /// `Type::Ref`.  Mirrors `warmspot.py:663 _green_args_spec`.
    pub fn with_green_types(greens: Vec<(&str, GreenType)>, reds: Vec<(&str, Type)>) -> Self {
        Self::with_green_types_and_virtualizable(greens, reds, None)
    }

    /// [`Self::with_green_types`] + optional virtualizable name.
    pub fn with_green_types_and_virtualizable(
        greens: Vec<(&str, GreenType)>,
        reds: Vec<(&str, Type)>,
        virtualizable: Option<&str>,
    ) -> Self {
        let mut vars = Vec::new();
        for (name, gt) in greens {
            vars.push(JitDriverVar::green_with_type(
                name,
                green_type_to_ir(gt),
                gt,
            ));
        }
        for (name, tp) in reds {
            vars.push(JitDriverVar::red(name, tp));
        }
        Self::finish_with_vars(vars, virtualizable)
    }

    /// Create a descriptor with optional virtualizable metadata.
    pub fn with_virtualizable(
        greens: Vec<(&str, Type)>,
        reds: Vec<(&str, Type)>,
        virtualizable: Option<&str>,
    ) -> Self {
        let mut vars = Vec::new();
        for (name, tp) in greens {
            vars.push(JitDriverVar::green(name, tp));
        }
        for (name, tp) in reds {
            vars.push(JitDriverVar::red(name, tp));
        }
        Self::finish_with_vars(vars, virtualizable)
    }

    fn finish_with_vars(vars: Vec<JitDriverVar>, virtualizable: Option<&str>) -> Self {
        // warmspot.py:664 — `red_args_types` carries one history-kind
        // char per red arg in declaration order. Built from the red-only
        // slice of `vars` so adding a green/red split helper later (S2)
        // does not need a parallel update path here.
        let red_args_types: Vec<char> = vars
            .iter()
            .filter(|v| v.kind == VarKind::Red)
            .map(|v| v.tp.to_char())
            .collect();
        let mut sd = JitDriverStaticData {
            index: None,
            name: "jitdriver".into(),
            vars,
            virtualizable: virtualizable.map(str::to_string),
            flat_entry: None,
            result_type: Type::Ref,
            is_recursive: false,
            stack_resident_reds: false,
            mainjitcode: None,
            mainjitcode_loader: None,
            mainjitcode_loaded: std::sync::OnceLock::new(),
            portal_runner_adr: 0,
            handle_jitexc_from_bh: None,
            virtualizable_info: None,
            greenfield_info: None,
            index_of_virtualizable: -1,
            portal_calldescr: None,
            portal_finishtoken: None,
            propagate_exc_descr: None,
            red_args_types,
            no_loop_header: false,
            assembler_helper_adr: 0,
            vable_token_descr: None,
            frame_value_count_fn: None,
            get_unique_id: None,
            should_unroll_one_iteration_ptr: None,
            warmstate: None,
        };
        // warmspot.py:529/538 — keep `index_of_virtualizable` in sync
        // with the `virtualizable_arg_index()` derived from `reds`.
        // Stays `-1` when the driver has no virtualizable.
        if let Some(idx) = sd.virtualizable_arg_index() {
            sd.index_of_virtualizable = idx as i32;
        }
        sd
    }

    /// `warmspot.py` `jd.portal_calldescr = self.cpu.calldescrof(
    ///     jd._PTR_PORTAL_FUNCTYPE.TO, ...ARGS, ...RESULT, EffectInfo.MOST_GENERAL)`.
    /// `calldescrof` is `descr.py get_call_descr`, memoized in `_cache_call`.
    ///
    /// Populates `self.portal_calldescr` from `self.vars` (green + red
    /// types, in declaration order) and `self.result_type`. A later call
    /// after `result_type` changes returns the descr for the new result
    /// type: the cache key includes `RESULT`.
    pub fn build_portal_calldescr(&mut self) {
        // `warmspot.py` `jd._PTR_PORTAL_FUNCTYPE.TO.ARGS`: the full
        // argument list of the portal runner, i.e. green + red (same
        // order as `vars`).  pyre keeps the same layout via `VarKind`.
        let arg_types: Vec<Type> = self.vars.iter().map(|v| v.tp).collect();
        // `descr.py get_call_descr`: signed iff FLAG_SIGNED (Int), size 0
        // for Void and 8 otherwise (`call_descr.rs` `result_metadata`).
        let (result_signed, result_size) = crate::call_descr::result_metadata(self.result_type);
        let descr = majit_ir::descr::gc_cache().lock().get_call_descr(
            arg_types,
            self.result_type,
            result_signed,
            result_size,
            majit_ir::EffectInfo::MOST_GENERAL,
        );
        self.portal_calldescr = Some(descr);
    }

    /// Index separating the constructor-preserved `[greens..., reds...]`
    /// layout. Keeping the declaration partition in `vars` lets both accessors
    /// below borrow slices instead of allocating pointer vectors.
    fn green_red_split(&self) -> usize {
        let split = self.vars.partition_point(|var| var.kind == VarKind::Green);
        debug_assert!(
            self.vars[split..]
                .iter()
                .all(|var| var.kind == VarKind::Red),
            "JitDriverStaticData vars must keep greens before reds"
        );
        split
    }

    /// Get only the green variables without allocating.
    pub fn greens(&self) -> &[JitDriverVar] {
        &self.vars[..self.green_red_split()]
    }

    /// Get only the red variables without allocating.
    pub fn reds(&self) -> &[JitDriverVar] {
        &self.vars[self.green_red_split()..]
    }

    /// Number of green variables.
    pub fn num_greens(&self) -> usize {
        self.vars
            .iter()
            .filter(|v| v.kind == VarKind::Green)
            .count()
    }

    /// Number of red variables.
    pub fn num_reds(&self) -> usize {
        self.vars.iter().filter(|v| v.kind == VarKind::Red).count()
    }

    /// Per-kind counts of green variables, in `(Int, Ref, Float)` order.
    ///
    /// Mirrors the partition `bhimpl_jit_merge_point` payload encodes via
    /// `@arguments("self", "i", "I", "R", "F", ...)` (`blackhole.py`):
    /// the greens are split by IR kind so the typed register lists in the
    /// `BC_JIT_MERGE_POINT` body line up with the JitDriver schema. Slice
    /// 91.5 uses these counts to validate the runtime payload shape.
    pub fn green_kind_counts(&self) -> (usize, usize, usize) {
        kind_counts(&self.vars, VarKind::Green)
    }

    /// Per-kind counts of red variables, in `(Int, Ref, Float)` order.
    ///
    /// Companion to [`Self::green_kind_counts`]; together they reproduce the six
    /// `[I, R, F, I, R, F]` length bytes of `BC_JIT_MERGE_POINT`.
    pub fn red_kind_counts(&self) -> (usize, usize, usize) {
        kind_counts(&self.vars, VarKind::Red)
    }

    /// jitdriver.py:12 `self.num_green_args ... rpython.jit.metainterp.warmspot`.
    ///
    /// Upstream-canonical name; alias of [`Self::num_greens`]. Matches
    /// `warmspot.py` `jd.num_green_args = len(jd._green_args_spec)`
    /// callers (`compile.py` `compile_tmp_callback`,
    /// `pyjitpl.py verify_green_args` green-constant assertion).
    pub fn num_green_args(&self) -> usize {
        self.num_greens()
    }

    /// jitdriver.py:13 `self.num_red_args ... rpython.jit.metainterp.warmspot`.
    ///
    /// Upstream-canonical name; alias of [`Self::num_reds`]. Matches
    /// `warmspot.py:666` `jd.num_red_args = len(red_args_types)` callers
    /// (`compile.py:1107-1118` red-arg loop bounds).
    pub fn num_red_args(&self) -> usize {
        self.num_reds()
    }

    /// `warmspot.py:663` `jd._green_args_spec = [TYPE for ARG, TYPE in
    /// jd._JIT_ENTER_FUNCTYPE.ARGS[:jd.num_green_args]]`.
    ///
    /// Returns the per-green-arg `GreenType` spec used by
    /// `make_unwrap_greenkey` (`warmstate.py`) and
    /// `make_jitcell_subclass` (`warmstate.py`) to dispatch
    /// `equal_whatever` / `hash_whatever`.
    ///
    /// `JitDriverVar.green_type` carries the upstream lltype subtype
    /// (`Ptr(rstr.STR)` / `Ptr(rstr.UNICODE)`) when the install path
    /// supplies it via [`JitDriverStaticData::with_green_types`] /
    /// [`JitDriver::declare_schema_typed`]; greens declared via the
    /// canonical [`Type`]-only API fall back to `GreenType::from(tp)`.
    pub fn green_args_spec(&self) -> Vec<GreenType> {
        self.vars
            .iter()
            .filter(|v| v.kind == VarKind::Green)
            .map(|v| v.green_type.unwrap_or_else(|| GreenType::from(v.tp)))
            .collect()
    }

    /// Convert `self.red_args_types` (history-kind char list per
    /// `warmspot.py:664`) into the IR-level `Type` slice consumed by
    /// `compile_tmp_callback` (`compile.py` red-arg loop).
    ///
    /// Pyre stores `red_args_types: Vec<char>` to mirror upstream's
    /// `'i' / 'r' / 'f'` representation; this helper bridges to the IR
    /// `Type` enum without the caller having to re-implement the
    /// mapping. A later cutover will drop the explicit `red_arg_types`
    /// argument from `compile_tmp_callback` and read from the jd
    /// directly via this helper.
    ///
    /// Panics if any entry is not one of 'i', 'r', 'f', 'v'.
    pub fn red_arg_types_as_ir_types(&self) -> Vec<Type> {
        self.red_args_types
            .iter()
            .map(|c| match c {
                'i' => Type::Int,
                'r' => Type::Ref,
                'f' => Type::Float,
                'v' => Type::Void,
                other => panic!(
                    "JitDriverStaticData::red_arg_types_as_ir_types: \
                     unknown history kind char {:?} in red_args_types — \
                     warmspot.py:664 emits only 'i' / 'r' / 'f' / 'v'",
                    other
                ),
            })
            .collect()
    }

    /// `warmstate.py` `make_unwrap_greenkey().unwrap_greenkey(greenkey)`.
    ///
    /// Upstream's `unwrap_greenkey` walks `_green_args_spec` and calls
    /// `unwrap(TYPE, greenbox)` on each `Const` greenbox, returning a
    /// tuple of unwrapped values. Pyre's caller has already extracted
    /// the `i64` payload from the `Const` opref before calling this
    /// helper (the upstream `Const`-isinstance check lives in
    /// `MIFrame::verify_green_args` at `frame.rs` per `pyjitpl.py`),
    /// so the input here is the already-unwrapped value list.
    ///
    /// Panics if `values.len() != self.num_green_args()` — upstream's
    /// spec-driven loop has an implicit assertion via the
    /// `unrolling_iterable` length match.
    pub fn unwrap_greenkey(&self, values: &[i64]) -> GreenKey {
        let spec = self.green_args_spec();
        assert_eq!(
            values.len(),
            spec.len(),
            "unwrap_greenkey: expected {} green values per _green_args_spec, got {}",
            spec.len(),
            values.len(),
        );
        GreenKey::with_types(values.to_vec(), spec)
    }

    /// Get the virtualizable variable, if any.
    pub fn virtualizable(&self) -> Option<&JitDriverVar> {
        let name = self.virtualizable.as_deref()?;
        self.vars.iter().find(|var| var.name == name)
    }

    /// rewrite.py:684 `jd.index_of_virtualizable` parity.
    ///
    /// Returns the index inside the ENTRY arglist — the values the compiled
    /// entry is invoked with — not the absolute index in `vars`. When the reds
    /// ARE the entry, that is a position among the reds and this agrees with
    /// [`Self::red_arg_virtualizable_index`]. When the entry is a flat
    /// state-field prefix the two part company: the reds describe the
    /// merge-point payload, where the whole state is a single red, so the same
    /// number picks out a different value in each list. The declared contract
    /// takes precedence here; see [`FlatEntryContract`].
    ///
    /// A consumer indexing an original CALL_ASSEMBLER red arglist wants the
    /// other accessor, whichever driver it holds.
    pub fn virtualizable_arg_index(&self) -> Option<usize> {
        if let Some(flat) = self.flat_entry {
            return Some(flat.index_of_virtualizable);
        }
        self.red_arg_virtualizable_index()
    }

    /// `warmspot.py jd.index_of_virtualizable = jitdriver.reds.index(vname)`.
    ///
    /// The virtualizable's position among the REDS, and only that — a flat
    /// entry contract does not override it, because the list this indexes is
    /// the red arglist a CALL_ASSEMBLER carries rather than the compiled
    /// entry's. Upstream has one coordinate system and spells it this way;
    /// a consumer whose list is `num_red_args` wide has to as well.
    pub fn red_arg_virtualizable_index(&self) -> Option<usize> {
        let name = self.virtualizable.as_deref()?;
        self.reds().iter().position(|var| var.name == name)
    }

    /// The flat entry contract, when this driver declares one.
    ///
    /// A consumer that needs the compiled loop's entry WIDTH must consult this
    /// rather than `num_reds()`: the two count different things, so a flat
    /// driver answered with a red count gets a truncation point in the middle
    /// of its live entry values. The virtualizable's position inside that
    /// width is already served model-aware by
    /// [`Self::virtualizable_arg_index`].
    pub fn flat_entry_contract(&self) -> Option<FlatEntryContract> {
        self.flat_entry
    }
}

#[cfg(test)]
mod portal_calldescr_cache_tests {
    use super::JitDriverStaticData;
    use majit_ir::Type;
    use std::sync::Arc;

    /// `warmspot.py` `cpu.calldescrof` → `descr.py get_call_descr`: the
    /// same `(ARGS, RESULT, MOST_GENERAL)` key returns the same object.
    #[test]
    fn build_portal_calldescr_interns_in_gc_cache() {
        let mut jd = JitDriverStaticData::new(vec![("g", Type::Int)], vec![("r", Type::Ref)]);
        jd.build_portal_calldescr();
        let first = jd
            .portal_calldescr
            .clone()
            .expect("portal_calldescr after first build");
        let cached = majit_ir::descr::gc_cache().lock().get_call_descr(
            vec![Type::Int, Type::Ref],
            Type::Ref,
            false,
            8,
            majit_ir::EffectInfo::MOST_GENERAL,
        );
        assert!(
            Arc::ptr_eq(&first, &cached),
            "Ref-result portal must share _cache_call with get_call_descr(..., signed=false)"
        );
        assert!(
            !first
                .as_call_descr()
                .expect("portal_calldescr is a CallDescr")
                .is_result_signed(),
            "Ref-result portal is_result_signed is false"
        );
        jd.build_portal_calldescr();
        let second = jd
            .portal_calldescr
            .clone()
            .expect("portal_calldescr after second build");
        assert!(
            Arc::ptr_eq(&first, &second),
            "same vars/result_type must reuse the _cache_call descr"
        );

        jd.result_type = Type::Int;
        jd.build_portal_calldescr();
        let third = jd
            .portal_calldescr
            .clone()
            .expect("portal_calldescr after result_type change");
        assert!(
            !Arc::ptr_eq(&first, &third),
            "a different RESULT is a different get_call_descr key"
        );
        let third_cd = third
            .as_call_descr()
            .expect("portal_calldescr is a CallDescr");
        assert_eq!(third_cd.result_type(), Type::Int);
        assert!(
            third_cd.is_result_signed(),
            "Int-result portal is_result_signed is true"
        );
    }
}

/// Trait implemented by declarative `#[jit_driver]` marker types.
///
/// This provides a stable seam between proc-macro-generated driver metadata
/// and the runtime `JitDriver` orchestration layer.
pub trait DeclarativeJitDriver {
    const GREENS: &'static [&'static str];
    const REDS: &'static [&'static str];
    const NUM_VARS: usize;
    const NUM_GREENS: usize;
    const NUM_REDS: usize;
    const VIRTUALIZABLE: Option<&'static str>;

    fn descriptor(
        green_types: &[Type],
        red_types: &[Type],
    ) -> Result<JitDriverStaticData, &'static str>;

    fn green_key(values: &[i64]) -> Result<GreenKey, &'static str>;
}

/// A named entry point registered with a [`JitDriver`].
///
/// Multiple functions can share the same JitDriver and compiled loops
/// by registering additional entry points with distinct green key schemas.
/// This models the warmspot multi-entry pattern where several
/// `jit_merge_point` calls in different functions share one driver.
#[derive(Debug, Clone)]
pub struct EntryPoint {
    /// Human-readable name of this entry point (e.g., function name).
    pub name: String,
    /// warmstate.py:564 `_green_args_spec` — per-entry TYPE used by
    /// `JitCell.comparekey` / `get_uhash`. `GreenType` retains the
    /// STR / UNICODE distinction that IR `Type` collapses into `Ref`.
    pub schema: Vec<GreenType>,
}

/// `warmstate.py make_entry_point` closure captures.
struct PortalEntryCaptures {
    /// `confirm_enter_jit`; a hook installed after `register_descriptor`
    /// stays visible because this is another handle to the WarmEnterState cell.
    confirm_enter_jit_ptr: std::rc::Rc<std::cell::Cell<Option<fn(&[Value]) -> bool>>>,
    /// `jitdriver_sd.index` — `isinstance(cell, JitCell)` operand.
    jd_index: usize,
}

/// High-level JIT driver that automates the tracing lifecycle.
///
/// Wraps [`MetaInterp`] and manages symbolic state, replacing ~80 lines
/// of boilerplate in each interpreter's mainloop with two method calls:
///
/// - [`merge_point`](JitDriver::merge_point) — replaces the tracing hook
///   (`jit_merge_point` in RPython)
/// - [`back_edge`](JitDriver::back_edge) — replaces back-edge handling
///   (`can_enter_jit` in RPython)
///
/// # Type Parameter
///
/// `S` implements [`JitState`] and defines how the interpreter's live
/// state maps to/from the JIT's representation.
/// PyPy warmspot.py JitDriver equivalent.
///
/// Manages the tracing/compilation lifecycle for a single jitdriver.
/// PyPy names: JitDriver(greens=[...], reds=[...], is_recursive=True).
/// One meta-interpreter attempt: a `warmstate.py bound_reached` /
/// `compile.py _trace_and_compile_from_bridge` local on this thread.
#[repr(C)]
pub struct TraceAttempt<S: JitState> {
    /// Driver-independent prefix; the thread word points at it.
    pub header: AttemptHeader,
    pub meta: Box<MetaInterp<S::Meta>>,
    pub sym: Option<Box<S::Sym>>,
    /// pyjitpl.py reached_loop_header direct compile_trace parity.
    /// The frontend decides whether to call compile_trace(); the driver only
    /// consumes the successful result and switches back to compiled code.
    pub compile_trace_success: bool,
    /// pyjitpl.py `raise_continue_running_normally` payload for a
    /// successful close-loop edge.
    pub continue_running_normally_payload: Option<(Vec<Value>, Option<usize>)>,
    /// Whether the live bridge trace was entered at a guard's own jitcode
    /// position rather than at a merge point the blackhole walked to.
    ///
    /// The abort handling in [`JitDriver::merge_point`] skips its resume handoff
    /// for a bridge, because a bridge used to be started only after the
    /// blackhole had already resumed the interpreter. A bridge entered at the
    /// guard has had no such resume — the walk is the only thing that ran —
    /// so it needs the handoff like a fresh trace does.
    pub bridge_entered_at_guard_resume: bool,
    /// resume.py: result of rebuild_from_resumedata for bridge tracing.
    /// RPython stores this in MIFrame registers; pyre stores it here
    /// for the caller to initialize PyreSym slot-to-OpRef mapping.
    pub resume_data_result: Option<crate::jit_state::ResumeDataResult>,
    /// RPython pyjitpl.py:3101 parity: true when the current bridge
    /// traces from an exception guard (GUARD_EXCEPTION / GUARD_NO_EXCEPTION).
    /// The caller should emit SAVE_EXC_CLASS + SAVE_EXCEPTION at trace start.
    pub last_bridge_is_exception_guard: bool,
    /// Whether this session's bridge attempt was declined, or had no target to
    /// close against -- the session PHASE, as distinct from the resumekey CLASS
    /// that `MetaInterp::bridge_info` carries.
    ///
    /// Upstream needs no such flag: `reached_loop_header`
    /// (pyjitpl.py) re-attempts `compile_trace` on every loop-header
    /// visit while `not self.partial_trace`, and never writes `self.resumekey`
    /// outside session start (pyjitpl.py / 2939). majit latches the
    /// declined attempt instead, so the latch needs storage of its own --
    /// clearing `bridge_info` to express it also destroys the class that
    /// `compile.py resumekey.compile_and_attach` dispatches on.
    pub bridge_attempt_declined: bool,
    /// Pushed by [`JitDriver::park_nested_trace`]; popped by
    /// [`JitDriver::restore_nested_trace`]. A base attempt is false.
    nested: bool,
    pub prev_live: *mut TraceAttempt<S>,
    pub next_live: *mut TraceAttempt<S>,
    live_head: *mut *mut TraceAttempt<S>,
    /// Snapshot of `meta.staticdata.liveness_info`, refreshed only when
    /// `(identity, generation)` changes so guard-failure resume borrows
    /// `&[u8]` directly without taking `SharedLiveness`'s RwLock or
    /// cloning/dropping an `Arc` (`pyjitpl.py MetaInterpStaticData.liveness_info`).
    liveness_cache: crate::pyjitpl::LivenessCache,
}

/// Prefix shared by every `TraceAttempt<S>`, whatever its driver.
///
/// `warmstate.py bound_reached` keeps each MetaInterp as a local on the
/// thread's stack; attempts of different jitdrivers interleave there. The
/// thread word heads one chain through `outer`, innermost first, and each
/// driver reads its own innermost attempt off that chain.
#[repr(C)]
pub struct AttemptHeader {
    /// First word: thread-exit hook. `threadlocal.rs` reads it as
    /// `unsafe fn(*mut u8)` and drops this thread's chain.
    release_this_thread: unsafe fn(*mut u8),
    /// Drops this one attempt (live-list unlink plus `Box` drop).
    release_one: unsafe fn(*mut AttemptHeader),
    /// The next attempt out on this thread, of any driver; null at the bottom.
    pub outer: *mut AttemptHeader,
    /// Identity of the `JitDriver` that linked this attempt: the address of
    /// its boxed live-attempt list, which stays put when the driver value
    /// moves. Compared on the `attempt()` fast path so a GilCell read is not
    /// required per access.
    owner: *const (),
    /// The linking thread's current-attempt word, which heads the chain this
    /// attempt sits on. A driver dropped on another thread unlinks the
    /// attempt through it.
    chain_word: *mut usize,
}

pub struct JitDriver<S: JitState> {
    /// Shared handles `MetaInterp::new_for_attempt` copies onto each thread's
    /// attempt. Never the MetaInterp a thread traces with (`warmstate.py`
    /// `bound_reached` constructs a local).
    meta_shared: Box<MetaInterp<S::Meta>>,
    /// Process-wide list of live attempts. Boxed so the GilCell address is
    /// stable across a `JitDriver` move (`build_jit_driver_pair` publishes a
    /// local). Mutated only inside short methods that cannot run Python,
    /// release the GIL, or re-enter the JIT.
    live_attempts: Box<majit_gc::rgil::GilCell<*mut TraceAttempt<S>>>,
    descriptor: Option<JitDriverStaticData>,
    /// Memoized [`Self::driver_descriptor_for`] answer.
    ///
    /// `warmspot.py make_driverhook_graphs` builds each
    /// `JitDriverStaticData` once at translation time and stores it in
    /// `metainterp_sd.jitdrivers_sd`; every runtime path then reads that one
    /// object. Here the answer was rebuilt on each consultation instead —
    /// either by cloning `descriptor` or by calling `JitState::driver_descriptor`
    /// — which allocates the `vars` Vec plus one `String` per variable and frees
    /// them again. Entering compiled code consults it, so a call-heavy program
    /// paid that malloc/free pair per entry.
    ///
    /// The outer `Option` is "already resolved", the inner one is the answer.
    /// Both producers are configuration-time constants: `descriptor` is only
    /// written by `declare_schema`, `declare_schema_typed` and
    /// `register_descriptor` (each of which clears this cache), and no
    /// `JitState::driver_descriptor` implementation reads its `meta` argument.
    descriptor_cache: Option<Option<std::sync::Arc<JitDriverStaticData>>>,
    /// Identity reds the lowerer lists on `jit_merge_point` after the
    /// named portal reds (`identity_slot_registers`). A plain `[int]` is
    /// ptr then len. Not `JitDriverStaticData::vars`: those
    /// are the portal-runner arguments (`warmspot.py`
    /// `cpu.calldescrof(portal_runner)`). `(int, ref, float)`.
    merge_point_identity_reds: (usize, usize, usize),
    /// Additional entry points sharing this driver's compiled loops.
    entry_points: Vec<EntryPoint>,
    /// PyPy JitDriver(is_recursive=True): enables max_unroll_recursion
    /// for recursive portal calls (pyjitpl.py _opimpl_recursive_call).
    is_recursive: bool,
    /// Opt-in for reds that live on the thread stack. Copied onto the
    /// registered [`JitDriverStaticData`] at `register_descriptor`.
    stack_resident_reds: bool,
    /// Driver-shared `Assembler`: holds the
    /// `all_liveness` payload (`assembler.py:30`) populated incrementally
    /// by `__JitMeta::install_canonical_liveness` (canonical entry) and
    /// each per-pc JitCode build (per-marker triples via
    /// `JitCodeBuilder::finalize_liveness`).
    ///
    /// The Mutex serialises factory invocations from blackhole resume
    /// callers; in practice tracing/resume run single-threaded for the
    /// state-field JIT consumer, so contention is negligible.
    ///
    /// Snapshot contract: factory calls that can append distinct
    /// liveness entries must run before tracing starts, followed by
    /// `sync_liveness_info_from_shared_asm()`.  This preserves PyPy's
    /// `make_jitcodes() -> finish_setup()` order while keeping
    /// `MetaInterpStaticData.liveness_info` immutable during tracing.
    shared_asm: std::sync::Arc<parking_lot::Mutex<majit_jitcode::codewriter::assembler::Assembler>>,
    /// resume.py:1367 — CPU allocation backend for virtual materialization
    /// during blackhole resume. Registered by the embedding interpreter at
    /// startup.
    blackhole_allocator: Option<Box<dyn crate::resume::BlackholeAllocator + Send>>,
    /// warmspot.py handle_jitexception parity: portal runner callback.
    /// Called when ContinueRunningNormally is raised at a recursive portal
    /// jtransform.py `portal_jd.index` — the `jitdrivers_sd` slot this
    /// driver's portal occupies. `call.py:147 jd.mainjitcode` holds the portal
    /// JitCode itself, so this driver stores only the slot; `None` until
    /// `register_dispatch_jitcode` runs.
    portal_jd_index: Option<usize>,
    /// This driver's payload for the process-global `frame_value_count` store,
    /// built once by `register_dispatch_jitcode`. `None` until then.
    state_field_fvc: Option<StateFieldFvcData>,
    /// Portal `JitState::state_field_layout`, seeded once on first
    /// `resume_in_blackhole`. Copied onto the builder so
    /// `blackhole_from_resumedata` does not walk the chain per failure.
    state_field_layout: crate::blackhole::StateFieldLayout,
    /// `warmstate.py make_entry_point` closure captures.
    portal_entry: PortalEntryCaptures,
    /// Reusable buffers for the compiled-entry argument walk.
    ///
    /// `warmstate.py execute_assembler` builds the entry arguments
    /// with no allocation at all: the reds are already unboxed locals, and
    /// `func_execute_token` writes them straight into the jitframe the backend
    /// owns. Here the same walk minted a fresh `Vec` per entry — one for the
    /// raw live values, one for their types, one for the typed pair, and one
    /// more for each virtualizable box list — so a call-heavy program paid
    /// several malloc/free pairs per entry for buffers whose shape is fixed by
    /// the compiled artifact and therefore identical on every call.
    ///
    /// The driver outlives every entry through it, so the buffers are cleared
    /// and refilled rather than reallocated; after the first entry their
    /// capacity already covers the artifact's inputarg count. Same motivation
    /// as [`Self::descriptor_cache`], one layer further in.
    ///
    /// One set is enough even though a compiled run can re-enter the driver:
    /// the taker holds its buffers as a local for the whole entry, so a nested
    /// entry finds this slot empty and starts from fresh ones. Nesting
    /// therefore costs what it costs today and never aliases; only the
    /// outermost entry's buffers survive to be reused.
    ///
    /// Held behind a pointer because the hand-out and the hand-back are moves:
    /// the struct is five `Vec` headers, so an inline slot moved a hundred and
    /// twenty bytes out of this field and the same back into it on every entry,
    /// for buffers whose contents never move at all. `None` is the window
    /// between the two, which is what a nested entry finds.
    entry_scratch: Option<Box<EntryScratch>>,
    /// Machine-word projection of one guard exit's typed deadframe values.
    /// Kept separate from `entry_scratch`: bridge tracing can re-enter this
    /// driver while the outer guard is still consuming these words, and that
    /// nested entry should still be able to reuse the ordinary entry buffers.
    exit_raw_scratch: Option<Vec<i64>>,
}

unsafe fn release_thread_trace_attempt_chain(raw: *mut u8) {
    let mut current = raw as *mut AttemptHeader;
    while !current.is_null() {
        let outer = unsafe { (*current).outer };
        let release_one = unsafe { (*current).release_one };
        unsafe { release_one(current) };
        current = outer;
    }
    majit_gc::threadlocal::clear_current_trace_attempt();
}

unsafe fn release_one_trace_attempt<S: JitState>(header: *mut AttemptHeader) {
    let ptr = header as *mut TraceAttempt<S>;
    unsafe { unlink_live_attempt(ptr) };
    unsafe { drop(Box::from_raw(ptr)) };
}

/// Remove `target` from the chain of the thread that linked it, without
/// dropping it. That thread is this one or one parked outside the GIL.
unsafe fn splice_out_of_thread_chain(target: *mut AttemptHeader) {
    let chain_word = unsafe { (*target).chain_word };
    let head = unsafe { *chain_word } as *mut AttemptHeader;
    if head == target {
        unsafe { *chain_word = (*target).outer as usize };
        return;
    }
    let mut p = head;
    while !p.is_null() {
        let next = unsafe { (*p).outer };
        if next == target {
            unsafe { (*p).outer = (*target).outer };
            return;
        }
        p = next;
    }
}

unsafe fn unlink_live_attempt<S: JitState>(ptr: *mut TraceAttempt<S>) {
    // GilCell mutation; this scope must not run Python, release the GIL, or re-enter the JIT.
    let prev = unsafe { (*ptr).prev_live };
    let next = unsafe { (*ptr).next_live };
    let head = unsafe { (*ptr).live_head };
    if !prev.is_null() {
        unsafe { (*prev).next_live = next };
    } else if !head.is_null() {
        unsafe { *head = next };
    }
    if !next.is_null() {
        unsafe { (*next).prev_live = prev };
    }
    unsafe {
        (*ptr).prev_live = std::ptr::null_mut();
        (*ptr).next_live = std::ptr::null_mut();
    }
}

impl<S: JitState> TraceAttempt<S> {
    fn new_empty(
        meta: Box<MetaInterp<S::Meta>>,
        live_head: *mut *mut TraceAttempt<S>,
        owner: *const (),
    ) -> Box<Self> {
        Box::new(Self {
            header: AttemptHeader {
                release_this_thread: release_thread_trace_attempt_chain,
                release_one: release_one_trace_attempt::<S>,
                outer: std::ptr::null_mut(),
                owner,
                chain_word: std::ptr::null_mut(),
            },
            meta,
            sym: None,
            compile_trace_success: false,
            continue_running_normally_payload: None,
            bridge_entered_at_guard_resume: false,
            resume_data_result: None,
            last_bridge_is_exception_guard: false,
            bridge_attempt_declined: false,
            nested: false,
            prev_live: std::ptr::null_mut(),
            next_live: std::ptr::null_mut(),
            live_head,
            liveness_cache: crate::pyjitpl::LivenessCache::default(),
        })
    }
}

/// The virtualizable `warmstate.py execute_assembler` holds in
/// `virtualizable = args[index_of_virtualizable]` across
/// `func_execute_token`.
///
/// That local is a GCREF, so the GC transformer rewrites it when the
/// nursery moves. `sync_before` retargets the trace context's own root at
/// the callee frame; this value is what still names the outer frame until
/// `restore_trace_vable_ptr`. Absent (`present == false`) is "no recording
/// context", and is distinct from a present null: only the absent value
/// clears the array lengths.
struct SavedVablePtr {
    present: bool,
    raw: *const u8,
    root: Option<majit_gc::shadow_stack::OwnerRootGuard>,
}

impl SavedVablePtr {
    /// No recording context (`present == false`).
    #[inline(always)]
    fn absent() -> Self {
        Self {
            present: false,
            raw: std::ptr::null(),
            root: None,
        }
    }

    #[inline(always)]
    fn from_optional(ptr: Option<*const u8>) -> Self {
        match ptr {
            None => Self::absent(),
            Some(ptr) => Self::from_present(ptr),
        }
    }

    #[inline(never)]
    fn from_present(ptr: *const u8) -> Self {
        if ptr.is_null() {
            return Self {
                present: true,
                raw: std::ptr::null(),
                root: None,
            };
        }
        // Same snap `TraceCtx::set_virtualizable_heap_ptr` performs before
        // it plants. A from-space stub that is still intact yields the
        // forwarded object; the owner slot is what survives once the
        // nursery reuses that address.
        let addr = majit_gc::gc_current_object_address(ptr as usize);
        let root =
            if majit_gc::gc_owns_object(addr) && majit_gc::shadow_stack::mutator_is_registered() {
                Some(majit_gc::shadow_stack::OwnerRootGuard::new(
                    majit_ir::GcRef(addr),
                ))
            } else {
                None
            };
        Self {
            present: true,
            raw: addr as *const u8,
            root,
        }
    }

    /// The address the guard holds now.
    ///
    /// Not inlined. `execute_assembler` reloads `virtualizable` after
    /// `func_execute_token` because the GC transformer rewrote that local.
    /// The word captured before the call is from-space once the nursery
    /// has been reused, so this read stays on the far side of that call.
    #[inline(never)]
    fn current(&self) -> Option<*const u8> {
        if !self.present {
            return None;
        }
        if let Some(root) = &self.root {
            return Some(root.get().0 as *const u8);
        }
        if self.raw.is_null() {
            return Some(std::ptr::null());
        }
        Some(majit_gc::gc_current_object_address(self.raw as usize) as *const u8)
    }
}

impl<S: JitState> JitDriver<S> {
    /// This thread's current attempt. Allocates the base attempt from the
    /// driver's shared handles when the thread word is 0.
    #[inline(always)]
    pub fn attempt(&self) -> &mut TraceAttempt<S> {
        unsafe { &mut *self.ensure_attempt() }
    }

    fn live_head_ptr(&self) -> *mut *mut TraceAttempt<S> {
        // GilCell read; this scope must not run Python, release the GIL, or re-enter the JIT.
        self.live_attempts.get()
    }

    #[inline(always)]
    fn owner_id(&self) -> *const () {
        &*self.live_attempts as *const majit_gc::rgil::GilCell<*mut TraceAttempt<S>> as *const ()
    }

    #[inline(always)]
    fn ensure_attempt(&self) -> *mut TraceAttempt<S> {
        let current = majit_gc::threadlocal::current_trace_attempt();
        if current != 0 {
            let header = current as *mut AttemptHeader;
            if unsafe { (*header).owner == self.owner_id() } {
                return current as *mut TraceAttempt<S>;
            }
        }
        self.ensure_attempt_slow()
    }

    /// This driver's innermost attempt on this thread, or null. Does not
    /// allocate the base attempt.
    #[inline(always)]
    fn current_attempt_ptr_or_null(&self) -> *mut TraceAttempt<S> {
        let current = majit_gc::threadlocal::current_trace_attempt();
        if current == 0 {
            return std::ptr::null_mut();
        }
        let header = current as *mut AttemptHeader;
        if unsafe { (*header).owner == self.owner_id() } {
            return current as *mut TraceAttempt<S>;
        }
        self.find_own_attempt()
    }

    /// Walk this thread's chain for the innermost attempt this driver owns.
    /// An attempt another driver's attempt encloses stays where it is
    /// (`warmstate.py bound_reached` locals of two jitdrivers on one stack).
    #[inline(never)]
    fn find_own_attempt(&self) -> *mut TraceAttempt<S> {
        let owner = self.owner_id();
        let mut p = majit_gc::threadlocal::current_trace_attempt() as *mut AttemptHeader;
        while !p.is_null() {
            if unsafe { (*p).owner == owner } {
                return p as *mut TraceAttempt<S>;
            }
            p = unsafe { (*p).outer };
        }
        std::ptr::null_mut()
    }

    #[inline(never)]
    fn ensure_attempt_slow(&self) -> *mut TraceAttempt<S> {
        let own = self.find_own_attempt();
        if !own.is_null() {
            return own;
        }
        let meta = Box::new(self.meta_shared.new_for_attempt());
        let mut boxed = TraceAttempt::new_empty(meta, self.live_head_ptr(), self.owner_id());
        boxed.header.outer = majit_gc::threadlocal::current_trace_attempt() as *mut AttemptHeader;
        boxed.header.chain_word = majit_gc::threadlocal::current_trace_attempt_addr();
        let ptr = Box::into_raw(boxed);
        self.link_live(ptr);
        majit_gc::threadlocal::set_current_trace_attempt(ptr as usize);
        ptr
    }

    fn link_live(&self, ptr: *mut TraceAttempt<S>) {
        // GilCell mutation; this scope must not run Python, release the GIL, or re-enter the JIT.
        let head_cell = self.live_attempts.get();
        let head = unsafe { *head_cell };
        unsafe {
            (*ptr).prev_live = std::ptr::null_mut();
            (*ptr).next_live = head;
            (*ptr).live_head = head_cell;
            if !head.is_null() {
                (*head).prev_live = ptr;
            }
            *head_cell = ptr;
        }
    }

    fn for_each_live_attempt(&self, mut f: impl FnMut(&mut TraceAttempt<S>)) {
        // GilCell read; this scope must not run Python, release the GIL, or re-enter the JIT.
        let mut p = unsafe { *self.live_attempts.get() };
        while !p.is_null() {
            let next = unsafe { (*p).next_live };
            f(unsafe { &mut *p });
            p = next;
        }
    }

    /// Free this driver's attempts on this thread's chain, leaving other
    /// drivers' attempts linked. Called from thread-exit and tests.
    pub fn release_thread_attempts(&mut self) {
        loop {
            let own = self.find_own_attempt();
            if own.is_null() {
                return;
            }
            unsafe {
                splice_out_of_thread_chain(own as *mut AttemptHeader);
                release_one_trace_attempt::<S>(own as *mut AttemptHeader);
            }
        }
    }

    /// Drop this thread's base attempt when it holds no recorder.
    ///
    /// `warmstate.py bound_reached` / `compile.py
    /// _trace_and_compile_from_bridge` drop the MetaInterp local when the
    /// attempt returns. Nested park leaves an idle base on the thread word;
    /// compiled run then has nothing for the extra-root walkers to visit.
    pub fn drop_idle_base_attempt(&mut self) {
        let current = self.current_attempt_ptr_or_null();
        if current.is_null() {
            return;
        }
        let drop = unsafe {
            !(*current).nested
                && (*current).meta.tracing.is_none()
                && !(*current).meta.has_live_metainterp_attempt()
        };
        if !drop {
            return;
        }
        unsafe {
            splice_out_of_thread_chain(current as *mut AttemptHeader);
            release_one_trace_attempt::<S>(current as *mut AttemptHeader);
        }
    }

    /// `warmstate.py` `bound_reached` / `compile.py
    /// _trace_and_compile_from_bridge`: install a fresh `MetaInterp` for the
    /// new attempt and suspend the complete outer object.
    pub fn park_nested_trace(&mut self) {
        let enclosing = self.ensure_attempt();
        let nested_meta = Box::new(unsafe { (*enclosing).meta.new_for_attempt() });
        let mut nested =
            TraceAttempt::new_empty(nested_meta, self.live_head_ptr(), self.owner_id());
        nested.nested = true;
        nested.header.outer = majit_gc::threadlocal::current_trace_attempt() as *mut AttemptHeader;
        nested.header.chain_word = majit_gc::threadlocal::current_trace_attempt_addr();
        let ptr = Box::into_raw(nested);
        self.link_live(ptr);
        majit_gc::threadlocal::set_current_trace_attempt(ptr as usize);
    }

    /// Restore the outer attempt parked by [`Self::park_nested_trace`].
    pub fn restore_nested_trace(&mut self) {
        let current = self.current_attempt_ptr_or_null();
        if current.is_null() || unsafe { !(*current).nested } {
            return;
        }
        unsafe {
            splice_out_of_thread_chain(current as *mut AttemptHeader);
            release_one_trace_attempt::<S>(current as *mut AttemptHeader);
        }
    }

    /// `warmstate.py bound_reached` finally: `cell.flags &= ~JC_TRACING`
    /// on the cell the attempt marked, then drop the attempt's History.
    /// Nested `park_nested_trace` state is not touched.
    pub fn close_bound_reached_attempt(&mut self, cell: &BaseJitCell) {
        cell.flags.set(cell.flags.get() & !JcFlags::JC_TRACING);
        let attempt = self.attempt();
        attempt.meta.discard_unfinished_compile_and_run_once();
        attempt.sym = None;
    }
}

/// Take the GIL for a live-list mutation when this thread does not already
/// hold it (`JitDriver` drop and thread-exit). No-op before `rgil::allocate`
/// and when this thread already owns the word; the GIL is not recursive.
fn live_list_gil_guard() -> Option<majit_gc::rgil::GilGuard> {
    if !majit_gc::rgil::gil_is_initialized() || majit_gc::rgil::am_i_holding_the_gil() {
        None
    } else {
        Some(majit_gc::rgil::GilGuard::acquire())
    }
}

impl<S: JitState> Drop for JitDriver<S> {
    fn drop(&mut self) {
        // GilCell mutation; this scope must not run Python, release the GIL, or re-enter the JIT.
        let _gil = live_list_gil_guard();
        let mut p = unsafe { *self.live_attempts.get() };
        unsafe { *self.live_attempts.get() = std::ptr::null_mut() };
        while !p.is_null() {
            let next = unsafe { (*p).next_live };
            // The attempt can sit on this thread's chain or on a thread
            // parked outside the GIL, with another driver's attempts around
            // it; unlink it from whichever chain linked it.
            unsafe { splice_out_of_thread_chain(p as *mut AttemptHeader) };
            unsafe { drop(Box::from_raw(p)) };
            p = next;
        }
    }
}

/// Per-entry scratch owned by [`JitDriver`]; see [`JitDriver::entry_scratch`].
#[derive(Default)]
struct EntryScratch {
    /// The typed live values handed to the backend as the entry's inputargs.
    live_values: Vec<Value>,
    /// `JitState::extract_live` output, before it is paired with its types.
    raw: Vec<i64>,
    /// `JitState::live_value_types` output.
    types: Vec<Type>,
    /// `JitState::export_virtualizable_boxes_into` field output, in
    /// `VirtualizableInfo::read_boxes` order.
    vable_boxes: Vec<i64>,
    /// `JitState::export_virtualizable_boxes_into` per-array lengths.
    vable_lengths: Vec<usize>,
}

impl EntryScratch {
    /// Drop the previous entry's typed buffers.
    ///
    /// `execute_assembler`'s raw path writes only the unspecialized red words,
    /// so [`JitDriver::take_entry_scratch_raw`] leaves these alone. A fill of
    /// `live_values`, `types`, `vable_boxes` or `vable_lengths` clears them
    /// first; `raw` is not touched here.
    fn clear_typed(&mut self) {
        self.live_values.clear();
        self.types.clear();
        self.vable_boxes.clear();
        self.vable_lengths.clear();
    }
}

thread_local! {
    /// Publication of the state-field JIT's flat jitcode registry + packed
    /// liveness, read by the stateless global `frame_value_count` callback
    /// below. `resume.py` decodes through the resuming metainterp's own
    /// `staticdata.jitcodes`; this slot names the driver whose metainterp
    /// the calling thread is tracing or resuming, which is that thread's
    /// execution state. Each thread republishes at its own trace entry and
    /// reads only its own publication, so another thread's entry during a
    /// GIL release cannot redirect a decode in flight.
    static STATE_FIELD_FVC: std::cell::RefCell<Option<StateFieldFvcData>> =
        const { std::cell::RefCell::new(None) };
}

/// Identity stamped on each driver's publication so a thread can tell whose
/// store it currently holds. Non-zero; `0` is never handed out.
static STATE_FIELD_FVC_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// One driver's contribution to the per-thread store, assembled once at
/// `register_dispatch_jitcode` so re-publishing costs three refcount bumps
/// rather than cloning the registry and the liveness buffer.
#[derive(Clone)]
struct StateFieldFvcData {
    /// Which driver built this. Compared against the current store to
    /// skip a redundant install.
    epoch: u64,
    jitcodes: std::sync::Arc<Vec<std::sync::Arc<crate::jitcode::JitCode>>>,
    all_liveness: std::sync::Arc<Vec<u8>>,
    op_live: u8,
}

/// resume.py:1050/1338 `jitcode = metainterp_sd.jitcodes[jitcode_pos]` parity
/// for the state-field JIT compile-time multi-frame decode
/// (`rebuild_from_numbering`). Resolves each frame's jitcode STATELESSLY from
/// the flat global registry by its self-describing absolute index, then
/// derives the per-frame box count from that jitcode's liveness at pc
/// (jitcode.py `enumerate_vars` → `length_i + length_r + length_f`).
/// Structural mirror of `pyre-jit-trace::state::frame_value_count_at`.
fn state_field_frame_value_count(jitcode_index: i32, pc: i32) -> usize {
    STATE_FIELD_FVC.with(|cell| {
        let data = cell.borrow();
        let Some(data) = data.as_ref() else {
            return 0;
        };
        // A negative index or pc is not a registry slot. `as usize`
        // wraps it and `get_live_vars_info` then reads another frame's
        // liveness.
        let Some(index) = usize::try_from(jitcode_index).ok() else {
            return 0;
        };
        let Some(resolved_pc) = usize::try_from(pc).ok() else {
            return 0;
        };
        let Some(jc) = data.jitcodes.get(index) else {
            return 0;
        };
        let off = jc.get_live_vars_info(resolved_pc, data.op_live);
        let all_liveness = &data.all_liveness;
        if off + 2 < all_liveness.len() {
            all_liveness[off] as usize
                + all_liveness[off + 1] as usize
                + all_liveness[off + 2] as usize
        } else {
            0
        }
    })
}

/// Epoch of the calling thread's state-field store, or `0`
/// when no driver has published on it yet. Diagnostic for the single-slot
/// store described on [`JitDriver::republish_state_field_fvc`].
#[doc(hidden)]
pub fn current_state_field_fvc_epoch() -> u64 {
    STATE_FIELD_FVC.with(|cell| cell.borrow().as_ref().map_or(0, |data| data.epoch))
}

/// Publish the driver's flat jitcode registry + packed liveness for the
/// stateless global `frame_value_count` decode. The cranelift backend
/// reads the callback via `get_frame_value_count_fn`. Registers the
/// callback once (process-global slot), then
/// refreshes the calling thread's payload for the installing driver — but only
/// when the store does not already hold that driver's data, so the
/// trace-entry calls that keep it honest cost one `u64` compare.
fn install_state_field_fvc(data: &StateFieldFvcData) {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        majit_ir::resumedata::set_frame_value_count_fn(state_field_frame_value_count);
    });
    STATE_FIELD_FVC.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().is_some_and(|held| held.epoch == data.epoch) {
            return;
        }
        *slot = Some(data.clone());
    });
}

/// Why [`JitDriver::bridge_from_guard_resume_position`] gave the guard's own
/// position up and handed the failure to the blackhole arm instead.
///
/// Its ladder runs before the walk and every rung ends in the same
/// `abort_trace`, which is counted under one `Counters.ABORT_*` id that the
/// unclassified default also uses. The rung is therefore only knowable at the
/// point it is chosen; carrying it out of the closure is what lets
/// [`Self::diag_slot`] tally each one separately.
#[derive(Clone, Copy)]
enum GuardResumeDecline {
    /// No rebuilt resume data, no frame in it, no position to convert, or no
    /// live trace session to seed — there is nothing to enter at.
    NoResumeState,
    /// The frame names a jitcode other than the dispatch one. A position is an
    /// offset into the jitcode the frame NAMES, so entering a different one
    /// there lands mid-instruction in unrelated code.
    ForeignJitcode,
    /// The applying reader met a write it has no applying twin for, so the
    /// trace records a store the heap did not receive.
    ReplayIncomplete,
    /// The register-index count and the rebuilt-value count disagree, so the
    /// two sides read different liveness and no per-register pairing off them
    /// is trustworthy.
    RegCountMismatch,
    /// A live register holds a virtual, which has no concrete value, or nothing
    /// at all. The walk executes, so a register it cannot read a value out of
    /// is not one it can run past.
    UnreadableRegister,
    /// A section names a `jitcode_index` the flat registry does not hand out.
    /// `resume.py:1051` indexes that registry directly, so an index outside it
    /// names no code to enter.
    UnregisteredJitcode,
    /// A section below the top is suspended somewhere that is not the far side
    /// of a `BC_INLINE_CALL`, so nothing there says which callee it is waiting
    /// on or which register takes the result.
    NoInlineCallSite,
    /// The call site's `j` operand does not resolve to a JitCode, so the frame
    /// stacked on top of it is not the one the bytecode names.
    CallSiteNotAJitcode,
    /// The call site names a different callee than the section actually stacked
    /// on it, so the two descriptions of the same call stack disagree.
    CallSiteCalleeMismatch,
    /// The callee ends in a typed return but the call that pushed it has no
    /// slot of that kind, so the pop would have nowhere to put the result.
    CalleeReturnSlotMismatch,
}

impl GuardResumeDecline {
    /// The `MC_DIAG` slot this rung is tallied in.
    const fn diag_slot(self) -> usize {
        match self {
            GuardResumeDecline::NoResumeState => 83,
            GuardResumeDecline::ForeignJitcode => 84,
            GuardResumeDecline::ReplayIncomplete => 85,
            GuardResumeDecline::RegCountMismatch => 86,
            GuardResumeDecline::UnreadableRegister => 87,
            GuardResumeDecline::UnregisteredJitcode => 88,
            GuardResumeDecline::NoInlineCallSite => 89,
            GuardResumeDecline::CallSiteNotAJitcode => 90,
            GuardResumeDecline::CallSiteCalleeMismatch => 91,
            GuardResumeDecline::CalleeReturnSlotMismatch => 92,
        }
    }

    /// The same rung, for the log line that names it without a slot legend.
    const fn label(self) -> &'static str {
        crate::MC_DIAG_LABELS[self.diag_slot()]
    }
}

impl From<crate::jitcode::InlineResumeSiteError> for GuardResumeDecline {
    fn from(err: crate::jitcode::InlineResumeSiteError) -> Self {
        match err {
            crate::jitcode::InlineResumeSiteError::NoInlineCallSite => {
                GuardResumeDecline::NoInlineCallSite
            }
            crate::jitcode::InlineResumeSiteError::CallSiteNotAJitcode => {
                GuardResumeDecline::CallSiteNotAJitcode
            }
            crate::jitcode::InlineResumeSiteError::CallSiteCalleeMismatch => {
                GuardResumeDecline::CallSiteCalleeMismatch
            }
            crate::jitcode::InlineResumeSiteError::CalleeReturnSlotMismatch => {
                GuardResumeDecline::CalleeReturnSlotMismatch
            }
        }
    }
}

impl<S: JitState> crate::jit::JitParameterTarget for JitDriver<S> {
    fn set_param(&mut self, name: &str, value: i64) -> Result<(), crate::jit::JitHintError> {
        // warmstate.py JitCounter.compute_threshold: nonpositive thresholds
        // disable counting. The public driver setter takes unsigned values.
        let value = match name {
            "threshold" | "function_threshold" | "trace_eagerness" => value.max(0),
            _ => value,
        };
        self.set_param(name, value);
        Ok(())
    }

    fn set_param_enable_opts(&mut self, value: &str) {
        self.set_param_enable_opts(value);
    }
}

/// Answer of [`JitDriver::enter_compiled_function_entry`].
enum SteadyCompiledEntry {
    /// No compiled token for this hash. The cold door still runs.
    Miss,
    /// This call is finished. `None` is a decline, `Some` a resume pc.
    Done(Option<usize>),
}

/// Answer of [`JitDriver::function_entry_runner`].
///
/// `warmspot.py ll_portal_runner` calls `maybe_compile_and_run` before the
/// portal body. `warmstate.py execute_assembler` returns a
/// `DoneWithThisFrameDescrInt` / `DoneWithThisFrameDescrRef` result straight
/// out of that runner. [`FunctionEntryRunner::Finished`] is that word (an
/// int, or a ref address stored as `i64`). [`FunctionEntryRunner::Resume`]
/// and [`FunctionEntryRunner::Run`] still enter the portal body; those arms
/// keep the finish latch the inline door drains.
pub enum FunctionEntryRunner {
    Finished(i64),
    Resume(usize),
    Run,
}

fn map_runner_resume(resume: Option<usize>) -> FunctionEntryRunner {
    match resume {
        Some(pc) => FunctionEntryRunner::Resume(pc),
        None => FunctionEntryRunner::Run,
    }
}

/// Greens a door already holding `live` should compare.
///
/// `GreenRefPin::reload` rewrites Ref slots in `live.values`; those bits
/// are the `*greenargs` `warmstate.py maybe_compile_and_run` walks with
/// `JitCell.comparekey`. Types come from the caller (`G::TYPES`) when
/// supplied, else `live.types`.
#[inline(always)]
fn live_or_passed_greenargs<'a>(
    live: Option<&'a majit_ir::GreenKey>,
    greenargs: Option<(&'a [i64], &'a [GreenType])>,
) -> Option<(&'a [i64], &'a [GreenType])> {
    match live {
        Some(live) => Some((
            live.values.as_slice(),
            greenargs.map_or(live.types.as_slice(), |(_, types)| types),
        )),
        None => greenargs,
    }
}

fn door_ref_pin<St: JitState>(
    _state: &St,
    values: &[i64],
    types: &[GreenType],
    caller_pin_save: Option<usize>,
) -> crate::warmstate::GreenRefPin {
    // Always adopt the caller's pin: `green_key_expr` pushed every Ref
    // green before `green_uhash_step`. Re-pinning `values` would copy a
    // pointer taken before that collecting call (`gctransform/shadowstack.py`).
    if let Some(save) = caller_pin_save {
        crate::warmstate::GreenRefPin::adopt(save)
    } else {
        crate::warmstate::GreenRefPin::pin_slices(values, types)
    }
}

/// `warmstate.py` `maybe_compile_and_run` before it builds assembler args.
///
/// [`BackEdgeWarmth::Interpret`] is the not-found arm after `jitcounter.tick`
/// returned false: no cell install, no descriptor, no live-value list.
/// [`BackEdgeWarmth::Trace`] is that same tick returning true; the counter is
/// already reset, so the caller publishes live values and calls
/// [`JitDriver::commit_back_edge_trace`] without ticking again.
/// [`BackEdgeWarmth::Full`] is every arm that continues past the cheap lookup
/// (a compiled token, a chain, a dead token, `JC_DONT_TRACE_HERE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackEdgeWarmth {
    Interpret,
    Trace,
    Full,
}

enum DoorLookup {
    /// Handled on the door (tick, tracing start, or nothing to do).
    Handled(Option<usize>),
    /// `EnterJitAssembler(procedure_token, ...)`.
    Enter {
        cell_key: u64,
        token: std::sync::Arc<majit_backend::JitCellToken>,
    },
    /// Continue into `back_edge_internal`, which resolves the cell itself.
    Occupied,
}

impl<S: JitState> JitDriver<S> {
    /// Create a new JitDriver with the given hot-counting threshold.
    pub fn new(threshold: u32) -> Self {
        let mut meta = MetaInterp::new(threshold);
        // `warmspot.py` sets `jd.result_type` from the portal return kind
        // once, when the driver is built. A state with no `FinishReturn`
        // leaves the `Type::Ref` `MetaInterp::new` starts from.
        if let Some(tp) = S::PORTAL_RESULT_TYPE {
            meta.set_result_type(tp);
        }
        if let Some(info) = S::__build_virtualizable_info() {
            meta.set_virtualizable_info(info);
        }
        JitDriver {
            meta_shared: Box::new(meta),
            live_attempts: Box::new(majit_gc::rgil::GilCell::new(std::ptr::null_mut())),
            descriptor: None,
            descriptor_cache: None,
            merge_point_identity_reds: (0, 0, 0),
            entry_points: Vec::new(),
            is_recursive: false,
            stack_resident_reds: false,
            // resume.py `allocate_with_vtable` must return an object.
            // `NullAllocator` leaves a virtual ref as 0, so a vable slot
            // that held one is not a live box after the guard.
            blackhole_allocator: Some(Box::new(crate::resume::LlmodelBlackholeAllocator)),
            portal_jd_index: None,
            state_field_fvc: None,
            state_field_layout: crate::blackhole::StateFieldLayout::default(),
            portal_entry: PortalEntryCaptures {
                confirm_enter_jit_ptr: std::rc::Rc::new(std::cell::Cell::new(None)),
                jd_index: 0,
            },
            entry_scratch: Some(Box::default()),
            exit_raw_scratch: Some(Vec::new()),
            #[expect(
                clippy::arc_with_non_send_sync,
                reason = "Arc preserves shared JitCode/descriptor identity across compiled artifacts; the non-Send translator payload is confined to the single-threaded build phase and is never transferred between threads"
            )]
            shared_asm: std::sync::Arc::new(parking_lot::Mutex::new(
                majit_jitcode::codewriter::assembler::Assembler::new(),
            )),
        }
    }

    /// Borrow the driver-shared `Assembler` mutex
    /// so macro-emitted install/prebuild paths can append dispatch and
    /// embedded sub-JitCode liveness entries into a single `all_liveness`
    /// table before `staticdata.liveness_info` is snapshotted.
    ///
    /// Returned `Arc<Mutex<...>>` is cheap to clone; clones share the
    /// same underlying mutex.
    pub fn shared_asm(
        &self,
    ) -> std::sync::Arc<parking_lot::Mutex<majit_jitcode::codewriter::assembler::Assembler>> {
        self.shared_asm.clone()
    }

    /// Copy `shared_asm`'s `all_liveness` byte
    /// stream into `staticdata.liveness_info`, mirroring
    /// `pyjitpl.py MetaInterpStaticData.finish_setup self.liveness_info = "".join(asm.all_liveness)`.
    ///
    /// Must run while `staticdata` Arc is uniquely owned (i.e. before
    /// the first trace clones it), after macro-emitted prebuild has
    /// registered every per-marker liveness entry.
    pub fn sync_liveness_info_from_shared_asm(&mut self) {
        let asm_guard = self.shared_asm.lock();
        self.attempt()
            .meta
            .sync_liveness_info(asm_guard.all_liveness());
    }

    /// Install the state-field JIT canonical liveness payload before
    /// any tracing path runs.  Mirrors RPython `warmspot.py:281-289`'s
    /// `make_jitcodes() → finish_setup(codewriter)` for the narrow
    /// `pyjitpl.py MetaInterpStaticData.finish_setup self.liveness_info = "".join(asm.all_liveness)`
    /// slice — full `finish_setup` requires `CodeWriter` /
    /// `CallControl` construction, which is not yet wired.
    ///
    /// Caller responsibility: build a fresh
    /// `majit_jitcode::codewriter::assembler::Assembler`,
    /// register the canonical
    /// `__JitMeta::canonical_liveness_slots()` triple via
    /// `Assembler::_encode_liveness`, then pass `&asm` here.
    /// Shared staticdata is mutated in place
    /// (`pyjitpl.py MetaInterpStaticData.finish_setup`).
    pub fn install_canonical_liveness(
        &mut self,
        asm: &majit_jitcode::codewriter::assembler::Assembler,
    ) {
        self.attempt().meta.install_canonical_liveness(asm);
    }

    /// Register the dispatch JitCode singleton. Called once at install time
    /// by the macro-generated `__JitMeta::install_canonical_liveness`.
    /// `__trace_<fn>` clones this singleton for every trace iteration;
    /// resume-side `resolve_jitcode` closures clone it for the root frame
    /// (`resume.py`).
    ///
    /// RPython parity: `metainterp_sd.jitcodes[portal_jd.index]` global
    /// registry slot assignment, scoped to the per-`#[jit_interp]` driver.
    pub fn register_dispatch_jitcode(&mut self, jitcode: crate::jitcode::JitCode) {
        let (registry, dispatch_arc) =
            build_jitcode_registry(crate::jitcode::global_build_jitcodes(), jitcode);
        self.adopt_dispatch_registry(registry, dispatch_arc);
    }

    /// Register a dispatch JitCode the build-time table already holds.
    ///
    /// Same registration as [`Self::register_dispatch_jitcode`], for the other
    /// shape of consumer: one whose jitcodes are a build artefact published
    /// behind `Arc`, with no owned copy to hand over. Without this door such a
    /// consumer can only reach [`crate::pyjitpl::MetaInterp::install_jitcodes`],
    /// which publishes the table and nothing else — no `BC_JIT_MERGE_POINT`
    /// payload cross-check against the declared schema, and neither half of the
    /// `call.py grab_initial_jitcodes` back-pointer, so `is_main_jitcode` is
    /// false for the portal and a blackhole chain walks off its bottom.
    ///
    /// The jitcode must already name its index, which a build-time table
    /// assigns to every entry; an unnumbered one has to be appended, and
    /// appending needs ownership.
    pub fn register_dispatch_jitcode_shared(
        &mut self,
        jitcode: &std::sync::Arc<crate::jitcode::JitCode>,
    ) {
        let (registry, dispatch_arc) =
            build_seeded_jitcode_registry(crate::jitcode::global_build_jitcodes(), jitcode)
                .unwrap_or_else(|| {
                    panic!(
                        "register_dispatch_jitcode_shared: dispatch JitCode {:?} names no index,                          so it is not one the build-time table numbered; a jitcode that has to be                          appended must be passed by value through `register_dispatch_jitcode`",
                        jitcode.name(),
                    )
                });
        self.adopt_dispatch_registry(registry, dispatch_arc);
    }

    /// The registration both doors share, once the registry and the portal's
    /// own `Arc` have been decided.
    fn adopt_dispatch_registry(
        &mut self,
        registry: Vec<std::sync::Arc<crate::jitcode::JitCode>>,
        dispatch_arc: std::sync::Arc<crate::jitcode::JitCode>,
    ) {
        // Validate after `build_jitcode_registry` has selected the canonical
        // indexed identity. A seeded caller is only a locator: name, index,
        // and merge offset do not prove equal bodies, and validating that
        // disposable shell before adopting `all_jitcodes[index]` would install
        // unchecked bytecode. `codewriter.py CodeWriter.make_jitcodes` owns
        // the identity invariant `all_jitcodes[jitcode.index] is jitcode`;
        // validate that exact object before publishing it as `mainjitcode`.
        validate_dispatch_jitcode_payload(self, &dispatch_arc);
        // call.py `grab_initial_jitcodes`:
        //
        //     jd.mainjitcode = self.get_jitcode(jd.portal_graph)
        //     jd.mainjitcode.jitdriver_sd = jd
        //
        // Both directions, as upstream sets them: the driver's static data owns
        // the portal JitCode, and the portal JitCode names its driver back.
        // `call.py jd.index = idx` is this driver's own slot — the macro's
        // install pipeline runs `ensure_descriptor_registered` before reaching
        // here, so it is assigned. Fall back to the single-portal slot 0 only
        // when a consumer skipped that step.
        if let Some(seed_index) = dispatch_arc.jitdriver_sd() {
            self.ensure_descriptor_registered_at(seed_index);
        } else {
            self.ensure_descriptor_registered();
        }
        let portal_jd_index = self.index().unwrap_or(0);
        // The back-pointer is what makes this jitcode a *portal* jitcode to
        // every reader of `JitCode::jitdriver_sd`: `pyjitpl.py is_main_jitcode
        // is_main_jitcode`, `pyjitpl.py _try_tco`'s portal-frame opt-out,
        // and `blackhole.py:1764`'s walk up a blackhole chain, which without it
        // runs off the bottom of a `#[jit_interp]` frontend's chain instead of
        // stopping at its root.  Translation-side jitcodes get it from
        // `codewriter.rs`'s `make_jitcodes`; this is the macro frontend's equivalent.
        dispatch_arc.set_jitdriver_sd(portal_jd_index);
        self.attempt()
            .meta
            .jitdriver_sd_mut(portal_jd_index, |jd| {
                jd.mainjitcode = Some(dispatch_arc);
            })
            .expect("register_dispatch_jitcode: this driver's jitdrivers_sd slot is vacant");
        self.portal_jd_index = Some(portal_jd_index);
        // warmspot.py:281-282 `metainterp_sd.jitcodes = make_jitcodes()` — the
        // drained list is owned by the staticdata, which is what `resume.py:1051`
        // indexes. `Arc` identity carries over from the worklist above, so the
        // `Arc::ptr_eq` dedup and the `set_index` stamps stay valid.
        self.attempt().meta.install_jitcodes(registry.clone());
        // Publish the registry + packed liveness for the stateless global
        // `frame_value_count` decode. `install_canonical_liveness` ran just
        // before this call, so staticdata carries the final liveness buffer.
        let all_liveness = self.meta_interp().staticdata.liveness_info().snapshot_vec();
        let op_live = self.meta_interp().staticdata.op_live() as u8;
        let data = StateFieldFvcData {
            epoch: STATE_FIELD_FVC_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            jitcodes: std::sync::Arc::new(registry),
            all_liveness: std::sync::Arc::new(all_liveness),
            op_live,
        };
        install_state_field_fvc(&data);
        self.state_field_fvc = Some(data);
    }

    /// pyjitpl.py:3294 `self.jitdriver_sd.mainjitcode` — this driver's portal
    /// JitCode. Returns `None` until `register_dispatch_jitcode` has been
    /// called; upstream has no such window, since `call.py grab_initial_jitcodes` assigns
    /// every driver's `mainjitcode` before the metainterp ever runs.
    pub fn dispatch_jitcode(&self) -> Option<std::sync::Arc<crate::jitcode::JitCode>> {
        self.meta_interp().mainjitcode_of(self.portal_jd_index?)
    }

    /// `call.py grab_initial_jitcodes` for a portal the build-time table
    /// already holds. Production never goes through the macro frontend's
    /// `register_dispatch_jitcode`; the extracted portal is `jd.mainjitcode`.
    pub fn install_extracted_portal_jitcode(
        &mut self,
        jitcode: std::sync::Arc<crate::jitcode::JitCode>,
    ) {
        let portal_jd_index = self.index().unwrap_or(0);
        jitcode.set_jitdriver_sd(portal_jd_index);
        self.attempt()
            .meta
            .jitdriver_sd_mut(portal_jd_index, |jd| {
                jd.mainjitcode = Some(jitcode);
            })
            .expect("install_extracted_portal_jitcode: jitdrivers_sd slot is vacant");
        self.portal_jd_index = Some(portal_jd_index);
    }

    /// `call.py grab_initial_jitcodes` binding without decoding the portal.
    /// Same slot assignment as [`Self::install_extracted_portal_jitcode`]; the
    /// jitcode is filled by `MetaInterp::mainjitcode_of` on the first read.
    pub fn install_extracted_portal_jitcode_loader(
        &mut self,
        loader: fn() -> Option<std::sync::Arc<crate::jitcode::JitCode>>,
    ) {
        let portal_jd_index = self.index().unwrap_or(0);
        self.attempt()
            .meta
            .jitdriver_sd_mut(portal_jd_index, |jd| {
                jd.mainjitcode_loader = Some(loader);
            })
            .expect("install_extracted_portal_jitcode_loader: jitdrivers_sd slot is vacant");
        self.portal_jd_index = Some(portal_jd_index);
    }

    /// Point the calling thread's state-field store back at this driver, reusing what
    /// [`Self::register_dispatch_jitcode`] already built.
    ///
    /// That store is a single slot per thread and is written only when a driver
    /// publishes, so a test holding more than one driver alive can otherwise
    /// decode against whichever published last. That is not a benign miss:
    /// [`JitDriverStaticData::frame_value_count_fn`] records that the wrong
    /// store frequently *succeeds*, decoding an unrelated jitcode at the same pc
    /// and silently returning a mistyped frame count.
    ///
    /// The store is now re-aimed automatically at both trace entries
    /// ([`Self::force_start_tracing`] and [`Self::start_bridge_tracing`]), which
    /// is what every compile is reached through, so calling this by hand is no
    /// longer required — it stays for consumers that already do, and to let a
    /// pool aim the store at checkout rather than at trace start.
    ///
    /// A driver that has not registered a dispatch jitcode has nothing to
    /// publish and is left alone.
    ///
    /// `warmspot.py WarmRunnerDesc.__init__ metainterp_sd.jitcodes` now owns the table
    /// (`MetaInterp::install_jitcodes`), but one `MetaInterpStaticData` per
    /// driver is still not upstream's ONE table, and this store is a separate
    /// separate publication of it besides. Re-aiming on entry only removes the
    /// window in which the wrong one is read.
    pub fn republish_state_field_fvc(&self) {
        if let Some(data) = self.state_field_fvc.as_ref() {
            install_state_field_fvc(data);
        }
    }

    /// This driver's store epoch, or `0` before it registered a dispatch
    /// jitcode. Compare against [`current_state_field_fvc_epoch`] to see whose
    /// store the thread is holding.
    #[doc(hidden)]
    pub fn state_field_fvc_epoch(&self) -> u64 {
        self.state_field_fvc.as_ref().map_or(0, |data| data.epoch)
    }

    /// Register a BlackholeAllocator for virtual materialization during
    /// guard failure blackhole resume. Without this, virtual objects
    /// and raw buffers are allocated as null/zero.
    pub fn register_blackhole_allocator(
        &mut self,
        allocator: impl crate::resume::BlackholeAllocator + Send + 'static,
    ) {
        self.blackhole_allocator = Some(Box::new(allocator));
    }

    /// The allocator a reader materializes virtuals through
    /// (`ResumeDataBoxReader.allocate_with_vtable` is
    /// `execute_new_with_vtable`: the box holds the object it allocated).
    pub fn blackhole_allocator(&self) -> Option<&dyn crate::resume::BlackholeAllocator> {
        self.blackhole_allocator
            .as_deref()
            .map(|allocator| allocator as &dyn crate::resume::BlackholeAllocator)
    }

    /// Frames `start_bridge_tracing` already seated via
    /// `rebuild_from_resumedata`. Zero means that rebuild has not run, so a
    /// portal wrapper may still call it.
    pub fn portal_framestack_len(&self) -> usize {
        self.attempt().meta.framestack.frames.len()
    }

    /// State-independent `start_bridge_tracing` body for an entry no
    /// direct reader preceded (`execute_replay = true`): pendingfields
    /// and virtuals through the executing BoxReader
    /// (`resume.py ResumeDataBoxReader.allocate_with_vtable` is
    /// `execute_new_with_vtable`), ResumeAtPosition, compiled-target
    /// lookups, `rebuild_from_resumedata`'s vref decode
    /// (`consume_vref_and_vable_boxes`) then `newframe` / `consume_boxes`,
    /// then virtualref reconnection (`pyjitpl.py
    /// rebuild_state_after_failure` after that return).
    ///
    /// The generatorentry (jd2) path calls this because `driver_pair()`
    /// is typed for `PyreJitState`.
    pub fn resume_bridge_from_executing_reader(
        &mut self,
        descr_arc: &std::sync::Arc<dyn majit_ir::Descr>,
        resume_data: &crate::ResumeDataResult,
        fail_values: &[i64],
        fail_types: &[majit_ir::Type],
        materialized: &[Option<std::sync::Arc<crate::jitcode::JitCode>>],
    ) -> bool {
        let Some(allocator) = self
            .blackhole_allocator
            .as_deref()
            .map(|allocator| allocator as &dyn crate::resume::BlackholeAllocator)
        else {
            return false;
        };
        let virtual_count = resume_data
            .storage
            .as_deref()
            .map_or(0, |storage| storage.rd_virtuals().map_or(0, <[_]>::len));
        let mut reader =
            crate::BridgeVirtualCache::executing(virtual_count, allocator, fail_values, fail_types);
        if !self.attempt().meta.apply_state_independent_bridge_resume(
            descr_arc,
            resume_data,
            &mut reader,
        ) {
            return false;
        }
        // resume.py `rebuild_from_resumedata`: `consume_vref_and_vable_boxes`
        // before the `newframe` loop.
        let Some(virtualref_boxes) = self
            .attempt()
            .meta
            .consume_bridge_virtualref_boxes(resume_data, &mut reader)
        else {
            return false;
        };
        let liveness = self
            .attempt()
            .meta
            .staticdata
            .liveness_info()
            .snapshot_arc();
        let op_live = self.attempt().meta.staticdata.op_live() as u8;
        let rebuilt = self
            .attempt()
            .meta
            .rebuild_portal_framestack_from_resumedata(
                &resume_data.frames,
                fail_values,
                fail_types,
                materialized,
                liveness.as_ref(),
                op_live,
                &mut reader,
            );
        if !rebuilt {
            return false;
        }
        // pyjitpl.py `rebuild_state_after_failure` after
        // `rebuild_from_resumedata` returns the vref pairs.
        // Re-read through the still-live cache: `getref_base()` at
        // reconnection, not a usize copied before `newframe`.
        self.attempt()
            .meta
            .reconnect_bridge_virtualrefs(virtualref_boxes, &reader);
        true
    }

    /// Pre-register the per-driver green / red schema with the embedded
    /// `JitDriverStaticData::vars`.  The macro-emitted install path
    /// (`#[jit_interp]` codegen) calls this before
    /// `ensure_descriptor_registered` runs, so
    /// `green_kind_counts` / `red_kind_counts` reflect the actual schema
    /// the dispatch JitCode body's `BC_JIT_MERGE_POINT` carries —
    /// matching `warmspot.py:663-665` `jd._green_args_spec` /
    /// `red_args_types` derivation from the `JIT_ENTER_FUNCTYPE`.
    ///
    /// Idempotent: if `with_descriptor` already populated the
    /// descriptor (e.g. consumer-side preconfiguration), this is a
    /// no-op.  Otherwise it replaces the empty stub fallback that
    /// `ensure_descriptor_registered` would install.
    pub fn declare_schema(&mut self, greens: Vec<(&str, Type)>, reds: Vec<(&str, Type)>) {
        if self.descriptor.is_some() {
            return;
        }
        self.descriptor = Some(JitDriverStaticData::new(greens, reds));
        self.descriptor_cache = None;
    }

    /// [`Self::declare_schema`] variant whose green list carries the
    /// upstream lltype subtype directly (`GreenType::Str` /
    /// `GreenType::Unicode` / canonical `Int`/`Ref`/`Float`/`Void`),
    /// mirroring `warmspot.py:663 jd._green_args_spec`.  Used by the
    /// `#[jit_interp]` install path so `JitDriverStaticData::
    /// green_args_spec` reports STR/UNICODE without falling back to
    /// `Ref`.  Reds keep IR `Type` (no `equal_whatever` dispatch on
    /// runtime args).
    pub fn declare_schema_typed(
        &mut self,
        greens: Vec<(&str, GreenType)>,
        reds: Vec<(&str, Type)>,
    ) {
        if self.descriptor.is_some() {
            return;
        }
        self.descriptor = Some(JitDriverStaticData::with_green_types(greens, reds));
        self.descriptor_cache = None;
    }

    /// Identity reds the lowerer lists on `jit_merge_point` after the
    /// named portal reds. `register_dispatch_jitcode` adds these to
    /// `red_kind_counts` so the payload length is exact.
    ///
    /// `(int, ref, float)` from `identity_slot_registers`. A plain `[int]`
    /// is ptr then len.
    pub fn declare_merge_point_identity_reds(&mut self, counts: (usize, usize, usize)) {
        self.merge_point_identity_reds = counts;
    }

    /// Name the descriptor's virtualizable and state its flat entry contract.
    ///
    /// `warmspot.py make_virtualizable_infos` names the virtualizable
    /// on the jitdriver static data, which is what makes
    /// `compile.py`'s field-reload preamble run at all. A driver whose
    /// entry is a flat state-field prefix cannot say it through the reds — see
    /// [`FlatEntryContract`] — so both halves arrive together here, after
    /// [`Self::declare_schema_typed`] has built the descriptor from the
    /// merge-point payload schema.
    ///
    /// No-op when no descriptor exists yet: a virtualizable declaration with
    /// no green/red schema behind it has nothing to index into.
    pub fn declare_flat_entry_contract(
        &mut self,
        virtualizable: &str,
        contract: FlatEntryContract,
    ) {
        let Some(descriptor) = self.descriptor.as_mut() else {
            return;
        };
        descriptor.virtualizable = Some(virtualizable.to_string());
        descriptor.flat_entry = Some(contract);
        // warmspot.py:538 `jd.index_of_virtualizable` — the flat contract's
        // index, not a position in the reds, because the entry it describes is
        // not the red list.
        descriptor.index_of_virtualizable = contract.index_of_virtualizable as i32;
        let registered_index = descriptor.index;
        self.descriptor_cache = None;
        // Registration files a CLONE of the descriptor, so after it there are
        // two copies and the consumers are split between them: a trace start
        // reads the driver's, while `initialize_virtualizable` reads the
        // registered one. Writing only the first is a silent disagreement
        // about whether this driver has a virtualizable at all.
        //
        // Upstream has no such split to keep in step — `warmspot.py:259`
        // builds the static data and `warmspot.py:537` stamps
        // `jd.index_of_virtualizable` on the very object the table holds — so
        // declaring after registration stays a supported order here too, and
        // the registered copy is brought along rather than left behind.
        if let Some(index) = registered_index {
            self.attempt().meta.jitdriver_sd_mut(index, |registered| {
                registered.virtualizable = Some(virtualizable.to_string());
                registered.flat_entry = Some(contract);
                registered.index_of_virtualizable = contract.index_of_virtualizable as i32;
            });
        }
    }

    /// Declare `contract` if — and only if — this driver's virtualizable is one
    /// the compiled entry's field-load preamble can serve. Reports whether it
    /// was declared.
    ///
    /// Declaring the contract is what puts the driver on
    /// `compile.py:508-511`'s preamble: the fields ride through the optimizer
    /// as expanded inputargs and are reloaded from the virtualizable at entry
    /// instead of being handed over one argument per element. That only works
    /// for a virtualizable whose arrays the preamble can reach — see
    /// [`crate::virtualizable::VirtualizableInfo::arrays_are_entry_reloadable`]
    /// — and which array storage a state's fields register as is resolved from
    /// the containers the interpreter author declared, at
    /// `VirtualizableInfo`-build time. So the caller supplies the two numbers
    /// only it can know (the width of its own entry and the virtualizable's
    /// position in it) and the gate is answered here, off the vinfo already
    /// installed on this driver.
    ///
    /// The name comes from the same vinfo (`interp_jit.py:25`
    /// `jitdriver_sd.virtualizable_info.name`) rather than from the caller, so
    /// the descriptor cannot end up naming a virtualizable other than the one
    /// the gate was answered about.
    ///
    /// A driver with no virtualizable info, or one holding an array the
    /// preamble cannot reload, is left exactly as it was: no contract, no name,
    /// and the entry keeps whichever shape it already had.
    pub fn arm_flat_entry_contract(&mut self, contract: FlatEntryContract) -> bool {
        let Some(info) = self.attempt().meta.virtualizable_info() else {
            return false;
        };
        if !info.arrays_are_entry_reloadable() {
            return false;
        }
        let name = info.name.clone();
        self.declare_flat_entry_contract(&name, contract);
        true
    }

    /// The entry contract this driver's descriptor carries, if one was armed.
    ///
    /// Reads through the driver rather than the registered static data because
    /// `register_descriptor` mirrors the stamped copy back onto the driver, so
    /// this answer is the same before and after registration.
    pub fn flat_entry_contract(&self) -> Option<FlatEntryContract> {
        self.descriptor.as_ref()?.flat_entry_contract()
    }

    pub fn with_descriptor(threshold: u32, descriptor: JitDriverStaticData) -> Self {
        let mut driver = Self::new(threshold);
        // warmstate.py:564 `_green_args_spec` carries lltype TYPE per
        // green arg, including `Ptr(rstr.STR)` / `Ptr(rstr.UNICODE)`
        // distinct from generic Ptr.  `JitDriverVar.green_type` is the
        // STR/UNICODE-preserving slot populated by
        // `JitDriverStaticData::with_green_types` (`warmspot.py:663`
        // `_green_args_spec` parity).  When the descriptor was built
        // through that constructor (e.g. `#[jit_interp]` install path
        // via `declare_schema_typed`), use the per-var subtype directly;
        // otherwise fall back to `GreenType::from(v.tp)` for the
        // canonical Int/Ref/Float/Void mapping.
        let greens: Vec<GreenType> = descriptor
            .greens()
            .iter()
            .map(|v| v.green_type.unwrap_or_else(|| v.tp.into()))
            .collect();
        driver.descriptor = Some(descriptor);
        driver.entry_points.push(EntryPoint {
            name: "primary".to_string(),
            schema: greens,
        });
        // PyPy's `finish_setup` (`pyjitpl.py`) wires
        // `portal_finishtoken` / `propagate_exc_descr` after the driver
        // is present in `metainterp_sd.jitdrivers_sd`.  Register the
        // pre-built descriptor now so the existing
        // `register_jitdriver_sd` tail call performs that wiring on the
        // actual jitdriver slot, not just on the CPU-global propagate
        // descr.  Later macro-emitted `ensure_descriptor_registered`
        // calls are idempotent because the descriptor now has an index.
        driver.ensure_descriptor_registered();
        driver
    }

    /// Registered slot index of this driver's descriptor, populated by
    /// [`crate::pyjitpl::MetaInterpStaticData::register_jitdriver_sd`].  Mirrors the RPython
    /// attribute `jitdriver_sd.index` (`rpython/jit/codewriter/call.py:46-47`)
    /// read by `jtransform.py:1704` and `compile_tmp_callback`.  Returns `None`
    /// before registration runs.
    pub fn index(&self) -> Option<usize> {
        self.descriptor.as_ref().and_then(|d| d.index)
    }

    /// PyPy `call.py:46-47` `for index, jd in enumerate(jitdrivers_sd):
    /// jd.index = index` parity.  If a consumer constructed this driver
    /// via [`JitDriver::with_descriptor`] (the descriptor carries
    /// `greens`/`reds`/`virtualizable` already), reuse THAT descriptor
    /// when registering — `register_descriptor` was previously called
    /// with a freshly-built empty `JitDriverStaticData::new(vec![],
    /// vec![])`, which clobbered the consumer-provided descriptor's
    /// fields and caused `jitdrivers_sd[idx].num_green_args() == 0` even
    /// when the dispatch JitCode body's `BC_JIT_MERGE_POINT` carried a
    /// real `greens` payload (`pyjitpl.py opimpl_jit_merge_point`
    /// would then mis-validate the green count).
    ///
    /// Idempotent: returns immediately when [`JitDriver::index`] is
    /// already `Some(_)`.  When the consumer did NOT pre-build a
    /// descriptor (`self.descriptor` is `None`), falls back to an empty
    /// stub — pyre-only fail-soft, since PyPy's `jitdrivers_sd` list
    /// would never contain such an entry.
    pub fn ensure_descriptor_registered(&mut self) {
        self.ensure_descriptor_registered_with_index(None);
    }

    fn ensure_descriptor_registered_at(&mut self, index: usize) {
        self.ensure_descriptor_registered_with_index(Some(index));
    }

    fn ensure_descriptor_registered_with_index(&mut self, preinstalled_index: Option<usize>) {
        if self.index().is_some() {
            if let Some(index) = preinstalled_index {
                assert_eq!(
                    self.index(),
                    Some(index),
                    "registered driver descriptor index disagrees with its seeded portal",
                );
            }
            return;
        }
        let jd = self
            .descriptor
            .take()
            .unwrap_or_else(|| JitDriverStaticData::new(vec![], vec![]));
        let _ = self.register_descriptor_with_index(jd, preinstalled_index);
    }

    /// Register `jd` with the embedded `MetaInterpStaticData` and stamp the
    /// returned index onto `self.descriptor`. Mirrors RPython's
    /// `CallControl.__init__` (`call.py`) where `jd.index = idx` is
    /// stamped right after `metainterp_sd.jitdrivers_sd.append(jd)`.
    ///
    /// The macro-emitted `__JitMeta::install_canonical_liveness` invokes
    /// [`JitDriver::ensure_descriptor_registered`] once per consumer
    /// startup, before the dispatch JitCode body is built (which bakes
    /// `jd.index` into `BC_JIT_MERGE_POINT` / `BC_LOOP_HEADER` payloads —
    /// see `jtransform.py, :1716`).
    pub fn register_descriptor(&mut self, jd: JitDriverStaticData) -> usize {
        self.register_descriptor_with_index(jd, None)
    }

    fn register_descriptor_with_index(
        &mut self,
        mut jd: JitDriverStaticData,
        preinstalled_index: Option<usize>,
    ) -> usize {
        jd.stack_resident_reds |= self.stack_resident_reds;
        let idx = {
            let crate::pyjitpl::MetaInterp {
                staticdata,
                backend,
                ..
            } = self.attempt().meta.as_mut();
            match preinstalled_index {
                Some(index) => staticdata.preinstall_jitdriver_sd(jd, index, &**backend),
                None => staticdata.register_jitdriver_sd(jd, &**backend),
            }
        };
        // Mirror onto self.descriptor so JitDriver::index() returns Some(idx)
        // — A.3.1a's accessor reads through descriptor, not the
        // staticdata Vec, so the stamped clone must live on the driver too.
        self.descriptor = Some(
            self.attempt()
                .meta
                .staticdata
                .jitdriver_sd(idx)
                .expect("register_descriptor: slot just written"),
        );
        self.descriptor_cache = None;
        // warmspot.py `make_enter_functions`: the driver's `warmstate`
        // exists from registration on.
        self.attempt().meta.make_enter_function(idx);
        // `make_entry_point` captures `confirm_enter_jit` off that state.
        if let Some(confirm) = self
            .attempt()
            .meta
            .warm_state_ref_for_driver(idx)
            .map(|warm| warm.confirm_enter_jit_handle())
        {
            self.portal_entry.confirm_enter_jit_ptr = confirm;
        }
        self.portal_entry.jd_index = idx;
        idx
    }

    /// PyPy warmstate.py get_assembler_token(greenkey).
    /// Returns the JitCellToken for the compiled loop at this green key.
    ///
    /// Bound on this driver's WarmEnterState (`JitDriver::index`).
    pub fn get_loop_token(
        &self,
        green_key: u64,
    ) -> Option<std::sync::Arc<majit_backend::JitCellToken>> {
        self.meta_shared
            .get_loop_token_on_driver(self.index().unwrap_or(0), green_key)
    }

    /// Attach a GC allocator to the active backend.
    pub fn set_gc_allocator(&mut self, gc: Box<dyn GcAllocator>) {
        self.attempt().meta.backend_mut().set_gc_allocator(gc);
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "gc_box"))]
/// Whether the process-global JIT has finished `install_jitframe_gc`.
static JITFRAME_GC_INSTALLED: majit_gc::rgil::GilCell<core::cell::Cell<bool>> =
    majit_gc::rgil::GilCell::new(core::cell::Cell::new(false));

/// Install the smallest collector the interpreter's compiled tier needs.
///
/// RPython's `gc_ll_descr.malloc_jitframe` allocates every entry frame as a
/// typed GC object. The interpreter's compiled tier constructs no heap object
/// yet, so its collector needs exactly that one type. The backend is
/// process-global, so its collector is too: one `gc_sync` singleton serves
/// every thread that later runs the JIT, as RPython's one `gc_ll_descr` does.
/// A per-thread box would leave a later thread without a collector.
/// When `gc_sync::is_initialized` is already true, this installs nothing and
/// lets the process collector serve.
#[cfg(all(not(target_arch = "wasm32"), feature = "gc_box"))]
pub fn install_jitframe_gc<S: JitState>(driver: &mut JitDriver<S>) {
    JITFRAME_GC_INSTALLED.with(|installed| {
        if installed.get() {
            return;
        }
        if !majit_gc::gc_sync::is_initialized() {
            let mut gc = majit_gc::collector::MiniMarkGC::new();
            crate::register_active_backend_jitframe_gc_type(&mut gc);
            majit_gc::gc_sync::store_singleton(Box::new(gc));
            driver.attempt().meta.backend_mut().install_gc_standalone();
        }
        installed.set(true);
    });
}

#[cfg(target_arch = "wasm32")]
pub fn install_jitframe_gc<S: JitState>(_driver: &mut JitDriver<S>) {}

impl<S: JitState> JitDriver<S> {
    /// Route compiled `New` / `NewWithVtable` through the installed GC
    /// allocator instead of the backend's `malloc` stub.
    ///
    /// The backends have carried this setting since it was added for aheui's
    /// nursery-backed nodes, and until now none of them had a caller: it is an
    /// inherent method on each backend struct, and `backend_mut` is private, so
    /// no consumer of `JitDriver` could reach it. Only the dynasm backend acts
    /// on it — cranelift already routes `New` through an installed GC, and the
    /// wasm backend takes it as a no-op — so on those two the setting is
    /// already the behaviour and this call is a statement of intent.
    pub fn set_new_via_gc(&mut self, enabled: bool) {
        self.attempt().meta.backend_mut().set_new_via_gc(enabled);
    }

    /// llmodel.py:64-69 self.vtable_offset configuration.
    /// Frontend supplies the byte offset of the type pointer field, mirroring
    /// RPython's `symbolic.get_field_token(rclass.OBJECT, 'typeptr', ...)`.
    /// `None` matches RPython's gcremovetypeptr behavior (no vtable write).
    pub fn set_vtable_offset(&mut self, offset: Option<usize>) {
        self.attempt().meta.backend_mut().set_vtable_offset(offset);
    }

    /// Byte offset of the class word `bh_new_with_vtable` writes beside the
    /// type word. `None` leaves that word unwritten, the same as
    /// [`Self::set_vtable_offset`].
    pub fn set_w_class_offset(&mut self, offset: Option<usize>) {
        self.attempt().meta.backend_mut().set_w_class_offset(offset);
    }

    /// `AbstractLLCPU.subclassrange_min_offset`, beside [`Self::set_vtable_offset`].
    pub fn set_subclassrange_min_offset(&mut self, offset: Option<usize>) {
        majit_backend::set_cpu_subclassrange_min_offset(offset);
        #[cfg(all(
            feature = "dynasm",
            not(feature = "cranelift"),
            not(target_arch = "wasm32")
        ))]
        self.attempt()
            .meta
            .backend_mut()
            .set_subclassrange_min_offset(offset);
    }

    /// PyPy JitDriver(is_recursive=True).
    /// Enables max_unroll_recursion for recursive portal calls.
    pub fn set_is_recursive(&mut self, value: bool) {
        self.is_recursive = value;
    }

    /// Opt in to stack-resident reds. A driver whose red arguments live
    /// on the thread stack and change address per evaluation (Grain's
    /// `Vm`, frame, `Scope`) must set this so a Ref red is not folded to
    /// `ConstPtr`. Heap-red drivers leave it false, matching
    /// `optimizer.py make_constant` / `resume.py _number_boxes`.
    pub fn set_stack_resident_reds(&mut self, value: bool) {
        self.stack_resident_reds = value;
        if let Some(d) = self.descriptor.as_mut() {
            d.stack_resident_reds = value;
        }
        self.descriptor_cache = None;
        if let Some(idx) = self.index() {
            self.meta_shared
                .jitdriver_sd_mut(idx, |d| d.stack_resident_reds = value);
        }
    }

    /// Whether this driver opted in to stack-resident reds.
    pub fn stack_resident_reds(&self) -> bool {
        self.stack_resident_reds
            || self
                .descriptor
                .as_ref()
                .is_some_and(|d| d.stack_resident_reds)
    }

    /// Mark that the live bridge walk started at the failing guard
    /// (`pyjitpl.py handle_guard_failure` /
    /// `initialize_state_from_guard_failure`).
    ///
    /// [`Self::merge_point`]'s Abort arm stages `pending_abort_blackhole`
    /// only when this is set, so `run_blackhole_interp_to_cancel_tracing`
    /// can `convert_and_run_from_pyjitpl` the live framestack.
    /// [`Self::bridge_from_guard_resume_position`] raises it around its
    /// own walk; the Python portal's `trace_and_compile_from_bridge`
    /// raises it around `jit_merge_point_keyed`.
    pub fn set_bridge_entered_at_guard_resume(&mut self, entered: bool) {
        self.attempt().bridge_entered_at_guard_resume = entered;
    }

    /// PyPy warmspot.py set_param_max_unroll_recursion().
    pub fn set_max_unroll_recursion(&mut self, value: usize) {
        self.meta_shared
            .warm_state_for_driver(self.index().unwrap_or(0))
            .set_param_max_unroll_recursion(value as u32);
    }

    /// RPython-compatible alias used by warmstate/compile wiring.
    pub fn set_param_max_unroll_recursion(&mut self, value: usize) {
        self.set_max_unroll_recursion(value);
    }

    /// warmspot.py:73 `jd.warmstate.set_param_enable_opts(enable_opts)`.
    ///
    /// Takes the `':'`-separated pass names of `ALL_OPTS`; `"all"` restores the
    /// full set. Dropping `"unroll"` selects the simple-loop compilation path
    /// for this driver alone, which is why this is per-driver rather than a
    /// process-wide switch. `set_param` cannot carry it — that surface is
    /// `i64`-valued, and this parameter is a string upstream too.
    pub fn set_param_enable_opts(&mut self, value: &str) {
        // warmspot.py `jd.warmstate.set_param_enable_opts` is bound on
        // that driver's WarmEnterState (`JitDriver::index`).
        self.meta_shared
            .warm_state_for_driver(self.index().unwrap_or(0))
            .set_param_enable_opts(value);
    }

    /// Whether this driver was declared recursive.
    pub fn is_recursive(&self) -> bool {
        self.is_recursive
    }

    pub fn with_declarative<D: DeclarativeJitDriver>(
        threshold: u32,
        green_types: &[Type],
        red_types: &[Type],
    ) -> Result<Self, &'static str> {
        let descriptor = D::descriptor(green_types, red_types)?;
        Ok(Self::with_descriptor(threshold, descriptor))
    }

    /// Whether the driver is currently tracing.
    ///
    /// `ll_portal_runner` / the merge-point `if driver.is_tracing()` residual
    /// consult this on every portal and loop header. An idle thread after
    /// `bound_reached` finally has no recording session; skip the thread word
    /// (`warmstate.py` the MetaInterp local is gone).
    #[inline]
    pub fn is_tracing(&self) -> bool {
        let ptr = self.recording_attempt_ptr();
        if ptr.is_null() {
            return false;
        }
        unsafe { (*ptr).meta.is_tracing() }
    }

    /// `MetaInterp::trace_attempt_in_progress`: a trace attempt owns this
    /// driver, including the window the recorder sits in `compile_tracing`.
    #[inline]
    pub fn trace_attempt_in_progress(&self) -> bool {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return false;
        }
        unsafe { (*ptr).meta.trace_attempt_in_progress() }
    }

    /// True when this driver holds a `compile_and_run_once` /
    /// `handle_guard_failure` attempt, including the walk window that
    /// parks History in `compile_tracing` (`with_trace_ctx_and_framestack`).
    /// Nested `bound_reached` parks through [`Self::park_nested_trace`]
    /// when this is true (`warmstate.py bound_reached` builds a fresh
    /// MetaInterp).
    #[inline]
    pub fn has_live_metainterp_attempt(&self) -> bool {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return false;
        }
        unsafe { (*ptr).meta.has_live_metainterp_attempt() }
    }

    /// warmstate.py `cell.flags & JC_TRACING` for this green key.
    ///
    /// `maybe_compile_and_run` skips only a cell that is already being
    /// traced in an outer invocation of the same greens. A live session
    /// on another key or another driver does not suppress this cell.
    /// Bound on this driver's WarmEnterState (`JitDriver::index`).
    #[inline]
    pub fn cell_is_tracing(&self, green_key: u64) -> bool {
        self.cell_is_tracing_on_driver(self.index().unwrap_or(0), green_key)
    }

    /// warmstate.py `cell.flags & JC_TRACING` on `jitdriver_sd.warmstate`
    /// for `jd_no`. Secondary doors pass the same number
    /// `force_start_tracing` elects (`descriptor.index`).
    ///
    /// WarmEnterState lives on the shared `jitdrivers_sd` Arc; the thread's
    /// MetaInterp is only the recorder (`warmstate.py bound_reached`).
    #[inline]
    pub fn cell_is_tracing_on_driver(&self, jd_no: usize, green_key: u64) -> bool {
        self.meta_shared
            .warm_state_ref_for_driver(jd_no)
            .and_then(|warm| warm.get_cell(green_key))
            .is_some_and(|cell| cell.is_tracing())
    }

    /// `warmstate.py` `confirm_enter_jit` capture on `jitdriver_sd.warmstate`.
    #[inline]
    pub fn confirm_enter_jit_is_installed(&self, jd_no: usize) -> bool {
        self.meta_shared
            .warm_state_ref_for_driver(jd_no)
            .is_some_and(|warm| warm.has_confirm_enter_jit())
    }

    /// Single-pass tracing: take the `(walk_final_pc, walk_final_reds, green banks)`
    /// snapshot captured at a terminal trace transition. CloseLoop and Finish
    /// publish it before draining the ctx; a fresh TraceAction::Abort publishes
    /// the current portal pc so the `__merge` wrapper resumes after its
    /// committed prefix. The banks are `TraceCtx::portal_resume_args`,
    /// captured while the ctx is still live. `None` outside single-pass.
    #[inline]
    pub fn take_single_pass_outcome(
        &mut self,
    ) -> Option<(usize, Vec<crate::Value>, ContinueRunningNormallyArgs)> {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return None;
        }
        unsafe { (*ptr).meta.single_pass_outcome.take() }
    }

    /// Publish `(pc, empty reds, green banks)` before `compile_loop` or
    /// `take_trace_meta` drains the ctx.
    ///
    /// `warmspot.py ll_portal_runner` rebuilds every portal green from
    /// `jitexc.py ContinueRunningNormally`. The banks are the live
    /// merge-point or header registers (`TraceCtx::portal_resume_args`).
    fn publish_single_pass_outcome(&mut self, pc: usize) {
        let args = self
            .attempt()
            .meta
            .trace_ctx()
            .map(|ctx| ctx.portal_resume_args())
            .expect(
                "single-pass outcome needs ContinueRunningNormally banks \
                 (warmspot.py handle_jitexception getattr(e, attrname)[count])",
            );
        self.attempt().meta.single_pass_outcome = Some((pc, Vec::new(), args));
    }

    /// Return `ContinueRunningNormally` banks to `portal_resume_scratch`.
    ///
    /// The `#[jit_interp]` expansion calls this after assigning greens so
    /// the next compiled entry reuses the Vec capacities. `ResumeAt` has
    /// no banks (`jtransform.py` `promote_greens` already passed).
    pub fn recycle_portal_resume(&mut self, resume: &mut PortalResume) {
        if let Some(args) = resume.args_mut() {
            args.green_int.clear();
            args.green_ref.clear();
            args.green_float.clear();
            args.red_int.clear();
            args.red_ref.clear();
            args.red_float.clear();
            std::mem::swap(args, &mut self.attempt().meta.portal_resume_scratch);
        }
    }

    /// Function-entry maps `PortalResume` to a pc and would otherwise drop
    /// the Vec capacities. Recycle first (`blackhole.py`
    /// `recycle_merge_point_args`).
    fn resume_pc_recycling(&mut self, mut resume: PortalResume) -> Option<usize> {
        let pc = resume.resume_pc();
        self.recycle_portal_resume(&mut resume);
        pc
    }

    /// `MetaInterp.run_blackhole_interp_to_cancel_tracing` delegates to
    /// `blackhole.convert_and_run_from_pyjitpl`.
    ///
    /// A tracing abort can land anywhere in the portal jitcode, including in
    /// the middle of a source opcode whose remaining effects have not run.  The
    /// walk's own registers name no source position there, so RPython does not
    /// read one: it converts `metainterp.framestack` into a blackhole chain,
    /// runs it forward until the bottommost frame reaches its
    /// `jit_merge_point`, and resumes the interpreter from the greens that
    /// merge point reports through `ContinueRunningNormally`, which
    /// `WarmRunnerDesc.handle_jitexception` catches. Every opcode the walk left half-executed
    /// therefore *finishes* instead of being skipped.
    ///
    /// Returns the resume pc when the conversion ran and reached a merge point,
    /// having already written the blackhole's register banks back into `state`.
    /// `None` leaves the abort on the pre-existing source-pc handoff — the walk
    /// did not abort, or the state shape has no seed path.
    ///
    /// **`None` means "declined before the chain ran", and only that.** Once
    /// `drive_multi_frame_blackhole` returns, the chain has executed the rest
    /// of the half-finished opcodes against the real heap; the caller's
    /// source-pc handoff resumes at a pc dispatch advanced before those
    /// opcodes' arms, so answering `None` there runs them a second time —
    /// the very double-application this conversion exists to prevent. Every
    /// post-chain path therefore returns `Some`, using the `single_pass_finish` + `usize::MAX` "no forward pc" outcome when it has no merge point to
    ///   resume at. Upstream has no such split:
    /// `blackhole.convert_and_run_from_pyjitpl` never returns to its caller.
    ///
    /// **Seeding.** The walk keeps state fields on the sym; the blackhole reads
    /// them out of the identity registers `StateFieldLayout` names.  The abort
    /// arm captured the sym's image, and this places it into the root frame's
    /// banks before the conversion.  A `[.. ; virt]` array needs two more
    /// things: its elements are pushed into native `state` (they
    /// live on the trace-ctx shadow during the walk, and the chain's
    /// `getarrayitem_vable_*` read the real object), and the virtualizable
    /// identity seeded into its own slot plus handed to the chain alongside the
    /// vinfo pointer `seed_deopt_vinfo_ptr` allows.
    ///
    /// A generated plain `[int]` is ptr then len identity slots. The abort
    /// conversion seeds those from `extract_live` (the same prefix the
    /// compiled entry uses). `num_scalars` is the real int scalar count.
    pub fn take_interpret_bail_residual(&mut self) -> Option<String> {
        self.attempt().meta.interpret_bail_residual.take()
    }

    pub fn interpret_abort_reason_label(&self) -> Option<&'static str> {
        self.attempt()
            .meta
            .last_interpret_abort_reason
            .map(abort_counter_name)
    }

    pub fn pending_abort_blackhole_mut(&mut self) -> Option<&mut crate::PendingAbortBlackhole> {
        self.attempt().meta.pending_abort_blackhole.as_mut()
    }

    /// Drop a staged abort that will not be converted.
    ///
    /// `pyjitpl.py handle_guard_failure` converts once, on the live walker.
    /// A walk that already flushed or adopted its end state must not leave
    /// the framestack for a later `convert_and_run_from_pyjitpl`.
    pub fn discard_pending_abort_blackhole(&mut self) {
        if let Some(pending) = self.attempt().meta.pending_abort_blackhole.take() {
            crate::pyjitpl::recycle_framestack(pending.framestack);
        }
        // `handle_guard_failure`'s `finally` for the dropped stash.
        self.attempt().meta.finish_cancel_tracing();
    }

    pub fn take_pending_abort_blackhole(&mut self) -> Option<PendingAbortBlackhole> {
        self.attempt().meta.pending_abort_blackhole.take()
    }

    pub fn run_pending_abort_blackhole(
        &mut self,
        state: &mut S,
        env: &S::Env,
    ) -> Option<PortalResume> {
        self.run_pending_abort_blackhole_configured(state, env, None, None, None, None)
    }

    pub fn run_pending_abort_blackhole_configured(
        &mut self,
        state: &mut S,
        env: &S::Env,
        jitdrivers_sd: Option<std::sync::Arc<[crate::blackhole::BhJitDriverSd]>>,
        per_frame: Option<&[(i64, usize)]>,
        on_enter_level: Option<&dyn Fn(i64)>,
        on_leave_level: Option<&dyn Fn(i64, crate::blackhole::LevelExit) -> Option<i64>>,
    ) -> Option<PortalResume> {
        self.attempt().meta.interpret_bail_residual = None;
        let pending = self.attempt().meta.pending_abort_blackhole.take()?;
        let resume = self.drive_pending_abort_blackhole(
            pending,
            state,
            env,
            jitdrivers_sd,
            per_frame,
            on_enter_level,
            on_leave_level,
        );
        // `compile_and_run_once`'s `finally` after
        // `run_blackhole_interp_to_cancel_tracing`.
        self.attempt().meta.finish_cancel_tracing();
        resume
    }

    fn drive_pending_abort_blackhole(
        &mut self,
        pending: PendingAbortBlackhole,
        state: &mut S,
        env: &S::Env,
        jitdrivers_sd: Option<std::sync::Arc<[crate::blackhole::BhJitDriverSd]>>,
        per_frame: Option<&[(i64, usize)]>,
        on_enter_level: Option<&dyn Fn(i64)>,
        on_leave_level: Option<&dyn Fn(i64, crate::blackhole::LevelExit) -> Option<i64>>,
    ) -> Option<PortalResume> {
        let PendingAbortBlackhole {
            framestack,
            scalar_values,
            ref_scalar_values,
            virt_array_values,
            virtualizable_ptr,
            last_exc_value,
            raising_exception,
            mut abort_banks,
        } = pending;
        // pyjitpl.py popframe appends to free_frames_list; the standalone
        // walk's pool is that list. Recycle on every exit.
        let mut recycle = crate::pyjitpl::RecycleFramestackOnDrop(framestack);
        let framestack = &mut recycle.0;
        let layout = state.state_field_layout();
        // `writeback_virt_array_state_fields_from_values`, run here rather than
        // by the `jit_merge_point!` hook's own virt-array writeback: the chain
        // is about to re-execute the tail of the aborted opcodes against the
        // live struct, so it has to see the walk's elements, not the
        // trace-start ones.
        if let Some(values) = virt_array_values {
            let bits: Vec<i64> = values
                .iter()
                .map(|v| crate::trace_ctx::value_to_raw_bits(*v))
                .collect();
            state.writeback_virt_array_state_fields_from_values(&bits);
            self.attempt().meta.single_pass_virt_array_values = None;
        }
        // Guard-failure resume still uses `seed_deopt_vinfo_ptr` (null for a
        // heap virtualizable). This drive re-executes the aborted opcode,
        // including vable ops inside an inlined callee. Upstream reads that
        // handle from `fielddescr.get_vinfo()` (`blackhole.py`
        // `bhimpl_getfield_vable_*`), which every interpreter can see.
        // pyre keeps it on the interpreter, so the chain — and any child
        // `interpret_unresolved_inline_call` clones from it — must carry the
        // driver's `virtualizable_info` rather than the null resume seed.
        let vinfo_held = self.attempt().meta.virtualizable_info();
        let vinfo_ptr = vinfo_held
            .as_ref()
            .map_or(std::ptr::null(), std::sync::Arc::as_ptr);
        let root = framestack.frames.first_mut()?;
        if let Some(slot) = layout.vable_identity_ref_slot()
            && slot < root.ref_regs.len()
        {
            root.ref_regs[slot] = Some(majit_ir::OpRef::const_ptr(majit_ir::GcRef(
                virtualizable_ptr as usize,
            )));
        }
        // `scalar_values` is `[int scalars.., float scalars..]` — the order
        // `collect_scalar_state_field_values` builds and
        // `writeback_scalar_state_fields_from_values` consumes.
        for (field_idx, value) in scalar_values.iter().take(layout.num_scalars).enumerate() {
            let slot = layout.scalar_slot(field_idx);
            if slot < root.int_regs.len() {
                root.int_regs[slot] = Some(majit_ir::OpRef::const_int(*value));
            }
        }
        // Dispatch `getarrayitem_raw_i` reads the ptr register, so a
        // re-executed root frame needs the ptr/len identity slots seeded.
        // `extract_live` already emits that prefix (scalars, then ptr then
        // len per plain `[int]`).
        if layout.num_plain_int_arrays > 0 {
            let meta = state.build_meta(0, env);
            let live = state.extract_live(&meta);
            for k in 0..layout.num_plain_int_arrays {
                let (ptr_slot, len_slot) = layout.array_identity_slots(k);
                let live_base = layout.num_scalars + 2 * k;
                if let Some(&ptr) = live.get(live_base)
                    && ptr_slot < root.int_regs.len()
                {
                    root.int_regs[ptr_slot] = Some(majit_ir::OpRef::const_int(ptr));
                }
                if let Some(&len) = live.get(live_base + 1)
                    && len_slot < root.int_regs.len()
                {
                    root.int_regs[len_slot] = Some(majit_ir::OpRef::const_int(len));
                }
            }
        }
        for (field_idx, value) in scalar_values.iter().skip(layout.num_scalars).enumerate() {
            let slot = layout.float_scalar_slot(field_idx);
            if slot < root.float_regs.len() {
                root.float_regs[slot] =
                    Some(majit_ir::OpRef::const_float(f64::from_bits(*value as u64)));
            }
        }
        for (field_idx, value) in ref_scalar_values.iter().enumerate() {
            let slot = layout.ref_scalar_slot(field_idx);
            if slot < root.ref_regs.len() {
                root.ref_regs[slot] =
                    Some(majit_ir::OpRef::const_ptr(majit_ir::GcRef(*value as usize)));
            }
        }

        let cpu = self.attempt().meta.blackhole_cpu();
        self.attempt()
            .meta
            .staticdata
            .blackholeinterpbuilder
            .borrow_mut()
            .debug_assert_cpu(cpu);
        let outcome = {
            let mut pool = crate::pyjitpl::SharedBlackholeInterpPool::new(
                &self.attempt().meta.staticdata.blackholeinterpbuilder,
            );
            drive_multi_frame_blackhole(
                &mut pool,
                framestack,
                layout.clone(),
                vinfo_ptr,
                virtualizable_ptr,
                // PyFrame's operand-stack base; a state-field machine's
                // `[.. ; virt]` array starts at 0 and a heap virtualizable reaches
                // here with a null vinfo, so the base is never read.
                0,
                self.attempt().meta.staticdata.as_ref(),
                last_exc_value,
                raising_exception,
                per_frame,
                on_enter_level,
                on_leave_level,
                jitdrivers_sd,
                abort_banks.as_mut().map(|banks| banks.as_mut_slice()),
            )
        };
        let MultiFrameBlackholeResult { outcome, terminal } = outcome;
        if crate::majit_log_enabled() {
            eprintln!("[bh] abort-blackhole: convert_and_run → {:?}", outcome);
        }
        // The chain has run: it executed the rest of the half-finished opcodes
        // against the real heap.  The sym image the Abort arm staged predates
        // those effects, so applying it would roll `state` back to before them.
        // A terminal image or covering ContinueRunningNormally lists replace
        // that stash; keep it only when the chain produced neither.
        let crn_lists_cover = match &outcome {
            crate::jitexc::JitException::ContinueRunningNormally(args) => {
                layout.has_no_scalar_identity() || layout.crn_reds_are_identity(args)
            }
            _ => false,
        };
        if terminal.is_some() || crn_lists_cover {
            self.attempt().meta.single_pass_scalar_values = None;
            self.attempt().meta.single_pass_ref_scalar_values = None;
            self.attempt().meta.single_pass_virt_array_values = None;
        } else if crate::majit_log_enabled() {
            eprintln!(
                "[bh] abort-blackhole: no terminal image — state falls back to \
                 the staged sym scalars"
            );
        }
        // `warmspot.py handle_jitexception` raises `DoneWithThisFrame*` /
        // `ExitFrameWithExceptionRef` or re-enters the portal; it never
        // restores a nested jitcode's banks onto the portal virtualizable.
        // State-field machines write the identity-slot slice back. A Python
        // portal has none (`has_no_scalar_identity`): the chain already
        // ran vable ops against the live frame, and the terminal image of a
        // function jitcode starts with an int that `restore_single_frame`
        // would store as `PyreJitState.frame`.
        let writeback = |state: &mut S, resume_pc: usize| {
            if layout.has_no_scalar_identity() {
                return;
            }
            let Some(terminal) = terminal.as_ref() else {
                return;
            };
            let (ints, refs, floats) = abort_blackhole_restore_banks(&layout, terminal);
            let meta = S::build_meta(state, resume_pc, env);
            state.restore_banked3(&meta, ints, refs, floats);
            state.recover_after_compiled_run();
        };
        match outcome {
            // The bottommost frame reached its `jit_merge_point`
            // (`blackhole.py:1068-1069`): resume the interpreter at the green
            // pc it reported.  Every `greens` declaration puts `pc` first.
            crate::jitexc::JitException::ContinueRunningNormally(args) => {
                let args = *args;
                // `bhimpl_jit_merge_point` already built the six lists.
                // `warmspot.py handle_jitexception` reads them in place.
                let Some(&resume_pc) = args.green_int.first() else {
                    // Unreachable for any declared jitdriver — every `greens`
                    // declaration puts `pc` first.  Do NOT return `None`: that
                    // is the pre-chain decline answer, and the chain has
                    // already run the aborted opcodes' tails against the real
                    // heap, so the caller's source-pc handoff would execute
                    // them a second time.  Ending the dispatch loop is the
                    // only outcome here that cannot double-apply.
                    debug_assert!(false, "merge point reported no green pc");
                    eprintln!(
                        "[bh] abort-blackhole: ContinueRunningNormally with no green pc \
                         AFTER the chain ran — ending the dispatch loop rather than \
                         replaying the aborted opcodes"
                    );
                    writeback(state, usize::MAX);
                    self.attempt().meta.single_pass_finish = true;
                    return Some(PortalResume::ContinueRunningNormally(args));
                };
                // A negative green is not a guest pc. `as usize` wraps it
                // and the dispatch loop resumes in unrelated code. The
                // chain has already run, so end it the same way a missing
                // green does. The other greens still go back: the epilogue
                // reads them after the loop ends.
                let Ok(resume_pc) = usize::try_from(resume_pc) else {
                    debug_assert!(false, "merge point reported a negative green pc");
                    eprintln!(
                        "[bh] abort-blackhole: ContinueRunningNormally green pc {resume_pc} \
                         is not a position — ending the dispatch loop"
                    );
                    writeback(state, usize::MAX);
                    self.attempt().meta.single_pass_finish = true;
                    return Some(PortalResume::ContinueRunningNormally(args));
                };
                // `iirrr` portal registers pack greens in front of reds
                // (`next_instr`, `is_being_profiled`, then `pycode`). A
                // state with no scalar identity slots has `int_scalar_base`
                // 0, so the int bank's first word is that green pc.
                // `restore` reads `values[0]` as the red frame.
                // `ContinueRunningNormally` already split the colors
                // (`warmspot.py handle_jitexception`); re-enter with the
                // reds. A state-field machine keeps the identity-slot
                // slice: its reds live past `int_scalar_base`.
                let meta = S::build_meta(state, resume_pc, env);
                let (ints, refs, floats) = crn_restore_banks(&layout, terminal.as_ref(), &args);
                state.restore_banked3(&meta, ints, refs, floats);
                state.recover_after_compiled_run();
                Some(PortalResume::ContinueRunningNormally(args))
            }
            // The portal itself returned inside the blackhole
            // (`blackhole.py _done_with_this_frame`).  There is no forward
            // green pc; the native dispatch loop must exit and run its own
            // post-loop return, which is what `single_pass_finish` tells the
            // `jit_merge_point!` hook to do — it breaks before reading the pc.
            crate::jitexc::JitException::DoneWithThisFrameVoid
            | crate::jitexc::JitException::DoneWithThisFrameInt(_)
            | crate::jitexc::JitException::DoneWithThisFrameRef(_)
            | crate::jitexc::JitException::DoneWithThisFrameFloat(_) => {
                // `usize::MAX` is the same "no forward pc" sentinel the
                // guard-failure resume uses for this outcome.  It reaches
                // `build_meta` only as the `header_pc` the `#[jit_interp]`
                // impl ignores, and the hook breaks before using it as a pc.
                //
                // Publish the scalar the chain returned.  A dispatch JitCode
                // that lowered the source post-loop epilogue has already run it
                // here, so the value IS the portal's result; leaving it unread
                // makes the hook break and native Rust run that suffix a second
                // time.  Void carries no scalar and leaves the latch empty.
                // Ref publishes `Value::Ref`, the same latch Int and Float use.
                match &outcome {
                    crate::jitexc::JitException::DoneWithThisFrameInt(v) => {
                        self.attempt().meta.single_pass_finish_values =
                            Some(core::iter::once(Value::Int(*v)).collect());
                    }
                    crate::jitexc::JitException::DoneWithThisFrameFloat(v) => {
                        self.attempt().meta.single_pass_finish_values =
                            Some(core::iter::once(Value::Float(*v)).collect());
                    }
                    crate::jitexc::JitException::DoneWithThisFrameRef(v) => {
                        self.attempt().meta.single_pass_finish_values =
                            Some(core::iter::once(Value::Ref(*v)).collect());
                    }
                    _ => {}
                }
                writeback(state, usize::MAX);
                self.attempt().meta.single_pass_finish = true;
                let portal = self.dispatch_jitcode();
                Some(PortalResume::DoneWithThisFrame(Some(
                    greens_from_blackhole_registers(portal.as_deref(), terminal.as_ref()),
                )))
            }
            // `blackhole.py _exit_frame_with_exception` → the exception
            // escaped every converted frame.  Hand it to the interpreter's own
            // machinery.
            //
            // `JitState::deliver_blackhole_exception` defaults to `None` — an
            // interpreter with no exception surface has nothing to hand it to.
            // That answer must NOT become this function's `None`, which means
            // "declined before running anything" and sends the caller to the
            // source-pc handoff: the chain has already executed the aborted
            // opcodes' tails against the real heap, so that handoff would run
            // them twice.  Upstream cannot reach this — `blackhole.py
            // convert_and_run_from_pyjitpl` does not return, it propagates the
            // exception out to `warmspot.py handle_jitexception` — so
            // ending the dispatch loop is the closest non-replaying answer.
            // A frontend that wants the exception implements the hook.
            // The chain stopped without finishing the frame
            // (`JitException::BailToInterpreter`).  The frame's own resume
            // coordinate is stamped, but this driver resumes at a GREEN pc and
            // the bail reports a jitcode one, so there is no pc to hand back.
            // End the dispatch loop for the same reason the no-surface
            // exception arm below does: the chain has already executed the
            // aborted opcodes' tails against the real heap, so the `None`
            // source-pc handoff would run them twice.
            crate::jitexc::JitException::BailToInterpreter => {
                // The terminal image is the nested jitcode's register
                // file (e.g. `new` with 5 ints), not the portal
                // virtualizable (`PyFrame` has 6 scalars). Writing it
                // back panics in `virt_restore_scalars_raw` and would
                // smash the live frame residuals already updated.
                // Leave `state` as the heap left it.
                // Upstream's blackhole never returns. The interpret
                // portal panics with this residual instead of rewinding.
                self.attempt().meta.interpret_bail_residual = Some(
                    terminal
                        .as_ref()
                        .and_then(|image| image.bail_residual.clone())
                        .unwrap_or_else(|| "BailToInterpreter".to_owned()),
                );
                self.attempt().meta.single_pass_finish = true;
                let portal = self.dispatch_jitcode();
                Some(PortalResume::BailToInterpreter(Some(
                    greens_from_blackhole_registers(portal.as_deref(), terminal.as_ref()),
                )))
            }
            crate::jitexc::JitException::ExitFrameWithExceptionRef(exc) => {
                let portal = self.dispatch_jitcode();
                let args = Some(greens_from_blackhole_registers(
                    portal.as_deref(),
                    terminal.as_ref(),
                ));
                let Some(resume_pc) = state.deliver_blackhole_exception(exc) else {
                    // `convert_and_run_from_pyjitpl` raises
                    // `ExitFrameWithExceptionRef`; PortalResume does not
                    // carry the exception, so park it where a frontend
                    // that returned None still reads residual-call raises.
                    crate::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(exc.0 as i64));
                    eprintln!(
                        "[bh] abort-blackhole: exception escaped every converted frame and \
                         this interpreter has no `deliver_blackhole_exception` — ending the \
                         dispatch loop rather than replaying the aborted opcodes"
                    );
                    writeback(state, usize::MAX);
                    self.attempt().meta.single_pass_finish = true;
                    return Some(PortalResume::ExitFrameWithException {
                        pc: usize::MAX,
                        args,
                    });
                };
                writeback(state, resume_pc);
                Some(PortalResume::ExitFrameWithException {
                    pc: resume_pc,
                    args,
                })
            }
        }
    }

    fn clear_single_pass_finish(&mut self) {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return;
        }
        unsafe {
            (*ptr).meta.single_pass_finish = false;
            (*ptr).meta.single_pass_finish_values = None;
        }
    }

    /// `pyjitpl.py finishframe` only raises `DoneWithThisFrame*` with this
    /// frame's `resultbox`. A leftover flag or word from a prior walk is
    /// another call's resultbox.
    fn clear_finish_latches(&mut self) {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return;
        }
        unsafe {
            (*ptr).meta.single_pass_finish = false;
            (*ptr).meta.single_pass_finish_values = None;
            (*ptr).meta.back_edge_finish_word = None;
        }
    }

    /// Whether the just-published single-pass outcome came from a terminal
    /// dispatch return (`TraceAction::Finish`) rather than a `CloseLoop`
    /// back-edge. A CloseLoop resumes the native loop at the merge-point green
    /// pc and keeps interpreting; a Finish means the interpreted function has
    /// returned, so the native dispatch loop must EXIT and run its own
    /// post-loop return once. The walk-final pc captured for a Finish is the
    /// interpreter pc past the terminal opcode, which only lands past the
    /// program end (making `while pc < size` exit) when the terminal is the
    /// last opcode — a mid-program terminal would otherwise re-enter the loop.
    /// The macro reads this to `break` instead of resuming at that pc.
    /// Consumes (`take`s) the flag.
    pub fn take_single_pass_finish(&mut self) -> bool {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return false;
        }
        let attempt = unsafe { &mut *ptr };
        let finish = std::mem::replace(&mut attempt.meta.single_pass_finish, false);
        if finish {
            // The Finish arm also publishes `back_edge_finish_word` for the
            // function-entry Run drain. Consuming the flag without the word
            // leaves that resultbox for the next portal call.
            let _ = attempt.meta.back_edge_finish_word.take();
        }
        finish
    }

    /// Integer FINISH result produced by a single-pass tracing walk.
    pub fn take_single_pass_finish_int(&mut self) -> Option<i64> {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return None;
        }
        let values = unsafe { (*ptr).meta.single_pass_finish_values.take() }?;
        match values.first() {
            Some(Value::Int(v)) => Some(*v),
            Some(Value::Float(v)) => Some(v.to_bits() as i64),
            _ => None,
        }
    }

    /// Ref FINISH result produced by a single-pass tracing walk.
    ///
    /// `compile.py DoneWithThisFrameDescrRef`: the address
    /// `warmstate.py execute_assembler` returns for a REF portal.
    pub fn take_single_pass_finish_ref(&mut self) -> Option<usize> {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return None;
        }
        let values = unsafe { (*ptr).meta.single_pass_finish_values.take() }?;
        match values.first() {
            Some(Value::Ref(v)) => Some(v.as_usize()),
            _ => None,
        }
    }

    /// Float FINISH result produced by a single-pass tracing walk.
    pub fn take_single_pass_finish_float(&mut self) -> Option<f64> {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return None;
        }
        let values = unsafe { (*ptr).meta.single_pass_finish_values.take() }?;
        match values.first() {
            Some(Value::Float(v)) => Some(*v),
            Some(Value::Int(v)) => Some(f64::from_bits(*v as u64)),
            _ => None,
        }
    }

    /// The FINISH arguments of the compiled run a `back_edge*` call just made,
    /// when that run ended in FINISH. `compile.py` marks a FINISH descr
    /// `final_descr = True`: the traced function has RETURNED, so the portal
    /// must return rather than resume the interpreter — upstream's `handle_fail`
    /// raises `jitexc.DoneWithThisFrame*` at this point. The `back_edge*`
    /// signature is `Option<resume_pc>` and cannot say "returned", so the value
    /// travels here. Call immediately after `back_edge*`; consumes (`take`s) it.
    ///
    /// A caller that drains this must return from the portal without using the
    /// `Some(resume_pc)` the same call produced: that pc is the back edge, and
    /// resuming there re-runs the loop the compiled run already completed.
    pub fn take_back_edge_finish(&mut self) -> Option<Vec<Value>> {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return None;
        }
        let meta = unsafe { &mut (*ptr).meta };
        // The int fast path publishes one word. `get_result` for
        // `DoneWithThisFrameDescrInt` is that word, not an exit-value buffer.
        if let Some(value) = meta.back_edge_finish_word.take() {
            self.clear_single_pass_finish();
            return Some(vec![Value::Int(value)]);
        }
        // The latch holds the exit values in their decoded storage, which is
        // inline for the widths a finish actually returns. Taken rather than
        // copied: the buffer is owned here and has no reader left, so a width
        // that did spill hands its allocation over instead of duplicating it.
        let values = meta.back_edge_finish.take();
        if values.is_some() {
            self.clear_single_pass_finish();
        }
        values.map(smallvec::SmallVec::into_vec)
    }

    /// [`Self::take_back_edge_finish`] projected onto one integer word — the
    /// return shape of an `-> i64` `#[jit_interp]` portal. A `Float` finish
    /// argument is projected by its bits, matching how such a portal spells a
    /// float return (`f64::to_bits() as i64`).
    pub fn take_back_edge_finish_int(&mut self) -> Option<i64> {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return None;
        }
        let meta = unsafe { &mut (*ptr).meta };
        if let Some(value) = meta.back_edge_finish_word.take() {
            self.clear_single_pass_finish();
            return Some(value);
        }
        let values = meta.back_edge_finish.take()?;
        self.clear_single_pass_finish();
        match values.first() {
            Some(Value::Int(v)) => Some(*v),
            Some(Value::Float(v)) => Some(v.to_bits() as i64),
            _ => None,
        }
    }

    /// [`Self::take_back_edge_finish`] projected onto one ref address — the
    /// return shape of a `*mut T` / `*const T` `#[jit_interp]` portal.
    /// `DoneWithThisFrameDescrRef.get_result` is that address.
    pub fn take_back_edge_finish_ref(&mut self) -> Option<usize> {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return None;
        }
        let meta = unsafe { &mut (*ptr).meta };
        if let Some(value) = meta.back_edge_finish_word.take() {
            self.clear_single_pass_finish();
            return Some(value as usize);
        }
        let values = meta.back_edge_finish.take()?;
        self.clear_single_pass_finish();
        match values.first() {
            Some(Value::Ref(v)) => Some(v.as_usize()),
            _ => None,
        }
    }

    /// [`Self::take_back_edge_finish`] projected onto one float word — the
    /// return shape of an `-> f64` `#[jit_interp]` portal.
    pub fn take_back_edge_finish_float(&mut self) -> Option<f64> {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return None;
        }
        let meta = unsafe { &mut (*ptr).meta };
        if let Some(value) = meta.back_edge_finish_word.take() {
            self.clear_single_pass_finish();
            return Some(f64::from_bits(value as u64));
        }
        let values = meta.back_edge_finish.take()?;
        self.clear_single_pass_finish();
        match values.first() {
            Some(Value::Float(v)) => Some(*v),
            Some(Value::Int(v)) => Some(f64::from_bits(*v as u64)),
            _ => None,
        }
    }

    /// Push the walk's scalar state fields into native `state`. The walk
    /// advances a scalar (notably a SEL's new `selected`) on the sym only;
    /// native `state` stays at its trace-start value until this write-back.
    /// The values were captured off the still-live sym inside the CloseLoop
    /// arm (`single_pass_scalar_values`, scalar index order) — the arm clears
    /// the sym before returning, so they cannot be re-read here. Consumes
    /// (`take`s) the stash. No-op when no CloseLoop stashed values (the hot
    /// path) or the state has no scalar fields. Called from the whole-circuit
    /// single-pass `jit_merge_point!` branch, before `recover_after_compiled_run`
    /// so recover refines the storage-derived caches (e.g. stacksize from the
    /// now-current selected) from the written-back scalars.
    #[inline]
    pub fn writeback_scalar_state_fields(&mut self, state: &mut S) {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return;
        }
        if let Some(values) = unsafe { (*ptr).meta.single_pass_scalar_values.take() } {
            state.writeback_scalar_state_fields_from_values(&values);
        }
    }

    /// Push the walk's ref state fields into native `state`.
    ///
    /// The ref twin of [`Self::writeback_scalar_state_fields`], and its
    /// consumer is the one the twin does not have: a resume whose native
    /// `state` was left behind by a compiled run rather than kept current by
    /// the interpreter. Consumes (`take`s) the stash; no-op when the close
    /// staged none or the state declares no ref fields.
    #[inline]
    pub fn writeback_ref_scalar_state_fields(&mut self, state: &mut S) {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return;
        }
        let Some(values) = (unsafe { (*ptr).meta.single_pass_ref_scalar_values.take() }) else {
            return;
        };
        for (index, value) in values.into_iter().enumerate() {
            state.writeback_live_ref_scalar_state_field(index, value);
        }
    }

    /// Push the walk's loop-carried virtualizable-array element values into
    /// native `state`, the array analog of `writeback_scalar_state_fields`. The
    /// walk mutates the array on the trace-ctx shadow; native `state`'s array is
    /// stale at the close because `synchronize_virtualizable` skips the
    /// write-back when `VirtualizableInfo::outer_executor_owns_state` is set —
    /// the observer/replay merge-point form, where an outer executor owns the
    /// live struct. Without this, the compiled-loop seed
    /// (`extract_live_values` reads native `state`) reflects the trace-start
    /// array, so the loop re-executes the peeled iteration — double-firing any
    /// side-effecting residual. Consumes (`take`s) the stash. No-op when the
    /// state has no virtualizable array. Called from the whole-circuit
    /// single-pass `jit_merge_point!` branch, after `writeback_scalar_state_fields`
    /// and before `recover_after_compiled_run`.
    #[inline]
    pub fn writeback_virt_array_state_fields(&mut self, state: &mut S) {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return;
        }
        if let Some(values) = unsafe { (*ptr).meta.single_pass_virt_array_values.take() } {
            let bits: Vec<i64> = values
                .iter()
                .map(|v| crate::trace_ctx::value_to_raw_bits(*v))
                .collect();
            state.writeback_virt_array_state_fields_from_values(&bits);
        }
    }

    pub fn discard_single_pass_resume(&mut self) {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return;
        }
        unsafe {
            (*ptr).meta.single_pass_compiled_key = None;
            (*ptr).meta.single_pass_scalar_values = None;
            (*ptr).meta.single_pass_ref_scalar_values = None;
            (*ptr).meta.single_pass_virt_array_values = None;
            (*ptr).continue_running_normally_payload = None;
        }
    }

    pub fn log_single_pass_parity_resume(&self, resume_pc: usize, state: &S, env: &S::Env) {
        if !portal_rca_enabled() {
            return;
        }
        if resume_pc == usize::MAX {
            // The finish sentinel: the interpreted function returned, so there
            // is no resume coordinate to build a state image against.
            eprintln!("[portal-rca][parity-crn] resume_pc=<finish>");
            return;
        }
        let key = self.attempt().meta.single_pass_compiled_key;
        let meta = S::build_meta(state, resume_pc, env);
        eprintln!("[portal-rca][parity-crn] resume_pc={resume_pc} compiled_key={key:?}");
        if let Some(dump) = state.debug_state_fields(&meta) {
            eprintln!("[portal-rca][parity-crn-state]\n{dump}");
        }
    }

    /// RPython JC_TRACING parity: true only when tracing this specific
    /// key. `target_raw` is the structured `(code_ptr, pc)` greenkey
    /// matching pyjitpl.py:1396-1401's element-wise comparison.
    #[inline]
    pub fn is_tracing_key(&self, target_raw: (usize, usize)) -> bool {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            return false;
        }
        unsafe { (*ptr).meta.is_tracing_key(target_raw) }
    }

    /// Whether the driver is currently tracing a bridge.
    ///
    /// This reports the `self.resumekey` CLASS (pyjitpl.py:2905 / 2939), which
    /// now survives a declined bridge attempt. Both consumers want a live
    /// session rather than the bare class — `close_loop_args_at` reads it
    /// mid-walk to decide whose LABEL types the JUMP must match, and
    /// `ll_portal_runner` reads it to force concrete force-helper calls onto
    /// the plain interpreter — but `self.attempt().sym` is not the liveness signal:
    /// `start_bridge_tracing` sets `bridge_info` (through
    /// `start_retrace_from_guard`) and then runs `rebuild_from_resumedata`
    /// BEFORE `self.attempt().sym = Some(sym)`, so the protection window opens while
    /// `sym` is still `None`. Narrowing this to a live session needs a signal
    /// that spans the whole window, so it is left as the class for now.
    #[inline]
    pub fn is_bridge_tracing(&self) -> bool {
        // `ll_portal_runner` consults this on every CALL_ASSEMBLER entry.
        // An idle portal after `bound_reached` finally has no recording
        // session (`warmstate.py execute_assembler`); skip the thread word.
        let ptr = self.recording_attempt_ptr();
        if ptr.is_null() {
            return false;
        }
        unsafe { (*ptr).meta.bridge_info().is_some() }
    }

    /// The green key of the active trace, if any.
    pub fn current_trace_green_key(&mut self) -> Option<u64> {
        self.attempt().meta.trace_ctx().map(|ctx| ctx.green_key())
    }

    /// pyjitpl.py compile_loop + raise_if_successful bookkeeping,
    /// shared by the `CloseLoop` and `CloseLoopWithArgs` arms.  Captures the
    /// start cell BEFORE `compile_loop` drains the trace ctx, compiles, and on
    /// success stashes the just-compiled key for the single-pass direct-entry
    /// hook. The loop's merge-point pc is the cell's greens
    /// (`warmstate.py` `BaseJitCell`), not a field written here.
    fn compile_and_record_loop(&mut self, jump_args: &[Operand]) -> crate::CompileOutcome {
        let (loop_header_pc, loop_green_key) = match self.attempt().meta.trace_ctx() {
            Some(ctx) => (Some(ctx.header_pc), Some(ctx.green_key())),
            None => (None, None),
        };
        if crate::closedbg_enabled() {
            eprintln!(
                "@@@CLOSE LOOP-COMPILE green_key={} header_pc={} jump_args={}",
                loop_green_key.map(|k| k as i64).unwrap_or(-1),
                loop_header_pc.map(|p| p as i64).unwrap_or(-1),
                jump_args.len()
            );
        }
        let outcome = self.attempt().meta.compile_loop(jump_args);
        // `warmstate.py bound_reached` `finally: cell.flags &= ~JC_TRACING`
        // runs when the consumed `TraceCtx` drops its `TracingCellMark`, or
        // in `JitDriver::close_bound_reached_attempt` when a NestedTraceGuard
        // took the cell.
        if crate::closedbg_enabled() {
            eprintln!(
                "@@@CLOSE LOOP-COMPILE outcome={:?}",
                match &outcome {
                    crate::CompileOutcome::Compiled { .. } => "Compiled",
                    crate::CompileOutcome::Cancelled => "Cancelled",
                    crate::CompileOutcome::Aborted => "Aborted",
                    crate::CompileOutcome::SwitchToBlackhole { .. } => "SwitchToBlackhole",
                }
            );
        }
        if matches!(outcome, crate::CompileOutcome::Compiled { .. })
            && let Some(k) = self.attempt().meta.last_compiled_key()
        {
            // Stash the just-compiled loop's key so the merge-point hook
            // can arm the CRN/lazy back-edge label entry with the
            // walk-final state instead of replaying the walked peeled
            // preamble (cross-loop-cut: this is cut_inner_green_key).
            self.attempt().meta.single_pass_compiled_key = Some(k);
        }
        outcome
    }

    /// ResumeFromInterpDescr parity: data needed to compile an entry bridge
    /// from the currently active trace.
    ///
    /// An entry bridge starts with the unoptimized interpreter arguments and
    /// closes with a JUMP into an already-compiled loop.  The key it attaches
    /// to is `original_boxes[:num_green_args]` — the greens of the merge point
    /// tracing STARTED at (`_compile_and_run_once`, pyjitpl.py), with
    /// no function-entry versus loop-header distinction; whether the trace came
    /// from the interpreter at all is already decided by the absent bridge
    /// origin at the caller.
    pub fn compile_trace_entry_data(&mut self) -> Option<u64> {
        let original_green_key = self
            .attempt()
            .meta
            .trace_ctx()
            .map(|ctx| ctx.root_green_key())?;
        self.attempt().meta.trace_meta()?;
        Some(original_green_key)
    }

    /// `pyjitpl.py run_blackhole_interp_to_cancel_tracing` → `blackhole.py
    /// convert_and_run_from_pyjitpl`: stage the aborted framestack, its walk
    /// image and the state-field seed in `pending_abort_blackhole` for the
    /// `jit_merge_point` hook. Every `SwitchToBlackhole` reason takes this,
    /// `ABORT_SEGMENTED_TRACE` included.
    fn stage_switch_to_blackhole(&mut self, abort_raising_exception: bool) {
        let mut aborted_walk = None;
        let mut aborted = self.attempt().meta.tracing.as_mut().and_then(|ctx| {
            ctx.aborted_framestack.take().map(|stack| {
                aborted_walk = ctx.aborted_walk.take();
                stack
            })
        });
        if let Some(ctx) = self.attempt().meta.tracing.as_ref() {
            if aborted_walk.is_none()
                && let Some(ref mut fs) = aborted
            {
                for frame in fs.frames.iter_mut() {
                    frame.freeze_values_into_const_boxes(ctx);
                }
            }
            if self.attempt().meta.interpret_framestack_for_abort {
                for frame in self.attempt().meta.framestack.frames.iter_mut() {
                    frame.freeze_values_into_const_boxes(ctx);
                }
            }
        }
        let virt_and_ptr = self.attempt().meta.trace_ctx().map(|ctx| {
            (
                ctx.collect_virtualizable_element_values(),
                ctx.virtualizable_heap_ptr().map_or(0, |p| p as i64),
            )
        });
        // A failed instruction has no executable blackhole continuation
        // (`run_blackhole_interp_to_cancel_tracing` /
        // `publish_walk_abort_handoff`).
        let staged =
            aborted
                .or_else(|| {
                    (self.attempt().meta.interpret_framestack_for_abort
                        && !self.attempt().meta.framestack.is_empty()
                        && !self.attempt().meta.tracing.as_ref().is_some_and(|ctx| {
                            ctx.abort_after_panic || ctx.symbolic_residual_abort
                        }))
                    .then(|| {
                        std::mem::replace(
                            &mut self.attempt().meta.framestack,
                            crate::pyjitpl::MIFrameStack::empty(),
                        )
                    })
                })
                .filter(|framestack| !framestack.is_empty())
                .map(|framestack| {
                    let (virt_array_values, virtualizable_ptr) = virt_and_ptr.unwrap_or((None, 0));
                    (framestack, virt_array_values, virtualizable_ptr)
                });
        if let Some((framestack, virt_array_values, virtualizable_ptr)) = staged {
            let (scalar_values, ref_scalar_values) = match self.attempt().meta.trace_ctx() {
                Some(ctx) => (
                    ctx.close_scalar_values.take().unwrap_or_default(),
                    ctx.close_ref_scalar_values.take().unwrap_or_default(),
                ),
                None => (Vec::new(), Vec::new()),
            };
            let (scalar_values, ref_scalar_values) =
                if scalar_values.is_empty() && ref_scalar_values.is_empty() {
                    if let Some(sym) = self.attempt().sym.as_ref() {
                        (
                            S::collect_scalar_state_field_values(sym),
                            S::collect_ref_scalar_state_field_values(sym),
                        )
                    } else {
                        (Vec::new(), Vec::new())
                    }
                } else {
                    (scalar_values, ref_scalar_values)
                };
            let (last_exc_value, raising_exception, abort_banks) = match aborted_walk {
                Some(image) => (
                    image.last_exc_value,
                    image.raising_exception,
                    Some(image.banks),
                ),
                None => (
                    self.attempt().meta.last_exc_value,
                    abort_raising_exception,
                    None,
                ),
            };
            self.attempt().meta.pending_abort_blackhole = Some(PendingAbortBlackhole {
                framestack,
                scalar_values,
                ref_scalar_values,
                virt_array_values,
                virtualizable_ptr,
                last_exc_value,
                raising_exception,
                abort_banks,
            });
        }
    }

    /// pyjitpl.py run_blackhole_interp_to_cancel_tracing
    /// run_blackhole_interp_to_cancel_tracing: a fresh trace has
    /// executed its portal body forward with real residual heap
    /// effects.  Before dropping that live frame, publish its
    /// current source pc and scalar state for the single-pass
    /// jit_merge_point hook.  The hook restores those scalars,
    /// runs `recover_after_compiled_run`, and continues the native
    /// interpreter from this pc rather than replaying the committed
    /// trace prefix.
    ///
    /// Bridge/compiled guard-failure recovery owns a separate
    /// blackhole resume path below `back_edge_internal`; do not
    /// feed that path through this fresh-trace handoff.
    ///
    /// Unless the bridge was entered at the guard's own position
    /// — then there was no separate resume: the walk is the only
    /// thing that ran, and it ran the failing opcode's tail. Its
    /// frames are the sole record of where that left the
    /// interpreter, so this bridge needs the handoff for the
    /// same reason a fresh trace does.
    ///
    /// `handle_guard_failure` catches `SwitchToBlackhole` with
    /// `run_blackhole_interp_to_cancel_tracing` →
    /// `MetaInterp.aborted_tracing` →
    /// `convert_and_run_from_pyjitpl` on the live framestack.
    /// A deterministic bridge abort (`BC_ABORT`, a refused
    /// walk-local residual) is still that abort: converting
    /// from the abort point finishes the half-opcode. Returning
    /// `None` from `bridge_from_guard_resume_position` would
    /// take `ResumeGuardDescr.handle_fail`'s else-arm
    /// (`resume_in_blackhole` from the guard deadframe) and
    /// replay residuals the walk already executed
    /// (`note_residual_committed` / `ITER_NEXT`).
    fn stage_cancel_tracing_handoff(&mut self, abort_raising_exception: bool) {
        // This gate asks whether the session still has a bridge
        // artifact to resume into, which is the PHASE, not the
        // resumekey class. A declined attempt has none, so it takes
        // the fresh-trace handoff exactly as it did when the decline
        // arms cleared `bridge_info`.
        if !(self.attempt().meta.bridge_info().is_none()
            || self.attempt().bridge_attempt_declined
            || self.attempt().bridge_entered_at_guard_resume)
        {
            return;
        }
        let pc = self
            .attempt()
            .meta
            .trace_ctx()
            .and_then(|ctx| ctx.walk_final_pc);
        if let Some(pc) = pc {
            self.publish_single_pass_outcome(pc);
            if let Some(scalars) = self
                .attempt()
                .meta
                .trace_ctx()
                .and_then(|ctx| ctx.close_scalar_values.take())
            {
                self.attempt().meta.single_pass_scalar_values = Some(scalars);
            } else if let Some(sym) = self.attempt().sym.as_ref() {
                let scalars = S::collect_scalar_state_field_values(sym);
                if !scalars.is_empty() {
                    self.attempt().meta.single_pass_scalar_values = Some(scalars);
                }
            }
            let virt_elems = self
                .attempt()
                .meta
                .trace_ctx()
                .and_then(|ctx| ctx.collect_virtualizable_element_values());
            if let Some(elems) = virt_elems {
                self.attempt().meta.single_pass_virt_array_values = Some(elems);
            }
        }
        self.stage_switch_to_blackhole(abort_raising_exception);
    }

    /// pyjitpl.py `_create_segmented_trace_and_blackhole` loop arm:
    ///
    /// ```python
    /// target_token = compile.compile_simple_loop(
    ///     metainterp, greenkey, metainterp.history.trace,
    ///     fake_runtime_boxes, enable_opts, cut_at, patch_jumpop_at_end=False)
    /// jd_sd.warmstate.attach_procedure_to_interp(
    ///     greenkey, target_token.targeting_jitcell_token)
    /// ```
    ///
    /// Split out of the `TraceAction::SegmentedLoop` arm so the arm can host
    /// the bridge else-arm (pyjitpl.py) beside it without the two
    /// compiles pushing the shared handoff and blackhole tail apart.
    fn compile_segmented_loop(&mut self) {
        self.attempt().meta.compile_and_attach_segmented_loop();
    }

    /// RPython rlib.jit.current_trace_length().
    /// Returns the number of ops in the active trace, or -1 if not tracing.
    pub fn current_trace_length(&mut self) -> i64 {
        match self.attempt().meta.trace_ctx() {
            Some(ctx) => ctx.num_ops() as i64,
            None => -1,
        }
    }

    /// Abort the active trace and clear driver-owned symbolic state.
    pub fn abort_current_trace(&mut self, permanent: bool) {
        if self.attempt().meta.is_tracing() {
            self.attempt().meta.abort_trace(permanent);
            self.attempt().sym = None;
            self.attempt().meta.clear_trace_session();
            self.attempt().compile_trace_success = false;
            self.attempt().continue_running_normally_payload = None;
        }
    }

    /// reached_loop_header() called compile_trace() successfully and the
    /// driver should switch to compiled code after the merge-point closure
    /// returns.
    ///
    /// TODO: substitutes for `ContinueRunningNormally`
    /// stack unwind (`pyjitpl.py` `raise_if_successful`). RPython
    /// raises across the interpreter to break out of trace recording; the
    /// Rust dispatch loop cannot raise across the FFI boundary into
    /// `merge_point_keyed`, so a one-shot `bool` consumed by
    /// `take_compile_trace_success` substitutes. Same semantics: stop
    /// tracing immediately, switch into compiled code on next iteration.
    pub fn note_compile_trace_success(&mut self) {
        crate::debug::log_one("jit-summary", "compile-trace: note success");
        self.attempt().compile_trace_success = true;
        self.attempt().continue_running_normally_payload = None;
    }

    fn note_continue_running_normally(
        &mut self,
        values: Option<Vec<Value>>,
        restart_pc: Option<usize>,
    ) {
        self.attempt().compile_trace_success = true;
        self.attempt().continue_running_normally_payload =
            values.map(|values| (values, restart_pc));
    }

    pub fn compile_trace_success_pending(&self) -> bool {
        self.attempt().compile_trace_success
    }

    fn take_compile_trace_success(&mut self) -> bool {
        std::mem::take(&mut self.attempt().compile_trace_success)
    }

    fn take_continue_running_normally_payload(&mut self) -> Option<(Vec<Value>, Option<usize>)> {
        self.attempt().continue_running_normally_payload.take()
    }

    /// Tracing hook — call at the top of the dispatch loop.
    ///
    /// If tracing is active, calls `trace_fn` with the active [`MetaInterp`]
    /// (via which the closure can obtain the active [`crate::trace_ctx::TraceCtx`]) and
    /// symbolic state, then handles the result automatically:
    ///
    /// - `CloseLoop` → validates depths, collects jump args, compiles
    /// - `Finish` → compiles a terminal trace ending in `FINISH`
    /// - `Abort` → aborts trace (may retry later)
    /// - `AbortPermanent` → `aborted_tracing`; does not set `JC_DONT_TRACE_HERE`
    /// - `Continue` → no action
    ///
    /// # Example
    ///
    /// ```ignore
    /// driver.merge_point(|meta, sym| {
    ///     let ctx = meta.trace_ctx().expect("merge_point invariant");
    ///     trace_instruction(ctx, sym, program, pc, &state)
    /// });
    /// ```
    #[inline]
    pub fn merge_point<F>(&mut self, mut trace_fn: F)
    where
        F: FnMut(&mut MetaInterp<S::Meta>, &mut S::Sym) -> TraceAction,
    {
        if !self.attempt().meta.is_tracing() {
            return;
        }
        // A stash still here belongs to an earlier abort whose consumer never
        // ran (a `jit_merge_point!` expansion without a `state` argument, or a
        // non-macro driver).  It names frames from a finished walk, so drop it
        // rather than let this merge point's handoff read it.
        if let Some(pending) = self.attempt().meta.pending_abort_blackhole.take() {
            crate::pyjitpl::recycle_framestack(pending.framestack);
        }
        if self.attempt().sym.is_none() || self.attempt().meta.trace_meta().is_none() {
            crate::debug::log_one("jit-abort", "mp: abort:sym_none");
            self.attempt().meta.abort_trace(false);
            self.attempt().sym = None;
            self.attempt().meta.clear_trace_session();
            return;
        }

        // pyjitpl.py: when `reached_loop_header` returns WITHOUT
        // raising — the `current_merge_points.append` path at :3058-3060 — the
        // metainterp restores its pc and keeps executing the guest under
        // recording:
        //
        // ```python
        // self.pc = saved_pc
        // ...
        // # and the same MIFrame goes on with `opcode = ...; dispatch`
        // ```
        //
        // No guest instruction runs outside the recorder while the trace is
        // live. This driver's caller works the other way round: a merge point
        // that returns hands control back to the NATIVE dispatch loop, which
        // executes the instruction the merge point sits on
        // (`#pc = __sp_pc; continue;` in the `jit_merge_point!` expansion).
        // For every other outcome that is correct — the trace has ended. For
        // the append path it would execute one guest instruction with no IR op
        // recorded for it, and the next walk segment would resume a whole
        // instruction later with the sym still holding the previous
        // iteration's boxes. So the append path re-enters the walk HERE
        // instead of returning, which is what makes it upstream's "keep
        // interpreting" rather than "hand the guest back".
        //
        // Self-limiting the way upstream's scan is: the flag is set only when
        // the scan found NO same-greenkey merge point, and the same call
        // registers one, so the next visit takes the retrace/abort branch.
        loop {
            // Phase 1: split-borrow the attempt into meta and sym, run closure.
            let action = {
                let attempt = self.attempt();
                let Some(sym) = attempt.sym.as_mut() else {
                    crate::debug::log_one("jit-abort", "mp: abort:sym_none2");
                    attempt.meta.abort_trace(false);
                    attempt.meta.clear_trace_session();
                    return;
                };
                trace_fn(&mut attempt.meta, sym)
            }; // borrows dropped here

            // pyjitpl.py:1617-1620 places the `force_finish_trace` segmenting
            // check INSIDE the tracing loop, in `MIFrame.debug_merge_point`, so
            // a JC_FORCE_FINISH key segments before the 1.0x too-long check can
            // abort it.  Pyre's counterpart lives at the same place, in the
            // production tracer's `jit_merge_point` arm
            // (`jitcode_dispatch/mod.rs`, whose `create_segmented_trace` the
            // walk returns `DispatchOutcome::SegmentTrace` from); `trace.rs`
            // maps it onto the `TraceAction::SegmentedLoop` /
            // `SegmentedBridge` arm below.  `pyjitpl/dispatch.rs` carries a
            // second copy on `MIFrame::run_one_step`, which production tracing
            // does not go through.  A check here instead would be unreachable:
            // the walk returns `Continue` only once its framestack drains, and
            // an over-budget walk returns `Abort` from inside its own loop.

            // Phase 2: handle trace result with full access to self
            match action {
                TraceAction::Continue => {}
                TraceAction::CompileTrace => {
                    // Successful compile-into-existing-target: raise_if_successful()
                    // raises ContinueRunningNormally (pyjitpl.py), which
                    // bypasses the `except SwitchToBlackhole` handler, so only the
                    // successful live history teardown runs — `aborted_tracing`
                    // accounting is NOT reached on success (the loop/bridge counter
                    // was already bumped at backend-compile time).
                    self.attempt().meta.finish_trace_live();
                    // No aborted_tracing follows on success, so drop the
                    // pending_abort_* payload finish_trace_live staged (else it
                    // attaches this key to a later, unrelated abort's hook).
                    self.attempt().meta.clear_pending_abort();
                    self.attempt().sym = None;
                    self.attempt().meta.clear_trace_session();
                    self.attempt().compile_trace_success = true;
                    self.attempt().continue_running_normally_payload = None;
                    return;
                }
                TraceAction::CloseLoop => {
                    // Snapshot the walk-final (pc, reds) off the active TraceCtx
                    // BEFORE `compile_loop` (below) drains it, stashing onto the
                    // MetaInterp so the `__merge` wrapper can read it after the
                    // trace closes. `None` whenever the walk did not populate the
                    // reds.
                    //
                    // Resume pc is the walk-final green pc the dispatch stashed
                    // (an interpreter program pc, NOT the JitCode op cursor). The
                    // reds vector published here is INTENTIONALLY empty. The
                    // merge-point hook transfers walk-final loop state without it:
                    // scalar state fields (e.g. selected) are captured here from
                    // the still-live sym (`single_pass_scalar_values`) and written
                    // into native `state` by the macro hook after the walk closes,
                    // then `recover` re-derives the storage-backed cache fields
                    // (stacksize, storage refs) from the walk-advanced shared
                    // storage. `dispatch` does populate `ctx.walk_final_reds` from
                    // the merge point's red-operand slots, but that register-bank
                    // snapshot is NOT a valid `restore_values` source for the
                    // state-field model — those slots are type-grouped operand
                    // order, not `collect_jump_args` order, and include reds (e.g.
                    // floats) with no state-field target, so restoring them would
                    // write the wrong values. A JIT whose merge point carries real
                    // red operands would instead source reds here, but none that
                    // close exist today.
                    let pc = self
                        .attempt()
                        .meta
                        .trace_ctx()
                        .and_then(|ctx| ctx.walk_final_pc);
                    if let Some(p) = pc {
                        self.publish_single_pass_outcome(p);
                    }
                    // Capture the walk-final scalar state-field values off the
                    // still-live sym in scalar index order (idx `0..num_scalars`),
                    // BEFORE `self.attempt().sym = None` at the end of this arm drops them.
                    // native `state` is not in scope here (only in the
                    // `jit_merge_point!` macro expansion), so stash the values on
                    // the MetaInterp for the macro hook to apply after the close.
                    // Empty when the state has no scalar fields.
                    if let Some(scalars) = self
                        .attempt()
                        .meta
                        .trace_ctx()
                        .and_then(|ctx| ctx.close_scalar_values.take())
                    {
                        self.attempt().meta.single_pass_scalar_values = Some(scalars);
                    } else if let Some(sym) = self.attempt().sym.as_ref() {
                        let scalars = S::collect_scalar_state_field_values(sym);
                        if !scalars.is_empty() {
                            self.attempt().meta.single_pass_scalar_values = Some(scalars);
                        }
                    }
                    if let Some(ref_scalars) = self
                        .attempt()
                        .meta
                        .trace_ctx()
                        .and_then(|ctx| ctx.close_ref_scalar_values.take())
                    {
                        self.attempt().meta.single_pass_ref_scalar_values = Some(ref_scalars);
                    } else if let Some(sym) = self.attempt().sym.as_ref() {
                        let ref_scalars = S::collect_ref_scalar_state_field_values(sym);
                        if !ref_scalars.is_empty() {
                            self.attempt().meta.single_pass_ref_scalar_values = Some(ref_scalars);
                        }
                    }
                    // Capture the walk-final loop-carried virt-array element values
                    // off the still-live trace ctx (the walk mutated the ctx shadow,
                    // not native `state`), before `compile_loop` drains the ctx. The
                    // macro hook writes them into native `state` so the compiled loop
                    // resumes at S_{k+1} instead of re-executing the peeled iteration
                    // (pyjitpl.py live_arg_boxes += virtualizable_boxes).
                    // `None` when the state has no virtualizable array.
                    let virt_elems = self
                        .attempt()
                        .meta
                        .trace_ctx()
                        .and_then(|ctx| ctx.collect_virtualizable_element_values());
                    if let Some(elems) = virt_elems {
                        self.attempt().meta.single_pass_virt_array_values = Some(elems);
                    }
                    // pyjitpl.py reached_loop_header: `live_arg_boxes` is built ONCE, here at
                    // the top of `reached_loop_header`, and every consumer below
                    // reads that same list — the bridge's closing JUMP
                    // (line 2988 `compile_trace`), the merge-point scan
                    // (line 3019), and `current_merge_points.append` (line 3059).
                    //
                    // `remove_consts_and_duplicates` RECORDS a `SAME_AS` op for
                    // every constant or duplicate it rewrites, so normalizing once
                    // per consumer appends a duplicate set of them. On the path
                    // where a bridge close falls through to the loop close
                    // (`RetraceNeeded` / `Declined`) that second set lands after
                    // `compile_trace` sampled `potential_retrace_position`, moving
                    // every later trace position off by the number of rewrites.
                    // `reached_loop_header` (pyjitpl.py) runs on a live
                    // MIFrame and builds `live_arg_boxes` from `greenboxes +
                    // redboxes`; upstream has no "no symbolic state" arm, so the
                    // `None` fallback below stands in for an invariant rather than
                    // for a real state. It holds by construction: `merge_point`
                    // returns early when `self.attempt().sym.is_none()`, its walk loop head
                    // re-establishes `Some` on every iteration, and `trace_fn`
                    // receives `&mut S::Sym` — never `&mut self` — so nothing
                    // between the loop head and here can write the `Option`.
                    debug_assert!(
                        self.attempt().sym.is_some(),
                        "reached_loop_header: sym must be live on the CloseLoop arm",
                    );
                    // `reached_loop_header` built this list from the marker
                    // operands (`prepare_list_of_boxes`) and already ran
                    // `remove_consts_and_duplicates`. Both close routes
                    // (`opimpl_jit_merge_point` and header-revisit
                    // `close_header_revisit`) stash it on `close_jump_boxes`.
                    let live_arg_boxes: Vec<OpRef> = self
                        .attempt()
                        .meta
                        .trace_ctx()
                        .expect("reached_loop_header: CloseLoop requires a live TraceCtx")
                        .close_jump_boxes
                        .take()
                        .expect(
                            "reached_loop_header: close_jump_boxes must be built at this \
                             merge point (`opimpl_jit_merge_point` / `close_header_revisit`)",
                        )
                        .into_iter()
                        .map(|(o, _)| o)
                        .collect();
                    // recorder → compile edge (`MetaInterp.compile_loop`
                    // `live_arg_boxes`). `close_loop_live_values` still
                    // unpacks the recorder-namespace OpRef list.
                    let jump_boxes: Vec<Operand> = {
                        let rec = &mut self
                            .attempt()
                            .meta
                            .trace_ctx()
                            .expect("reached_loop_header: live TraceCtx")
                            .recorder;
                        live_arg_boxes
                            .iter()
                            .copied()
                            .map(|r| rec.box_for_operand(r))
                            .collect()
                    };
                    // pyjitpl.py reached_loop_header:
                    //
                    //     if not self.partial_trace:
                    //         ptoken = self.get_procedure_token(greenboxes)
                    //         if has_compiled_targets(ptoken):
                    //             self.compile_trace(live_arg_boxes, ptoken)
                    //     # raises in case it works
                    //
                    // The walker published the token key it reached (`close_jump_into_key`); this is
                    // the `compile_trace` call, and its success ends the trace exactly the way
                    // `raise_if_successful` (pyjitpl.py) does.
                    // Set when this visit already ran `compile_trace`, so the
                    // bridge-origin block below does not run it a second time.
                    // `reached_loop_header` calls `compile_trace` once per header visit.
                    let mut compile_trace_attempted = false;
                    if let Some(target_key) = self
                        .attempt()
                        .meta
                        .trace_ctx()
                        .and_then(|ctx| ctx.take_close_jump_into_key())
                    {
                        let mut result = crate::pyjitpl::BridgeCompileResult::Declined;
                        // Whether the close was actually evaluated.  Both conditions below are
                        // transient — `partial_trace` clears with the retrace it belongs to, and a
                        // key acquires compiled targets the moment its loop compiles — and
                        // upstream re-tests them at every later visit of the same header
                        // (pyjitpl.py:3001-3007 runs once per visit, with no memory of the last).
                        // Only an attempt that ran and did not compile may be latched below.
                        let mut attempted = false;
                        let mut continue_running_normally_values = None;
                        // pyjitpl.py `if not self.partial_trace:` — a retrace must not bridge
                        // into the very loop it exists to respecialize.
                        if self.attempt().meta.partial_trace().is_none()
                            && self.attempt().meta.has_compiled_targets(target_key)
                        {
                            compile_trace_attempted = true;
                            attempted = true;
                            continue_running_normally_values = {
                                let trace_meta = self.attempt().meta.trace_meta().cloned();
                                match (trace_meta, self.attempt().sym.as_ref()) {
                                    (Some(meta), Some(sym)) => {
                                        self.attempt().meta.trace_ctx().and_then(|ctx| {
                                            S::close_loop_live_values(
                                                ctx,
                                                sym,
                                                &meta,
                                                &live_arg_boxes,
                                            )
                                        })
                                    }
                                    _ => None,
                                }
                            };
                            // pyjitpl.py `compile.compile_trace(self, self.resumekey, ...)`:
                            // the resumekey decides the bridge shape.  A guard origin is a
                            // ResumeGuardDescr (`close_bridge` patches the failing guard); no bridge
                            // origin is a ResumeFromInterpDescr entry bridge
                            // (`compile_trace_from_interp`, compile.py:1002-1021).
                            result = if self.attempt().meta.bridge_info().is_some() {
                                let compiled =
                                    self.attempt().meta.close_bridge(target_key, &jump_boxes);
                                compiled
                            } else {
                                match self.compile_trace_entry_data() {
                                    Some(original_green_key) => {
                                        let outcome =
                                            self.attempt().meta.compile_trace_from_interp(
                                                target_key,
                                                &jump_boxes,
                                                original_green_key,
                                            );
                                        self.attempt().meta.classify_compile_outcome(outcome)
                                    }
                                    None => crate::pyjitpl::BridgeCompileResult::Declined,
                                }
                            };
                        }
                        match result {
                            crate::pyjitpl::BridgeCompileResult::Compiled => {
                                // pyjitpl.py raise_if_successful → raise_continue_running_normally:
                                // the trace is over, the interpreter enters the loop it jumped into.
                                self.attempt().sym = None;
                                self.attempt().meta.clear_trace_session();
                                self.note_continue_running_normally(
                                    continue_running_normally_values,
                                    None,
                                );
                                self.attempt().meta.finish_trace_live();
                                self.attempt().meta.clear_pending_abort();
                                return;
                            }
                            crate::pyjitpl::BridgeCompileResult::RetraceNeeded => {
                                // pyjitpl.py:3003 and the sibling RetraceNeeded
                                // arm below: `compile_trace` armed
                                // `partial_trace`, so fall through to the
                                // reached_loop_header path that routes
                                // compile_loop -> compile_retrace in this call.
                                self.attempt().bridge_attempt_declined = true;
                            }
                            crate::pyjitpl::BridgeCompileResult::Declined => {
                                // pyjitpl.py `raise_if_successful` does not raise
                                // on None, so control reaches the
                                // `current_merge_points` scan (`reached_loop_header`).
                                // No prior same-greenkey entry appends and
                                // tracing continues; the next visit retries
                                // `compile_trace`. A prior entry calls
                                // `compile_loop`, which gives the trace up when
                                // that key still `has_compiled_targets`.
                                //
                                // An unattempted close (`partial_trace` already
                                // set, or the token is gone) reaches the same
                                // scan: `reached_loop_header` skips
                                // `compile_trace` and falls into the
                                // `current_merge_points` loop unchanged. With no
                                // prior same-greenkey entry it appends and keeps
                                // tracing; with one it falls through to
                                // `compile_loop` / `compile_retrace` below.
                                if attempted {
                                    crate::mc_diag_bump(50); // bridge_declined_close
                                } else {
                                    crate::mc_diag_bump(67); // bridge_unattempted_close
                                }
                                if self
                                    .keep_tracing_after_declined_jump(target_key, &live_arg_boxes)
                                {
                                    continue;
                                }
                                self.attempt().bridge_attempt_declined = true;
                            }
                            crate::pyjitpl::BridgeCompileResult::Failed => {
                                self.attempt().meta.abort_trace(false);
                                self.attempt().sym = None;
                                self.attempt().meta.clear_trace_session();
                                return;
                            }
                        }
                    }
                    // pyjitpl.py reached_loop_header parity.
                    // Path 1: bridge — only if has_compiled_targets (line 2982).
                    //
                    // pyjitpl.py `if not self.partial_trace:` gates the whole
                    // bridge attempt. Once `retrace_needed` has armed
                    // `partial_trace` the loop being closed is a RETRACE of an
                    // existing loop, so re-entering `compile_trace` would ask the
                    // optimizer to bridge into the very loop the retrace exists to
                    // respecialize — and on `RetraceNeeded` it would arm the
                    // retrace a second time. Fall straight through to the
                    // merge-point scan, which is the only consumer upstream leaves
                    // for a partial trace.
                    // pyjitpl.py `if not self.partial_trace:` is the only
                    // compile_trace gate. Upstream retries on every header
                    // visit; do not skip a later visit after a decline.
                    // `compile_trace_attempted` is that one call for this visit.
                    let has_partial_trace = self.attempt().meta.partial_trace().is_some();
                    if !compile_trace_attempted
                        && let Some(bridge) = self
                            .attempt()
                            .meta
                            .bridge_info()
                            .filter(|_| !has_partial_trace)
                    {
                        let bridge_key = bridge.green_key;
                        // pyjitpl.py:2981-2982:
                        //     ptoken = self.get_procedure_token(greenboxes)
                        //     if has_compiled_targets(ptoken): ...
                        // `greenboxes` is the *current* merge point's greens — the
                        // one this trace just reached — not the bridge origin from
                        // the failed guard.  A bridge that closes on an inner merge
                        // point (the cross-loop cut) must JUMP into the loop living
                        // AT that merge point: `pc` is a green, baked into each
                        // compiled loop as a constant, so jumping into the origin
                        // loop instead would enter it carrying another pc's reds.
                        let close_greens = self
                            .attempt()
                            .meta
                            .trace_ctx()
                            .and_then(|ctx| ctx.close_greens.clone());
                        // `get_procedure_token(greenboxes)` (pyjitpl.py) walks
                        // the cell chain and settles a chained bucket on the
                        // greens themselves; a bare bucket hash cannot, because a
                        // bucket whose occupant was filed under a minted cell key
                        // holds no cell AT the hash. `compile_loop` files and
                        // looks its loop up under the resolved key
                        // (`WarmEnterState::resolve_cell_key`), so a door reading
                        // the unresolved hash and a `compile_loop` reading the
                        // resolved one answer differently about one close: the
                        // door reports no target and falls through to a
                        // `compile_loop` that refuses the same key for already
                        // having a loop, giving the trace up as ABORT_BAD_LOOP.
                        // The guard is left as it was, so every later failure
                        // retraces it to the same answer and no bridge is ever
                        // built. Resolve here so both doors read one cell.
                        let close_key = self
                            .attempt()
                            .meta
                            .trace_ctx()
                            .and_then(|ctx| ctx.close_green_key());
                        // Pin the walked close at load, before `get_uhash` /
                        // `hash_whatever(Ref)` (`gctransform/shadowstack.py`).
                        let mut close_hash_dbg: Option<u64> = None;
                        let resolved_key = match close_key.as_ref() {
                            Some(key) => {
                                let pin = crate::warmstate::GreenRefPin::pin(key);
                                let mut live = pin.live_clone(key);
                                pin.reload(&mut live);
                                let hash = live.get_uhash();
                                pin.reload(&mut live);
                                close_hash_dbg = Some(hash);
                                // compile.py / pyjitpl.py reached_loop_header
                                // match greens on jitdriver_sd.warmstate.
                                let jd_no = self.attempt().meta.active_jitdriver_sd.unwrap_or(0);
                                Some(
                                    self.attempt()
                                        .meta
                                        .warm_state_ref_for_driver(jd_no)
                                        .and_then(|warm| {
                                            warm.cell_key_for(&pin, &live).or(Some(hash))
                                        })
                                        .unwrap_or(hash),
                                )
                            }
                            // `ctx.green_key` is resolved at trace start.
                            None => self.current_trace_green_key(),
                        };
                        // The cell token a close resolves is `jump_op.getdescr()`
                        // upstream (unroll.py:196 `cell_token =
                        // jump_op.getdescr()`, :321-322 `jitcelltoken =
                        // jump_op.getdescr()`), an object identity that cannot
                        // miss, so the `unwrap_or(bridge_key)` below stands in for
                        // an invariant. It holds: `current_trace_green_key()` is
                        // `trace_ctx().map(|c| c.green_key())` and `merge_point`
                        // only dispatches while `is_tracing()`, so the `or_else`
                        // leg always answers.
                        debug_assert!(
                            resolved_key.is_some(),
                            "reached_loop_header: bridge close must resolve a target green key",
                        );
                        if crate::closedbg_enabled() {
                            eprintln!(
                                "@@@CLOSE BRIDGE-TARGET close_greens={close_greens:?} close_hash={} resolved_key={} origin_key={}",
                                close_hash_dbg.map(|k| k as i64).unwrap_or(-1),
                                resolved_key.map(|k| k as i64).unwrap_or(-1),
                                self.current_trace_green_key()
                                    .map(|k| k as i64)
                                    .unwrap_or(-1),
                            );
                        }
                        let has_targets = resolved_key
                            .is_some_and(|k| self.attempt().meta.has_compiled_targets(k));
                        let target_key = resolved_key.unwrap_or(bridge_key);
                        if crate::closedbg_enabled() {
                            let hp = self
                                .attempt()
                                .meta
                                .trace_ctx()
                                .map(|c| c.header_pc as i64)
                                .unwrap_or(-1);
                            let nops = self
                                .attempt()
                                .meta
                                .trace_ctx()
                                .map(|c| c.num_ops() as i64)
                                .unwrap_or(-1);
                            eprintln!(
                                "@@@CLOSE BRIDGE bridge_key={} target_key={} has_targets={} header_pc={} num_ops={} -> {}",
                                bridge_key,
                                target_key,
                                has_targets as i32,
                                hp,
                                nops,
                                if has_targets {
                                    "close_bridge"
                                } else {
                                    "NEW-LOOP(degenerate?)"
                                }
                            );
                        }
                        if has_targets {
                            if crate::majit_log_enabled() {
                                eprintln!(
                                    "[bridge] CloseLoop -> close_bridge target_key={} (bridge_origin={})",
                                    target_key, bridge_key
                                );
                            }
                            if self.attempt().sym.is_some() {
                                // pyjitpl.py `compile_trace(live_arg_boxes,
                                // ptoken)`: the bridge JUMP passes the very list
                                // built above — not a second, separately
                                // normalized one.
                                let continue_running_normally_values = {
                                    let trace_meta = self.attempt().meta.trace_meta().cloned();
                                    match (trace_meta, self.attempt().sym.as_ref()) {
                                        (Some(meta), Some(sym)) => {
                                            self.attempt().meta.trace_ctx().and_then(|ctx| {
                                                S::close_loop_live_values(
                                                    ctx,
                                                    sym,
                                                    &meta,
                                                    &live_arg_boxes,
                                                )
                                            })
                                        }
                                        _ => None,
                                    }
                                };
                                let result =
                                    self.attempt().meta.close_bridge(target_key, &jump_boxes);
                                match result {
                                    crate::pyjitpl::BridgeCompileResult::Compiled => {
                                        self.attempt().sym = None;
                                        self.attempt().meta.clear_trace_session();
                                        // pyjitpl.py raise_if_successful():
                                        // successful bridge closure terminates tracing.
                                        self.note_continue_running_normally(
                                            continue_running_normally_values,
                                            None,
                                        );
                                        // Success edge: live teardown only, no
                                        // aborted_tracing accounting (see the
                                        // CompileTrace arm above).
                                        self.attempt().meta.finish_trace_live();
                                        self.attempt().meta.clear_pending_abort();
                                        return;
                                    }
                                    // pyjitpl.py: after retrace_needed(),
                                    // partial_trace is set on MetaInterp. Fall through
                                    // to compile_loop → compile_retrace in same call.
                                    crate::pyjitpl::BridgeCompileResult::RetraceNeeded => {
                                        // `bridge_info` is pyre's `self.resumekey`
                                        // class discriminator, and upstream writes
                                        // that field exactly twice — pyjitpl.py:2905
                                        // `ResumeFromInterpDescr(original_greenkey)`
                                        // and pyjitpl.py:2939 `= resumedescr` — both
                                        // at session start. `retrace_needed`
                                        // (pyjitpl.py) sets only
                                        // `partial_trace` / `retracing_from` /
                                        // `exported_state` / `heapcache.reset()`, so
                                        // the resumekey a guard-originated session
                                        // carries must survive into
                                        // `compile_retrace`'s
                                        // `resumekey.compile_and_attach`
                                        // (compile.py:392-393). Clearing it here
                                        // turned every such retrace into a
                                        // `ResumeFromInterpDescr` front-door install.
                                        //
                                        // Only the CLASS survives, not the
                                        // attempt: upstream closes this gate
                                        // through `partial_trace`
                                        // (pyjitpl.py), which
                                        // `retrace_needed` always arms because
                                        // compile.py:1079 calls it
                                        // unconditionally. majit calls it only
                                        // when `compile_bridge` produced an
                                        // exported state (`pyjitpl.rs`), so
                                        // without the latch the gate would stay
                                        // open on the `exported == None` edge.
                                        self.attempt().bridge_attempt_declined = true;
                                        // Fall through — do NOT return.
                                    }
                                    // pyjitpl.py raise_if_successful() does not
                                    // raise on a None target token, so the trace is
                                    // not given up: fall through to compile_loop the
                                    // way reached_loop_header falls into its
                                    // merge-point scan.
                                    crate::pyjitpl::BridgeCompileResult::Declined => {
                                        crate::mc_diag_bump(50); // bridge_declined_close
                                        // `reached_loop_header` — no prior same-greenkey
                                        // entry appends and the walk continues.
                                        // A prior entry falls through to
                                        // compile_loop.
                                        if self.keep_tracing_after_declined_jump(
                                            target_key,
                                            &live_arg_boxes,
                                        ) {
                                            continue;
                                        }
                                        // The resumekey survives because upstream
                                        // never clears it in this region
                                        // (pyjitpl.py:2979-3060); only the attempt
                                        // latch is set.
                                        self.attempt().bridge_attempt_declined = true;
                                    }
                                    crate::pyjitpl::BridgeCompileResult::Failed => {
                                        self.attempt().meta.abort_trace(false);
                                        self.attempt().sym = None;
                                        self.attempt().meta.clear_trace_session();
                                        return;
                                    }
                                }
                            } else {
                                self.attempt().meta.abort_trace(false);
                                self.attempt().sym = None;
                                self.attempt().meta.clear_trace_session();
                                return;
                            }
                        } else {
                            // No targets: pyjitpl.py `reached_loop_header`
                            // skips `compile_trace` and falls into the
                            // merge-point scan. No prior same-greenkey entry
                            // appends and the walk continues; a prior entry
                            // falls through to compile_loop. Compiling a loop
                            // on this first visit left the origin guard
                            // unbridged (`recursive_call_frame_relocation`
                            // tid=2).
                            crate::mc_diag_bump(51); // bridge_no_targets_close
                            if self.keep_tracing_after_declined_jump(target_key, &live_arg_boxes) {
                                continue;
                            }
                            self.attempt().bridge_attempt_declined = true;
                        }
                    }
                    let Some(trace_meta) = self.attempt().meta.trace_meta().cloned() else {
                        self.attempt().meta.abort_trace(false);
                        self.attempt().sym = None;
                        self.attempt().meta.clear_trace_session();
                        return;
                    };
                    let Some(sym) = self.attempt().sym.as_ref() else {
                        self.attempt().meta.abort_trace(false);
                        self.attempt().meta.clear_trace_session();
                        return;
                    };
                    if S::validate_close(sym, &trace_meta) {
                        // `reached_loop_header`: the merge-point scan and
                        // `current_merge_points.append` both read the one
                        // `live_arg_boxes` built at the top of this arm.
                        // Read via `trace_meta().cloned()` so the
                        // `active_trace_session` envelope stays live for
                        // `close_loop_live_values`. `compile_loop` owns
                        // the post-exit invariant that session lifetime tracks
                        // `self.tracing` (see `compile_loop` wrapper).
                        let provisional_meta = self.attempt().meta.trace_meta().cloned().unwrap();
                        // When cross-loop cut redirects to a different header_pc,
                        // rebuild meta from merge point to get the inner header's
                        // frame layout (vsd, slot_types).
                        let meta = {
                            if let Some((cut_pc, ref cut_boxes)) =
                                self.attempt().meta.cross_loop_cut_info()
                            {
                                S::build_meta_from_merge_point(&provisional_meta, cut_pc, cut_boxes)
                            } else {
                                provisional_meta
                            }
                        };
                        let continue_running_normally_values =
                            self.attempt().meta.trace_ctx().and_then(|ctx| {
                                S::close_loop_live_values(ctx, sym, &meta, &live_arg_boxes)
                            });
                        let outcome = self.compile_and_record_loop(&jump_boxes);
                        match outcome {
                            crate::CompileOutcome::Compiled { .. } => {
                                // pyjitpl.py raise_if_successful →
                                // raise_continue_running_normally(live_arg_boxes).
                                self.note_continue_running_normally(
                                    continue_running_normally_values,
                                    None,
                                );
                                // compile_loop already drained tracing+session.
                            }
                            crate::CompileOutcome::Cancelled => {
                                // `warmstate.py bound_reached` `finally` runs
                                // when the `TraceCtx` is dropped.
                                // Early cancel keeps tracing.
                            }
                            crate::CompileOutcome::Aborted => {
                                self.attempt().meta.abort_trace(false);
                            }
                            crate::CompileOutcome::SwitchToBlackhole { reason } => {
                                // `pyjitpl.py compile_loop` /
                                // `_compile_and_run_once`: one
                                // `run_blackhole_interp_to_cancel_tracing`.
                                // The walker has no metainterp framestack here;
                                // `abort_trace` is that catch's accounting and
                                // hands the framestack to the portal blackhole.
                                self.attempt().meta.stage_abort_reason(reason);
                                self.attempt().meta.abort_trace(false);
                            }
                        }
                    } else {
                        crate::debug::log_one("jit-abort", "mp: abort:validate_close");
                        self.attempt().meta.abort_trace(false);
                        self.attempt().meta.clear_trace_session();
                    }
                    // pyjitpl.py: a `reached_loop_header` that only
                    // appended a merge point RETURNS — the trace is not over and
                    // the metainterp goes on recording into the next iteration.
                    // Dropping `self.attempt().sym` is how this driver says "the trace ended
                    // here" (`merge_point` aborts on a None sym), so that one path
                    // has to keep it — and it must re-enter the walk rather than
                    // let the native dispatch loop run the merge point's own
                    // instruction unrecorded (see the loop header above).
                    if self.attempt().meta.take_keep_tracing_after_close() {
                        // The walk-final handoff staged at the top of this arm
                        // describes a trace that ENDED. Discard it: publishing it
                        // would make the `jit_merge_point!` expansion write the
                        // walk state into native `state` and resume the guest at
                        // the merge-point pc, which is exactly the instruction the
                        // next walk segment still has to record.
                        self.attempt().meta.single_pass_outcome = None;
                        self.attempt().meta.single_pass_scalar_values = None;
                        self.attempt().meta.single_pass_ref_scalar_values = None;
                        self.attempt().meta.single_pass_virt_array_values = None;
                        // pyjitpl.py:1571/1574 `saved_pc` — the resumed walk
                        // re-enters at the merge point's own guest pc, so the
                        // merge-point op must fall through once instead of
                        // closing again with nothing recorded in between, and
                        // the walk must be seeded THERE rather than wherever
                        // its segment began. `register_retrace_merge_point`
                        // registered this merge point under `close_header_pc`,
                        // the same pc `close_green_pc` names, so resuming
                        // anywhere else also disagrees with that registration.
                        //
                        // The slot is here because nothing available reaches
                        // this branch: it fires on no test in this crate, no
                        // majit example, and no downstream corpus program at
                        // thresholds 2/8/32/128. A zero says "still unreached";
                        // the first non-zero is the first evidence this
                        // resumption is exercised at all.
                        crate::mc_diag_bump(78); // retrace_close_resumed
                        if let Some(ctx) = self.attempt().meta.trace_ctx() {
                            ctx.resume_walk_after_close();
                        }
                        continue;
                    }
                    self.attempt().sym = None;
                }
                TraceAction::CloseLoopWithArgs {
                    jump_args,
                    loop_header_pc,
                } => {
                    // recorder → compile edge (`MetaInterp.compile_loop`
                    // `live_arg_boxes`). `close_loop_live_values` still
                    // unpacks the recorder-namespace OpRef list.
                    let jump_boxes: Vec<Operand> = {
                        let rec = &mut self
                            .attempt()
                            .meta
                            .trace_ctx()
                            .expect("reached_loop_header: live TraceCtx")
                            .recorder;
                        jump_args
                            .iter()
                            .copied()
                            .map(|r| rec.box_for_operand(r))
                            .collect()
                    };
                    // pyjitpl.py reached_loop_header parity.
                    //
                    // pyjitpl.py `if not self.partial_trace:` gates the whole
                    // bridge attempt, the same way it does on the `CloseLoop` twin
                    // above: once `retrace_needed` has armed `partial_trace` the
                    // loop being closed is a RETRACE, and re-entering
                    // `compile_trace` would both bridge into the loop the retrace
                    // exists to respecialize and arm the retrace a second time.
                    // pyjitpl.py `if not self.partial_trace:` is the only
                    // compile_trace gate. Upstream retries on every header
                    // visit; do not skip a later visit after a decline.
                    let has_partial_trace = self.attempt().meta.partial_trace().is_some();
                    if let Some(bridge) = self
                        .attempt()
                        .meta
                        .bridge_info()
                        .filter(|_| !has_partial_trace)
                    {
                        let bridge_key = bridge.green_key;
                        let bridge_code_ptr = bridge.code_ptr;
                        // pyjitpl.py: ptoken = self.get_procedure_token(greenboxes)
                        // Use the TARGET loop header's green key, not the bridge origin.
                        let target_key = loop_header_pc
                            .map(|pc| crate::green_key_from_code_ptr(bridge_code_ptr, pc))
                            .unwrap_or(bridge_key);
                        let has_targets = self.attempt().meta.has_compiled_targets(target_key);
                        if has_targets {
                            let continue_running_normally_values = {
                                let trace_meta = self.attempt().meta.trace_meta().cloned();
                                match (trace_meta, self.attempt().sym.as_ref()) {
                                    (Some(meta), Some(sym)) => {
                                        self.attempt().meta.trace_ctx().and_then(|ctx| {
                                            S::close_loop_live_values(ctx, sym, &meta, &jump_args)
                                        })
                                    }
                                    _ => None,
                                }
                            };
                            let result = self.attempt().meta.close_bridge(target_key, &jump_boxes);
                            match result {
                                crate::pyjitpl::BridgeCompileResult::Compiled => {
                                    self.attempt().sym = None;
                                    self.attempt().meta.clear_trace_session();
                                    // pyjitpl.py raise_if_successful():
                                    // successful bridge closure terminates tracing.
                                    self.note_continue_running_normally(
                                        continue_running_normally_values,
                                        loop_header_pc,
                                    );
                                    // Success edge: live teardown only, no
                                    // aborted_tracing accounting (see the
                                    // CompileTrace arm above).
                                    self.attempt().meta.finish_trace_live();
                                    self.attempt().meta.clear_pending_abort();
                                    return;
                                }
                                // pyjitpl.py: after retrace_needed(),
                                // partial_trace is set on MetaInterp. Fall through
                                // to compile_loop → compile_retrace in same call.
                                crate::pyjitpl::BridgeCompileResult::RetraceNeeded => {
                                    // Same as the `CloseLoop` twin: `bridge_info`
                                    // is the `self.resumekey` class discriminator
                                    // and upstream writes it only at session start
                                    // (pyjitpl.py:2905 / 2939), never in
                                    // `retrace_needed` (pyjitpl.py), so
                                    // it has to survive into
                                    // `resumekey.compile_and_attach`
                                    // (compile.py:392-393). The attempt latch is
                                    // set for the same reason as on that twin —
                                    // `partial_trace` only closes this gate when
                                    // `compile_bridge` exported a state.
                                    self.attempt().bridge_attempt_declined = true;
                                    // Fall through — do NOT return.
                                }
                                // pyjitpl.py raise_if_successful() does not
                                // raise on a None target token, so the trace is not
                                // given up: fall through to compile_loop the way
                                // reached_loop_header falls into its merge-point
                                // scan.
                                crate::pyjitpl::BridgeCompileResult::Declined => {
                                    crate::mc_diag_bump(50); // bridge_declined_close
                                    // `reached_loop_header` — no prior same-greenkey
                                    // entry appends and the walk continues.
                                    // A prior entry falls through to compile_loop.
                                    if self.keep_tracing_after_declined_jump(target_key, &jump_args)
                                    {
                                        continue;
                                    }
                                    // The resumekey survives because upstream never
                                    // clears it in this region
                                    // (pyjitpl.py:2979-3060); only the attempt
                                    // latch is set.
                                    self.attempt().bridge_attempt_declined = true;
                                }
                                crate::pyjitpl::BridgeCompileResult::Failed => {
                                    self.attempt().meta.abort_trace(false);
                                    self.attempt().sym = None;
                                    self.attempt().meta.clear_trace_session();
                                    return;
                                }
                            }
                        } else {
                            // No targets: pyjitpl.py `reached_loop_header`
                            // skips `compile_trace` and falls into the
                            // merge-point scan. No prior same-greenkey entry
                            // appends and the walk continues; a prior entry
                            // falls through to compile_loop.
                            crate::mc_diag_bump(51); // bridge_no_targets_close
                            if self.keep_tracing_after_declined_jump(target_key, &jump_args) {
                                continue;
                            }
                            self.attempt().bridge_attempt_declined = true;
                        }
                    }
                    // pyjitpl.py: compile_trace already compiled a bridge
                    // to the existing loop. Don't call compile_loop again.
                    if self.compile_trace_success_pending() {
                        self.attempt().sym = None;
                        self.attempt().meta.clear_trace_session();
                        return;
                    }
                    let Some(trace_meta) = self.attempt().meta.trace_meta().cloned() else {
                        self.attempt().meta.abort_trace(false);
                        self.attempt().sym = None;
                        self.attempt().meta.clear_trace_session();
                        return;
                    };
                    let Some(sym) = self.attempt().sym.as_ref() else {
                        self.attempt().meta.abort_trace(false);
                        self.attempt().meta.clear_trace_session();
                        return;
                    };
                    if S::validate_close_with_jump_args(sym, &trace_meta, &jump_args) {
                        // Keep `active_trace_session` alive across compile_loop
                        // — the session envelope mirrors RPython's
                        // `self.history`. Clone for `close_loop_live_values`.
                        let provisional_meta = self.attempt().meta.trace_meta().cloned().unwrap();
                        let meta = {
                            if let Some((cut_pc, ref cut_boxes)) =
                                self.attempt().meta.cross_loop_cut_info()
                            {
                                S::build_meta_from_merge_point(&provisional_meta, cut_pc, cut_boxes)
                            } else {
                                provisional_meta
                            }
                        };
                        let continue_running_normally_values =
                            self.attempt().meta.trace_ctx().and_then(|ctx| {
                                S::close_loop_live_values(ctx, sym, &meta, &jump_args)
                            });
                        let outcome = self.compile_and_record_loop(&jump_boxes);
                        match outcome {
                            crate::CompileOutcome::Compiled { .. } => {
                                // pyjitpl.py raise_if_successful →
                                // raise_continue_running_normally(live_arg_boxes).
                                self.note_continue_running_normally(
                                    continue_running_normally_values,
                                    loop_header_pc,
                                );
                            }
                            crate::CompileOutcome::Cancelled => {
                                // `warmstate.py bound_reached` `finally` runs
                                // when the `TraceCtx` is dropped.
                                // Early cancel keeps tracing.
                            }
                            crate::CompileOutcome::Aborted => {
                                self.attempt().meta.abort_trace(false);
                            }
                            crate::CompileOutcome::SwitchToBlackhole { reason } => {
                                self.attempt().meta.stage_abort_reason(reason);
                                self.attempt().meta.abort_trace(false);
                            }
                        }
                    } else {
                        if crate::majit_log_enabled() {
                            eprintln!(
                                "[mp] abort:validate_close_with_jump_args actual_len={}",
                                jump_args.len()
                            );
                        }
                        self.attempt().meta.abort_trace(false);
                        self.attempt().meta.clear_trace_session();
                    }
                    // `reached_loop_header` keeps tracing after a cancel no
                    // matter how the JUMP arguments were supplied. Same latch
                    // as the `CloseLoop` arm: `resume_walk_after_close` and
                    // leave `self.attempt().sym` in place.
                    if self.attempt().meta.take_keep_tracing_after_close() {
                        self.attempt().meta.single_pass_outcome = None;
                        self.attempt().meta.single_pass_scalar_values = None;
                        self.attempt().meta.single_pass_ref_scalar_values = None;
                        self.attempt().meta.single_pass_virt_array_values = None;
                        crate::mc_diag_bump(78); // retrace_close_resumed
                        if let Some(ctx) = self.attempt().meta.trace_ctx() {
                            ctx.resume_walk_after_close();
                        }
                        continue;
                    }
                    self.attempt().sym = None;
                }
                TraceAction::Finish {
                    finish_args,
                    finish_arg_types,
                    exit_with_exception,
                    exc_value,
                } => {
                    self.attempt().meta.single_pass_finish_values = self
                        .attempt()
                        .meta
                        .trace_ctx()
                        .map(|ctx| ctx.walk_finish_values.iter().copied().collect());
                    // `pyjitpl.py finishframe`: after `compile_done_with_this_frame`
                    // the portal raises `jitexc.DoneWithThisFrame*` with
                    // `resultbox`. The function-entry Run arm drains
                    // `back_edge_finish_word` first; leaving it empty re-enters
                    // `#portal_ident` at pc 0.
                    if let Some(values) = self.attempt().meta.single_pass_finish_values.as_ref() {
                        match values.first() {
                            Some(Value::Int(v)) => {
                                self.attempt().meta.back_edge_finish_word = Some(*v);
                            }
                            Some(Value::Float(v)) => {
                                self.attempt().meta.back_edge_finish_word =
                                    Some(v.to_bits() as i64);
                            }
                            Some(Value::Ref(v)) => {
                                self.attempt().meta.back_edge_finish_word =
                                    Some(v.as_usize() as i64);
                            }
                            _ => {}
                        }
                    }
                    // A terminal dispatch return is also a valid single-pass
                    // handoff: the interpreted function has returned, so native
                    // execution must EXIT the dispatch loop and run its own
                    // post-loop work exactly once. The scalar/virt-array write-back
                    // still applies (post-loop reads the walk-final state), but the
                    // `single_pass_finish` flag tells the macro to `break` rather
                    // than resume at the captured pc. The captured pc (i0, past the
                    // terminal opcode) only lands past the program end — where
                    // `while pc < size` would exit on resume — when the terminal is
                    // the last opcode; a mid-program terminal would re-enter the
                    // loop body, so the exit is signalled explicitly.
                    //
                    // The flag is not conditional on that pc.  `Finish` IS the
                    // interpreted function returning, so the dispatch loop has
                    // to exit either way; a walk that published its finish
                    // values without a final pc would otherwise leave the hook
                    // with neither a break nor a resume and spin the native
                    // loop.
                    //
                    // The outcome is not conditional on it either, and for the
                    // same reason: the hook reads `single_pass_finish` only
                    // from INSIDE the outcome branch, so publishing nothing
                    // would hide the flag it is supposed to carry.
                    // `usize::MAX` is the no-position sentinel the wrapper
                    // itself returns for a finish, so a consumer that ignores
                    // the flag fails loudly instead of resuming somewhere.
                    let pc = self
                        .attempt()
                        .meta
                        .trace_ctx()
                        .and_then(|ctx| ctx.walk_final_pc)
                        .unwrap_or(usize::MAX);
                    self.publish_single_pass_outcome(pc);
                    self.attempt().meta.single_pass_finish = true;
                    // `virtualizable.py write_from_resume_data_partial` writes
                    // every static field before the portal runner continues.
                    // A `void_return` Finish has no resultbox; the native
                    // suffix reads these reds (`compile_done_with_this_frame`
                    // then `DoneWithThisFrameVoid`).
                    if let Some(scalars) = self
                        .attempt()
                        .meta
                        .trace_ctx()
                        .and_then(|ctx| ctx.close_scalar_values.take())
                    {
                        self.attempt().meta.single_pass_scalar_values = Some(scalars);
                    } else if let Some(sym) = self.attempt().sym.as_ref() {
                        let scalars = S::collect_scalar_state_field_values(sym);
                        if !scalars.is_empty() {
                            self.attempt().meta.single_pass_scalar_values = Some(scalars);
                        }
                    }
                    if let Some(ref_scalars) = self
                        .attempt()
                        .meta
                        .trace_ctx()
                        .and_then(|ctx| ctx.close_ref_scalar_values.take())
                    {
                        self.attempt().meta.single_pass_ref_scalar_values = Some(ref_scalars);
                    } else if let Some(sym) = self.attempt().sym.as_ref() {
                        let ref_scalars = S::collect_ref_scalar_state_field_values(sym);
                        if !ref_scalars.is_empty() {
                            self.attempt().meta.single_pass_ref_scalar_values = Some(ref_scalars);
                        }
                    }
                    let virt_elems = self
                        .attempt()
                        .meta
                        .trace_ctx()
                        .and_then(|ctx| ctx.collect_virtualizable_element_values());
                    if let Some(elems) = virt_elems {
                        self.attempt().meta.single_pass_virt_array_values = Some(elems);
                    }
                    // `pyjitpl.py finishframe_exception` `excvalue =
                    // self.last_exc_value` across
                    // `compile_exit_frame_with_exception`. interpret already
                    // copied the machine field onto this walked MetaInterp
                    // owner. A `#[jit_interp]` merge_point Finish that never
                    // ran interpret seeds the field from the action. Do not
                    // reopen `BH_LAST_EXC_VALUE` during compile (residual-call
                    // re-raise) and do not read `GUARD_EXC_VALUE`
                    // (`GuardExcRoot`).
                    if exit_with_exception && self.attempt().meta.last_exc_value == 0 {
                        self.attempt().meta.last_exc_value = exc_value;
                    }
                    // pyjitpl.py:3198-3220 + 3238-3245 parity — upstream's
                    // `compile_done_with_this_frame` and
                    // `compile_exit_frame_with_exception` both call
                    // `compile.compile_trace(self, self.resumekey, exits)` →
                    // `compile.giveup()` on failure.  Both live on
                    // `MetaInterp` in upstream; the shared helper
                    // `compile_finish_from_active_session` dispatches bridge
                    // vs root based on the session's `bridge_info` and picks
                    // the FINISH descr per `exit_with_exception`.  The
                    // TraceAction::Finish arm stays as a thin wrapper that
                    // routes the pyre-dispatch-layer finish emission
                    // (`pyjitpl/dispatch.rs`'s `run_one_step`) into the same
                    // helper, matching the
                    // `except SwitchToBlackhole as stb: self.aborted_tracing`
                    // shape at pyjitpl.py.
                    if let Err(stb) = self.attempt().meta.compile_finish_from_active_session(
                        &finish_args,
                        finish_arg_types,
                        exit_with_exception,
                    ) {
                        self.attempt().meta.aborted_tracing(stb.reason);
                    } else if exit_with_exception {
                        // `#[jit_interp]` merge_point Finish: the native
                        // dispatch loop's next residual call reads
                        // `BH_LAST_EXC_VALUE` (`executor.rs execute_varargs`;
                        // `finish_with_exception_republishes_the_escaping_exception`).
                        // Compile saw the cell closed; publish the forwarded
                        // MetaInterp field (`walk_last_exc_refs`).
                        let live = self.attempt().meta.last_exc_value;
                        if live != 0 {
                            crate::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(live));
                        }
                    }
                    self.attempt().sym = None;
                }
                action @ (TraceAction::SegmentedLoop | TraceAction::SegmentedBridge { .. }) => {
                    // FBW `try_adopt_*_blackhole` already ran
                    // `aborted_tracing` then `convert_and_run_from_pyjitpl`
                    // (`pyjitpl.py run_blackhole_interp_to_cancel_tracing`).
                    // History is gone, so this arm cannot compile or abort again.
                    if self.attempt().meta.live_history_mut().is_none() {
                        self.attempt().sym = None;
                        self.attempt().meta.leave_profiler_tracing();
                        self.attempt().meta.clear_trace_session();
                        break;
                    }
                    // pyjitpl.py _create_segmented_trace_and_blackhole,
                    // compile half.  Upstream branches on whether the segmented
                    // trace owns a merge point and entered from the interpreter:
                    //   loop:   target_token = compile.compile_simple_loop(...)
                    //           warmstate.attach_procedure_to_interp(greenkey, token)
                    //   bridge: target_token = compile.compile_trace(
                    //               metainterp, metainterp.resumekey, [exception_box])
                    //           if target_token is not token: compile.giveup()
                    // then leaves through one shared
                    // pyjitpl.py SwitchToBlackhole(ABORT_SEGMENTED_TRACE).
                    // `create_segmented_trace` made that choice while it still
                    // held the `TraceCtx`; the box it carries is the FINISH
                    // operand the bridge arm still has to record.
                    let bridge_exception_box = match action {
                        TraceAction::SegmentedBridge { exception_box } => Some(exception_box),
                        _ => None,
                    };
                    // pyjitpl.py:1671-1672 blackholes back to the interpreter
                    // rather than jumping to compiled code.  Publish the
                    // single-pass handoff first — the walk executed everything
                    // it recorded, so the interpreter has to continue from where
                    // the walk stopped (`create_segmented_trace` stashed that
                    // pc) and with the walk's scalar / virtualizable state.
                    // Read before `take_trace_meta` drains the session.
                    let pc = self
                        .attempt()
                        .meta
                        .trace_ctx()
                        .and_then(|ctx| ctx.walk_final_pc);
                    if let Some(pc) = pc {
                        self.publish_single_pass_outcome(pc);
                        if let Some(scalars) = self
                            .attempt()
                            .meta
                            .trace_ctx()
                            .and_then(|ctx| ctx.close_scalar_values.take())
                        {
                            self.attempt().meta.single_pass_scalar_values = Some(scalars);
                        } else if let Some(sym) = self.attempt().sym.as_ref() {
                            let scalars = S::collect_scalar_state_field_values(sym);
                            if !scalars.is_empty() {
                                self.attempt().meta.single_pass_scalar_values = Some(scalars);
                            }
                        }
                        let virt_elems = self
                            .attempt()
                            .meta
                            .trace_ctx()
                            .and_then(|ctx| ctx.collect_virtualizable_element_values());
                        if let Some(elems) = virt_elems {
                            self.attempt().meta.single_pass_virt_array_values = Some(elems);
                        }
                    }
                    // `_create_segmented_trace_and_blackhole` `raise
                    // SwitchToBlackhole(Counters.ABORT_SEGMENTED_TRACE)` reaches
                    // the same `run_blackhole_interp_to_cancel_tracing` handler.
                    if self.attempt().meta.bridge_info().is_none()
                        || self.attempt().bridge_attempt_declined
                        || self.attempt().bridge_entered_at_guard_resume
                    {
                        self.stage_switch_to_blackhole(false);
                    }
                    let abort_reason = match bridge_exception_box {
                        // pyjitpl.py:1665-1668, the else-arm: a guard-origin
                        // bridge has no merge point to make a loop out of, so
                        // the segment is closed as an ordinary bridge.
                        // `compile_finish_from_active_session` IS
                        // `compile.compile_trace(metainterp, self.resumekey,
                        // [exception_box])` for a bridge origin: it records the
                        // FINISH under `sd.exit_frame_with_exception_descr_ref`
                        // and returns `Err` exactly where upstream's
                        // `target_token is not token` reaches `compile.giveup()`
                        // (compile.py:27, `SwitchToBlackhole(ABORT_BRIDGE)`).
                        //
                        // The flag this arm answers to was already being armed
                        // with nothing to act on it: `prepare_trace_segmenting`
                        // (pyjitpl.py) sets FORCE_BRIDGE_SEGMENTING on
                        // the source loop token, `start_retrace_from_guard`
                        // reads it back into `force_finish_trace`
                        // (compile.py:725-731), and the bridge then ran on to
                        // the ordinary over-limit abort — the retracing-forever
                        // outcome the flag is set to prevent.  Upstream's own
                        // note at pyjitpl.py: "creating a segmented bridge
                        // is generally quite safe".
                        Some(exception_box) => {
                            // Read before the compile drains the tracer: the
                            // bridge's own key is what its abort hook reports.
                            let green_key =
                                self.attempt().meta.trace_ctx().map(|ctx| ctx.green_key);
                            let result = self.attempt().meta.compile_finish_from_active_session(
                                &[exception_box],
                                vec![majit_ir::Type::Int],
                                /* exit_with_exception */ true,
                            );
                            // On the giveup path `abort_trace_live` already
                            // staged this key; on the success path it was
                            // cleared again.  Stage it either way so the hook
                            // below does not report key 0.
                            self.attempt().meta.pending_abort_green_key = green_key;
                            match result {
                                Ok(()) => crate::counters::ABORT_SEGMENTED_TRACE,
                                Err(stb) => stb.reason,
                            }
                        }
                        None => {
                            self.attempt().meta.take_trace_meta().unwrap();
                            self.compile_segmented_loop();
                            crate::counters::ABORT_SEGMENTED_TRACE
                        }
                    };
                    // Blackhole transition: clear all driver tracing state.
                    // `take_trace_meta` / `compile_finish_from_active_session`
                    // above drained the M-ownership side;
                    // `leave_profiler_tracing` fires the matching
                    // `finally: profiler.end_tracing()` unless a
                    // cancel-tracing blackhole is staged, which
                    // `finish_cancel_tracing` closes after the drive.
                    // `clear_trace_session` is then a no-op for both effects
                    // (session already drained, profiler already left) and
                    // only cleans `bridge_info`.
                    self.attempt().sym = None;
                    self.attempt().meta.leave_profiler_tracing();
                    self.attempt().meta.clear_trace_session();
                    // pyjitpl.py:1673 `raise SwitchToBlackhole(
                    // Counters.ABORT_SEGMENTED_TRACE)` — upstream's handler
                    // (pyjitpl.py) runs `aborted_tracing(stb.reason)`, so a
                    // segmented trace counts as an abort with its own reason.
                    // A bridge arm that gave up carries `ABORT_BRIDGE` instead,
                    // for the same reason: `giveup` raises its own
                    // SwitchToBlackhole and that is the reason the handler sees.
                    self.attempt().meta.aborted_tracing(abort_reason);
                }
                TraceAction::Decline => {
                    // This is a pre-trace coverage refusal, not
                    // `SwitchToBlackhole`.  Upstream's
                    // `maybe_compile_and_run` only clears `JC_TRACING` in its
                    // `finally` arm; charging `abort_trace_live` here would
                    // run `aborted_tracing` on a graph that never entered
                    // `_interpret`.
                    self.attempt().meta.decline_trace_live();
                    self.attempt().sym = None;
                    self.attempt().bridge_attempt_declined = false;
                    self.attempt().meta.clear_trace_session();
                }
                // Consumed inside the metainterp dispatch loop
                // (PyreMetaInterp::step_inline_frame pops the inline frame and
                // records the CALL_ASSEMBLER); it never reaches the jitdriver.
                // Defensive: treat an escaped instance as a plain Abort.
                action @ (TraceAction::RecursiveCallAssembler { .. }
                | TraceAction::Abort
                | TraceAction::SwitchToBlackhole(_)) => {
                    // FBW `try_adopt_*_blackhole` already ran
                    // `aborted_tracing` then `convert_and_run_from_pyjitpl`.
                    if self.attempt().meta.live_history_mut().is_none() {
                        self.attempt().sym = None;
                        self.attempt().bridge_attempt_declined = false;
                        self.attempt().meta.clear_trace_session();
                        break;
                    }
                    if self.attempt().meta.bridge_info().is_some() {
                        crate::debug::log_one("jit-abort", "Abort during bridge tracing");
                    }
                    if self.attempt().bridge_attempt_declined {
                        crate::mc_diag_bump(52); // abort_after_declined
                    }
                    // `AbstractResumeGuardDescr.done_compiling` does not stick
                    // a failed bridge. A setup abort or a deterministic bridge
                    // abort leaves the guard's jitcounter where `jitcounter.tick`
                    // reset it, and the next failure ticks again.
                    // pyjitpl.py `run_blackhole_interp_to_cancel_tracing(stb)`
                    // consumes both the reason and raising_exception from the
                    // same signal. The Python worker returns it with the action;
                    // legacy dispatch sites still put it on the trace context.
                    let pending_stb = match &action {
                        TraceAction::SwitchToBlackhole(stb) => Some(*stb),
                        _ => None,
                    };
                    // `history.py:37-43`: false unless the abort site raised at a
                    // point where `last_exc_value` still has to be raised
                    // (`pyjitpl.py:3389-3390` vable escape, `pyjitpl.py:3714-3716`
                    // `do_not_in_trace_call`). A too-long signal carries false,
                    // as upstream's `SwitchToBlackhole(ABORT_TOO_LONG)` does.
                    let abort_raising_exception = pending_stb
                        .as_ref()
                        .is_some_and(|stb| stb.raising_exception);
                    // Explicit SwitchToBlackhole signals bypass the legacy
                    // length classification. In particular, the too-long raise
                    // has already disabled its callee and retired the log.
                    let reason_int = match pending_stb
                        .map(|stb| stb.reason)
                        .or_else(|| self.attempt().meta.take_pending_abort_reason())
                    {
                        Some(r) => r,
                        // The standalone JitCodeMachine still returns plain
                        // Abort for its post-step overflow. Keep its legacy
                        // classification here until it owns the MetaInterp
                        // decision. A SwitchToBlackhole always takes the Some
                        // arm, as pyjitpl.py's exception catch does.
                        None => match self.attempt().meta.blackhole_if_trace_too_long() {
                            Some(r) => r.as_int(),
                            None => {
                                crate::mc_diag_bump(71);
                                AbortReason::Generic.as_int()
                            }
                        },
                    };
                    if matches!(
                        action,
                        TraceAction::Abort | TraceAction::SwitchToBlackhole(_)
                    ) {
                        self.stage_cancel_tracing_handoff(abort_raising_exception);
                    }
                    self.attempt().meta.abort_trace_live(false);
                    // `MetaInterp._interpret` counts every
                    // `SwitchToBlackhole` abort, including a bridge whose
                    // greenkey is None.
                    self.attempt().meta.aborted_tracing(reason_int);
                    self.attempt().sym = None;
                    self.attempt().bridge_attempt_declined = false;
                    self.attempt().meta.clear_trace_session();
                }
                TraceAction::AbortPermanent => {
                    // FBW `try_adopt_*_blackhole` already ran
                    // `aborted_tracing` then `convert_and_run_from_pyjitpl`.
                    if self.attempt().meta.live_history_mut().is_none() {
                        self.attempt().sym = None;
                        self.attempt().bridge_attempt_declined = false;
                        self.attempt().meta.clear_trace_session();
                        break;
                    }
                    // `pyjitpl.py aborted_tracing` does not set
                    // `JC_DONT_TRACE_HERE`. The only upstream writer of that
                    // flag from an abort is `blackhole_if_trace_too_long`
                    // ABORT_TOO_LONG, which names the huge function via
                    // `disable_noninlinable_function`. This arm is a
                    // `SwitchToBlackhole` whose unwind is
                    // `run_blackhole_interp_to_cancel_tracing` →
                    // `aborted_tracing(stb.reason)` — same bookkeeping as
                    // Abort. Passing `permanent=true` would stamp the flag
                    // through `abort_tracing`, and `can_inline_callable`
                    // (`warmstate.py`) reads it, so one unrecordable opcode
                    // would retire the function from inlining everywhere.
                    let is_bridge = self.attempt().meta.bridge_info().is_some();
                    if is_bridge {
                        crate::mc_diag_bump(82); // bridge_abort_permanent
                        crate::debug::log_one("jit-abort", "AbortPermanent during bridge tracing");
                    }
                    if self.attempt().bridge_attempt_declined {
                        crate::mc_diag_bump(52); // abort_after_declined
                    }
                    // The same `run_blackhole_interp_to_cancel_tracing` handoff as Abort, so a
                    // published walk image is staged before `abort_trace_live` recycles it.
                    // (`abort_trace`'s `stage_interpret_abort_blackhole` already returns when
                    // `pending_abort_blackhole` is set.)
                    self.stage_cancel_tracing_handoff(false);
                    self.attempt().meta.abort_trace(false);
                    self.attempt().sym = None;
                    // The session ends here, so the latch must not outlive it.
                    // This arm does not share the Abort/Decline teardown, so it
                    // clears the latch itself.
                    self.attempt().bridge_attempt_declined = false;
                    self.attempt().meta.clear_trace_session();
                }
            }
            break;
        }
    }

    /// `pyjitpl.py` `reached_loop_header` after `compile_trace` returns
    /// without raising.
    ///
    /// The reverse scan (`reached_loop_header`) either finds a prior
    /// same-greenkey merge point — the caller then runs `compile_loop`,
    /// which gives up when that key still `has_compiled_targets` — or
    /// appends `(live_arg_boxes, start)` and keeps tracing. The next header
    /// visit retries `compile_trace` (`if not self.partial_trace`).
    ///
    /// Returns `true` when this visit appended and the walk should continue.
    fn keep_tracing_after_declined_jump(
        &mut self,
        target_key: u64,
        live_arg_boxes: &[OpRef],
    ) -> bool {
        let (header_pc, close, start) = {
            let Some(ctx) = self.attempt().meta.trace_ctx() else {
                return false;
            };
            // pyjitpl.py same_greenkey: the green key is the identity.
            // `header_pc` recorded below is this close's guest pc.
            // Pass the typed close as-is: filtering on `get_uhash() ==
            // target_key` dropped a live typed key whose hash disagreed
            // with `green_key_from_code_ptr` (profiled folded to false)
            // and fell through to hash-only, which then matched the
            // origin seed.
            (
                ctx.close_header_pc(),
                ctx.close_green_key(),
                ctx.green_key_values().cloned(),
            )
        };
        // Pin the walked close/start at load, before `warm_state_for_driver`
        // (`make_enter_function`) (`gctransform/shadowstack.py`).
        let close_pin = close.as_ref().map(crate::warmstate::GreenRefPin::pin);
        let start_pin = start.as_ref().map(crate::warmstate::GreenRefPin::pin);
        // pyjitpl.py `reached_loop_header` compares and appends the LIVE
        // boxes of this visit (`same_greenkey` /
        // `current_merge_points.append((live_arg_boxes, start))`). Prefer
        // a live close, then a live start, that resolves to `target_key`;
        // the installed cell only names the target when no live key
        // resolves to it. A typed key whose raw hash equals a minted cell
        // id is not that cell. `reached_loop_header` reads
        // `self.jitdriver_sd` (the tracing driver), which is
        // `active_jitdriver_sd` here: a bridge keeps the source driver,
        // not the host `JitDriver::index`.
        let jd_no = self.attempt().meta.active_jitdriver_sd.unwrap_or(0);
        let types = self
            .attempt()
            .meta
            .staticdata
            .with_jitdriver_sd(jd_no, |jd| jd.green_args_spec())
            .expect("the driver this trace runs on");
        let key_typed = {
            let warm = self.attempt().meta.warm_state_for_driver(jd_no);
            // `resolve_cell_key`, not a raw-hash compare. A miss still
            // returns the arriving hash, so a typed key whose raw hash
            // equals a minted id would otherwise match; the live key must
            // have found a cell (`lookup_chain_with_key`).
            let mut chosen = None;
            if let (Some(pin), Some(key)) = (close_pin.as_ref(), close.as_ref()) {
                let mut live = pin.live_clone(key);
                if warm.cell_key_for(pin, &live) == Some(target_key) {
                    pin.reload(&mut live);
                    chosen = Some(live);
                }
            }
            if chosen.is_none() {
                if let (Some(pin), Some(key)) = (start_pin.as_ref(), start.as_ref()) {
                    let mut live = pin.live_clone(key);
                    if warm.cell_key_for(pin, &live) == Some(target_key) {
                        pin.reload(&mut live);
                        chosen = Some(live);
                    }
                }
            }
            if chosen.is_none() {
                chosen = warm.installed_greenkey(target_key, &types);
            }
            if chosen.is_none() {
                if let (Some(pin), Some(key)) = (close_pin.as_ref(), close.as_ref()) {
                    let mut live = pin.live_clone(key);
                    pin.reload(&mut live);
                    chosen = Some(live);
                }
            }
            if chosen.is_none() {
                if let (Some(pin), Some(key)) = (start_pin.as_ref(), start.as_ref()) {
                    let mut live = pin.live_clone(key);
                    pin.reload(&mut live);
                    chosen = Some(live);
                }
            }
            chosen.expect(
                "keep_tracing_after_declined_jump: a merge point keeps its greens: \
                 pyjitpl.py reached_loop_header live_arg_boxes",
            )
        };
        let already = {
            let Some(ctx) = self.attempt().meta.trace_ctx() else {
                return false;
            };
            ctx.find_merge_point_same_greenkey(&key_typed).is_some()
        };
        if already {
            return false;
        }
        let green_boxes: Vec<crate::trace_ctx::GreenBox> = live_arg_boxes
            .iter()
            .map(|&op| crate::trace_ctx::GreenBox::new(op, op.ty().unwrap_or(majit_ir::Type::Void)))
            .collect();
        {
            let Some(ctx) = self.attempt().meta.trace_ctx() else {
                return false;
            };
            ctx.add_merge_point_with_key(target_key, key_typed, green_boxes, header_pc);
            // `saved_pc`: the resumed walk executes the
            // merge-point instruction once instead of closing again with
            // nothing recorded in between.
            ctx.resume_walk_after_close();
            ctx.close_greens = None;
            ctx.close_green_pc = None;
        }
        // The handoff staged for a trace that ENDED must not publish: the
        // walk is still recording.
        self.attempt().meta.single_pass_outcome = None;
        self.attempt().meta.single_pass_scalar_values = None;
        self.attempt().meta.single_pass_ref_scalar_values = None;
        self.attempt().meta.single_pass_virt_array_values = None;
        true
    }

    /// pyjitpl.py `blackhole_if_trace_too_long` + pyjitpl.py
    /// `aborted_tracing(reason)` parity shape.
    ///
    /// Runs the upstream bookkeeping, unwinds the live tracing state via
    /// `abort_trace_live`, then fires `aborted_tracing(reason)` for the
    /// accounting event — all exactly once — and clears driver-owned
    /// per-session state (sym / trace_meta / bridge_info).  Returns
    /// `true` when an abort fired so callers can act on it.
    #[inline]
    pub fn blackhole_if_trace_too_long(&mut self) -> bool {
        let Some(reason) = self.attempt().meta.blackhole_if_trace_too_long() else {
            return false;
        };
        self.attempt().meta.abort_trace_live(false);
        self.attempt().meta.aborted_tracing(reason.as_int());
        self.clear_tracing_session_state();
        true
    }

    #[cold]
    #[inline(never)]
    fn clear_tracing_session_state(&mut self) {
        self.attempt().sym = None;
        self.attempt().bridge_attempt_declined = false;
        self.attempt().meta.clear_trace_session();
    }

    /// Back-edge handler — call when a backward jump is detected.
    ///
    /// Handles hot counting, trace start, and compiled code execution.
    /// Returns `true` if compiled code ran successfully and the interpreter
    /// should jump to `target_pc` with restored state.
    ///
    /// `pre_run` is called before executing compiled code (e.g., to flush
    /// buffered I/O).
    ///
    /// # Example
    ///
    /// ```ignore
    /// if target <= pc {
    ///     if driver.back_edge(target, &mut state, program, || writer.flush()) {
    ///         pc = target;
    ///         continue;
    ///     }
    /// }
    /// ```
    /// Returns `Some(resume)` when compiled code ran (FINISH or guard
    /// failure with blackhole resume). `PortalResume::resume_pc` is the
    /// position; the six lists are `jitexc.py ContinueRunningNormally`.
    /// Returns `None` otherwise.
    pub fn back_edge(
        &mut self,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
    ) -> Option<PortalResume> {
        let (key, carried) =
            match self.try_empty_chain_tick(target_pc as u64, None, None, target_pc, state, env) {
                DoorLookup::Handled(handled) => return handled.map(continue_at_pc),
                DoorLookup::Enter { cell_key, token } => (cell_key, Some(token)),
                DoorLookup::Occupied => (target_pc as u64, None),
            };
        self.back_edge_internal(
            key,
            None,
            false,
            carried.is_some(),
            carried,
            target_pc,
            state,
            env,
            None,
            pre_run,
            None,
        )
    }

    pub fn back_edge_keyed(
        &mut self,
        green_key: u64,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
    ) -> Option<PortalResume> {
        let (key, carried) =
            match self.try_empty_chain_tick(green_key, None, None, target_pc, state, env) {
                DoorLookup::Handled(handled) => return handled.map(continue_at_pc),
                DoorLookup::Enter { cell_key, token } => (cell_key, Some(token)),
                DoorLookup::Occupied => (green_key, None),
            };
        self.back_edge_internal(
            key,
            None,
            false,
            carried.is_some(),
            carried,
            target_pc,
            state,
            env,
            None,
            pre_run,
            None,
        )
    }

    /// Takes the green key's hash and the greens already in hand.
    ///
    /// Only the hash is needed unconditionally — it selects the cell and
    /// answers `has_compiled_loop`. Comparison is
    /// `JitCell.comparekey(*greenargs2)` against these slices, so a compiled
    /// back edge never builds a [`GreenKey`]. An owned key is built from the
    /// same slices only when a cell is installed (`JitCell(*greenargs)`).
    ///
    /// This is upstream's split: `get_uhash(*greenargs)` hashes the greens in
    /// place on every back edge, and the greens are stored on the cell only
    /// when one is installed (`warmstate.py`).
    ///
    /// Not `#[cold]`: this is the interpreter's per-iteration door, and the
    /// empty-chain arm (`warmstate.py`) is the common path. The
    /// compiled-entry / tracing-start bodies stay in `back_edge_internal`,
    /// which is `#[inline(never)]` so they do not land in the dispatch loop.
    #[inline]
    pub fn back_edge_structured<G: majit_ir::GreenSpec>(
        &mut self,
        green_key_hash: u64,
        green_values: &[i64],
        green_spec: G,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
        caller_pin_save: Option<usize>,
    ) -> Option<PortalResume> {
        let _ = green_spec;
        self.back_edge_structured_inner::<G>(
            green_key_hash,
            green_values,
            target_pc,
            state,
            env,
            pre_run,
            caller_pin_save,
        )
    }

    /// `back_edge_structured_inner` plus `back_edge_greenargs` calling
    /// `back_edge_internal_control` so the terminal image is still owned.
    /// Generated `can_enter_jit!` matches the `PortalControl` itself
    /// (`warmspot.py handle_jitexception` consuming the raised `JitException`).
    pub fn back_edge_portal_control<G: majit_ir::GreenSpec>(
        &mut self,
        green_key_hash: u64,
        green_values: &[i64],
        green_spec: G,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
        caller_pin_save: Option<usize>,
    ) -> Option<PortalControl> {
        let _ = green_spec;
        let pin = door_ref_pin(state, green_values, G::TYPES, caller_pin_save);
        let mut live = majit_ir::GreenKey::from_greenargs(green_values, G::TYPES);
        pin.reload(&mut live);
        let greenargs = Some((green_values, G::TYPES));
        let (key, carried) = match self.try_empty_chain_tick(
            green_key_hash,
            greenargs,
            Some((&pin, &mut live)),
            target_pc,
            state,
            env,
        ) {
            DoorLookup::Handled(handled) => {
                return handled.map(PortalControl::ResumeAt);
            }
            DoorLookup::Enter { cell_key, token } => (cell_key, Some(token)),
            DoorLookup::Occupied => (green_key_hash, None),
        };
        self.back_edge_internal_control(
            key,
            greenargs,
            false,
            carried.is_some(),
            carried,
            target_pc,
            state,
            env,
            None,
            pre_run,
            Some((&pin, &mut live)),
        )
    }

    #[inline]
    fn back_edge_structured_inner<G: majit_ir::GreenSpec>(
        &mut self,
        green_key_hash: u64,
        green_values: &[i64],
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
        caller_pin_save: Option<usize>,
    ) -> Option<PortalResume> {
        let pin = door_ref_pin(state, green_values, G::TYPES, caller_pin_save);
        let mut live = majit_ir::GreenKey::from_greenargs(green_values, G::TYPES);
        pin.reload(&mut live);
        self.back_edge_greenargs(
            green_key_hash,
            Some((green_values, G::TYPES)),
            Some((&pin, &mut live)),
            target_pc,
            state,
            env,
            pre_run,
        )
    }

    fn back_edge_greenargs(
        &mut self,
        green_key_hash: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
        mut pin_live: Option<(&crate::warmstate::GreenRefPin, &mut majit_ir::GreenKey)>,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
    ) -> Option<PortalResume> {
        let (key, carried) = if let Some((pin, live)) = pin_live.as_mut() {
            match self.try_empty_chain_tick(
                green_key_hash,
                greenargs,
                Some((pin, live)),
                target_pc,
                state,
                env,
            ) {
                DoorLookup::Handled(handled) => return handled.map(continue_at_pc),
                DoorLookup::Enter { cell_key, token } => (cell_key, Some(token)),
                DoorLookup::Occupied => (green_key_hash, None),
            }
        } else {
            match self.try_empty_chain_tick(green_key_hash, greenargs, None, target_pc, state, env)
            {
                DoorLookup::Handled(handled) => return handled.map(continue_at_pc),
                DoorLookup::Enter { cell_key, token } => (cell_key, Some(token)),
                DoorLookup::Occupied => (green_key_hash, None),
            }
        };
        self.back_edge_internal(
            key,
            greenargs,
            false,
            carried.is_some(),
            carried,
            target_pc,
            state,
            env,
            None,
            pre_run,
            pin_live,
        )
    }

    /// [`Self::back_edge_structured`] for a caller that has already resolved
    /// the cell and read its token — the resolve happens once, at that caller,
    /// and its result travels here instead of being recomputed.
    ///
    /// `warmstate.py` is this shape: `maybe_compile_and_run` reads the
    /// token at `:483`, decides on it, and passes that object to the executor
    /// as an argument (`raise EnterJitAssembler(procedure_token,
    /// *execute_args)`) rather than handing on a key for the executor to look
    /// up again. A door that instead probes and then calls the hash-taking
    /// entry point pays for two cell resolutions per warm call and, on a
    /// chained bucket, can decide about one cell's token and enter another's.
    ///
    /// `greenargs` is this invocation's greens when the caller holds them
    /// (`warmstate.py maybe_compile_and_run` `confirm_enter_jit(*args)`).
    /// A door holding the invocation's greens passes `Some`; hash-only doors
    /// pass `None` and compiled-entry confirm falls back to
    /// `cell.current_greens()`. `function_entry_internal` confirms in its
    /// decision and enters through [`Self::run_confirmed_entry`].
    ///
    /// `cell_key` must be a [`Self::resolve_cell_key`] result and
    /// `procedure_token` must be the token read from THAT key — normally
    /// [`Self::runnable_procedure_token`] asked with this same `cell_key`.
    /// Neither is re-derived here: the key is used as-is (re-resolving a
    /// resolved key would also rebuild the caller's `GreenKey` on a chained
    /// bucket, which is the allocation the carry exists to avoid), and the
    /// token is entered as given.
    ///
    /// Unannotated, as `warmstate.py maybe_compile_and_run` is: the body is
    /// a call to `back_edge_internal`, which stays out of line.
    pub fn back_edge_resolved(
        &mut self,
        cell_key: u64,
        procedure_token: std::sync::Arc<majit_backend::JitCellToken>,
        greenargs: Option<(&[i64], &[GreenType])>,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
    ) -> Option<PortalResume> {
        self.back_edge_internal(
            cell_key,
            greenargs,
            false,
            false,
            Some(procedure_token),
            target_pc,
            state,
            env,
            None,
            pre_run,
            None,
        )
    }

    /// [`Self::back_edge_resolved`] for a door whose `maybe_compile_and_run`
    /// decision already ran `confirm_enter_jit` (`warmstate.py` calls it once,
    /// before `EnterJitAssembler`).
    fn run_confirmed_entry(
        &mut self,
        cell_key: u64,
        procedure_token: std::sync::Arc<majit_backend::JitCellToken>,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
    ) -> Option<PortalResume> {
        self.back_edge_internal(
            cell_key,
            None,
            true,
            false,
            Some(procedure_token),
            target_pc,
            state,
            env,
            None,
            || {},
            None,
        )
    }

    pub fn back_edge_or_run_compiled(
        &mut self,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
    ) -> Option<DetailedDriverRunOutcome> {
        self.back_edge_or_run_compiled_internal(
            target_pc as u64,
            None,
            target_pc,
            state,
            env,
            pre_run,
        )
    }

    pub fn back_edge_or_run_compiled_keyed(
        &mut self,
        green_key: u64,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
    ) -> Option<DetailedDriverRunOutcome> {
        self.back_edge_or_run_compiled_internal(green_key, None, target_pc, state, env, pre_run)
    }

    /// RPython-style jit_merge_point dispatch hook.
    ///
    /// Called from the outer interpreter dispatch loop on every iteration.
    /// This hook only feeds the active trace. Warmup counting, tracing start,
    /// and compiled-code entry belong to `can_enter_jit`/function-entry paths.
    pub fn jit_merge_point_keyed<F>(
        &mut self,
        _green_key: u64,
        target_pc: usize,
        _state: &mut S,
        _env: &S::Env,
        _pre_run: impl FnOnce(),
        trace_fn: F,
    ) -> Option<DetailedDriverRunOutcome>
    where
        F: FnMut(&mut MetaInterp<S::Meta>, &mut S::Sym) -> TraceAction,
    {
        // RPython JC_TRACING parity: in RPython, MetaInterp._interpret()
        // runs all bytecodes within the same portal call. In pyre,
        // eval_loop_jit calls jit_merge_point at each bytecode, so the
        // green_key changes per bytecode (includes pc). Use is_tracing()
        // (not is_tracing_key) to accept all bytecodes from the tracing
        // portal. A residual callee's portal may start a nested MetaInterp
        // after parking this attempt; `trace_continuation_suspended` stops
        // this merge-point from recording the callee onto this TraceCtx.
        if self.attempt().meta.is_tracing() && !self.attempt().meta.trace_continuation_suspended() {
            // pyjitpl.py: record frame.pc for capture_resumedata.
            if let Some(ctx) = self.attempt().meta.trace_ctx() {
                ctx.last_traced_pc = target_pc;
            }
            self.merge_point(trace_fn);
            if self.take_compile_trace_success() {
                let (continue_running_normally_values, continue_running_normally_pc) = self
                    .take_continue_running_normally_payload()
                    .map_or((None, None), |(values, pc)| (Some(values), pc));
                // Re-observing a success the CompileTrace arm already tore down
                // (compile_trace_success flag). Live teardown only — the
                // accounting must not fire (it would double-count a single
                // successful compile as two aborts).
                self.attempt().meta.abort_trace_live(false);
                self.attempt().meta.clear_pending_abort();
                self.attempt().sym = None;
                self.attempt().meta.clear_trace_session();
                return Some(DetailedDriverRunOutcome::Jump {
                    via_blackhole: false,
                    continue_running_normally_values,
                    continue_running_normally_pc,
                });
            }
        }
        None
    }

    /// RPython-style can_enter_jit path.
    ///
    /// Called from a back-edge. Unlike `jit_merge_point_keyed`, this path
    /// never starts tracing and only runs already-compiled code.
    pub fn can_enter_jit_keyed(
        &mut self,
        green_key: u64,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
    ) -> Option<DetailedDriverRunOutcome> {
        // `maybe_compile_and_run`: `cell.flags & JC_TRACING` returns before
        // `get_procedure_token()`.
        if self.cell_is_tracing(green_key) {
            return None;
        }
        if !state.can_trace() {
            return None;
        }
        // `warmstate.py:471-478`: a temporary token is not entered. Reporting
        // `None` rather than an `Abort` outcome keeps the answer the same shape
        // as the "no compiled code at all" case, which is what a tmp-only cell
        // is from this path's point of view.
        if self.has_runnable_compiled_loop(green_key) {
            let confirm_reds = self.confirm_enter_jit_reds(state, env, target_pc);
            let confirm_types = self.confirm_enter_jit_green_types(None);
            if self.has_confirmed_runnable_compiled_loop(
                green_key,
                None,
                &confirm_types,
                &confirm_reds,
            ) {
                return Some(
                    self.run_compiled_detailed_keyed(green_key, target_pc, state, env, pre_run),
                );
            }
        }
        None
    }

    pub fn back_edge_declarative<D: DeclarativeJitDriver>(
        &mut self,
        green_values: &[i64],
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
    ) -> Result<Option<usize>, &'static str> {
        let green_key = D::green_key(green_values)?;
        let pin = crate::warmstate::GreenRefPin::pin(&green_key);
        let mut live = pin.live_clone(&green_key);
        let hash = live.get_uhash();
        pin.reload(&mut live);
        Ok(self
            .back_edge_greenargs(
                hash,
                Some((green_key.values.as_slice(), green_key.types.as_slice())),
                Some((&pin, &mut live)),
                target_pc,
                state,
                env,
                pre_run,
            )
            .and_then(|resume| self.resume_pc_recycling(resume)))
    }

    /// Whether this guard's resume stream carries deferred heap writes over
    /// more than one virtual.
    ///
    /// Read straight off the guard's own exit layout — the same lookup
    /// `start_retrace_from_guard` makes for `retrace.storage`, but reachable
    /// before a trace session exists, so a decline that turns on it does not
    /// have to open one and tear it down.
    ///
    /// The virtual count is the whole question: a guard carrying deferred
    /// writes over one virtual is served correctly and one carrying two is
    /// not. See the caller for what separates them.
    fn guard_carries_pending_fields(
        &self,
        descr_arc: &std::sync::Arc<dyn majit_ir::Descr>,
    ) -> bool {
        // `ResumeGuardDescr.get_resumestorage()`: the payload is the descr's.
        crate::resume::get_resumestorage(descr_arc).is_some_and(|storage| {
            !storage.rd_pendingfields().is_none_or(<[_]>::is_empty)
                && storage.rd_virtuals().map_or(0, <[_]>::len) > 1
        })
    }

    /// `compile.py handle_fail`'s bridging arm.
    ///
    /// Upstream's `handle_fail` is an if/else: a guard that `must_compile()`
    /// traces a bridge, and one that does not resumes in the blackhole. Never
    /// both. Tracing starts at the guard itself —
    /// `initialize_state_from_guard_failure` → `rebuild_state_after_failure`
    /// rebuilds the frames and `setup_resume_at_op(pc)` puts each back at its
    /// own position — so the rest of the opcode the guard sits inside is
    /// recorded into the bridge.
    ///
    /// A decline means the blackhole resumes with no bridge. The blackhole
    /// stops at the next merge point and returns that pc, and nothing records
    /// a trace from there.
    ///
    /// Returns the interpreter position to resume at, or `None` when the
    /// bridge could not be entered AT ALL — the caller then takes the
    /// blackhole arm, which is upstream's other branch. Every decline is
    /// therefore sited BEFORE the walk: once the walk has run, the tail has
    /// happened, and handing the same guard to the blackhole would apply it a
    /// second time.
    fn bridge_from_guard_resume_position(
        &mut self,
        descr_arc: &std::sync::Arc<dyn majit_ir::Descr>,
        state: &mut S,
        env: &S::Env,
        raw_values: &[i64],
        target_pc: usize,
    ) -> Option<PortalResume> {
        use majit_ir::resumedata::RebuiltValue;
        // Only a state whose machine IS a dispatch jitcode has a guard
        // position to re-enter at; every other JitState resumes through its
        // own frontend.
        let dispatch = self.dispatch_jitcode()?;
        // The cut below is OFF by default and upstream has no equivalent:
        // `compile.py ResumeGuardDescr.handle_fail` bridges whenever
        // `must_compile` fires, whatever the guard's deferred writes look
        // like. What the guard's pendingfields once threatened was a double
        // application — the entry's applying reader storing them on its way
        // in and the blackhole arm this decline hands the guard to storing
        // them again — and that is answered by SITING the decision ahead of
        // `start_bridge_tracing`, which is where it now is, not by refusing.
        // A guard admitted here reaches exactly one of the two readers.
        //
        // The wrong answers that later narrowed the cut to `nv > 1` were
        // never this entry's either: they are made at the CLOSE, by a loop
        // whose single LABEL its own closing JUMP specialized, and
        // `compile_loop` now declines to compile that shape rather than
        // publishing a label nothing can enter soundly (see
        // `MetaInterp::closing_jump_fixes_label_slots`).
        //
        // Sited here rather than in the ladder below because
        // `compile.py ResumeGuardDescr.handle_fail` runs ONE of resume.py's
        // two readers per guard and never both: `start_bridge_tracing` asks
        // for the applying one, which stores the deferred writes on its way
        // in, and the blackhole arm this decline hands the guard to then
        // stores them a second time.
        // A prior walk's `TraceAction::Finish` leaves `single_pass_finish`
        // standing when the portal runner drained `back_edge_finish_word`
        // and never took the flag. A JUMP close that reuses it reports
        // `DoneWithThisFrame` with no result and the runner re-enters at
        // pc 0. The Finish arm also publishes the word latch for the Run
        // drain; leaving that standing returns the prior resultbox on the
        // next portal call.
        self.clear_finish_latches();
        if no_guard_resume_bridge_enabled() {
            return None;
        }
        if guard_resume_refuse_pending_fields() && self.guard_carries_pending_fields(descr_arc) {
            let why = GuardResumeDecline::ReplayIncomplete;
            crate::mc_diag_bump(why.diag_slot());
            if crate::majit_log_enabled() {
                eprintln!("[bridge] guard-resume entry declined: {}", why.label());
            }
            return None;
        }
        // No blackhole runs before this entry, so its replay is the one that
        // owes the guard's deferred writes to the heap.
        if !self.start_bridge_tracing(descr_arc, state, env, raw_values, target_pc, true, &[]) {
            return None;
        }
        // From here the trace session is LIVE, so a decline has to tear it
        // down rather than return through it.
        type Seeded = Vec<crate::jit_state::GuardResumeFrame>;
        let seeded = (|| -> Result<Seeded, GuardResumeDecline> {
            use GuardResumeDecline as Decline;
            let resume = self
                .attempt()
                .resume_data_result
                .as_ref()
                .ok_or(Decline::NoResumeState)?;
            // The slot the decline arm bumps names the rung; a rung this walk
            // can refuse at any depth needs the frame it refused at too, so
            // every decline below also logs. Same policy, and the same reason,
            // as `read_frame_liveness_reg_indices`: a bridge that is never
            // built looks exactly like a bridge that was never attempted, and
            // the difference is the whole diagnosis.
            if crate::bridge_debug_enabled() {
                eprintln!(
                    "[bridgeB] rebuild {} frame(s): {:?}",
                    resume.frames.len(),
                    resume
                        .frames
                        .iter()
                        .map(|f| (f.jitcode_index, f.pc, f.values.len()))
                        .collect::<Vec<_>>(),
                );
            }
            // `resume.py` `jitcode = jitcodes[jitcode_pos]`: the position
            // is an offset into the jitcode the frame NAMES. Entering a
            // different one at that offset lands mid-instruction in unrelated
            // code, and the walk decodes whatever byte is there. The root frame
            // is the one this driver re-enters at, so a root that names any
            // jitcode other than the dispatch one is a decline.
            let dispatch_index = dispatch.try_index().ok_or(Decline::NoResumeState)?;
            let root_index = usize::try_from(
                resume
                    .frames
                    .first()
                    .ok_or(Decline::NoResumeState)?
                    .jitcode_index,
            )
            .map_err(|_| Decline::ForeignJitcode)?;
            if root_index != dispatch_index {
                // Unlike the pending-fields decline this one cannot be
                // hoisted: the frame it reads only exists once
                // `rebuild_from_resumedata` has run, which is inside the call
                // this rung is downstream of. A guard declined here therefore
                // has had its virtuals allocated and its stores applied once
                // before the blackhole applies them again — the re-application
                // is idempotent (the stream carries the values, so neither
                // pass reads what the other wrote) and the first set of
                // virtuals becomes garbage.
                if crate::bridge_debug_enabled() {
                    eprintln!("[bridgeB] DECLINE root frame does not name the dispatch jitcode");
                }
                return Err(Decline::ForeignJitcode);
            }
            // `resume.py _prepare_pendingfields` replays the guard's deferred
            // heap writes through `execute_and_record`, which applies them to
            // the heap AND puts them in the trace. This entry asked for that
            // applying reader, so a guard carrying deferred writes is served
            // here rather than declined — but only as far as the reader has an
            // applying twin for what it meets. Where it did not, it recorded a
            // write it could not perform, and resuming would run against a heap
            // that half-describes what the trace says.
            //
            // Decline exactly there. The blackhole arm applies all of them,
            // which is where these guards were served before.
            if self
                .attempt()
                .meta
                .tracing
                .as_ref()
                .is_some_and(|ctx| ctx.bridge_replay_incomplete())
            {
                if crate::bridge_debug_enabled() {
                    eprintln!("[bridgeB] DECLINE the guard carries pending fields");
                }
                return Err(Decline::ReplayIncomplete);
            }
            let fail_types = resume.fail_arg_types.clone();
            let rd_consts = resume
                .storage
                .as_ref()
                .and_then(|s| s.rd_consts())
                .unwrap_or(&[]);
            // `resume.py:1051` `jitcodes[jitcode_pos]` — the same flat registry
            // the blackhole rebuild resolves through, so a frame names its
            // jitcode absolutely and no walk of a parent's `descrs` is needed
            // to find it. Taken owned because the seeding below borrows
            // `self.attempt().meta.tracing` mutably to intern this bridge's constants.
            let jitcodes = self.attempt().meta.jitcodes_snapshot();
            let op_live = self.attempt().meta.staticdata.op_live() as u8;
            let all_liveness = self
                .attempt()
                .meta
                .staticdata
                .liveness_info()
                .snapshot_arc();
            // One entry per encoded resume section, in the stream's own order.
            // `opencoder.py SnapshotIterator.__init__` reverses on the WRITER
            // side, so the sections are already caller-first and
            // `rebuild_from_resumedata` just appends them as it reads.
            let mut sections: Vec<(std::sync::Arc<crate::jitcode::JitCode>, usize)> =
                Vec::with_capacity(resume.frames.len());
            for frame in resume.frames.iter() {
                let Some(index) = usize::try_from(frame.jitcode_index).ok() else {
                    if crate::bridge_debug_enabled() {
                        eprintln!(
                            "[bridgeB] DECLINE negative jitcode_index={}",
                            frame.jitcode_index
                        );
                    }
                    return Err(Decline::UnregisteredJitcode);
                };
                let Some(jitcode) = jitcodes.get(index) else {
                    if crate::bridge_debug_enabled() {
                        eprintln!(
                            "[bridgeB] DECLINE unregistered jitcode_index={}",
                            frame.jitcode_index
                        );
                    }
                    return Err(Decline::UnregisteredJitcode);
                };
                let pc = usize::try_from(frame.pc).map_err(|_| Decline::NoResumeState)?;
                sections.push((jitcode.clone(), pc));
            }
            // A frame below the top is suspended inside a `BC_INLINE_CALL`
            // whose operands say which callee it is waiting on and which of its
            // own registers takes the result. Neither is in the resume stream —
            // `opencoder.py _ensure_parent_resumedata` blanks the result
            // register before reading a parent's liveness — so recover them the
            // way `pyjitpl.py make_result_of_lastop` does, off the bytecode,
            // and check that the call found there names the frame that is
            // actually stacked on top of it.
            let mut call_sites = Vec::with_capacity(sections.len());
            for (depth, (jitcode, pc)) in sections.iter().enumerate() {
                let Some((callee, _)) = sections.get(depth + 1) else {
                    call_sites.push(None);
                    continue;
                };
                call_sites.push(Some(jitcode.inline_resume_site_for(*pc, callee).map_err(
                    |why| {
                        if crate::bridge_debug_enabled() {
                            eprintln!(
                                "[bridgeB] DECLINE inline resume site at depth={depth} pc={pc} jc={:?}: {why:?}",
                                jitcode.name()
                            );
                        }
                        why
                    },
                )?));
            }
            let allocator = self.blackhole_allocator.as_deref();
            let ctx = self
                .attempt()
                .meta
                .tracing
                .as_mut()
                .ok_or(Decline::NoResumeState)?;
            let virtual_count = resume
                .storage
                .as_ref()
                .map_or(0, |storage| storage.rd_virtuals().map_or(0, <[_]>::len));
            let mut virt_cache = match allocator {
                Some(allocator) => crate::BridgeVirtualCache::executing(
                    virtual_count,
                    allocator,
                    raw_values,
                    &fail_types,
                ),
                None => crate::BridgeVirtualCache::recording(
                    virtual_count,
                    &[],
                    raw_values,
                    &fail_types,
                ),
            };
            let mut frames = Vec::with_capacity(sections.len());
            for (depth, (jitcode, pc)) in sections.into_iter().enumerate() {
                let values = &resume.frames[depth].values;
                // Every frame visits its own liveness at its own position,
                // which is what `ResumeDataBoxReader::consume_boxes` does per
                // `f.get_current_position_info()`: `enumerate_vars` calls one
                // bank callback per live index and stores nothing. Rebuilt
                // values follow that bank order (int, then ref, then float;
                // see `FrameLivenessRegIndices`), so one cursor pairs each
                // index with the next value. The root frame's materialized
                // indices stay on the trace ctx for `setup_bridge_sym`, which
                // is static and has no jitcode.
                //
                // The same two conditions `read_frame_liveness_reg_indices`
                // declines on produce empty banks here, and the count check
                // then declines unless `values` is empty too.
                let header = if !jitcode.can_decode_live_vars(pc, op_live) {
                    if crate::bridge_debug_enabled() {
                        eprintln!(
                            "[bridgeB] read_frame_liveness_reg_indices: no liveness startpoint at pc={pc} op_live={op_live} — declining (empty banks)"
                        );
                    }
                    None
                } else {
                    let info = jitcode.get_live_vars_info(pc, op_live);
                    if !majit_jitcode::liveness::liveness_record_is_complete(&all_liveness, info) {
                        if crate::bridge_debug_enabled() {
                            eprintln!(
                                "[bridgeB] read_frame_liveness_reg_indices: liveness info {info} incomplete (len={}) at pc={pc} — declining (empty banks)",
                                all_liveness.len()
                            );
                        }
                        None
                    } else {
                        Some((
                            all_liveness[info] as u32,
                            all_liveness[info + 1] as u32,
                            all_liveness[info + 2] as u32,
                            info,
                        ))
                    }
                };
                // `consume_boxes` fills every live register of the frame, so a
                // count that disagrees means the two sides read different
                // liveness and no per-register pairing off them is trustworthy.
                // `enumerate_vars` walks exactly `length_i + length_r + length_f`
                // indices, which is that count; the bytes alone decide it.
                let live_count = match header {
                    Some((length_i, length_r, length_f, _)) => {
                        length_i as usize + length_r as usize + length_f as usize
                    }
                    None => 0,
                };
                if live_count != values.len() {
                    if crate::bridge_debug_enabled() {
                        eprintln!(
                            "[bridgeB] DECLINE depth={depth} pc={pc} liveness {live_count} != values {}",
                            values.len()
                        );
                    }
                    return Err(Decline::RegCountMismatch);
                }
                if crate::bridge_debug_enabled() {
                    let shown = if header.is_some() {
                        crate::resume::read_frame_liveness_reg_indices(
                            &jitcode,
                            pc,
                            op_live,
                            &all_liveness,
                        )
                    } else {
                        crate::resume::FrameLivenessRegIndices::default()
                    };
                    eprintln!(
                        "[bridgeB] liveness pc={pc} i={:?} r={:?} f={:?}",
                        shown.int, shown.ref_, shown.float
                    );
                    let code = &jitcode.code;
                    let n = code.len().saturating_sub(pc).min(16);
                    eprint!("[bridgeB] code[{pc}..]=");
                    for b in &code[pc..pc + n] {
                        eprint!(" {b:02x}");
                    }
                    eprintln!();
                }
                let mut regs = Vec::with_capacity(values.len());
                if let Some((_, _, _, info)) = header {
                    let mut decline: Option<Decline> = None;
                    let mut cursor = 0usize;
                    {
                        let consume = |bank: majit_ir::Type, index: u32| {
                            if decline.is_some() {
                                return;
                            }
                            let (opref, value) = match &values[cursor] {
                                RebuiltValue::Box(n, kind) => {
                                    let (_opref, value) = crate::jit_state::bridge_decode_red(
                                        *n,
                                        *kind,
                                        raw_values,
                                        &fail_types,
                                    );
                                    // resume.py ResumeDataBoxReader.load_box_from_cpu:
                                    // IntFrontendOp(num, cpu.get_int_value(deadframe, num)).
                                    // with_input_layout reserved the failarg coordinate
                                    // (`opencoder.py Trace.__init__(max_num_inputargs)`);
                                    // the box is born here with the deadframe value.
                                    let typed = match *kind {
                                        majit_ir::Type::Ref => {
                                            majit_ir::Value::Ref(majit_ir::GcRef(value as usize))
                                        }
                                        majit_ir::Type::Float => {
                                            majit_ir::Value::Float(f64::from_bits(value as u64))
                                        }
                                        _ => majit_ir::Value::Int(value),
                                    };
                                    let opref = ctx.load_box_from_cpu(*n as u32, *kind, typed);
                                    (opref, value)
                                }
                                RebuiltValue::Const(_) | RebuiltValue::ConstRef(_) => {
                                    let c = values[cursor].const_at_use(rd_consts);
                                    let bits = c.as_raw_i64();
                                    let opref = match bank {
                                        majit_ir::Type::Ref => ctx.const_ref(bits),
                                        majit_ir::Type::Float => ctx.const_float(bits),
                                        _ => ctx.const_int(bits),
                                    };
                                    (opref, bits)
                                }
                                // resume.py consume_boxes → getvirtual: a virtual
                                // is allocated and the register holds the object.
                                // Unassigned still has nothing to execute.
                                RebuiltValue::Virtual(vidx) => {
                                    let rd_virtuals = resume
                                        .storage
                                        .as_ref()
                                        .map(|storage| storage.rd_virtuals().unwrap_or(&[]));
                                    let opref = crate::materialize_bridge_virtual(
                                        ctx,
                                        *vidx,
                                        rd_virtuals,
                                        resume,
                                        &mut virt_cache,
                                    );
                                    let bits = if opref.is_none() {
                                        None
                                    } else {
                                        virt_cache.concrete_root_of(opref).or_else(|| {
                                            ctx.box_value(opref).and_then(|value| match value {
                                                majit_ir::Value::Ref(r) => {
                                                    Some(r.as_usize() as i64)
                                                }
                                                majit_ir::Value::Int(i) => Some(i),
                                                majit_ir::Value::Float(f) => {
                                                    Some(f.to_bits() as i64)
                                                }
                                                majit_ir::Value::Void => None,
                                            })
                                        })
                                    };
                                    let Some(bits) = bits else {
                                        if crate::bridge_debug_enabled() {
                                            eprintln!(
                                                "[bridgeB] DECLINE depth={depth} virtual {vidx} \
                                                 has no concrete"
                                            );
                                        }
                                        decline = Some(Decline::UnreadableRegister);
                                        return;
                                    };
                                    (opref, bits)
                                }
                                RebuiltValue::Unassigned => {
                                    if crate::bridge_debug_enabled() {
                                        eprintln!(
                                            "[bridgeB] DECLINE depth={depth} unreadable slot {:?}",
                                            values[cursor]
                                        );
                                    }
                                    decline = Some(Decline::UnreadableRegister);
                                    return;
                                }
                            };
                            regs.push(crate::jit_state::GuardResumeReg {
                                bank,
                                index,
                                opref,
                                value,
                            });
                            cursor += 1;
                        };
                        // SAFETY: `liveness_record_is_complete` proved the
                        // three count bytes and the three banks of those
                        // lengths (`jitcode.py` `enumerate_vars`).
                        unsafe {
                            majit_jitcode::codewriter::jitcode::enumerate_vars_by_bank(
                                info,
                                &all_liveness,
                                consume,
                            );
                        }
                    }
                    if let Some(why) = decline {
                        return Err(why);
                    }
                }
                if crate::bridge_debug_enabled() {
                    eprint!("[bridgeB] seeded");
                    for reg in &regs {
                        eprint!(
                            " {:?}[{}]={:#x}/{:?}",
                            reg.bank, reg.index, reg.value, reg.opref
                        );
                    }
                    eprintln!();
                }
                frames.push(crate::jit_state::GuardResumeFrame {
                    jitcode,
                    pc,
                    regs,
                    result_slot: call_sites[depth].and_then(|site| site.result_slot()),
                    // The `descrs` slot the call that pushed THIS frame named —
                    // it lives on the caller's site, one level out.
                    sub_idx: depth
                        .checked_sub(1)
                        .and_then(|caller| call_sites[caller])
                        .map(|site| site.sub_idx),
                });
            }
            Ok(frames)
        })();
        let mut frames = match seeded {
            Ok(frames) => frames,
            Err(why) => {
                crate::mc_diag_bump(why.diag_slot());
                if crate::majit_log_enabled() {
                    eprintln!("[bridge] guard-resume entry declined: {}", why.label());
                }
                // The ladder above already decided; it is the abort that cannot
                // see which rung chose. Name the reason here so the
                // `abort_trace` below tallies a bridge given up rather than
                // falling into the unclassified default, which shares its id.
                self.attempt()
                    .meta
                    .stage_abort_reason(crate::counters::ABORT_BRIDGE);
                self.attempt().meta.abort_trace(false);
                self.clear_tracing_session_state();
                self.attempt().resume_data_result = None;
                self.attempt().last_bridge_is_exception_guard = false;
                return None;
            }
        };

        // Generated `setup_bridge_sym` rebinds a missing identity register
        // from the live state. Grain's two reds are those identities and
        // the resume stream can still name a walk-local address; rewrite
        // the concrete shadows before the walk residual-calls through them.
        state.rebind_bridge_reds_from_fail(&mut frames, raw_values);

        self.attempt().bridge_entered_at_guard_resume = true;
        let mut entered = false;
        self.merge_point(|meta, sym| {
            // `merge_point` re-enters its closure for the `saved_pc`
            // resumption a declined close asks for. The guard's position is a
            // one-off; a resumption is an ordinary merge-point entry, which
            // the `jit_merge_point!` wrapper owns. Returning here leaves
            // tracing live and hands it over.
            if std::mem::replace(&mut entered, true) {
                return TraceAction::Continue;
            }
            meta.with_trace_ctx_and_token_resolver(
                |ctx,
                 rec_target,
                 rec_decision,
                 rec_exec,
                 rec_exec_ref,
                 rec_exec_float,
                 rec_exec_void| {
                    let runtime = crate::pyjitpl::ClosureRuntimeWithResolver::new(
                        |pc: usize| pc,
                        rec_target,
                        rec_decision,
                        rec_exec,
                        rec_exec_ref,
                        rec_exec_float,
                        rec_exec_void,
                    );
                    S::trace_from_guard_resume_position(ctx, sym, &frames, target_pc, &runtime)
                        .unwrap_or(TraceAction::Abort)
                },
            )
            .unwrap_or(TraceAction::Abort)
        });
        self.attempt().bridge_entered_at_guard_resume = false;

        // Where the interpreter goes next. This is the `jit_merge_point!`
        // hook's own single-pass handoff, in the same order and with the same
        // steps: the walk advanced the state on the sym, so whichever arm
        // answers has to push it into native `state` before the interpreter
        // reads it. The hook runs for a walk that ended at a merge point; a
        // walk that started at a guard ends the same way and owes the same
        // transfer.
        let outcome = self.take_single_pass_outcome();
        // `pyjitpl.py MetaInterp.run_blackhole_interp_to_cancel_tracing`: the walk stopped
        // somewhere that is not a source-opcode boundary, so the half-executed
        // opcodes are finished in the blackhole and the position comes from
        // the merge point they reach. It outranks the walk's own pc for the
        // same reason it does in the hook. The abort's
        // `ContinueRunningNormally` banks replace the walk's close key:
        // `warmspot.py handle_jitexception` reads the merge point the
        // blackhole reached, not the walk that aborted.
        if let Some(resume) = self.run_pending_abort_blackhole(state, env) {
            let _ = outcome;
            self.writeback_scalar_state_fields(state);
            self.writeback_ref_scalar_state_fields(state);
            self.writeback_virt_array_state_fields(state);
            state.recover_after_compiled_run();
            self.log_single_pass_parity_resume(
                resume.resume_pc().unwrap_or(usize::MAX),
                state,
                env,
            );
            self.discard_single_pass_resume();
            return Some(resume);
        }
        if let Some((pc, reds, args)) = outcome {
            self.writeback_scalar_state_fields(state);
            self.writeback_ref_scalar_state_fields(state);
            self.writeback_virt_array_state_fields(state);
            if !reds.is_empty() {
                let resumed_meta = state.build_meta(pc, env);
                state.restore_values(&resumed_meta, &reds);
            }
            state.recover_after_compiled_run();
            self.log_single_pass_parity_resume(pc, state, env);
            self.discard_single_pass_resume();
            // A terminal dispatch return means the interpreted function has
            // returned, so the native dispatch loop must EXIT rather than
            // resume at a position. `single_pass_finish` is how that is said,
            // and it is deliberately left standing here for the caller to
            // consume: the `#[jit_interp]` expansion of both markers reads it
            // straight after the call and `break`s on it, which is the only
            // exit a dispatch loop is required to have.
            // Greens captured before the finish still go back: the epilogue
            // reads them after the break.
            let resume = if self.attempt().meta.single_pass_finish
                && (self.attempt().meta.single_pass_finish_values.is_some()
                    || self.attempt().meta.back_edge_finish_word.is_some())
            {
                PortalResume::DoneWithThisFrame(Some(args))
            } else {
                continue_with_args(args)
            };
            return Some(resume);
        }
        // Neither walk handoff answered. `_trace_and_compile_from_bridge`
        // ends in `ContinueRunningNormally` / `DoneWithThisFrame*` /
        // `ExitFrameWithExceptionRef`; the `must_compile` else-arm is
        // `resume_in_blackhole` and runs only when tracing never started.
        // `ResumeAt` would skip the loop-carried greens
        // `warmspot.py handle_jitexception` assigns.
        crate::mc_diag_bump(79); // guard_resume_bridge_no_handoff
        if let Some(args) = self
            .attempt()
            .meta
            .trace_ctx()
            .map(|ctx| ctx.portal_resume_args())
        {
            state.recover_after_compiled_run();
            return Some(continue_with_args(args));
        }
        // `ResumeGuardDescr.handle_fail` / `resume_in_blackhole` from the
        // caller's deadframe. Reached only when `merge_point` never invoked
        // the walk (`entered` stays false): a live `TraceCtx` with no
        // dispatch jitcode already returned above, and every
        // `TraceAction::Abort` / `SwitchToBlackhole` after
        // `start_bridge_tracing` stages `pending_abort_blackhole` for
        // `MetaInterp.aborted_tracing` → `convert_and_run_from_pyjitpl`.
        debug_assert!(
            !entered,
            "guard-resume walk started; MetaInterp.aborted_tracing must convert \
             the live framestack (blackhole.py convert_and_run_from_pyjitpl) \
             rather than ResumeGuardDescr.handle_fail resume_in_blackhole"
        );
        if crate::majit_log_enabled() {
            eprintln!(
                "[bridge] no-handoff: compile_trace_success={} single_pass_finish={} \
                 interpret_abort={:?} → resume_in_blackhole",
                self.attempt().compile_trace_success,
                self.attempt().meta.single_pass_finish,
                self.attempt().meta.last_interpret_abort_reason,
            );
        }
        state.recover_after_compiled_run();
        None
    }

    /// `warmstate.py` `maybe_compile_and_run`, not-found arm: hash already
    /// in hand, `lookup_chain` once, and if this hash owns no enterable
    /// procedure token, `jitcounter.tick` and return. A compiled token, a
    /// chained bucket, or a `JC_DONT_TRACE_HERE` cell this hash owns
    /// continues into `back_edge_internal`.
    ///
    /// `Handled(resume)` means this IS that cold case — including
    /// `Handled(None)` when the tick did not overflow. `Enter` carries the
    /// token as `maybe_compile_and_run` carries `procedure_token`.
    #[inline(always)]
    fn try_empty_chain_tick(
        &mut self,
        green_key_hash: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
        pin_live: Option<(&crate::warmstate::GreenRefPin, &mut majit_ir::GreenKey)>,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
    ) -> DoorLookup {
        // `warmstate.py maybe_compile_and_run` skips only a cell whose
        // `JC_TRACING` is set (`cell_is_tracing`); an outer parked attempt
        // does not occupy this door. Entry is the cell's procedure token.
        let jd_no = self.index().unwrap_or(0);
        let door = match self.meta_shared.warm_state_ref_for_driver(jd_no) {
            Some(warm) => warm.door_cell(
                green_key_hash,
                live_or_passed_greenargs(pin_live.as_ref().map(|(_, live)| &**live), greenargs),
            ),
            None => DoorCell::Empty,
        };
        match door {
            DoorCell::Tracing => return DoorLookup::Handled(None),
            DoorCell::Occupied => return DoorLookup::Occupied,
            DoorCell::Enter { cell_key, token } => {
                return DoorLookup::Enter { cell_key, token };
            }
            DoorCell::Empty => {}
        }
        if !state.can_trace() {
            return DoorLookup::Handled(None);
        }
        if self
            .meta_shared
            .warm_state_for_driver(jd_no)
            .tick_empty_chain(green_key_hash)
            && match pin_live {
                Some((pin, live)) => self.commit_start_tracing(
                    green_key_hash,
                    None,
                    Some((pin, live)),
                    target_pc,
                    state,
                    env,
                    None,
                ),
                None => self.commit_start_tracing(
                    green_key_hash,
                    greenargs,
                    None,
                    target_pc,
                    state,
                    env,
                    None,
                ),
            }
        {
            return DoorLookup::Handled(Some(target_pc));
        }
        DoorLookup::Handled(None)
    }

    /// RPython warmstate.py:482-501 / compile.py:711 parity.
    ///
    /// Returns `Some(pc)` when compiled code ran:
    /// - FINISH → `Some(target_pc)` (loop completed, re-enter at header)
    /// - Guard failure → `Some(resume_pc)` (resume from failure point)
    ///   Returns `None` when no compiled code exists or tracing started.
    ///
    /// Generated portals (`back_edge_portal_control`) use this entry so they
    /// do not capture the compiled-entry metadata snapshot.
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython metainterpreter routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and frame ownership"
    )]
    #[inline]
    fn back_edge_internal_control(
        &mut self,
        green_key_hash: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
        confirmed: bool,
        door_checked: bool,
        carried_procedure_token: Option<std::sync::Arc<majit_backend::JitCellToken>>,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        direct_live_values: Option<Vec<Value>>,
        pre_run: impl FnOnce(),
        pin_live: Option<(&crate::warmstate::GreenRefPin, &mut majit_ir::GreenKey)>,
    ) -> Option<PortalControl> {
        self.back_edge_internal_control_capture(
            green_key_hash,
            greenargs,
            confirmed,
            door_checked,
            carried_procedure_token,
            target_pc,
            state,
            env,
            direct_live_values,
            pre_run,
            pin_live,
            None,
        )
    }

    /// `warmstate.py maybe_compile_and_run` / `execute_assembler`. When
    /// `compiled_meta_out` is `Some`, a compiled-entry fail stores the
    /// metadata `JitState::build_meta` produced before `func_execute_token`
    /// so `warmspot.py handle_jitexception` restores from that snapshot.
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython metainterpreter routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and frame ownership"
    )]
    #[inline(never)]
    fn back_edge_internal_control_capture(
        &mut self,
        green_key_hash: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
        confirmed: bool,
        door_checked: bool,
        carried_procedure_token: Option<std::sync::Arc<majit_backend::JitCellToken>>,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        direct_live_values: Option<Vec<Value>>,
        pre_run: impl FnOnce(),
        pin_live: Option<(&crate::warmstate::GreenRefPin, &mut majit_ir::GreenKey)>,
        mut compiled_meta_out: Option<&mut Option<S::Meta>>,
    ) -> Option<PortalControl> {
        // **Resolve once, then carry.** The parameter is a raw bucket hash;
        // from here down `green_key` names ONE cell, not a celltable bucket —
        // the decision below, the token the runner executes and the
        // invalidation on a shape mismatch all read through this one number,
        // so they cannot name different cells the way a bucket hash
        // let them (`warmstate.py maybe_compile_and_run` resolves once and
        // carries the resolved token onward for the same reason). Identity for
        // every unchained bucket, so the collision-free path is unchanged.
        //
        // A caller arriving with `carried_procedure_token` has already done
        // this step and read its token from the result, so `green_key_hash` is
        // that resolved key and is taken as-is: resolving a resolved key would
        // rebuild the caller's `GreenKey` on a chained bucket, and the whole
        // point of the carry is that the key, the token and the run come from
        // one resolution.
        //
        // The cell key is resolved before anything is read off the cell.
        // `warmstate.py maybe_compile_and_run` tests
        // `JC_TRACING | JC_TEMPORARY` on that cell before
        // `get_procedure_token()`. JC_TRACING is the door return below;
        // JC_TEMPORARY stays on the token read that follows it.
        // The cell-owned half of the entry decision is taken from that same
        // resolution rather than from later walks back to the cell it already
        // found: `resolve_cell_key`, the token read and the `JC_TEMPORARY` test
        // are three questions about ONE cell, and upstream asks all three off
        // the single `cell` its chain walk bound
        // (`WarmEnterState.maybe_compile_and_run` — "these few lines inline
        // some logic that is also on the JitCell class, to avoid computing the
        // hash several times"). The procedure token is the enter predicate;
        // `fill_entry_reds_without_meta` supplies the live reds.
        //
        // Which shape the gate below takes, recorded before the token is moved
        // into it, so the amplified gate can take the same one.
        #[cfg(feature = "__back-edge-stage-probe")]
        let carried_token = carried_procedure_token.is_some();
        let green_key = match &carried_procedure_token {
            Some(_) => green_key_hash,
            None => self.resolved_entry_cell_key(
                green_key_hash,
                live_or_passed_greenargs(pin_live.as_ref().map(|(_, live)| &**live), greenargs),
            ),
        };
        // `warmstate.py maybe_compile_and_run`: `if cell.flags & JC_TRACING:
        // return`. Skip only THIS cell's `JC_TRACING`. A parked outer attempt
        // on another key still enters. `opimpl_jit_merge_point` records the
        // loop being traced; those back edges never reach
        // `maybe_compile_and_run`. A sibling still ticks on the occupied door
        // below. `door_checked` is the `DoorLookup::Enter` proof from
        // `try_empty_chain_tick`: that arm already tested `JC_TRACING |
        // JC_TEMPORARY` on this cell before reading the token.

        if !door_checked && self.cell_is_tracing(green_key) {
            return None;
        }
        // `EnterJitAssembler.procedure_token` is a live reference for the
        // run (`maybe_compile_and_run`). Carry the upgraded Arc the same way.
        // The not-carried arm reads that token off the cell `green_key`
        // already names (`cell.get_procedure_token()` after `get_jitcell`);
        // it does not resolve the greens again.
        let entry_procedure_token = match carried_procedure_token {
            Some(token) => Some(token),
            None => self.entry_procedure_token_for_cell_key(green_key),
        };
        if !state.can_trace() {
            return None;
        }

        if spdiag_enabled() {
            eprintln!(
                "@@@SPDIAG back_edge target_pc={target_pc} green_key={green_key} has_compiled={}",
                self.attempt().meta.has_compiled_loop(green_key)
            );
        }

        // `warmstate.py maybe_compile_and_run`: a cell whose token was
        // `attached by compile_tmp_callback()` is NOT entered — upstream falls
        // straight to `jitcounter.tick(hash, increment_threshold)` and, on
        // overflow, `bound_reached`. The resolution above reads the
        // cell-owned `JC_TEMPORARY` flag explicitly: a callback token has a
        // body, so token presence alone would enter it. The flag is what
        // identifies the tmp callback.
        // Binding the token rather than testing a predicate and
        // unwrapping afterwards keeps the decision and execution in step — the
        // fall-through below IS the counter processing upstream continues
        // with. Token presence stays one conjunct: it is the
        // `cell.get_procedure_token() is not None` half (code present and not
        // invalidated). `invalidate_loop` marks the token; presence is still
        // that token.
        // The token is read through the resolved cell key, so the artifact the
        // entry DECIDES on and the artifact it EXECUTES are the same object.
        //
        // The token itself is bound here rather than only tested, and travels
        // to the run below as an argument. `warmstate.py` reads
        // `procedure_token = cell.get_procedure_token()` once per
        // `maybe_compile_and_run` and `:509-511` carries it out through
        // `raise EnterJitAssembler(procedure_token, *execute_args)`; the
        // runner receives it and never asks the cell again. This is the same
        // resolve-once discipline the cell key above already follows, one
        // level in: the token the gate said yes about IS the token executed,
        // and a warm entry pays for one cell lookup, not one per question it
        // asks about that cell.
        //
        // A caller that already took its own decision on this cell's token
        // hands that same object in, and it is entered unread — the carry
        // reaches one level further out, to that caller, exactly as
        // `EnterJitAssembler` carries `:483`'s read past `maybe_compile_and_run`
        // and into the executor. Live reds come from
        // `fill_entry_reds_without_meta`; a fill that declined still builds
        // meta from the live state (`JitState::build_meta`).
        // Read once per entry, ahead of every stage, so no stage's difference
        // carries it. See [`BackEdgeStageRepeats`]; a default build has neither
        // this load nor the loops it feeds.
        #[cfg(feature = "__back-edge-stage-probe")]
        let stage_repeats = back_edge_stage_repeats();
        if let Some(procedure_token) = entry_procedure_token {
            let mut pre_run = Some(pre_run);
            // warmstate.py maybe_compile_and_run: confirm_enter_jit(*args)
            // with the portal greens then reds first, then unspecialize
            // reds for EnterJitAssembler. Confirm before extracting
            // scratch.live_values so a hook collection cannot leave a
            // copied Value::Ref in the assembler buffer. LABEL-ordered
            // direct_live_values stay assembler-only. The hook gets the
            // invocation's greens when the door holds them, the cell's
            // greens otherwise. `direct_live_values` is live after the hook
            // (`scratch.live_values.extend`); root it only across confirm
            // (`get_livevars_for_roots` / `push_roots`) and drop the
            // extra-area before the Vec is consumed. A caller whose
            // `maybe_compile_and_run_decision` already confirmed passes
            // `confirmed`, so the hook runs once.
            let jd_no = self.index().unwrap_or(0);
            let mut direct_live_values = direct_live_values;
            if !confirmed
                && self
                    .meta_shared
                    .warm_state_ref_for_driver(jd_no)
                    .is_some_and(|warm| warm.has_confirm_enter_jit())
            {
                let _direct_confirm_roots = direct_live_values
                    .as_mut()
                    .map(|values| crate::warmstate::root_confirm_ref_values(values));
                let confirm_args =
                    live_or_passed_greenargs(pin_live.as_ref().map(|(_, live)| &**live), greenargs);
                let confirm_types = self.confirm_enter_jit_green_types(confirm_args);
                let confirm_reds = self.confirm_enter_jit_reds(state, env, target_pc);
                if !self.confirm_compiled_entry_for_cell_key(
                    green_key,
                    confirm_args.map(|(v, _)| v),
                    &confirm_types,
                    &confirm_reds,
                ) {
                    return None;
                }
            }
            // `warmstate.py maybe_compile_and_run` unspecializes the reds to
            // words and `execute_assembler` hands them to the backend. Same
            // contract as `enter_compiled_function_entry`; a state that
            // declines, an unpatched token, LABEL-ordered values, a
            // virtualizable driver or a live recording context take the
            // typed path below.
            if direct_live_values.is_none()
                && self.attempt().meta.tracing.is_none()
                && self.attempt().meta.virtualizable_info().is_none()
            {
                let mut scratch = self.take_entry_scratch_raw();
                if state.fill_entry_raw_reds(&mut scratch.raw)
                    && procedure_token.inputarg_types().len() <= scratch.raw.len()
                {
                    if self.attempt().meta.has_on_compiled_entry() {
                        self.enter_compiled_entry_hook(green_key, target_pc);
                    }
                    if let Some(f) = pre_run.take() {
                        f();
                    }
                    let polled = if self.attempt().meta.result_type == Type::Ref {
                        self.attempt()
                            .meta
                            .poll_raw_ref_finish_raw(&procedure_token, green_key, &scratch.raw)
                            .map(|addr| addr as i64)
                    } else {
                        self.attempt().meta.poll_raw_int_finish_raw(
                            &procedure_token,
                            green_key,
                            &scratch.raw,
                        )
                    };
                    self.entry_scratch_out(scratch);
                    return match polled {
                        Ok(value) => {
                            self.attempt().meta.back_edge_finish = None;
                            self.attempt().meta.back_edge_finish_word = Some(value);
                            self.attempt().meta.single_pass_finish = true;
                            Some(PortalControl::Legacy(PortalResume::DoneWithThisFrame(None)))
                        }
                        Err(frame) => {
                            let live_meta = state.build_meta(target_pc, env);
                            let control = self.dispatch_handle_fail_control(
                                green_key,
                                target_pc,
                                state,
                                env,
                                frame,
                                &live_meta,
                                None,
                                0,
                                portal_rca_enabled(),
                                &SavedVablePtr::absent(),
                            );
                            if let Some(slot) = compiled_meta_out.as_mut() {
                                **slot = Some(live_meta);
                            }
                            control
                        }
                    };
                }
                self.entry_scratch_out(scratch);
            }
            let mut scratch = self.take_entry_scratch();
            let values_are_label_ordered = direct_live_values.is_some();
            let mut filled_without_meta = false;
            // `warmstate.py execute_assembler` keeps no meta object. Borrow
            // the live rebuild; a fill that declined still extracts through
            // that live meta so `is_compatible` can run.
            let live_meta = state.build_meta(target_pc, env);
            if let Some(values) = direct_live_values {
                scratch.live_values.extend(values);
            } else if state.fill_entry_reds_without_meta(&mut scratch.live_values) {
                filled_without_meta = true;
            } else {
                state.extract_live_values_into(
                    &live_meta,
                    &mut scratch.live_values,
                    &mut scratch.raw,
                    &mut scratch.types,
                );
            }
            let compiled_meta: &S::Meta = &live_meta;
            // The cached descriptor's `Arc` stays on the driver. Cloning it
            // on every entry bumped the count; `warmstate.py execute_assembler`
            // closes over the driver data instead of re-resolving it.
            let descriptor_ptr = self.driver_descriptor_ptr(state, compiled_meta);
            let descriptor = unsafe { descriptor_ptr.map(|ptr| &*ptr) };
            let vable = descriptor.and_then(JitDriverStaticData::virtualizable);
            if !filled_without_meta && !state.is_compatible(compiled_meta) {
                self.entry_scratch_out(scratch);
                self.invalidate_loop(green_key);
                return None;
            }
            // Stage E1, and the barrier the other stages are differenced
            // against. The gate above has just run, so every consultation it
            // makes is repeated here in the same order and under the same
            // condition rather than being reordered into a shape the entry
            // never takes.
            #[cfg(feature = "__back-edge-stage-probe")]
            {
                count_back_edge_stage_passes(BackEdgeStage::Gate, stage_repeats.gate);
                for _ in 0..stage_repeats.gate {
                    let token = if carried_token {
                        None
                    } else {
                        self.attempt().meta.entry_procedure_token(green_key)
                    };
                    let repeat_meta = if filled_without_meta {
                        None
                    } else {
                        Some(state.build_meta(target_pc, env))
                    };
                    let repeat_descriptor = self.driver_descriptor_for(state, compiled_meta);
                    let compatible = filled_without_meta || state.is_compatible(compiled_meta);
                    // Without this the four answers are dead and the loop
                    // prices nothing.
                    std::hint::black_box((token, repeat_meta, repeat_descriptor, compatible));
                    std::hint::black_box(&mut *state);
                }
                // The same loop and the same barrier with no stage in them, so
                // what the amplification itself costs is subtracted rather than
                // reported as a stage.
                count_back_edge_stage_passes(BackEdgeStage::Barrier, stage_repeats.barrier);
                for _ in 0..stage_repeats.barrier {
                    std::hint::black_box(&mut *state);
                }
            }
            // Capture the live recording context's virtualizable pointer
            // before `sync_before` writes the callee frame onto it.
            // `pyjitpl.py synchronize_virtualizable` always targets that
            // MetaInterp's own `virtualizable_boxes[-1]`; every exit after
            // this capture puts the outer pointer back.
            let recording = self.recording_attempt_ptr();
            let saved_vable_root = Self::save_trace_vable_ptr_at(recording);
            let saved_vable_ptr = &saved_vable_root;
            if !self.sync_before(state, compiled_meta, vable, recording) {
                self.entry_scratch_out(scratch);
                return None;
            }
            // Stage E2: scratch already holds the confirm-veto extract.
            // Clear first so every probe pass and the post-loop refill
            // start empty: the first pass would otherwise append a second
            // tuple, and `marshal_in == 0` would duplicate at the refill.
            #[cfg(feature = "__back-edge-stage-probe")]
            if !values_are_label_ordered {
                scratch.live_values.clear();
                scratch.raw.clear();
                scratch.types.clear();
                scratch.vable_boxes.clear();
                scratch.vable_lengths.clear();
                count_back_edge_stage_passes(BackEdgeStage::MarshalIn, stage_repeats.marshal_in);
                for _ in 0..stage_repeats.marshal_in {
                    let synced = self.sync_before(state, compiled_meta, vable, recording);
                    state.extract_live_values_into(
                        compiled_meta,
                        &mut scratch.live_values,
                        &mut scratch.raw,
                        &mut scratch.types,
                    );
                    let matched = Self::live_values_match_descriptor(
                        descriptor.as_deref(),
                        &scratch.live_values,
                        state.state_field_layout().total_live_values(),
                    );
                    let extended = self.extend_compiled_live_values_into(
                        &procedure_token,
                        state,
                        compiled_meta,
                        vable,
                        &mut scratch.live_values,
                        &mut scratch.vable_boxes,
                        &mut scratch.vable_lengths,
                    );
                    // Answered and not acted on: the shipping pass below takes
                    // the decision, and a probe pass that declined would only
                    // mean this stage cannot be amplified on this shape.
                    std::hint::black_box((synced, matched, extended));
                    std::hint::black_box(&mut *state);
                    scratch.live_values.clear();
                    scratch.raw.clear();
                    scratch.types.clear();
                    scratch.vable_boxes.clear();
                    scratch.vable_lengths.clear();
                }
                state.extract_live_values_into(
                    compiled_meta,
                    &mut scratch.live_values,
                    &mut scratch.raw,
                    &mut scratch.types,
                );
            }
            if !values_are_label_ordered {
                if !Self::live_values_match_descriptor(
                    descriptor,
                    &scratch.live_values,
                    state.state_field_layout().total_live_values(),
                ) {
                    self.entry_scratch_out(scratch);
                    self.restore_trace_vable_ptr(saved_vable_ptr);
                    return None;
                }

                if !self.extend_compiled_live_values_into(
                    &procedure_token,
                    state,
                    compiled_meta,
                    vable,
                    &mut scratch.live_values,
                    &mut scratch.vable_boxes,
                    &mut scratch.vable_lengths,
                ) {
                    self.entry_scratch_out(scratch);
                    self.restore_trace_vable_ptr(saved_vable_ptr);
                    return None;
                }
            }
            let live_values = &scratch.live_values;

            if crate::callee_rca_enabled() {
                let layout = state.state_field_layout();
                let labels = state.debug_state_live_labels(compiled_meta);
                let compiled_inputs = self
                    .attempt()
                    .meta
                    .warm_state_ref_for_driver(self.index().unwrap_or(0))
                    .and_then(|ws| ws.get_compiled(green_key))
                    .map(|compiled| compiled.inputarg_types().len())
                    .unwrap_or(0);
                eprintln!(
                    "[callee-rca][entry] green_key={green_key} target_pc={target_pc} \
                     compiled_inputs={} live_values={} layout={:?}",
                    compiled_inputs,
                    live_values.len(),
                    layout,
                );
                if let Some(dump) = state.debug_state_fields(compiled_meta) {
                    eprintln!("[callee-rca][entry-state]\n{dump}");
                }
                eprintln!(
                    "[callee-rca][entry-live]\n{}",
                    format_rca_live_values(labels.as_deref(), live_values)
                );
            }

            if let Some(f) = pre_run.take() {
                f();
            }

            // Host entry is dispatch key 0 (`warmstate.py execute_assembler`).
            let selected_dispatch_key = 0u32;
            // One read for the pair below. The flag is fixed at process start,
            // but the compiled run sits between the two sites and is opaque to
            // the optimizer, so asking twice is two loads and two calls.
            let portal_rca = portal_rca_enabled();
            if portal_rca {
                let labels = state.debug_state_live_labels(compiled_meta);
                eprintln!(
                    "[portal-rca][compiled-entry] green_key={green_key} target_pc={target_pc} \
                     dispatch_key={selected_dispatch_key} live_values={}",
                    live_values.len()
                );
                eprintln!(
                    "[portal-rca][compiled-entry-live]\n{}",
                    format_rca_live_values(labels.as_deref(), live_values)
                );
            }
            // Same point the RCA line above reports, but unconditional and
            // counted: every decline has already returned, and the compiled
            // body runs on the next statement, so one call here is one entry.
            // Scoped so the borrow ends before `self.attempt().meta` is taken mutably.
            self.attempt()
                .meta
                .fire_on_compiled_entry(green_key, target_pc);

            // `warmstate.py execute_assembler` reads `jitdriver_sd.result_type`
            // and returns `DoneWithThisFrameDescrInt` / `DoneWithThisFrameDescrRef`
            // `get_result`. Host entry is dispatch key 0. Int (and every
            // non-ref kind) stays on `poll_raw_int_finish`.
            let polled = if self.attempt().meta.result_type == Type::Ref {
                self.attempt()
                    .meta
                    .poll_raw_ref_finish(&procedure_token, green_key, live_values)
                    .map(|addr| addr as i64)
            } else {
                self.attempt()
                    .meta
                    .poll_raw_int_finish(&procedure_token, green_key, live_values)
            };
            match polled {
                Ok(value) => {
                    self.entry_scratch_out(scratch);
                    self.attempt().meta.back_edge_finish = None;
                    self.attempt().meta.back_edge_finish_word = Some(value);
                    self.restore_trace_vable_ptr(saved_vable_ptr);
                    if vable.is_some() {
                        self.sync_after(state, compiled_meta, vable, saved_vable_ptr);
                    }
                    self.attempt().meta.single_pass_finish = true;
                    // `warmstate.py execute_assembler` `DoneWithThisFrameDescr*`
                    // returns the word. `handle_jitexception` does not read
                    // green banks on that path.
                    return Some(PortalControl::Legacy(PortalResume::DoneWithThisFrame(None)));
                }
                Err(frame) => {
                    self.entry_scratch_out(scratch);
                    let control = self.dispatch_handle_fail_control(
                        green_key,
                        target_pc,
                        state,
                        env,
                        frame,
                        compiled_meta,
                        vable,
                        selected_dispatch_key,
                        portal_rca,
                        saved_vable_ptr,
                    );
                    if let Some(slot) = compiled_meta_out.as_mut() {
                        **slot = Some(live_meta);
                    }
                    return control;
                }
            }
        }

        // Re-enter the dispatch loop at `target_pc` so the trace HEADS where its
        // live-in snapshot was TAKEN.
        //
        // `maybe_start_tracing` reads `extract_live_values` off native `state`
        // at this call, but nothing is recorded until the next
        // `jit_merge_point!`. When the caller reaches that merge point without
        // executing anything — a back edge, whose `pc = tgt; continue;` follows
        // this macro immediately — the two coincide and the snapshot is exact.
        //
        // An ENTRY DOOR arms at the pc it is about to execute, so falling
        // through here runs one instruction natively, outside the trace and
        // after the snapshot. The trace then heads one instruction late while
        // its live-ins hold pre-instruction values, and that instruction's
        // write is silently dropped: the walk binds the register to its value
        // at the arming pc, so the write never reaches the compiled body OR
        // native `state`. Returning the target makes the caller `continue` to
        // it, and the merge point there records with tracing already live.
        //
        // For a back edge this is behaviourally identical to the `pc = tgt;
        // continue;` it pre-empts (`target_pc == tgt`); 21 of the corpus's 23
        // `can_enter_jit!` sites are that shape. Re-entry cannot loop: the next
        // pass returns at the `is_tracing()` guard opening this function.
        // Occupied bucket, no enterable token: the typed comparekey walk
        // (`maybe_compile_and_run_step_on_driver`) ticks the cell the greens own.
        // Frontend snapshot work stays behind `StartTracing`.
        let started = match pin_live {
            Some((pin, live)) => {
                self.maybe_start_tracing(green_key, None, Some((pin, live)), target_pc, state, env)
            }
            None => self.maybe_start_tracing(green_key, greenargs, None, target_pc, state, env),
        };
        if started {
            return Some(PortalControl::ResumeAt(target_pc));
        }
        None
    }

    #[inline(never)]
    fn back_edge_internal(
        &mut self,
        green_key_hash: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
        confirmed: bool,
        door_checked: bool,
        carried_procedure_token: Option<std::sync::Arc<majit_backend::JitCellToken>>,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        direct_live_values: Option<Vec<Value>>,
        pre_run: impl FnOnce(),
        pin_live: Option<(&crate::warmstate::GreenRefPin, &mut majit_ir::GreenKey)>,
    ) -> Option<PortalResume> {
        let green_key = match &carried_procedure_token {
            Some(_) => green_key_hash,
            None => self.resolved_entry_cell_key(
                green_key_hash,
                live_or_passed_greenargs(pin_live.as_ref().map(|(_, live)| &**live), greenargs),
            ),
        };
        let mut compiled_meta_holder = None;
        let mut control = self.back_edge_internal_control_capture(
            green_key_hash,
            greenargs,
            confirmed,
            door_checked,
            carried_procedure_token,
            target_pc,
            state,
            env,
            direct_live_values,
            pre_run,
            pin_live,
            Some(&mut compiled_meta_holder),
        )?;
        // `warmspot.py handle_jitexception` keeps the exception and its
        // lists traced while rebuilding portal arguments. A handwritten
        // frontend's build_meta may collect; generated portals build their
        // empty metadata directly and consume the lists themselves.
        let compiled_meta_holder = match &mut control {
            PortalControl::ResumeAt(pc) => return Some(continue_at_pc(*pc)),
            PortalControl::Legacy(_) => {
                let PortalControl::Legacy(resume) = control else {
                    unreachable!()
                };
                return Some(resume);
            }
            PortalControl::JitException {
                exception,
                terminal: published,
            } => {
                let _roots = crate::blackhole::root_jitexception_payload(exception);
                if *published
                    && let Some(image) = self.attempt().meta.blackhole_terminal_scratch.as_mut()
                {
                    unsafe {
                        majit_gc::shadow_stack::push_resume_ref_roots(
                            image.registers_r.as_mut_slice(),
                        );
                    }
                }
                match compiled_meta_holder {
                    Some(meta) => meta,
                    None => state.build_meta(target_pc, env),
                }
            }
        };
        self.finish_portal_control(control, state, &compiled_meta_holder, target_pc, green_key)
    }

    /// `warmstate.py execute_assembler` after `func_execute_token` returns a
    /// deadframe: `fail_descr.handle_fail(deadframe, ...)`.
    ///
    /// One class dispatch (`FailDescr::plain_resume_guard_storage`),
    /// matching the virtual `handle_fail`. Plain `ResumeGuardDescr` /
    /// `ResumeAtPositionDescr` with no heap virtualizable (none, or one
    /// without a `vable_token`) take the straight-line function; Forced /
    /// Exc / Copied / Finish / Propagate keep `consume_executed_frame` +
    /// [`Self::consume_compiled_entry_result`].
    fn dispatch_handle_fail_control(
        &mut self,
        green_key: u64,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        frame: majit_backend::DeadFrame,
        compiled_meta: &S::Meta,
        vable: Option<&JitDriverVar>,
        selected_dispatch_key: u32,
        portal_rca: bool,
        saved_vable_ptr: &SavedVablePtr,
    ) -> Option<PortalControl> {
        // `compile.py handle_fail(self, deadframe, ...)` is a method on
        // the descr reached through `jf_descr`. Borrow it off the
        // deadframe; `get_latest_descr_arc` / `ExitDescr::to_arc` is
        // the non-plain path that still needs a shared hold.
        let fd = self.attempt().meta.backend().get_latest_descr(&frame);
        if let Some(rgd) = crate::compile::plain_resume_guard(fd) {
            // `compile.py ResumeGuardDescr.handle_fail` has one body. A
            // driver whose virtualizable carries no `vable_token` (a
            // state-field machine) has no heap virtualizable to force, so it
            // takes the same straight-line function once the recording
            // context's saved pointer is put back.
            // `pyjitpl.py` `self.jitdriver_sd.virtualizable_info` — this
            // driver's slot. `MetaInterp::virtualizable_info` scans for an
            // elected sibling; `handle_fail` is a method on this portal.
            let jitdriver_sd = self.index().unwrap_or(0);
            let restore = match self
                .attempt()
                .meta
                .staticdata
                .with_jitdriver_sd(jitdriver_sd, |jd| {
                    jd.virtualizable_info
                        .as_ref()
                        .map(|info| info.has_vable_token())
                })
                .flatten()
            {
                None => Some(false),
                Some(false) => Some(true),
                Some(true) => None,
            };
            if let Some(restore) = restore {
                if restore {
                    self.restore_trace_vable_ptr(saved_vable_ptr);
                }
                return self.handle_fail(
                    &frame,
                    green_key,
                    target_pc,
                    state,
                    env,
                    compiled_meta,
                    jitdriver_sd,
                    rgd,
                );
            }
        }
        let mut result = self.attempt().meta.consume_executed_frame(green_key, frame);
        self.consume_compiled_entry_result(
            green_key,
            target_pc,
            state,
            env,
            &mut result,
            compiled_meta,
            vable,
            selected_dispatch_key,
            portal_rca,
            saved_vable_ptr,
        )
        .map(PortalControl::Legacy)
    }

    fn dispatch_handle_fail(
        &mut self,
        green_key: u64,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        frame: majit_backend::DeadFrame,
        compiled_meta: &S::Meta,
        vable: Option<&JitDriverVar>,
        selected_dispatch_key: u32,
        portal_rca: bool,
        saved_vable_ptr: &SavedVablePtr,
    ) -> Option<PortalResume> {
        self.dispatch_handle_fail_control(
            green_key,
            target_pc,
            state,
            env,
            frame,
            compiled_meta,
            vable,
            selected_dispatch_key,
            portal_rca,
            saved_vable_ptr,
        )
        .and_then(|control| {
            self.finish_portal_control(control, state, compiled_meta, target_pc, green_key)
        })
    }

    /// `debug_print` / `MAJIT_CALLEE_RCA` work for `handle_fail`.
    ///
    /// `have_debug_prints` is one word; the fat descr identity and
    /// `raw_exit_slots_from_deadframe` run only when a flag is set.
    #[cold]
    #[inline(never)]
    fn log_guard_fail_diag(
        &self,
        fd: &dyn majit_ir::FailDescr,
        deadframe: Option<&majit_backend::DeadFrame>,
        state: &S,
        compiled_meta: &S::Meta,
    ) {
        let descr_id = fd as *const dyn majit_ir::FailDescr as *const () as usize;
        if crate::majit_log_enabled() {
            eprintln!(
                "[jit] handle_fail: descr=0x{:x} values={}",
                descr_id,
                fd.fail_arg_types().len()
            );
        }
        if crate::callee_rca_enabled() {
            let raw_values = deadframe.map_or_else(Vec::new, |frame| {
                self.attempt().meta.raw_exit_slots_from_deadframe(frame, fd)
            });
            eprintln!(
                "[callee-rca][guard-fail] descr=0x{:x} raw_values={:?} exit_types={:?}",
                descr_id,
                raw_values,
                fd.fail_arg_types(),
            );
            if let Some(dump) = state.debug_state_fields(compiled_meta) {
                eprintln!("[callee-rca][post-execute-token-state]\n{dump}");
            }
        }
    }

    /// `compile.py` `AbstractResumeGuardDescr.handle_fail` for the plain
    /// `ResumeGuardDescr` / `ResumeAtPositionDescr` with no heap virtualizable
    /// (none, or one without a `vable_token`).
    fn handle_fail(
        &mut self,
        deadframe: &majit_backend::DeadFrame,
        green_key: u64,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        compiled_meta: &S::Meta,
        jitdriver_sd: usize,
        rgd: &crate::compile::ResumeGuardDescr,
    ) -> Option<PortalControl> {
        crate::io_buffer::io_buffer_commit();
        let fd: &dyn majit_ir::FailDescr = rgd;
        self.attempt().meta.record_guard_failure_event(
            green_key,
            fd,
            rgd.back_edge_poll
                .load(std::sync::atomic::Ordering::Relaxed),
        );
        if crate::majit_log_enabled() || crate::callee_rca_enabled() {
            self.log_guard_fail_diag(fd, Some(deadframe), state, compiled_meta);
        }
        // `warmstate.py execute_assembler` / `warmspot.py
        // assembler_call_helper` call `handle_fail(deadframe,
        // metainterp_sd, jitdriver_sd)` with this driver's `jitdriver_sd`.
        // `must_compile(self, deadframe, metainterp_sd, jitdriver_sd)`:
        // tick this portal's warmstate, the `jd` `execute_assembler` /
        // `assembler_call_helper` passed into `handle_fail`.
        //
        // `compile.py AbstractResumeGuardDescr.must_compile` /
        // `ResumeGuardDescr.store_hash`: TY_NONE (`store_hash` writes
        // `hash & ST_SHIFT_MASK`) uses `status` as the jitcounter hash
        // and does not read the deadframe or `rd_loop_token`. The
        // `make_a_counter_per_value` arm (type bits set and
        // `ST_BUSY_FLAG` clear) is the only reader of
        // `cpu.get_value_direct`. Pass the deadframe so that
        // arm can load the operand; a plain guard does no
        // `get_value_direct` / `descr_owning_clt` work.
        let (must_compile, _) = self.attempt().meta.must_compile_resume_guard(
            rgd,
            &[],
            None,
            green_key,
            jitdriver_sd,
            Some(deadframe),
        );
        // compile.py: must_compile() and not stack_almost_full().
        // MAJIT_NO_BRIDGE (diagnostic): suppress bridge recording so every
        // guard failure resumes via blackhole — isolates bridge-record
        // resume defects from the blackhole path.
        //
        // Pending-field guards bridge through setup_bridge_sym's
        // pending-field prologue (resume.py _prepare_pendingfields).
        let should_bridge = must_compile
            && !majit_metainterp::MetaInterp::<S::Meta>::stack_almost_full()
            && !no_bridge_enabled()
            && bridge_fuel_take();

        if should_bridge
            && let Some(resume) = self.trace_and_compile_from_bridge(
                fd,
                None,
                Some(deadframe),
                state,
                env,
                target_pc,
                green_key,
            )
        {
            return Some(PortalControl::Legacy(resume));
        }
        Some(
            self.resume_in_blackhole_control(fd, Some(rgd), Some(deadframe), None, 0, state, env)
                .unwrap_or_else(|| self.fail_blackhole_resume(green_key, state)),
        )
    }

    /// Finish, loop-back, or guard failure after the assembler returned.
    ///
    /// `warmstate.py execute_assembler` reads `get_latest_descr` and either
    /// returns `DoneWithThisFrameDescr*.get_result` or calls `handle_fail`.
    /// The int finish that already returned a word never reaches this.
    ///
    /// `compile.py AbstractResumeGuardDescr.handle_fail(self, deadframe, ...)`
    /// for Forced / Exc / Copied / Finish / Propagate. Plain
    /// `ResumeGuardDescr` / `ResumeAtPositionDescr` with no heap virtualizable
    /// (none, or one without a `vable_token`) run [`Self::handle_fail`].
    fn consume_compiled_entry_result(
        &mut self,
        green_key: u64,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        result: &mut crate::pyjitpl::CompileResult,
        compiled_meta: &S::Meta,
        vable: Option<&JitDriverVar>,
        selected_dispatch_key: u32,
        portal_rca: bool,
        saved_vable_ptr: &SavedVablePtr,
    ) -> Option<PortalResume> {
        // `execute_assembler` has already returned. Restore the caller's
        // saved recording-context virtualizable pointer (`None` when no
        // trace was active). `warmstate.py` has no MetaInterp on this path.
        self.restore_trace_vable_ptr(saved_vable_ptr);
        if portal_rca {
            let descr_id = result
                .descr_arc
                .as_ref()
                .map(majit_ir::descr_identity)
                .unwrap_or(0);
            eprintln!(
                "[portal-rca][compiled-exit] green_key={green_key} \
                 dispatch_key={selected_dispatch_key} is_finish={} descr=0x{:x} \
                 typed_values={:?}",
                result.is_finish, descr_id, result.typed_values
            );
        }

        // Stage E4, before the arm split, so it prices one pair of calls
        // rather than a different pair per outcome — and before the FINISH
        // arm takes the exit values out from under it.
        // The exit is consumed here, outside the function that read the
        // repeats for the earlier stages, so it reads them again.
        #[cfg(feature = "__back-edge-stage-probe")]
        if result.is_finish {
            let stage_repeats = back_edge_stage_repeats();
            count_back_edge_stage_passes(BackEdgeStage::MarshalOut, stage_repeats.marshal_out);
            for _ in 0..stage_repeats.marshal_out {
                if !result.is_finish && !result.typed_values.is_empty() {
                    state.restore_values(compiled_meta, &result.typed_values);
                }
                self.sync_after(state, compiled_meta, vable, saved_vable_ptr);
                std::hint::black_box(&mut *state);
            }
        }

        if result.is_finish && result.is_exit_frame_with_exception {
            // compile.py `ExitFrameWithExceptionDescrRef.handle_fail`:
            // `value = cpu.get_ref_value(deadframe, 0)` and raise
            // `jitexc.ExitFrameWithExceptionRef(value)`, which the portal
            // runner re-raises as the portal's own exception. It is not a
            // return value, so nothing is published on the finish latch;
            // the exception goes to the same interpreter hook the blackhole
            // `_exit_frame_with_exception` arms use.
            let exc = match result.typed_values.first() {
                Some(Value::Ref(exc)) => *exc,
                other => panic!("exit-with-exception FINISH carried {other:?}, not a Ref"),
            };
            self.sync_after(state, compiled_meta, vable, saved_vable_ptr);
            let Some(resume_pc) = state.deliver_blackhole_exception(exc) else {
                eprintln!(
                    "[jit] exception escaped the compiled portal and this interpreter has \
                     no `deliver_blackhole_exception` — ending the dispatch loop"
                );
                self.attempt().meta.single_pass_finish = true;
                return Some(PortalResume::ExitFrameWithException {
                    pc: usize::MAX,
                    args: None,
                });
            };
            return Some(PortalResume::ExitFrameWithException {
                pc: resume_pc,
                args: None,
            });
        }

        if result.is_finish {
            // compile.py `_DoneWithThisFrameDescr.final_descr = True`:
            // the compiled run ended in FINISH, so the traced function has
            // RETURNED. Upstream `handle_fail` raises `jitexc.DoneWithThisFrame*`
            // and unwinds the portal; there is no resume point past a final
            // descr. `target_pc` is the back edge, so resuming there restarts
            // the loop the run just finished — with only the FINISH's own
            // argument restored, not the loop-carried state — and the caller
            // re-enters compiled code at the next back edge, making one call
            // cost one full compiled run per remaining iteration.
            //
            // Publish the FINISH arguments out of band. Front end A reads the
            // same outcome as `DetailedDriverRunOutcome::Finished` and returns
            // from the portal; front end B's `Option<resume_pc>` signature has
            // no variant for "the function returned", so the `#[jit_interp]`
            // expansion drains this latch right after the call and returns it
            // as the portal's own return value.
            // Taken, not copied: this arm returns below, so the exit values
            // in `result` have no reader past this point.
            self.attempt().meta.back_edge_finish_word = None;
            self.attempt().meta.back_edge_finish = Some(std::mem::take(&mut result.typed_values));
            let run_meta = compiled_meta;
            // The FINISH arguments are NOT the loop-carried state, so they
            // are not written back into it. `warmstate.py:405-419
            // execute_assembler` takes the `DoneWithThisFrameDescr*` fast
            // path straight to `fail_descr.get_result(cpu, deadframe)` and
            // returns; the only thing it reads off the deadframe is the
            // portal's own result, and it touches no interpreter state on
            // the way out. A `restore_values` here decodes the FINISH
            // descr's `fail_arg_types` — one word for an int-returning
            // portal — into slots indexed by the state's live-value
            // layout, so a state with more than one live field indexes
            // past the end of the list it was handed.
            // The descriptor the entry decided on is the one the exit
            // syncs through — resolved once above and carried here rather
            // than asked for again. `warmstate.py/509-511` reads the
            // cell once per `maybe_compile_and_run` and carries the read
            // out to the executor for the same reason; the driver's static
            // data is a configuration-time constant (see
            // `descriptor_cache`), so a second consultation could only
            // return the same object at the cost of one more refcount pair
            // per compiled entry.
            self.sync_after(state, run_meta, vable, saved_vable_ptr);
            // `compile.py _DoneWithThisFrameDescr.final_descr`: the portal
            // returned. `warmspot.py handle_jitexception` answers
            // `DoneWithThisFrame*` by returning from `ll_portal_runner`
            // and reads no green banks. `ResumeAt` is the JUMP / tick
            // path, whose header `guard_value` already passed.
            self.attempt().meta.single_pass_finish = true;
            return Some(PortalResume::DoneWithThisFrame(None));
        }

        // compile.py handle_fail
        // `compile.py ResumeGuardDescr.handle_fail` / `resume.py
        // blackhole_from_resumedata` read fail values from the deadframe
        // in place (`resume.py ResumeDataDirectReader.decode_int` via
        // `self.cpu.get_int_value(self.deadframe, num)`). No dense list
        // is built unless `must_compile` starts a bridge.
        // `compile.py handle_fail(self, deadframe, ...)`: the failing
        // guard's own `ResumeGuardDescr` is what every read below is off
        // — its fail-arg types, its `rd_*` resume payload — not a layout
        // assembled per failure from the frontend's records.
        //
        // `handle_fail` is a method on the descr, reached through
        // `jf_descr` (`llmodel.py get_latest_descr`).
        // `get_latest_descr_arc` / `ExitDescr::to_arc` holds the descr
        // for Forced / Exc / Copied.
        let descr_arc = result
            .descr_arc
            .take()
            .expect("a guard exit carries its descr");
        let fd: &dyn majit_ir::FailDescr = descr_arc
            .as_fail_descr()
            .expect("a guard exit carries a FailDescr");
        let guard_value_operand = result.guard_value_operand;
        // `compile.py handle_fail` `resumedescr.rd_loop_token`.
        let descr_owning_key = result.rd_loop_token;
        // blackhole.py `_prepare_resume_from_failure(deadframe)`:
        // the pending exception grabbed at guard failure
        // (cpu.grab_exc_value) must seed the blackhole resume so an
        // exception guard unwinds into its handler instead of resuming
        // the no-exception continuation.
        let guard_exc = result.exception.exc_value;
        // `ResumeGuardForcedDescr.handle_fail` reads `jf_savedata`:
        // `get_savedata_ref` then `AllVirtuals.show`, passed as
        // `all_virtuals` to `resume_in_blackhole`. Keep the deadframe
        // (and the GCREF) until that show, matching
        // `handle_fail(self, deadframe, ...)`.
        let mut savedata_slot = [0i64; 1];
        let (_savedata_root, all_virtuals) = if !fd.is_guard_forced() {
            (None, None)
        } else {
            let root = result.savedata.map(|sd| {
                savedata_slot[0] = sd.as_usize() as i64;
                unsafe { crate::resume::DeadFrameRefRoots::enter(&mut savedata_slot, |_| true) }
            });
            let shown = root
                .as_ref()
                .map(|_| majit_ir::GcRef(savedata_slot[0] as usize))
                .and_then(crate::compile::AllVirtuals::show);
            (root, shown)
        };
        // `_prepare_resume_from_failure(deadframe)` seeds a pending
        // exception only when the deadframe holds one. A zero cell is
        // not parked: `GuardExcRoot::park` would still touch the TLS.
        // `AllVirtuals.show` allocates; re-read `jf_guard_exc`
        // (`llmodel.py grab_exc_value`).
        let guard_exc = result
            .deadframe
            .as_ref()
            .map(|frame| frame.grab_exc_value().0 as i64)
            .filter(|&exc| exc != 0)
            .unwrap_or(guard_exc);
        let _guard_exc_root =
            (guard_exc != 0).then(|| crate::blackhole::GuardExcRoot::park(guard_exc));

        if crate::majit_log_enabled() || crate::callee_rca_enabled() {
            self.log_guard_fail_diag(fd, result.deadframe.as_ref(), state, compiled_meta);
        }
        // Resolved once for the whole event, where the run handed the descr
        // back, and carried here: `compile.py handle_fail` reads
        // `resumedescr.rd_loop_token` once and hands the loop it names to
        // the `must_compile` call. A descr with no owner stamped is the
        // loop that was entered.
        let owning_key = descr_owning_key.unwrap_or(green_key);
        // `guard_value_operand` was read off the deadframe while it was
        // live (`compile.py must_compile` `cpu.get_value_direct`). The
        // fail-values slice is only the fallback for backends that
        // resolve the GUARD_VALUE index from the dense vector.
        // `warmstate.py execute_assembler` / `warmspot.py
        // assembler_call_helper` call `handle_fail(deadframe,
        // metainterp_sd, jitdriver_sd)` with this driver's `jitdriver_sd`.
        let jitdriver_sd = self.index().unwrap_or(0);
        let (must_compile, _) = self.attempt().meta.must_compile_with_owning_key(
            &descr_arc,
            &[],
            guard_value_operand,
            owning_key,
            jitdriver_sd,
        );
        // compile.py: must_compile() and not stack_almost_full().
        // MAJIT_NO_BRIDGE (diagnostic): suppress bridge recording so every
        // guard failure resumes via blackhole — isolates bridge-record
        // resume defects from the blackhole path.
        //
        // Pending-field guards bridge through setup_bridge_sym's
        // pending-field prologue (resume.py _prepare_pendingfields).
        let should_bridge = must_compile
            && !majit_metainterp::MetaInterp::<S::Meta>::stack_almost_full()
            && !no_bridge_enabled()
            && bridge_fuel_take();

        // compile.py handle_fail. `must_compile() and not
        // stack_almost_full()` → `_trace_and_compile_from_bridge`, else
        // `resume_in_blackhole`; the two are mutually exclusive and
        // neither returns. majit adapts by returning the interpreter
        // resume pc.
        //
        // The bridging arm enters the walk at the guard's own jitcode
        // position, so the rest of the opcode the guard sits inside is
        // recorded rather than run where the bridge cannot see it. It
        // declines — and only before running anything — for a state with
        // no dispatch jitcode, a resume frame it cannot seed a register
        // file from, or a bridge setup that gave up; the blackhole arm
        // below is then the answer, exactly as when the guard does not
        // `must_compile` at all.
        // Decode a dense list only when this failure will start a
        // bridge (`compile.py ResumeGuardDescr.handle_fail` when
        // `must_compile` fires — about once per 200 failures).
        if should_bridge
            && let Some(resume) = self.trace_and_compile_from_bridge(
                fd,
                Some(&descr_arc),
                result.deadframe.as_ref(),
                state,
                env,
                target_pc,
                green_key,
            )
        {
            return Some(resume);
        }

        self.resume_in_blackhole(
            fd,
            crate::compile::resume_guard_from_fail(fd),
            result.deadframe.as_ref(),
            all_virtuals,
            guard_exc,
            green_key,
            target_pc,
            state,
            env,
            compiled_meta,
        )
    }

    /// `compile.py` `AbstractResumeGuardDescr.handle_fail`: `start_compiling()`;
    /// `_trace_and_compile_from_bridge`; `done_compiling()` in `finally`.
    fn trace_and_compile_from_bridge(
        &mut self,
        fd: &dyn majit_ir::FailDescr,
        descr_arc: Option<&std::sync::Arc<dyn majit_ir::Descr>>,
        deadframe: Option<&majit_backend::DeadFrame>,
        state: &mut S,
        env: &S::Env,
        target_pc: usize,
        green_key: u64,
    ) -> Option<PortalResume> {
        fd.start_compiling();
        struct DoneCompiling<'a>(&'a dyn majit_ir::FailDescr);
        impl Drop for DoneCompiling<'_> {
            fn drop(&mut self) {
                self.0.done_compiling();
            }
        }
        let _done = DoneCompiling(fd);

        let mut raw_values = self.take_exit_raw_scratch();
        if let Some(frame) = deadframe {
            raw_values.extend(self.attempt().meta.raw_exit_slots_from_deadframe(frame, fd));
        }
        // `resume.py` `ResumeDataBoxReader.load_box_from_cpu` reads the
        // deadframe at decode time. This scratch is already a copy of
        // those slots; root its Ref words for the bridge setup below,
        // which allocates (`allocate_with_vtable`) and then reads them.
        // The guard ends before `raw_values` is moved.
        let ref_slot: Vec<bool> = fd
            .fail_arg_types()
            .iter()
            .map(|tp| *tp == majit_ir::Type::Ref)
            .collect();
        let descr_for_bridge =
            match descr_arc {
                Some(a) => std::sync::Arc::clone(a),
                None => self.attempt().meta.backend().get_latest_descr_arc(
                    deadframe.expect("plain handle_fail keeps the deadframe"),
                ),
            };
        let bridge_pc = {
            let _fail_arg_roots = unsafe {
                crate::resume::DeadFrameRefRoots::enter(&mut raw_values, |index| {
                    ref_slot.get(index).copied().unwrap_or(false)
                })
            };
            self.bridge_from_guard_resume_position(
                &descr_for_bridge,
                state,
                env,
                &raw_values,
                target_pc,
            )
        };
        if let Some(resume) = bridge_pc {
            if crate::majit_log_enabled() {
                eprintln!(
                    "[bridge] guard-resume bridge key={} descr=0x{:x} resume_pc={}",
                    green_key,
                    fd as *const dyn majit_ir::FailDescr as *const () as usize,
                    resume.resume_pc().unwrap_or(usize::MAX),
                );
            }
            self.exit_raw_scratch_out(raw_values);
            return Some(resume);
        }
        self.exit_raw_scratch_out(raw_values);
        None
    }

    /// `blackhole.py resume_in_blackhole`: reconstruct the chain, then run
    /// `_run_forever`. Propagate the original exception and its bottom-frame
    /// image to the generated portal (`warmspot.py handle_jitexception`).
    fn resume_in_blackhole_control(
        &mut self,
        fd: &dyn majit_ir::FailDescr,
        rgd: Option<&crate::compile::ResumeGuardDescr>,
        deadframe: Option<&majit_backend::DeadFrame>,
        all_virtuals: Option<(Vec<i64>, Vec<i64>)>,
        guard_exc: i64,
        state: &mut S,
        env: &S::Env,
    ) -> Option<PortalControl> {
        // `handle_fail` already holds `&ResumeGuardDescr`. Forced / Exc
        // wrappers unwrap through `resume_guard_from_fail`; Copied descrs
        // keep the `FailDescr` chase (`compile.py get_resumestorage`).
        let (rd_numb, rd_consts_slice, rd_virtuals_opt, fail_arg_types, rd_pendingfields, rd_locs) =
            if let Some(d) = rgd {
                resume_guard_descr_fields(d)
            } else if let Some(d) = crate::compile::resume_guard_from_fail(fd) {
                resume_guard_descr_fields(d)
            } else {
                fail_descr_resume_fields(fd)
            };
        let Some(rd_numb) = rd_numb else {
            return None;
        };
        let guard_virtuals = match rd_virtuals_opt {
            Some(rds) if !rds.is_empty() => crate::resume::guard_virtual_infos(fd),
            _ => None,
        };
        let rd_virtuals_slice = guard_virtuals.as_ref().map(|infos| infos.as_slice());
        let _ = env;
        let jitcodes = self.attempt().meta.jitcodes_snapshot();
        let fallback_alloc = crate::resume::NullAllocator;
        let allocator: &dyn crate::resume::BlackholeAllocator = self
            .blackhole_allocator
            .as_deref()
            .unwrap_or(&fallback_alloc);
        let n_fail_args = fail_arg_types.len();
        let mut fallback_raw = Vec::new();
        let fail_args = match deadframe.and_then(|frame| {
            majit_backend::fail_arg_source_from_frame_with_locs(frame, fd, rd_locs, n_fail_args)
        }) {
            Some(src) => src,
            None => {
                if let Some(frame) = deadframe {
                    fallback_raw = self.attempt().meta.raw_exit_slots_from_deadframe(frame, fd);
                }
                majit_backend::FailArgSource::Slice(&fallback_raw)
            }
        };
        if self.state_field_layout.total_live_values() == 0 {
            self.state_field_layout = Self::seed_state_field_layout_slow(
                &self.attempt().meta.staticdata.blackholeinterpbuilder,
                state,
            );
        }
        let vinfo = self.attempt().meta.virtualizable_info();
        let seed_vinfo_ptr = seed_deopt_vinfo_ptr(vinfo.as_ref());
        let cpu = self.attempt().meta.blackhole_cpu();
        let jitdrivers_sd = bh_jitdrivers_sd(&self.attempt().meta.staticdata);
        let vrefinfo: *const crate::virtualref::VirtualRefInfo =
            self.attempt().meta.staticdata.virtualref_info_ref();
        let (mut bh, vable_ptr) = {
            let attempt = self.attempt();
            let liveness_info = attempt.meta.staticdata.liveness_info();
            let all_liveness = attempt.liveness_cache.slice(&liveness_info);
            let mut bh_builder = attempt.meta.staticdata.blackholeinterpbuilder.borrow_mut();
            bh_builder.debug_assert_cpu(cpu);
            if !std::sync::Arc::ptr_eq(&bh_builder.jitdrivers_sd, &jitdrivers_sd) {
                Self::sync_bh_builder_jitdrivers_sd(&mut bh_builder, &jitdrivers_sd);
            }
            crate::resume::blackhole_from_resumedata(
                &mut bh_builder,
                &jitcodes,
                rd_consts_slice,
                all_liveness,
                fail_args,
                rd_virtuals_slice,
                Some(rd_pendingfields),
                // SAFETY: `set_virtualref_info` runs only during setup.
                Some(unsafe { &*vrefinfo } as &dyn crate::resume::VRefInfo),
                vinfo
                    .as_ref()
                    .map(|a| a.as_ref() as &dyn crate::resume::VirtualizableInfo),
                None,
                all_virtuals,
                allocator,
                rd_numb,
            )
        };
        if !seed_vinfo_ptr.is_null() {
            Self::seed_vable_on_bh_chain(&mut bh, seed_vinfo_ptr, vable_ptr);
        }
        let exception = {
            let mut pool = crate::pyjitpl::SharedBlackholeInterpPool::new(
                &self.attempt().meta.staticdata.blackholeinterpbuilder,
            );
            crate::blackhole::resume_in_blackhole(
                &mut pool,
                bh,
                guard_exc,
                None,
                None,
                Some(&mut self.attempt().meta.blackhole_terminal_scratch),
            )
        };
        if crate::majit_log_enabled() {
            Self::log_bh_chain_resume(&exception);
        }
        Some(PortalControl::JitException {
            exception,
            terminal: self.attempt().meta.blackhole_terminal_scratch.is_some(),
        })
    }

    #[cold]
    #[inline(never)]
    fn seed_state_field_layout_slow(
        bh_builder_cell: &crate::pyjitpl::SharedBlackholeInterpBuilder,
        state: &S,
    ) -> crate::blackhole::StateFieldLayout {
        let layout = state.state_field_layout();
        bh_builder_cell.borrow_mut().state_field_layout = layout.clone();
        layout
    }

    #[cold]
    #[inline(never)]
    fn sync_bh_builder_jitdrivers_sd(
        bh_builder: &mut crate::blackhole::BlackholeInterpBuilder,
        jitdrivers_sd: &std::sync::Arc<[crate::blackhole::BhJitDriverSd]>,
    ) {
        bh_builder.setup_jitdrivers_sd(std::sync::Arc::clone(jitdrivers_sd));
    }

    #[cold]
    #[inline(never)]
    fn seed_vable_on_bh_chain(
        bh: &mut crate::blackhole::BlackholeInterpreter,
        seed_vinfo_ptr: *const crate::virtualizable::VirtualizableInfo,
        vable_ptr: i64,
    ) {
        let mut current = Some(bh);
        while let Some(frame) = current {
            frame.virtualizable_info = seed_vinfo_ptr;
            frame.virtualizable_ptr = vable_ptr;
            current = frame.nextblackholeinterp.as_deref_mut();
        }
    }

    #[cold]
    #[inline(never)]
    fn log_bh_chain_resume(exception: &crate::jitexc::JitException) {
        eprintln!("[bh] back_edge_internal: chain resume → {:?}", exception);
    }

    pub fn recycle_merge_point_args(&mut self, args: Box<ContinueRunningNormallyArgs>) {
        self.attempt()
            .meta
            .staticdata
            .blackholeinterpbuilder
            .borrow_mut()
            .recycle_merge_point_args(args);
    }

    #[cold]
    #[inline(never)]
    pub fn note_compiled_guard_crn(&self, target_pc: usize, args: &ContinueRunningNormallyArgs) {
        let green_pc = args
            .green_int
            .first()
            .copied()
            .map(|pc| usize::try_from(pc).unwrap_or(usize::MAX));
        if portal_rca_enabled() {
            eprintln!(
                "[portal-rca][crn] target_pc={} green_int={:?} selected_green_pc={:?}",
                target_pc, args.green_int, green_pc,
            );
        }
        if let Some(pc) = green_pc {
            let _ = crate::handle_portal_crn_hook(target_pc, pc);
        }
    }

    #[cold]
    #[inline(never)]
    fn restore_crn_from_terminal(&mut self, state: &mut S, compiled_meta: &S::Meta) {
        let layout = state.state_field_layout();
        let (jitcode_index, position, op_live) = {
            let Some(terminal) = self.attempt().meta.blackhole_terminal_scratch.as_ref() else {
                return;
            };
            if crate::callee_rca_enabled() {
                let int_base = layout.int_scalar_base.min(terminal.registers_i.len());
                let ref_base = layout.ref_scalar_base.min(terminal.registers_r.len());
                eprintln!(
                    "[callee-rca][crn-pre] layout={:?} int_base={} ref_base={}",
                    layout, int_base, ref_base,
                );
                if let Some(dump) = state.debug_state_fields(compiled_meta) {
                    eprintln!("[callee-rca][crn-state-before]\n{dump}");
                }
            }
            if layout.num_vable_identity_slots == 0 {
                restore_banked3_from_terminal(state, compiled_meta, terminal);
                return;
            }
            (terminal.jitcode_index, terminal.position, terminal.op_live)
        };
        let attempt = self.attempt();
        let jc = attempt
            .meta
            .jitcode(jitcode_index)
            .expect("terminal jitcode_index");
        let terminal = attempt
            .meta
            .blackhole_terminal_scratch
            .as_ref()
            .expect("published terminal image");
        let liveness_info = attempt.meta.staticdata.liveness_info();
        let all_liveness = attempt.liveness_cache.slice(&liveness_info);
        writeback_live_state_scalars_from_blackhole(
            state,
            &layout,
            &jc,
            position,
            op_live,
            &terminal.registers_i,
            &terminal.registers_r,
            &terminal.registers_f,
            all_liveness,
        );
    }

    #[cold]
    #[inline(never)]
    fn log_crn_callee_rca_pre(
        state: &S,
        compiled_meta: &S::Meta,
        target_pc: usize,
        args: &ContinueRunningNormallyArgs,
    ) {
        let layout = state.state_field_layout();
        eprintln!(
            "[callee-rca][crn-pre] target_pc={} layout={:?} red_int={:?} red_ref={:?} red_float={:?}",
            target_pc, layout, args.red_int, args.red_ref, args.red_float,
        );
        if let Some(dump) = state.debug_state_fields(compiled_meta) {
            eprintln!("[callee-rca][crn-state-before]\n{dump}");
        }
    }

    #[cold]
    #[inline(never)]
    fn log_crn_callee_rca_post(state: &S, compiled_meta: &S::Meta) {
        if let Some(dump) = state.debug_state_fields(compiled_meta) {
            eprintln!("[callee-rca][crn-state-after]\n{dump}");
        }
    }

    fn fail_blackhole_resume(&mut self, green_key: u64, state: &mut S) -> ! {
        state.recover_after_compiled_run();
        self.invalidate_loop(green_key);
        panic!(
            "compiled guard failure did not produce ContinueRunningNormally \
             from the blackhole (blackhole.py resume_in_blackhole / \
             bhimpl_jit_merge_point)"
        );
    }

    /// Restore CRN banks into native `state`.
    ///
    /// `framework.py` `gct_direct_call` / `CollectAnalyzer` emit `push_roots`
    /// only around a call that can collect. `warmspot.py` `handle_jitexception`
    /// ContinueRunningNormally then calls `portal_ptr`; here the portal
    /// continues after this returns, so roots cover restore/recover only when
    /// those can collect or the non-identity overlay runs
    /// (`restore_crn_from_terminal`).
    #[inline(always)]
    pub fn apply_portal_crn(
        &mut self,
        state: &mut S,
        compiled_meta: &S::Meta,
        args: &mut ContinueRunningNormallyArgs,
        published: bool,
        target_pc: usize,
    ) {
        let layout = state.state_field_layout();
        let identity = layout.has_no_scalar_identity() || layout.crn_reds_are_identity(args);
        if !S::CRN_RESTORE_CAN_COLLECT && identity {
            if portal_rca_enabled() || crate::has_portal_crn_hooks() {
                self.note_compiled_guard_crn(target_pc, args);
            }
            #[cfg(debug_assertions)]
            let counts_before = if majit_gc::gc_sync::is_initialized() {
                Some(majit_gc::gc_sync::gc_query_reentrant(|gc| {
                    gc.collection_counts()
                }))
            } else {
                None
            };
            let callee_rca = crate::callee_rca_enabled();
            if callee_rca {
                Self::log_crn_callee_rca_pre(state, compiled_meta, target_pc, args);
            }
            state.restore_banked3(compiled_meta, &args.red_int, &args.red_ref, &args.red_float);
            state.recover_after_compiled_run();
            if callee_rca {
                Self::log_crn_callee_rca_post(state, compiled_meta);
            }
            #[cfg(debug_assertions)]
            if let Some(before) = counts_before {
                debug_assert_eq!(
                    majit_gc::gc_sync::gc_query_reentrant(|gc| gc.collection_counts()),
                    before,
                    "restore_banked3 / recover_after_compiled_run collected without roots",
                );
            }
            return;
        }
        self.apply_portal_crn_rooted(state, compiled_meta, args, published, target_pc, identity);
    }

    #[cold]
    #[inline(never)]
    fn apply_portal_crn_rooted(
        &mut self,
        state: &mut S,
        compiled_meta: &S::Meta,
        args: &mut ContinueRunningNormallyArgs,
        published: bool,
        target_pc: usize,
        identity: bool,
    ) {
        let needs_roots = S::CRN_RESTORE_CAN_COLLECT || !identity;
        let terminal_root_depth = if needs_roots {
            majit_gc::shadow_stack::resume_ref_roots_depth()
        } else {
            0
        };
        if needs_roots
            && published
            && let Some(image) = self.attempt().meta.blackhole_terminal_scratch.as_mut()
        {
            unsafe {
                majit_gc::shadow_stack::push_resume_ref_roots(image.registers_r.as_mut_slice());
            }
        }
        if portal_rca_enabled() || crate::has_portal_crn_hooks() {
            self.note_compiled_guard_crn(target_pc, args);
        }
        let args_root_depth = if needs_roots {
            majit_gc::shadow_stack::resume_ref_roots_depth()
        } else {
            0
        };
        if needs_roots {
            unsafe {
                majit_gc::shadow_stack::push_resume_ref_roots_pair(
                    args.green_ref.as_mut_slice(),
                    args.red_ref.as_mut_slice(),
                );
            }
        }
        let callee_rca = crate::callee_rca_enabled();
        if identity {
            if callee_rca {
                Self::log_crn_callee_rca_pre(state, compiled_meta, target_pc, args);
            }
            state.restore_banked3(compiled_meta, &args.red_int, &args.red_ref, &args.red_float);
        } else if published {
            self.restore_crn_from_terminal(state, compiled_meta);
        }
        state.recover_after_compiled_run();
        if callee_rca {
            Self::log_crn_callee_rca_post(state, compiled_meta);
        }
        if needs_roots {
            majit_gc::shadow_stack::pop_resume_ref_roots_to(args_root_depth);
            majit_gc::shadow_stack::pop_resume_ref_roots_to(terminal_root_depth);
        }
    }

    pub fn consume_terminal_portal_control(
        &mut self,
        control: PortalControl,
        state: &mut S,
        compiled_meta: &S::Meta,
        green_key: u64,
    ) -> Option<PortalResume> {
        match control {
            PortalControl::ResumeAt(pc) => Some(continue_at_pc(pc)),
            PortalControl::Legacy(resume) => Some(resume),
            PortalControl::JitException {
                exception: crate::jitexc::JitException::ContinueRunningNormally(_),
                terminal: _,
            } => {
                unreachable!(
                    "ContinueRunningNormally must be consumed by the generated portal \
                     or finish_portal_control, not consume_terminal_portal_control"
                );
            }
            PortalControl::JitException {
                exception:
                    outcome @ (crate::jitexc::JitException::DoneWithThisFrameVoid
                    | crate::jitexc::JitException::DoneWithThisFrameInt(_)
                    | crate::jitexc::JitException::DoneWithThisFrameRef(_)
                    | crate::jitexc::JitException::DoneWithThisFrameFloat(_)),
                terminal: published,
            } => {
                let terminal_root_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
                if published
                    && let Some(image) = self.attempt().meta.blackhole_terminal_scratch.as_mut()
                {
                    unsafe {
                        majit_gc::shadow_stack::push_resume_ref_roots(
                            image.registers_r.as_mut_slice(),
                        );
                    }
                }
                let mut finish_word: [i64; 1] = [0];
                let finish = match &outcome {
                    crate::jitexc::JitException::DoneWithThisFrameInt(v) => Some(*v),
                    crate::jitexc::JitException::DoneWithThisFrameFloat(v) => {
                        Some(v.to_bits() as i64)
                    }
                    crate::jitexc::JitException::DoneWithThisFrameRef(v) => {
                        Some(v.as_usize() as i64)
                    }
                    _ => None,
                };
                let finish_root_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
                if let crate::jitexc::JitException::DoneWithThisFrameRef(_) = &outcome {
                    finish_word[0] = finish.unwrap();
                    unsafe {
                        majit_gc::shadow_stack::push_resume_ref_roots(&mut finish_word);
                    }
                }
                if published
                    && let Some(terminal) = self.attempt().meta.blackhole_terminal_scratch.as_ref()
                {
                    restore_banked3_from_terminal(state, compiled_meta, terminal);
                }
                majit_gc::shadow_stack::pop_resume_ref_roots_to(finish_root_depth);
                if let crate::jitexc::JitException::DoneWithThisFrameRef(_) = &outcome {
                    self.attempt().meta.back_edge_finish_word = Some(finish_word[0]);
                } else if let Some(word) = finish {
                    self.attempt().meta.back_edge_finish_word = Some(word);
                }
                let resume = PortalResume::DoneWithThisFrame(Some(
                    self.banks_from_published_terminal(published),
                ));
                majit_gc::shadow_stack::pop_resume_ref_roots_to(terminal_root_depth);
                Some(resume)
            }
            PortalControl::JitException {
                exception: crate::jitexc::JitException::BailToInterpreter,
                terminal: published,
            } => {
                let terminal_root_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
                if published
                    && let Some(image) = self.attempt().meta.blackhole_terminal_scratch.as_mut()
                {
                    unsafe {
                        majit_gc::shadow_stack::push_resume_ref_roots(
                            image.registers_r.as_mut_slice(),
                        );
                    }
                }
                if published
                    && let Some(terminal) = self
                        .attempt()
                        .meta
                        .blackhole_terminal_scratch
                        .as_ref()
                        .filter(|image| !image.inner_portal)
                {
                    restore_banked3_from_terminal(state, compiled_meta, terminal);
                }
                let resume = PortalResume::BailToInterpreter(Some(
                    self.banks_from_published_terminal(published),
                ));
                majit_gc::shadow_stack::pop_resume_ref_roots_to(terminal_root_depth);
                Some(resume)
            }
            PortalControl::JitException {
                exception: crate::jitexc::JitException::ExitFrameWithExceptionRef(exc_ref),
                terminal: published,
            } => {
                let terminal_root_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
                if published
                    && let Some(image) = self.attempt().meta.blackhole_terminal_scratch.as_mut()
                {
                    unsafe {
                        majit_gc::shadow_stack::push_resume_ref_roots(
                            image.registers_r.as_mut_slice(),
                        );
                    }
                }
                let args = Some(self.banks_from_published_terminal(published));
                let resume = state
                    .deliver_blackhole_exception(exc_ref)
                    .map(|pc| PortalResume::ExitFrameWithException { pc, args });
                majit_gc::shadow_stack::pop_resume_ref_roots_to(terminal_root_depth);
                match resume {
                    Some(resume) => Some(resume),
                    None => self.fail_blackhole_resume(green_key, state),
                }
            }
        }
    }

    fn finish_portal_control(
        &mut self,
        control: PortalControl,
        state: &mut S,
        compiled_meta: &S::Meta,
        target_pc: usize,
        green_key: u64,
    ) -> Option<PortalResume> {
        match control {
            PortalControl::JitException {
                exception: crate::jitexc::JitException::ContinueRunningNormally(mut args),
                terminal: published,
            } => {
                self.apply_portal_crn(state, compiled_meta, args.as_mut(), published, target_pc);
                let mut dest = self.attempt().meta.take_portal_resume_scratch();
                std::mem::swap(&mut dest, args.as_mut());
                self.recycle_merge_point_args(args);
                Some(continue_with_args(dest))
            }
            other => self.consume_terminal_portal_control(other, state, compiled_meta, green_key),
        }
    }

    /// `blackhole.py` `resume_in_blackhole(metainterp_sd, jitdriver_sd,
    /// resumedescr, deadframe, all_virtuals)` followed by the
    /// `warmspot.py` `handle_jitexception` mapping of the raised exception
    /// (`PortalResume` stands in for the raise).
    fn resume_in_blackhole(
        &mut self,
        fd: &dyn majit_ir::FailDescr,
        rgd: Option<&crate::compile::ResumeGuardDescr>,
        deadframe: Option<&majit_backend::DeadFrame>,
        all_virtuals: Option<(Vec<i64>, Vec<i64>)>,
        guard_exc: i64,
        green_key: u64,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        compiled_meta: &S::Meta,
    ) -> Option<PortalResume> {
        let control = self
            .resume_in_blackhole_control(fd, rgd, deadframe, all_virtuals, guard_exc, state, env)
            .unwrap_or_else(|| self.fail_blackhole_resume(green_key, state));
        self.finish_portal_control(control, state, compiled_meta, target_pc, green_key)
    }

    /// Fill portal greens from a published terminal image. A
    /// `jitdriver_sd is None` walk (`_handle_jitexception`) publishes
    /// nothing; the old loop kept that raising frame live, so the mapping
    /// still returns with empty green banks.
    fn banks_from_published_terminal(&mut self, published: bool) -> ContinueRunningNormallyArgs {
        if !published {
            let mut args = self.attempt().meta.take_portal_resume_scratch();
            args.copy_green_banks_from(&[], &[], &[]);
            return args;
        }
        let portal = self.dispatch_jitcode();
        let jitcode_index = self
            .attempt()
            .meta
            .blackhole_terminal_scratch
            .as_ref()
            .map(|terminal| terminal.jitcode_index);
        let jc_fallback;
        let jc = match portal.as_deref() {
            Some(jc) => jc,
            None => match jitcode_index {
                Some(index) => {
                    jc_fallback = self
                        .attempt()
                        .meta
                        .jitcode(index)
                        .expect("terminal jitcode_index");
                    jc_fallback.as_ref()
                }
                None => {
                    let mut args = self.attempt().meta.take_portal_resume_scratch();
                    args.copy_green_banks_from(&[], &[], &[]);
                    return args;
                }
            },
        };
        let mut args = self.attempt().meta.take_portal_resume_scratch();
        match (
            jc.merge_point_green_regs(),
            self.attempt().meta.blackhole_terminal_scratch.as_ref(),
        ) {
            (Some((gi, gr, gf)), Some(terminal)) => args.fill_greens_from_named_registers(
                gi,
                gr,
                gf,
                &terminal.registers_i,
                &terminal.registers_r,
                &terminal.registers_f,
            ),
            _ => args.copy_green_banks_from(&[], &[], &[]),
        }
        args
    }

    fn back_edge_or_run_compiled_internal(
        &mut self,
        green_key: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
    ) -> Option<DetailedDriverRunOutcome> {
        // `warmstate.py maybe_compile_and_run`: only this cell's `JC_TRACING`
        // returns. A live session on another key still ticks.
        if self.cell_is_tracing(green_key) {
            return None;
        }
        match self.try_empty_chain_tick(green_key, greenargs, None, target_pc, state, env) {
            DoorLookup::Handled(_) => return None,
            // No carried-token entry on this path: fall through as the
            // previous `None` (occupied / compiled) arm did.
            DoorLookup::Enter { .. } | DoorLookup::Occupied => {}
        }
        if !state.can_trace() {
            if crate::debug::have_debug_prints() {
                crate::debug::log_one(
                    "jit-tracing",
                    &format!("back_edge blocked: can_trace=false key={green_key}"),
                );
            }
            return None;
        }

        // Same `warmstate.py maybe_compile_and_run` JC_TEMPORARY gate as
        // `back_edge_internal`: a cell holding only a `compile_tmp_callback`
        // token is counted normally instead of entered. Entering it would
        // Abort in the runner below and stop this route from reaching
        // `maybe_start_tracing` — the counter would stop ticking and the
        // real loop would never be traced.
        if self.has_runnable_compiled_loop(green_key) {
            let confirm_reds = self.confirm_enter_jit_reds(state, env, target_pc);
            let confirm_types = self.confirm_enter_jit_green_types(greenargs);
            if self.has_confirmed_runnable_compiled_loop(
                green_key,
                greenargs.map(|(v, _)| v),
                &confirm_types,
                &confirm_reds,
            ) {
                return Some(
                    self.run_compiled_detailed_keyed(green_key, target_pc, state, env, pre_run),
                );
            }
        }

        self.maybe_start_tracing(green_key, greenargs, None, target_pc, state, env);
        None
    }

    /// `warmstate.py bound_reached` constructs a fresh MetaInterp for a nested
    /// overflow. pyre keeps that overflow at 0.98 where the construction would
    /// start, because a single MetaInterp cannot nest without NestedTraceGuard.
    fn preserve_nested_overflow(&mut self, hash: u64) {
        let jd_no = self.index().unwrap_or(0);
        self.attempt()
            .meta
            .warm_state_for_driver(jd_no)
            .preserve_nested_overflow(hash);
    }

    /// Force-start tracing for a function entry.
    ///
    /// Bypasses the WarmEnterState hot counter (the caller already did its own
    /// counting). Used for function-entry JIT where the threshold is
    /// controlled externally. `greenargs` is `*greenargs` already in hand
    /// (`warmstate.py bound_reached` `JitCell(*greenargs)`); the owned
    /// `GreenKey` is built only at the cell-install site.
    ///
    /// `code_slot` is the live pin of the portal `W_Code`. Never
    /// `state.code_ptr()` (`gctransform/shadowstack.py`).
    pub fn force_start_tracing(
        &mut self,
        green_key: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
        code_slot: usize,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
    ) {
        self.force_start_tracing_with_cell(
            green_key, greenargs, code_slot, target_pc, state, env, None,
        )
    }

    /// `warmstate.py bound_reached` steps 4-5. `matched` is `None` when no
    /// door lookup ran; `Some` carries the door's one lookup (hit or known
    /// miss).
    pub fn force_start_tracing_with_cell(
        &mut self,
        green_key: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
        code_slot: usize,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        matched: Option<crate::warmstate::ResolvedJitCell>,
    ) {
        let pin = crate::warmstate::GreenRefPin::adopt(code_slot);
        majit_gc::ensure_type_registry_closed();
        self.republish_state_field_fvc();
        let meta = state.build_meta(target_pc, env);
        let descriptor = self.driver_descriptor_for(state, &meta);
        let vable = descriptor
            .as_deref()
            .and_then(JitDriverStaticData::virtualizable);
        if self.attempt().meta.trace_attempt_in_progress() {
            self.preserve_nested_overflow(green_key);
            return;
        }

        let recording = self.recording_attempt_ptr();
        let saved_vable_root = Self::save_trace_vable_ptr_at(recording);
        let saved_vable_ptr = &saved_vable_root;

        if !self.sync_before(state, &meta, vable, recording) {
            return;
        }
        let live_values = state.extract_live_values(&meta);
        if !Self::live_values_match_descriptor(
            descriptor.as_deref(),
            &live_values,
            state.state_field_layout().total_live_values(),
        ) {
            Self::restore_trace_vable_ptr_at(recording, saved_vable_ptr);
            return;
        }

        let mut owned_live = None;
        if let Some((values, types)) = greenargs {
            let mut live = majit_ir::GreenKey::from_greenargs(values, types);
            pin.reload(&mut live);
            owned_live = Some(live);
        }
        let greenargs_live = owned_live
            .as_ref()
            .map(|live| (live.values.as_slice(), live.types.as_slice()));
        let started = self.attempt().meta.force_start_tracing_cell(
            green_key,
            pin.save(),
            target_pc,
            greenargs_live,
            descriptor,
            &live_values,
            matched,
        );
        if let BackEdgeAction::StartedTracing = started {
            if spdiag_enabled() {
                eprintln!("@@@SPDIAG StartedTracing target_pc={target_pc} green_key={green_key}");
            }
            if let Some(ctx) = self.attempt().meta.trace_ctx() {
                ctx.header_pc = target_pc;
            }
            let mut sym = S::create_sym(&meta, target_pc);
            state.initialize_sym(&mut sym, &meta);
            self.attempt().sym = Some(Box::new(sym));
            self.attempt().meta.begin_trace_session(meta);
        } else {
            self.restore_trace_vable_ptr(saved_vable_ptr);
        }
    }

    #[cold]
    #[inline(never)]
    /// `warmstate.py bound_reached` steps 4-5 plus `setup_tracing`.
    /// Confirm, decay, and stack ran in `bound_reached_prelude`.
    ///
    /// Called when the counter threshold has ALREADY fired (from eval_loop_jit).
    /// Bypasses counter.tick() inside maybe_compile.
    ///
    /// `code_slot` is the live pin of the portal `W_Code`. Never
    /// `state.code_ptr()` (`gctransform/shadowstack.py`).
    pub fn bound_reached(
        &mut self,
        green_key: u64,
        code_slot: usize,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
    ) {
        self.bound_reached_with_cell(green_key, code_slot, target_pc, state, env, None)
    }

    /// `warmstate.py bound_reached` steps 4-5 plus `setup_tracing`.
    /// `matched` is `None` when no door lookup ran; `Some` carries the
    /// door's one lookup (hit or known miss).
    pub fn bound_reached_with_cell(
        &mut self,
        green_key: u64,
        code_slot: usize,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        matched: Option<crate::warmstate::ResolvedJitCell>,
    ) {
        if self.attempt().meta.trace_attempt_in_progress() {
            self.preserve_nested_overflow(green_key);
            return;
        }
        let pin = crate::warmstate::GreenRefPin::adopt(code_slot);
        majit_gc::ensure_type_registry_closed();
        let meta = state.build_meta(target_pc, env);
        let descriptor = self.driver_descriptor_for(state, &meta);
        let vable = descriptor
            .as_deref()
            .and_then(JitDriverStaticData::virtualizable);
        let recording = self.recording_attempt_ptr();
        let saved_vable_root = Self::save_trace_vable_ptr_at(recording);
        let saved_vable_ptr = &saved_vable_root;
        if !self.sync_before(state, &meta, vable, recording) {
            return;
        }
        let live_values = state.extract_live_values(&meta);
        if !Self::live_values_match_descriptor(
            descriptor.as_deref(),
            &live_values,
            state.state_field_layout().total_live_values(),
        ) {
            Self::restore_trace_vable_ptr_at(recording, saved_vable_ptr);
            return;
        }

        if let BackEdgeAction::StartedTracing = self.attempt().meta.bound_reached_cell(
            green_key,
            pin.save(),
            target_pc,
            None,
            descriptor,
            &live_values,
            matched,
        ) {
            if spdiag_enabled() {
                eprintln!("@@@SPDIAG StartedTracing target_pc={target_pc} green_key={green_key}");
            }
            if let Some(ctx) = self.attempt().meta.trace_ctx() {
                ctx.header_pc = target_pc;
            }
            let mut sym = S::create_sym(&meta, target_pc);
            state.initialize_sym(&mut sym, &meta);
            self.attempt().sym = Some(Box::new(sym));
            self.attempt().meta.begin_trace_session(meta);
        } else {
            self.restore_trace_vable_ptr(saved_vable_ptr);
        }
    }

    fn maybe_start_tracing(
        &mut self,
        green_key: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
        pin_live: Option<(&crate::warmstate::GreenRefPin, &mut majit_ir::GreenKey)>,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
    ) -> bool {
        // Occupied-bucket path: keep the typed comparekey walk so a
        // sibling cell at the same hash cannot answer
        // (`disable_noninlinable_on_a_typed_key_flags_its_one_cell`).
        // The empty-chain door never reaches here; it ticked already.
        let confirm_reds = self.confirm_enter_jit_reds(state, env, target_pc);
        // `live_after_hash` inside the decision can move a nursery Ref green.
        // Keep one pin for both arms and publish the reloaded key into
        // `bound_reached`; never re-pin the pre-decision `greenargs` copy
        // (`gctransform/shadowstack.py` `push_roots`).
        let had_caller_pin = pin_live.is_some();
        let had_greenargs = greenargs.is_some();
        let owned_decision_pin;
        let mut owned_live;
        let (decision_pin, decision_live): (
            &crate::warmstate::GreenRefPin,
            &mut majit_ir::GreenKey,
        ) = match pin_live {
            Some((pin, live)) => (pin, live),
            None => {
                owned_decision_pin = match greenargs {
                    Some((values, types)) => {
                        crate::warmstate::GreenRefPin::pin_slices(values, types)
                    }
                    None => crate::warmstate::GreenRefPin::pin_one(0),
                };
                owned_live = match greenargs {
                    Some((values, types)) => GreenKey::from_greenargs(values, types),
                    None => GreenKey::from_greenargs(&[], &[]),
                };
                owned_decision_pin.reload(&mut owned_live);
                (&owned_decision_pin, &mut owned_live)
            }
        };
        let decision_slot = decision_pin.save();
        let jd_no = self.index().unwrap_or(0);
        let resolved = if had_caller_pin || had_greenargs {
            decision_pin.reload(decision_live);
            let hash = decision_live.get_uhash();
            decision_pin.reload(decision_live);
            self.resolve_jit_cell(
                hash,
                decision_live.values.as_slice(),
                decision_live.types.as_slice(),
            )
        } else {
            match self
                .attempt()
                .meta
                .warm_state_ref_for_driver(jd_no)
                .and_then(|warm| {
                    warm.cell_by_key(green_key)
                        .map(|cell| (warm.bucket_of(green_key), cell))
                }) {
                Some((hash, cell)) => ResolvedJitCell::matched(cell, hash),
                None => ResolvedJitCell::miss(green_key),
            }
        };
        let matched = Some(resolved.clone());
        match self
            .attempt()
            .meta
            .maybe_compile_and_run_step_on_driver(
                jd_no,
                resolved,
                decision_slot,
                target_pc,
                &confirm_reds,
            )
            .0
        {
            HotResult::StartTracing => {
                // Overflow of a sibling while another trace is live. Incremental
                // drivers have no `NestedTraceGuard`; `bound_reached` refuses
                // the start so the outer attempt is not clobbered. The tick
                // already ran in `maybe_compile_and_run_step`.
                decision_pin.reload(decision_live);
                if had_caller_pin || had_greenargs {
                    self.commit_start_tracing(
                        green_key,
                        None,
                        Some((decision_pin, decision_live)),
                        target_pc,
                        state,
                        env,
                        matched,
                    )
                } else {
                    self.commit_start_tracing(green_key, None, None, target_pc, state, env, matched)
                }
            }
            _ => false,
        }
    }

    /// Same decision as [`Self::try_empty_chain_tick`], without building the
    /// live-value list. A true tick is consumed here and reported as
    /// [`BackEdgeWarmth::Trace`]; [`Self::commit_back_edge_trace`] is the
    /// `bound_reached` half and must not tick again.
    #[inline]
    pub fn back_edge_warmth(&mut self, green_key_hash: u64, state: &S) -> BackEdgeWarmth {
        // Warmth is per cell (`cell.is_tracing` / `get_procedure_token`
        // below). A parked outer attempt does not freeze every other key;
        // `cut_compiled_keys` was deleted with the compiled-loop side table.
        let jd_no = self.index().unwrap_or(0);
        if let Some(cell) = self
            .attempt()
            .meta
            .warm_state_ref_for_driver(jd_no)
            .and_then(|warm| warm.lookup_chain(green_key_hash))
        {
            if cell.next.borrow().is_some() {
                return BackEdgeWarmth::Full;
            }
            if cell.cell_bucket.get() == green_key_hash {
                if cell.is_compiled() {
                    return BackEdgeWarmth::Full;
                }
                if cell.is_tracing() {
                    return BackEdgeWarmth::Interpret;
                }
                if cell.has_seen_a_procedure_token() && cell.get_procedure_token().is_none() {
                    return BackEdgeWarmth::Full;
                }
                if cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE) {
                    return BackEdgeWarmth::Full;
                }
            }
        }
        if !state.can_trace() {
            return BackEdgeWarmth::Interpret;
        }
        if self
            .attempt()
            .meta
            .warm_state_for_driver(jd_no)
            .tick_empty_chain(green_key_hash)
        {
            BackEdgeWarmth::Trace
        } else {
            BackEdgeWarmth::Interpret
        }
    }

    /// `warmstate.py` `bound_reached` after the caller has published live values.
    /// The counter tick already fired; this does not tick again.
    #[cold]
    #[inline(never)]
    pub fn commit_back_edge_trace(
        &mut self,
        green_key_hash: u64,
        green_values: &[i64],
        green_types: &[GreenType],
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
    ) -> bool {
        self.commit_start_tracing(
            green_key_hash,
            Some((green_values, green_types)),
            None,
            target_pc,
            state,
            env,
            None,
        )
    }

    /// `warmstate.py bound_reached`: the tick has already fired, so build
    /// the frontend snapshot and start the trace. Not reached on a cold
    /// back edge — `maybe_compile_and_run` only calls `bound_reached` when
    /// `tick` returns True.
    #[cold]
    #[inline(never)]
    fn commit_start_tracing(
        &mut self,
        green_key: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
        mut pin_live: Option<(&crate::warmstate::GreenRefPin, &mut majit_ir::GreenKey)>,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        matched: Option<crate::warmstate::ResolvedJitCell>,
    ) -> bool {
        if spdiag_enabled() {
            eprintln!("@@@SPDIAG maybe_start_tracing target_pc={target_pc} green_key={green_key}");
        }
        // Denominator for slots 62/63, bumped before either refusal can return
        // so both are readable as fractions rather than bare totals.  Only this
        // door is counted: `force_start_tracing` and `bound_reached` open with
        // the same two checks, and folding three doors into one slot would say
        // nothing about any of them.
        crate::mc_diag_bump(61); // mst_entered
        // Slot 61 counts entries into this bound_reached commit, not cold
        // ticks. `warmstate.py maybe_compile_and_run` only calls
        // `bound_reached` when `tick` returns True, so a NotHot back edge
        // never arrives here. Slots 62/63 are refusals of this door and
        // stay zero until 61 has moved.

        // The liveness decoder's per-thread payload is only a publication
        // mechanism; ownership stays with this driver. Another live portal may
        // have published after this one was constructed, so re-aim the slot on
        // the ordinary hot-counter trace entry too. `force_start_tracing` and
        // `start_bridge_tracing` already do the same at their entry doors.
        self.republish_state_field_fvc();

        let meta = state.build_meta(target_pc, env);
        let descriptor = self.driver_descriptor_for(state, &meta);
        // Resolved here with the descriptor and carried to both ends of
        // the run; see `sync_before` for why it is not asked for twice.
        let vable = descriptor
            .as_deref()
            .and_then(JitDriverStaticData::virtualizable);
        let recording = self.recording_attempt_ptr();
        let saved_vable_root = Self::save_trace_vable_ptr_at(recording);
        let saved_vable_ptr = &saved_vable_root;
        if !self.sync_before(state, &meta, vable, recording) {
            crate::mc_diag_bump(62); // mst_sync_before_false
            return false;
        }
        let live_values = state.extract_live_values(&meta);
        if !Self::live_values_match_descriptor(
            descriptor.as_deref(),
            &live_values,
            state.state_field_layout().total_live_values(),
        ) {
            crate::mc_diag_bump(63); // mst_live_values_mismatch
            Self::restore_trace_vable_ptr_at(recording, saved_vable_ptr);
            return false;
        }

        let jd_no = self.index().unwrap_or(0);
        // `sync_before` / `build_meta` / `extract_live_values` can collect
        // and move a Ref green (`gctransform/shadowstack.py`). Reload
        // before `confirm_enter_jit(*args)` reads `live.values`.
        if let Some((pin, live)) = pin_live.as_mut() {
            pin.reload(*live);
        }
        // `bound_reached_prelude` runs `confirm_enter_jit` and can collect.
        // Pin `*greenargs` first so the prelude reads the live slots and a
        // later reload recovers the forwarded words
        // (`gctransform/shadowstack.py`).
        let mut owned_commit_pin = None;
        let mut owned_commit_key = None;
        if pin_live.is_none() {
            match greenargs {
                Some((values, types)) => {
                    let pin = crate::warmstate::GreenRefPin::pin_slices(values, types);
                    let mut key = GreenKey::from_greenargs(values, types);
                    pin.reload(&mut key);
                    owned_commit_pin = Some(pin);
                    owned_commit_key = Some(key);
                }
                None => {
                    owned_commit_pin = Some(crate::warmstate::GreenRefPin::pin_one(0));
                }
            }
        }
        let reconstructed;
        let prelude_ok = {
            let (greens, types): (&[i64], &[GreenType]) = match pin_live.as_ref() {
                Some((_, live)) => (live.values.as_slice(), live.types.as_slice()),
                None => match owned_commit_key.as_ref() {
                    Some(key) => (key.values.as_slice(), key.types.as_slice()),
                    None => {
                        reconstructed = self
                            .attempt()
                            .meta
                            .reconstructed_greenkey_without_greenargs(
                                jd_no, green_key, 0, target_pc,
                            );
                        match reconstructed.as_slices() {
                            Some((values, types)) => (values, types),
                            None => (&[], &[]),
                        }
                    }
                },
            };
            self.bound_reached_prelude(jd_no, greens, types, &live_values)
        };
        if !prelude_ok {
            self.restore_trace_vable_ptr(saved_vable_ptr);
            return false;
        }

        let (commit_slot, commit_values) = match pin_live {
            Some((pin, live)) => {
                pin.reload(live);
                (pin.save(), Some(live.clone()))
            }
            None => {
                let pin = owned_commit_pin
                    .as_ref()
                    .expect("pin_live None created an owned pin");
                match owned_commit_key.as_mut() {
                    Some(key) => {
                        pin.reload(key);
                        (pin.save(), Some(key.clone()))
                    }
                    None => (pin.save(), None),
                }
            }
        };
        let started = self.attempt().meta.start_back_edge_trace(
            green_key,
            commit_slot,
            target_pc,
            commit_values,
            descriptor.as_deref(),
            &live_values,
            matched,
        );
        match started {
            BackEdgeAction::Interpret => {
                self.restore_trace_vable_ptr(saved_vable_ptr);
                false
            }
            BackEdgeAction::StartedTracing => {
                if spdiag_enabled() {
                    eprintln!(
                        "@@@SPDIAG StartedTracing target_pc={target_pc} green_key={green_key}"
                    );
                }
                if let Some(ctx) = self.attempt().meta.trace_ctx() {
                    ctx.header_pc = target_pc;
                }
                let mut sym = S::create_sym(&meta, target_pc);
                state.initialize_sym(&mut sym, &meta);
                self.attempt().sym = Some(Box::new(sym));
                self.attempt().meta.begin_trace_session(meta);
                true
            }
            BackEdgeAction::AlreadyTracing | BackEdgeAction::RunCompiled => {
                self.restore_trace_vable_ptr(saved_vable_ptr);
                false
            }
        }
    }

    /// Borrow [`Self::entry_scratch`] for the duration of one compiled entry.
    ///
    /// Handed out by value rather than by reference because assembling the
    /// entry arguments calls back into `self`; every caller must return it
    /// through [`Self::entry_scratch_out`] before leaving, or the next entry
    /// starts from empty buffers (correct, just slower).
    ///
    /// The buffers arrive with their previous contents dropped and their
    /// capacity kept — see `JitState::export_virtualizable_boxes_into`.
    ///
    /// A nested entry finds the slot empty and builds its own set, which is the
    /// `unwrap_or_default` arm; the allocation it costs is the price of nesting
    /// and not of the ordinary entry, which finds the box the last one returned.
    fn take_entry_scratch(&mut self) -> Box<EntryScratch> {
        let mut scratch = self.entry_scratch.take().unwrap_or_default();
        scratch.live_values.clear();
        scratch.raw.clear();
        scratch.types.clear();
        scratch.vable_boxes.clear();
        scratch.vable_lengths.clear();
        scratch
    }

    /// [`Self::take_entry_scratch`] for the raw red path of
    /// `execute_assembler`.
    ///
    /// `maybe_compile_and_run` unspecializes reds into one word buffer and
    /// `func_execute_token` reads that buffer. Only `raw` is cleared. A caller
    /// that fills `live_values`, `types`, `vable_boxes` or `vable_lengths`
    /// clears those first via [`EntryScratch::clear_typed`].
    #[cold]
    #[inline(never)]
    fn alloc_entry_scratch() -> Box<EntryScratch> {
        Box::default()
    }

    #[inline(always)]
    fn take_entry_scratch_raw(&mut self) -> Box<EntryScratch> {
        let mut scratch = self
            .entry_scratch
            .take()
            .unwrap_or_else(Self::alloc_entry_scratch);
        scratch.raw.clear();
        scratch
    }

    /// Return the buffers [`Self::take_entry_scratch`] handed out.
    fn entry_scratch_out(&mut self, scratch: Box<EntryScratch>) {
        self.entry_scratch = Some(scratch);
    }

    fn take_exit_raw_scratch(&mut self) -> Vec<i64> {
        let mut raw = self.exit_raw_scratch.take().unwrap_or_default();
        raw.clear();
        raw
    }

    fn exit_raw_scratch_out(&mut self, raw: Vec<i64>) {
        self.exit_raw_scratch = Some(raw);
    }

    /// The driver's static data, resolved once and then shared.
    ///
    /// See [`Self::descriptor_cache`] for why the answer is memoized rather
    /// than rebuilt per consultation. Callers that need to hand ownership on
    /// (the trace-start and bridge-setup paths) clone out of the shared value;
    /// the per-entry paths only read through it.
    /// Address of the cached driver descriptor. The `Arc` in
    /// [`Self::descriptor_cache`] keeps it alive for the driver's life.
    #[inline(always)]
    fn driver_descriptor_ptr(
        &mut self,
        state: &S,
        meta: &S::Meta,
    ) -> Option<*const JitDriverStaticData> {
        if let Some(cached) = self.descriptor_cache.as_ref() {
            return cached.as_ref().map(std::sync::Arc::as_ptr);
        }
        self.init_driver_descriptor_ptr(state, meta)
    }

    #[cold]
    #[inline(never)]
    fn init_driver_descriptor_ptr(
        &mut self,
        state: &S,
        meta: &S::Meta,
    ) -> Option<*const JitDriverStaticData> {
        let mut resolved = self
            .descriptor
            .clone()
            .or_else(|| state.driver_descriptor(meta));
        if let Some(descriptor) = resolved.as_mut() {
            self.hydrate_descriptor_virtualizable_info(descriptor);
        }
        self.descriptor_cache = Some(resolved.map(std::sync::Arc::new));
        self.descriptor_cache
            .as_ref()
            .and_then(|cached| cached.as_ref().map(std::sync::Arc::as_ptr))
    }

    fn driver_descriptor_for(
        &mut self,
        state: &S,
        meta: &S::Meta,
    ) -> Option<std::sync::Arc<JitDriverStaticData>> {
        if let Some(cached) = &self.descriptor_cache {
            return cached.clone();
        }
        let mut resolved = self
            .descriptor
            .clone()
            .or_else(|| state.driver_descriptor(meta));
        if let Some(descriptor) = resolved.as_mut() {
            self.hydrate_descriptor_virtualizable_info(descriptor);
        }
        let resolved = resolved.map(std::sync::Arc::new);
        self.descriptor_cache = Some(resolved.clone());
        resolved
    }

    /// `warmspot.py jd.virtualizable_info` onto the driver-local descriptor
    /// copy. Production fills `jitdrivers_sd` via `register_jitdriver_sd`
    /// and `JitState::driver_descriptor` omits that slot.
    fn hydrate_descriptor_virtualizable_info(&self, descriptor: &mut JitDriverStaticData) {
        if descriptor.virtualizable_info.is_some() {
            return;
        }
        let idx = descriptor.index.unwrap_or(self.portal_entry.jd_index);
        // GilCell read; this scope must not run Python, release the GIL, or re-enter the JIT.
        let table = unsafe { &*self.meta_shared.staticdata.jitdrivers_sd.get() };
        if let Some(info) = table.get(idx).and_then(|jd| jd.virtualizable_info.clone()) {
            descriptor.virtualizable_info = Some(info);
        }
    }

    /// This driver's `jd.virtualizable_info` (`warmspot.py`), not MetaInterp
    /// election. The template never sets `active_jitdriver_sd`, so
    /// `MetaInterp::virtualizable_info` would scan `jitdrivers_sd`.
    #[inline(always)]
    fn this_driver_virtualizable_info(&self) -> Option<&VirtualizableInfo> {
        if let Some(Some(d)) = self.descriptor_cache.as_ref() {
            if let Some(info) = d.virtualizable_info.as_deref() {
                return Some(info);
            }
        }
        if let Some(d) = self.descriptor.as_ref() {
            if let Some(info) = d.virtualizable_info.as_deref() {
                return Some(info);
            }
        }
        let idx = self
            .descriptor
            .as_ref()
            .and_then(|d| d.index)
            .unwrap_or(self.portal_entry.jd_index);
        // GilCell read; this scope must not run Python, release the GIL, or re-enter the JIT.
        let table = unsafe { &*self.meta_shared.staticdata.jitdrivers_sd.get() };
        table
            .get(idx)
            .and_then(|jd| jd.virtualizable_info.as_deref())
    }

    fn live_values_match_descriptor(
        descriptor: Option<&JitDriverStaticData>,
        live_values: &[Value],
        state_field_live_count: usize,
    ) -> bool {
        let Some(descriptor) = descriptor else {
            return true;
        };
        // State-field JIT whose schema carries a vable_var red: the flat
        // `StateFieldLayout` live values ARE the runtime red shape (the values
        // the compiled entry is invoked with via `extract_live_values` — int
        // slots flow to `registers_i`, ref-bank scalars to `registers_r`).
        // The logical descriptor reds are the BC_JIT_MERGE_POINT payload
        // schema, in which the vable_var array appears as a single box
        // (red_schema's `vable_var` candidate); extract_live flat-expands it
        // into scalar + (ptr, len) i64 slots, so the flat live count cannot
        // equal the logical red count.  Validate the flat live count against
        // the declared flat layout instead — the logical-reds shape check
        // below is a category mismatch for the flat model.  This precedes the
        // reds check so state-field drivers that declare no logical reds are
        // still validated (not blanket-passed).  (`state_field_live_count == 0`
        // for non-state-field drivers such as pyre, which keep the strict reds
        // check.)
        if state_field_live_count != 0 {
            return live_values.len() == state_field_live_count;
        }
        // warmstate.py execute_assembler parity: the runtime entrypoint
        // is called with the JitDriver reds only.  An empty redlist therefore
        // requires zero live values (jtransform.py:1697-1703 validates the
        // redlist strictly); the shape check below covers that case rather
        // than blanket-accepting any live-value shape.  If the state reports
        // any other live-value shape while a descriptor is active, refuse the
        // run instead of silently accepting a pyre-specific prefix match.
        let reds = descriptor.reds();
        if live_values.len() != reds.len() {
            return false;
        }
        reds.iter()
            .zip(live_values.iter())
            .all(|(var, value)| var.tp == value.get_type())
    }

    /// warmstate.py:482-511: extend live values with virtualizable fields
    /// when the compiled loop expects more inputs than currently available.
    /// RPython always has jitdriver_sd available; pyre may have descriptor=None
    /// when re-entering from guard failure, so fall back to virtualizable_info
    /// directly.
    ///
    /// Appends in place and reports success, so the compiled-entry path can
    /// hand it a buffer that already has the artifact's capacity instead of a
    /// freshly minted one. `boxes` and `array_lengths` are scratch for the export;
    /// they arrive cleared and their contents are not read on return. On
    /// `false` `live_values` is restored to the length it arrived with, so a
    /// declining caller sees the buffer it passed.
    fn extend_compiled_live_values_into(
        &self,
        procedure_token: &majit_backend::JitCellToken,
        state: &S,
        meta: &S::Meta,
        virtualizable: Option<&JitDriverVar>,
        live_values: &mut Vec<Value>,
        boxes: &mut Vec<i64>,
        array_lengths: &mut Vec<usize>,
    ) -> bool {
        // `warmstate.py:188 cell.loop_token` is the single PyPy source of
        // truth for the entry-path inputarg shape, and this token IS what
        // `warm_state.get_compiled` returns — so the shape comes off the
        // cell. Arrives resolved for the reason `sync_before` gives:
        // `warmstate.py maybe_compile_and_run` reads the cell's token
        // once and carries the object into `execute_assembler`, where asking
        // the celltable again costs a walk, a `Weak::upgrade` and an `Arc`
        // drop for one length.
        let compiled_inputs = procedure_token.inputarg_types().len();
        if compiled_inputs <= live_values.len() {
            return true;
        }
        // Fall back to virtualizable_info's default name if no descriptor.
        let Some(info) = self.this_driver_virtualizable_info() else {
            return false;
        };
        // Try the driver's declared virtualizable first (RPython
        // jitdriver_sd.virtualizable), else jitdriver_sd.virtualizable_info.name
        // (interp_jit.py:25). Borrowed rather than cloned: both spellings
        // outlive this call, and the export below only reads the name. Arrives
        // pre-resolved for the reason given on `sync_before` — this is the
        // third consultation on one compiled entry, and the caller already
        // holds the answer.
        let name: &str = match virtualizable {
            Some(virtualizable) => &virtualizable.name,
            None => &info.name,
        };
        if !state.export_virtualizable_boxes_into(meta, name, &info, boxes, array_lengths) {
            return false;
        }
        let base = live_values.len();
        live_values.extend(
            boxes
                .iter()
                .zip(info.box_types(array_lengths))
                .map(|(&raw, ty)| crate::pyjitpl::heap_value_for_pub(ty, raw)),
        );
        if live_values.len() != compiled_inputs {
            live_values.truncate(base);
            return false;
        }
        true
    }

    /// Owning form of [`Self::extend_compiled_live_values_into`], for the
    /// bridge-setup and diagnostic paths that hold a `Vec` of their own and
    /// run far from the steady entry path.
    fn extend_compiled_live_values(
        &self,
        green_key: u64,
        state: &S,
        meta: &S::Meta,
        virtualizable: Option<&JitDriverVar>,
        mut live_values: Vec<Value>,
    ) -> Option<Vec<Value>> {
        // The cold form keeps the lookup: its callers hold a green key and no
        // token.
        let procedure_token = self.get_loop_token(green_key)?;
        let mut boxes = Vec::new();
        let mut array_lengths = Vec::new();
        self.extend_compiled_live_values_into(
            &procedure_token,
            state,
            meta,
            virtualizable,
            &mut live_values,
            &mut boxes,
            &mut array_lengths,
        )
        .then_some(live_values)
    }

    /// The thread's current attempt when it is recording; null otherwise.
    ///
    /// Compiled entries save/restore the recording virtualizable only while a
    /// MetaInterp is mid-trace (`warmstate.py maybe_compile_and_run` running
    /// `execute_assembler` from a live outer walk). The idle base attempt
    /// (`tracing` is None) is the common post-warmup case.
    #[inline(always)]
    fn recording_attempt_ptr(&self) -> *mut TraceAttempt<S> {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() || unsafe { (*ptr).meta.tracing.is_none() } {
            return std::ptr::null_mut();
        }
        ptr
    }

    fn sync_before(
        &mut self,
        state: &mut S,
        meta: &S::Meta,
        virtualizable: Option<&JitDriverVar>,
        recording: *mut TraceAttempt<S>,
    ) -> bool {
        let info = self.this_driver_virtualizable_info();

        // Descriptor-gated token-reset path — RPython
        // compile.py::sync_before_jit calls `vinfo.reset_vable_token(virt)`
        // when the JitDriver has a virtualizable declared.  Pyre routes
        // this through the interpreter's `sync_named_virtualizable_before_jit`.
        if let Some(virtualizable) = virtualizable {
            let ok = state.sync_named_virtualizable_before_jit(meta, &virtualizable.name, info);
            if !ok {
                return false;
            }
        }
        // `execute_assembler` clears the vable token only `if vinfo is not None`.
        // A driver with no virtualizable info has nothing to reset.
        if virtualizable.is_none() && info.is_none() {
            return true;
        }
        if recording.is_null() {
            return true;
        }
        Self::refresh_recording_vable(state, meta, recording, info)
    }

    #[cold]
    #[inline(never)]
    fn refresh_recording_vable(
        state: &mut S,
        meta: &S::Meta,
        recording: *mut TraceAttempt<S>,
        info: Option<&VirtualizableInfo>,
    ) -> bool {
        let attempt = unsafe { &mut *recording };
        if attempt.meta.tracing.is_none() {
            return true;
        }

        // Refresh the trace-entry vable heap pointer so `initialize_virtualizable`
        // reads array lengths directly from the concrete virtualizable object
        // (pyjitpl.py `vinfo.read_boxes(cpu, virtualizable, startindex)`).
        // `VirtualizableInfo.name` is the canonical identifier declared via
        // `virtualizable!(name = "...")`, so we can feed it straight to the
        // interpreter hooks without going through the descriptor.
        attempt.meta.set_vable_ptr(std::ptr::null());
        attempt.meta.set_vable_array_lengths(Vec::new());
        if let Some(info) = info {
            if let Some(ptr) = state.virtualizable_heap_ptr(meta, &info.name, info) {
                // The compiled entry's own vable (`compile.py`
                // `execute_assembler` / `vinfo.reset_vable_token`).  The
                // recording context's virtualizable is the trace's own vable
                // box (`virtualizable.py` `tracing_before_residual_call` /
                // `tracing_after_residual_call`); entering compiled code for
                // another frame must not retarget `TraceCtx.virtualizable_heap_ptr`.
                attempt.meta.set_vable_ptr(ptr.cast_const());
            }
            // Fallback cache for layouts that cannot expose array length on
            // the heap object alone (header-less embedded arrays). Unused in
            // production since PyFrame's `locals_cells_stack_w` is embedded
            // with a length_offset; retained so tests that don't stage a
            // fake heap object still reach `initialize_virtualizable`.
            let fallback_lengths = state
                .virtualizable_array_lengths(meta, &info.name, info)
                .unwrap_or_default();
            attempt.meta.set_vable_array_lengths(fallback_lengths);
        }
        true
    }

    /// Captures `execute_assembler`'s virtualizable local in an owner root.
    #[inline(always)]
    fn save_trace_vable_ptr_at(recording: *mut TraceAttempt<S>) -> SavedVablePtr {
        if recording.is_null() {
            return SavedVablePtr::absent();
        }
        Self::save_trace_vable_ptr_at_recording(recording)
    }

    #[cold]
    #[inline(never)]
    fn save_trace_vable_ptr_at_recording(recording: *mut TraceAttempt<S>) -> SavedVablePtr {
        SavedVablePtr::from_optional(unsafe {
            (*recording)
                .meta
                .tracing
                .as_ref()
                .map(|ctx| ctx.virtualizable_heap_ptr().unwrap_or(std::ptr::null()))
        })
    }

    /// Puts back the recording context's virtualizable frame saved before a
    /// compiled entry. `sync_after` does this for the exits that take it; the
    /// decline and finish exits call this directly, because a walk that resumes
    /// recording must flush into its own frame whether or not the entry ran.
    ///
    /// `sync_before` also writes `pending_vable_ptr`. Upstream the
    /// virtualizable is a local of `warmstate.py maybe_compile_and_run`
    /// `*args` / `bound_reached` / `execute_assembler`; a throwaway
    /// MetaInterp would not outlive that portal entry. `saved` is absent
    /// when no attempt owns the seed — the pointer dies with the door.
    /// A parked outer attempt keeps its own copy and restores it here.
    #[inline(always)]
    fn restore_trace_vable_ptr_at(recording: *mut TraceAttempt<S>, saved: &SavedVablePtr) {
        if recording.is_null() {
            return;
        }
        Self::restore_trace_vable_ptr_at_recording(recording, saved);
    }

    #[cold]
    #[inline(never)]
    fn restore_trace_vable_ptr_at_recording(
        recording: *mut TraceAttempt<S>,
        saved: &SavedVablePtr,
    ) {
        let attempt = unsafe { &mut *recording };
        match saved.current() {
            Some(ptr) => {
                if let Some(ctx) = attempt.meta.tracing.as_mut() {
                    ctx.set_virtualizable_heap_ptr(ptr);
                }
                attempt.meta.set_vable_ptr(ptr);
            }
            None => {
                attempt.meta.set_vable_ptr(std::ptr::null());
                attempt.meta.set_vable_array_lengths(Vec::new());
            }
        }
    }

    fn restore_trace_vable_ptr(&mut self, saved: &SavedVablePtr) {
        Self::restore_trace_vable_ptr_at(self.recording_attempt_ptr(), saved);
    }

    /// Counterpart of [`Self::sync_before`]; takes the same pre-resolved
    /// virtualizable red, and for the same reason. Restores the recording
    /// context's virtualizable pointer saved before that `sync_before`.
    fn sync_after(
        &mut self,
        state: &mut S,
        meta: &S::Meta,
        virtualizable: Option<&JitDriverVar>,
        saved_vable_ptr: &SavedVablePtr,
    ) {
        self.restore_trace_vable_ptr(saved_vable_ptr);
        let Some(virtualizable) = virtualizable else {
            return;
        };
        let vinfo = self.this_driver_virtualizable_info();
        state.sync_named_virtualizable_after_jit(meta, &virtualizable.name, vinfo);
    }

    /// Register an additional entry point for this driver.
    ///
    /// Multiple functions can share the same JitDriver and compiled loops.
    /// Each entry point has a name and a green key schema describing the
    /// types of its green (loop-invariant) variables.
    pub fn register_entry_point(&mut self, name: &str, green_key_schema: &[Type]) {
        // Accept IR `Type` for source compatibility. Callers that need to
        // declare STR/UNICODE greens can call `register_entry_point_typed`.
        let schema: Vec<GreenType> = green_key_schema.iter().copied().map(Into::into).collect();
        self.entry_points.push(EntryPoint {
            name: name.to_string(),
            schema,
        });
    }

    /// warmstate.py:564-565 — register an entry point with an explicit
    /// `GreenType` schema. Frontends that declare STR / UNICODE green
    /// args call this path so `comparekey` / `get_uhash` dispatch through
    /// `equal_whatever` / `hash_whatever` correctly.
    pub fn register_entry_point_typed(&mut self, name: &str, green_key_schema: &[GreenType]) {
        self.entry_points.push(EntryPoint {
            name: name.to_string(),
            schema: green_key_schema.to_vec(),
        });
    }

    /// Return all registered entry points.
    pub fn entry_points(&self) -> &[EntryPoint] {
        &self.entry_points
    }

    /// Look up an entry point by name.
    pub fn find_entry_point(&self, name: &str) -> Option<&EntryPoint> {
        self.entry_points.iter().find(|ep| ep.name == name)
    }

    /// Set virtualizable info for frame virtualization.
    pub fn set_virtualizable_info(&mut self, info: std::sync::Arc<VirtualizableInfo>) {
        if let Some(descriptor) = self.descriptor.as_mut() {
            descriptor.virtualizable_info = Some(info.clone());
        }
        self.descriptor_cache = None;
        // `jitdrivers_sd` is shared staticdata, so one MetaInterp writes it.
        // The current attempt's elected `active_jitdriver_sd` names the one
        // driver slot (`warmspot.py jd.virtualizable_info = ...`); the
        // template has none elected and assigns every slot.
        self.meta_current_or_shared_mut()
            .set_virtualizable_info(info);
    }

    /// Set the compilation threshold.
    pub fn set_threshold(&mut self, threshold: u32) {
        self.meta_shared
            .warm_state_for_driver(self.index().unwrap_or(0))
            .set_threshold(threshold);
    }

    /// RPython-compatible wrapper used by compile.py.
    pub fn send_loop_to_backend(
        &mut self,
        jump_args: &[Operand],
    ) -> crate::pyjitpl::CompileOutcome {
        let outcome = self.attempt().meta.compile_loop(jump_args);
        outcome
    }

    /// RPython-compatible wrapper used by compile.py for bridges.
    pub fn send_bridge_to_backend(
        &mut self,
        green_key: u64,
        finish_args: &[Operand],
    ) -> crate::pyjitpl::BridgeCompileResult {
        let result = self.attempt().meta.close_bridge(green_key, finish_args);
        result
    }

    /// Set the trace eagerness (guard failure threshold for bridge tracing).
    pub fn set_trace_eagerness(&mut self, eagerness: u32) {
        self.attempt()
            .meta
            .warm_state_for_driver(self.index().unwrap_or(0))
            .set_param_trace_eagerness(eagerness);
    }

    /// Set a callback for loop compilation events.
    pub fn set_on_compile_loop(
        &mut self,
        f: impl Fn(u64, usize, usize, &[majit_ir::OpCode]) + Send + 'static,
    ) {
        self.attempt().meta.set_on_compile_loop(f);
    }

    /// Set a callback for bridge compilation events.
    ///
    /// `f` receives `(green_key, descr_id, num_ops)`. The loop sibling above
    /// cannot stand in for it: a guard that declines to bridge still deopts
    /// through the blackhole and the loop keeps running, so only this count
    /// distinguishes a bridge that was built from one that was passed over.
    /// Upstream `JitHookInterface.after_compile_bridge(debug_info)` receives
    /// the fail descr.
    pub fn set_on_compile_bridge(&mut self, f: impl Fn(u64, usize, usize) + Send + 'static) {
        self.attempt().meta.set_on_compile_bridge(f);
    }

    /// Set a callback for guard failure events.
    ///
    /// `f` receives `(green_key, descr_id, count)`.
    pub fn set_on_guard_failure(&mut self, f: impl Fn(u64, usize, u32) + Send + 'static) {
        self.meta_shared.set_on_guard_failure(f);
        // The hook is shared; each live attempt carries its own copy of the
        // gate (`MetaInterp::new_for_attempt`).
        self.for_each_live_attempt(|attempt| attempt.meta.enable_guard_failure_diag());
    }

    /// Set a callback for swallowed compilation panics.
    ///
    /// `f` receives `(green_key)`. The tally this mirrors lives on the driver
    /// and is otherwise readable only through [`Self::get_stats`], which a
    /// process-global reader cannot window.
    pub fn set_on_internal_compile_panic(&mut self, f: impl Fn(u64) + Send + 'static) {
        self.attempt().meta.set_on_internal_compile_panic(f);
    }

    /// Set a callback fired immediately before a call enters compiled code.
    /// `f` receives `(green_key, target_pc)`.
    ///
    /// Scope: this driver reaches compiled code through `back_edge_internal`,
    /// which is the site the hook is installed at.  The sibling entry paths in
    /// this file serve other front ends and do not fire it yet, so a zero count
    /// is evidence only for a consumer whose entries all go through the back
    /// edge.
    pub fn set_on_compiled_entry(&mut self, f: impl Fn(u64, usize) + Send + 'static) {
        self.attempt().meta.set_on_compiled_entry(f);
    }

    /// Set a callback for trace abort events. `f` receives `(green_key, permanent)`
    /// where `permanent` is true when the abort disables the key permanently.
    pub fn set_on_trace_abort(&mut self, f: impl Fn(u64, bool) + Send + 'static) {
        self.attempt().meta.set_on_trace_abort(f);
    }

    /// Set a JIT parameter by name at runtime.
    ///
    /// Supported parameters:
    /// - `"threshold"` — compilation hot-count threshold
    /// - `"trace_eagerness"` — guard failure count before bridge tracing
    /// - `"function_threshold"` — function call count before inlining
    ///
    /// Unknown parameter names are silently ignored.
    pub fn set_param(&mut self, name: &str, value: i64) {
        // rlib/jit.py `set_param(driver, name, value)` writes
        // `jitdriver.warmstate`. `set_param(None, ...)` is
        // `MetaInterp::set_param_all_drivers`.
        self.attempt()
            .meta
            .warm_state_for_driver(self.index().unwrap_or(0))
            .set_param(name, value);
    }

    /// Return a snapshot of the cumulative JIT compilation statistics.
    pub fn get_stats(&self) -> JitStats {
        self.meta_shared.get_stats()
    }

    /// Return `(total allocator capacity, live code bytes)` from this
    /// driver's CPU-owned assembler memory manager.
    pub fn assembler_memory_stats(&self) -> (usize, usize) {
        self.meta_shared.assembler_memory_stats()
    }

    /// Read the `i`th reason-keyed abort tally, indexed as
    /// [`crate::jitprof::ABORT_COUNTER_KINDS`]. Breaks a `loops_aborted`
    /// total down by `Counters.ABORT_*` for a caller that cannot reach the
    /// profiler directly.
    pub fn abort_diag(&self, i: usize) -> u64 {
        self.meta_shared.staticdata.profiler.abort_diag(i)
    }

    /// `cpu.is_force_token_armed`. The backend lives on the shared template.
    #[inline]
    pub fn is_force_token_armed(&self, token: u64) -> bool {
        self.meta_shared.is_force_token_armed(token)
    }

    /// The thread's MetaInterp when this thread has an attempt, else the
    /// driver template. Does not allocate (`warmstate.py bound_reached`
    /// the MetaInterp is a stack local; idle compiled run has none).
    #[inline]
    fn meta_current_or_shared(&self) -> &MetaInterp<S::Meta> {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            self.meta_shared.as_ref()
        } else {
            unsafe { &(*ptr).meta }
        }
    }

    /// Mutable counterpart of [`Self::meta_current_or_shared`].
    ///
    /// Interior mutability like [`Self::attempt`]: the template box is
    /// uniquely owned and this scope must not run Python, release the GIL,
    /// or re-enter the JIT.
    #[inline]
    fn meta_current_or_shared_mut(&self) -> &mut MetaInterp<S::Meta> {
        let ptr = self.current_attempt_ptr_or_null();
        if ptr.is_null() {
            unsafe { &mut *Box::as_ptr(&self.meta_shared).cast_mut() }
        } else {
            unsafe { &mut (*ptr).meta }
        }
    }

    /// Get direct access to the underlying MetaInterp.
    #[inline]
    pub fn meta_interp(&self) -> &MetaInterp<S::Meta> {
        self.meta_current_or_shared()
    }

    /// Get mutable access to the underlying MetaInterp.
    pub fn meta_interp_mut(&mut self) -> &mut MetaInterp<S::Meta> {
        &mut self.attempt().meta
    }

    /// `warmstate.py execute_assembler` on the shared template. Compiled
    /// loops live on `jitdrivers_sd`; this does not mint a MetaInterp.
    #[inline]
    pub fn run_compiled_detailed_with_values_on_driver(
        &mut self,
        jd_no: usize,
        green_key: u64,
        live_values: &[crate::Value],
        dispatch_key: u32,
    ) -> Option<crate::pyjitpl::CompileResult> {
        self.meta_shared
            .run_compiled_detailed_with_values_on_driver(
                jd_no,
                green_key,
                live_values,
                dispatch_key,
            )
    }

    /// `warmstate.py execute_assembler` on the token the entry decision
    /// already read. Compiled loops live on `jitdrivers_sd`; this does
    /// not mint a MetaInterp.
    #[inline]
    pub fn run_compiled_detailed_with_token_on_driver(
        &mut self,
        green_key: u64,
        token: &std::sync::Arc<majit_backend::JitCellToken>,
        live_values: &[crate::Value],
        dispatch_key: u32,
    ) -> crate::pyjitpl::CompileResult {
        self.meta_shared.run_compiled_detailed_with_token_on_driver(
            green_key,
            token,
            live_values,
            dispatch_key,
        )
    }

    /// pyjitpl.py `MetaInterp.clear_exception` on the attempt this thread
    /// holds now, or on the template when it holds none. A compiled run can
    /// end the attempt that was current when it started, so a caller that
    /// ran compiled code reads the attempt again instead of keeping one.
    pub fn clear_exception(&mut self) {
        self.meta_current_or_shared_mut().clear_exception();
    }

    /// `warmstate.py execute_assembler` after `func_execute_token`.
    /// Does not mint a MetaInterp.
    #[inline]
    pub fn handle_executed_frame_detailed(
        &mut self,
        green_key: u64,
        frame: majit_backend::DeadFrame,
    ) -> crate::pyjitpl::CompileResult {
        self.meta_shared
            .handle_executed_frame_detailed(green_key, frame)
    }

    /// `warmstate.py bound_reached` steps 1-3. WarmEnterState lives on
    /// shared `jitdrivers_sd`; the thread's MetaInterp is not allocated
    /// (`bound_reached` constructs it only after confirm).
    pub fn bound_reached_prelude(
        &mut self,
        jd_no: usize,
        greens: &[i64],
        green_types: &[majit_ir::GreenType],
        reds: &[crate::Value],
    ) -> bool {
        self.meta_shared
            .bound_reached_prelude(jd_no, greens, green_types, reds)
    }

    /// `compile.py ResumeGuardForcedDescr.force_now` materializes
    /// virtuals through the same resume allocator used by ordinary guard
    /// failure.  In particular, a `jit.virtual_ref` frame must not be decoded
    /// through `NullAllocator`, or its `forced` writeback remains null.
    pub fn force_virtualizable_token(&mut self, token: u64) {
        let fallback_alloc = crate::resume::NullAllocator;
        let allocator: &dyn crate::resume::BlackholeAllocator = self
            .blackhole_allocator
            .as_deref()
            .unwrap_or(&fallback_alloc);
        self.meta_current_or_shared_mut()
            .force_virtualizable_token_with_allocator(token, allocator);
    }

    /// framework.py `root_walker.walk_roots` parity: visit every Ref-typed
    /// entry in every live compiled trace's `rd_consts` pool so the minor
    /// collector can forward them. See `MetaInterp::walk_rd_consts_refs`
    /// for the full rationale.
    pub fn walk_rd_consts_refs(&mut self, mut visitor: impl FnMut(&mut majit_ir::GcRef)) {
        // Published pools live on shared staticdata; walk them once from
        // the template, rooting each attempt's bridge source token. Each
        // live attempt still holds in-flight compile slots
        // (`warmstate.py bound_reached` the outer MetaInterp local).
        let sources = self.attempt_source_loop_tokens();
        self.meta_shared
            .walk_rd_consts_refs_rooting(&sources, &mut visitor);
        self.for_each_live_attempt(|attempt| {
            attempt.meta.walk_in_flight_compile_const_ptrs(&mut visitor);
        });
    }

    /// `NUMBERING` payloads only. `walk_rd_consts_refs` includes this walk
    /// and also stamps `ConstPtr` indexes (`ResumeGuardDescr.rd_consts`,
    /// compiled-loop ops, descr tracers).
    pub fn walk_rd_numb_refs(&mut self, mut visitor: impl FnMut(&mut majit_ir::GcRef)) {
        let sources = self.attempt_source_loop_tokens();
        self.meta_shared
            .walk_rd_numb_refs_rooting(&sources, &mut visitor);
    }

    /// `pyjitpl.py MetaInterp.resumekey_original_loop_token` of every live
    /// attempt. Each attempt's MetaInterp holds the source loop of the
    /// bridge it traces, and the GC traces that field from it; the
    /// published walk runs once on the template, so it roots them here.
    fn attempt_source_loop_tokens(&self) -> Vec<std::sync::Arc<majit_backend::JitCellToken>> {
        let mut sources = Vec::new();
        self.for_each_live_attempt(|attempt| {
            if let Some(token) = attempt.meta.resumekey_original_loop_token() {
                sources.push(token);
            }
        });
        sources
    }

    /// Stamp every `ConstPtr` index this driver still holds.
    ///
    /// `history.py` `ConstPtr` is a GC object MiniMark traces from the
    /// holder. `walk_rd_numb_refs` visits only `NUMBERING`. This walk
    /// is `walk_rd_consts_refs` plus the in-flight recorder, partial
    /// trace, and compile-snapshot walks.
    pub fn walk_const_ptr_holders(&mut self, mut visitor: impl FnMut(&mut majit_ir::GcRef)) {
        let sources = self.attempt_source_loop_tokens();
        self.meta_shared
            .walk_rd_consts_refs_rooting(&sources, &mut visitor);
        self.for_each_live_attempt(|attempt| {
            attempt.meta.walk_in_flight_compile_const_ptrs(&mut visitor);
            attempt.meta.walk_active_trace_refs(&mut visitor);
            attempt.meta.walk_partial_trace_refs(&mut visitor);
            attempt.meta.walk_compile_snapshot_refs(&mut visitor);
        });
    }

    /// framework.py `root_walker.walk_roots` parity: visit every
    /// inline `OpRef::ConstPtr(GcRef)` slot in the stashed
    /// `partial_trace.ops` op-graph (history.py `ConstPtr.value`).
    /// See `MetaInterp::walk_partial_trace_refs`.
    pub fn walk_partial_trace_refs(&mut self, mut visitor: impl FnMut(&mut majit_ir::GcRef)) {
        self.for_each_live_attempt(|attempt| {
            attempt.meta.walk_partial_trace_refs(&mut visitor);
        });
    }

    /// See `MetaInterp::settle_young_active_trace_concrete_refs`.
    pub fn settle_young_active_trace_concrete_refs(
        &mut self,
        classify: &mut dyn FnMut(usize) -> Option<usize>,
        in_nursery: &dyn Fn(usize) -> bool,
    ) {
        self.for_each_live_attempt(|attempt| {
            attempt
                .meta
                .settle_young_active_trace_concrete_refs(classify, in_nursery);
        });
    }

    /// See `MetaInterp::settle_active_trace_concrete_refs`.
    pub fn settle_active_trace_concrete_refs(
        &mut self,
        classify: &mut dyn FnMut(usize) -> Option<usize>,
    ) {
        self.for_each_live_attempt(|attempt| {
            attempt.meta.settle_active_trace_concrete_refs(classify);
        });
    }

    /// framework.py `root_walker.walk_roots` parity: visit every
    /// inline `ConstPtr.value` slot in the active recorder's op-graph
    /// (history.py `ConstPtr`). See `MetaInterp::walk_active_trace_refs`.
    pub fn walk_active_trace_refs(&mut self, mut visitor: impl FnMut(&mut majit_ir::GcRef)) {
        self.for_each_live_attempt(|attempt| {
            attempt.meta.walk_active_trace_refs(&mut visitor);
        });
    }

    /// GC walker for ConstPtr GcRefs in snapshot maps that are
    /// live during compilation. See `MetaInterp::walk_compile_snapshot_refs`.
    pub fn walk_compile_snapshot_refs(&mut self, mut visitor: impl FnMut(&mut majit_ir::GcRef)) {
        self.for_each_live_attempt(|attempt| {
            attempt.meta.walk_compile_snapshot_refs(&mut visitor);
        });
    }

    pub fn run_compiled_detailed_keyed(
        &mut self,
        green_key: u64,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
    ) -> DetailedDriverRunOutcome {
        self.run_compiled_detailed_keyed_with_dispatch_key(
            green_key, target_pc, state, env, pre_run, None,
        )
    }

    fn run_compiled_detailed_keyed_with_dispatch_key(
        &mut self,
        green_key: u64,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
        dispatch_key: Option<u32>,
    ) -> DetailedDriverRunOutcome {
        let mut live_values = Vec::new();
        let filled_without_meta = state.fill_entry_reds_without_meta(&mut live_values);
        // `warmstate.py execute_assembler` keeps no stored meta.
        let live_meta = state.build_meta(target_pc, env);
        let meta: &S::Meta = &live_meta;
        let descriptor = self.driver_descriptor_for(state, meta);
        // Resolved here with the descriptor and carried to both ends of
        // the run; see `sync_before` for why it is not asked for twice.
        let vable = descriptor
            .as_deref()
            .and_then(JitDriverStaticData::virtualizable);
        let recording = self.recording_attempt_ptr();
        let saved_vable_root = Self::save_trace_vable_ptr_at(recording);
        let saved_vable_ptr = &saved_vable_root;
        if (!filled_without_meta && !state.is_compatible(meta))
            || !self.sync_before(state, meta, vable, recording)
        {
            return DetailedDriverRunOutcome::Abort {
                restored: false,
                via_blackhole: false,
            };
        }
        if !filled_without_meta {
            live_values = state.extract_live_values(meta);
        }
        // `llmodel.py execute_token` does not log live values on the compiled
        // run; `logger.py log_loop` is the dump check.py binds to a census.
        if !Self::live_values_match_descriptor(
            descriptor.as_deref(),
            &live_values,
            state.state_field_layout().total_live_values(),
        ) {
            Self::restore_trace_vable_ptr_at(recording, saved_vable_ptr);
            return DetailedDriverRunOutcome::Abort {
                restored: false,
                via_blackhole: false,
            };
        }
        let Some(live_values) =
            self.extend_compiled_live_values(green_key, state, meta, vable, live_values)
        else {
            Self::restore_trace_vable_ptr_at(recording, saved_vable_ptr);
            return DetailedDriverRunOutcome::Abort {
                restored: false,
                via_blackhole: false,
            };
        };
        pre_run();
        let jd_no = self.index().unwrap_or(0);
        let result = if let Some(dispatch_key) = dispatch_key {
            self.meta_shared
                .run_compiled_detailed_with_values_on_driver(
                    jd_no,
                    green_key,
                    &live_values,
                    dispatch_key,
                )
        } else {
            self.meta_shared
                .run_compiled_detailed_with_values_on_driver(jd_no, green_key, &live_values, 0)
        };
        let Some(mut result) = result else {
            Self::restore_trace_vable_ptr_at(recording, saved_vable_ptr);
            return DetailedDriverRunOutcome::Abort {
                restored: false,
                via_blackhole: false,
            };
        };

        if result.is_finish {
            // Taken, not copied: this arm returns below, so the exit values in
            // `result` have no reader past this point.
            let typed_values = std::mem::take(&mut result.typed_values);
            let is_exit_frame_with_exception = result.is_exit_frame_with_exception;
            drop(result);
            Self::restore_trace_vable_ptr_at(recording, saved_vable_ptr);
            return DetailedDriverRunOutcome::Finished {
                typed_values,
                via_blackhole: false,
                raw_int_result: self.meta_shared.has_raw_int_finish(),
                is_exit_frame_with_exception,
            };
        }

        // A guard-failure through this runner still `restore_values`;
        // re-derive the list from the deadframe.
        let typed_values = if let (Some(frame), Some(fd)) = (
            result.deadframe.as_ref(),
            result.descr_arc.as_ref().and_then(|a| a.as_fail_descr()),
        ) {
            crate::pyjitpl::MetaInterp::<S::Meta>::decode_exit_slots(
                self.meta_shared.backend(),
                frame,
                fd.fail_arg_types(),
            )
        } else {
            std::mem::take(&mut result.typed_values)
        };
        state.restore_values(meta, &typed_values);
        self.sync_after(state, meta, vable, saved_vable_ptr);
        DetailedDriverRunOutcome::Jump {
            via_blackhole: false,
            continue_running_normally_values: None,
            continue_running_normally_pc: None,
        }
    }

    /// RPython compile.py:714 + pyjitpl.py rebuild_state_after_failure():
    /// run compiled code, distinguish normal JUMP from guard failure, and
    /// allow the caller to rebuild interpreter state and start bridge tracing
    /// from the recovered resume pc.
    /// `warmstate.py` `execute_assembler`: run compiled code and return
    /// the outcome. For guard failures, returns raw exit data without any
    /// state restoration — the caller processes it via handle_fail().
    pub fn run_compiled_detailed_with_bridge_keyed(
        &mut self,
        green_key: u64,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
    ) -> DetailedDriverRunOutcome {
        let Some(procedure_token) = self
            .meta_shared
            .get_procedure_token_on_driver(self.index().unwrap_or(0), green_key)
        else {
            if crate::majit_log_enabled() {
                eprintln!(
                    "[jit][run-compiled-abort] key={} reason=missing-procedure-token target_pc={}",
                    green_key, target_pc
                );
            }
            return DetailedDriverRunOutcome::Abort {
                restored: false,
                via_blackhole: false,
            };
        };
        self.run_compiled_detailed_with_bridge_token(
            green_key,
            &procedure_token,
            target_pc,
            state,
            env,
            pre_run,
        )
    }

    /// [`Self::run_compiled_detailed_with_bridge_keyed`] on the token the
    /// caller's entry decision read off the cell. `warmstate.py
    /// maybe_compile_and_run` carries that one token out through
    /// `EnterJitAssembler(procedure_token, *args)`, and `execute_assembler`
    /// runs it and keeps it alive without asking the cell again.
    pub fn run_compiled_detailed_with_bridge_token(
        &mut self,
        green_key: u64,
        procedure_token: &std::sync::Arc<majit_backend::JitCellToken>,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
    ) -> DetailedDriverRunOutcome {
        // Same retained buffers as `execute_assembler`: a function-entry
        // portal fills two reds on every call (`interp_jit.py` `frame`, `ec`).
        let mut scratch = self.take_entry_scratch();
        let filled_without_meta = state.fill_entry_reds_without_meta(&mut scratch.live_values);
        // `warmstate.py execute_assembler` keeps no stored meta.
        let live_meta = state.build_meta(target_pc, env);
        let meta: &S::Meta = &live_meta;
        // The cached descriptor's `Arc` stays on the driver, as on the
        // back-edge entry: cloning it here bumped and dropped the count on
        // every call.
        let descriptor_ptr = self.driver_descriptor_ptr(state, meta);
        let descriptor = unsafe { descriptor_ptr.map(|ptr| &*ptr) };
        // Resolved here with the descriptor and carried to both ends of
        // the run; see `sync_before` for why it is not asked for twice.
        let vable = descriptor.and_then(JitDriverStaticData::virtualizable);
        // warmstate.py maybe_compile_and_run enters execute_token when the
        // procedure token exists. `is_compatible` runs only for a frontend
        // whose fill declined, so `is_compatible` can still run.
        if !filled_without_meta && !state.is_compatible(meta) {
            if crate::majit_log_enabled() {
                eprintln!(
                    "[jit][run-compiled-skip] key={} reason=incompatible-state target_pc={}",
                    green_key, target_pc
                );
            }
            self.entry_scratch_out(scratch);
            return DetailedDriverRunOutcome::Abort {
                restored: false,
                via_blackhole: false,
            };
        }
        let recording = self.recording_attempt_ptr();
        let saved_vable_root = Self::save_trace_vable_ptr_at(recording);
        let saved_vable_ptr = &saved_vable_root;
        if !self.sync_before(state, meta, vable, recording) {
            if crate::majit_log_enabled() {
                eprintln!(
                    "[jit][run-compiled-abort] key={} reason=sync-before target_pc={}",
                    green_key, target_pc
                );
            }
            self.entry_scratch_out(scratch);
            return DetailedDriverRunOutcome::Abort {
                restored: false,
                via_blackhole: false,
            };
        }
        if !filled_without_meta {
            scratch.live_values.clear();
            state.extract_live_values_into(
                meta,
                &mut scratch.live_values,
                &mut scratch.raw,
                &mut scratch.types,
            );
        }
        // `llmodel.py execute_token` does not log live values on the compiled
        // run; `logger.py log_loop` is the dump check.py binds to a census.
        if !Self::live_values_match_descriptor(
            descriptor,
            &scratch.live_values,
            state.state_field_layout().total_live_values(),
        ) {
            if crate::debug::have_debug_prints() {
                crate::debug::log_one(
                    "jit-abort",
                    &format!(
                        "run-compiled-abort key={green_key} reason=live-values-descriptor-mismatch target_pc={target_pc} nvals={}",
                        scratch.live_values.len()
                    ),
                );
            }
            Self::restore_trace_vable_ptr_at(recording, saved_vable_ptr);
            self.entry_scratch_out(scratch);
            return DetailedDriverRunOutcome::Abort {
                restored: false,
                via_blackhole: false,
            };
        }
        if !self.extend_compiled_live_values_into(
            procedure_token,
            state,
            meta,
            vable,
            &mut scratch.live_values,
            &mut scratch.vable_boxes,
            &mut scratch.vable_lengths,
        ) {
            if crate::majit_log_enabled() {
                eprintln!(
                    "[jit][run-compiled-abort] key={} reason=extend-live-values target_pc={}",
                    green_key, target_pc
                );
            }
            Self::restore_trace_vable_ptr_at(recording, saved_vable_ptr);
            self.entry_scratch_out(scratch);
            return DetailedDriverRunOutcome::Abort {
                restored: false,
                via_blackhole: false,
            };
        }
        pre_run();
        let mut result = self.meta_shared.run_compiled_detailed_with_token_on_driver(
            green_key,
            procedure_token,
            &scratch.live_values,
            0,
        );

        let is_finish = result.is_finish;
        let is_exit_frame_with_exception = result.is_exit_frame_with_exception;
        // Carried past the finish arm below, which is the one that has none.
        let descr_arc = result.descr_arc.take();
        let guard_value_operand = result.guard_value_operand;
        // See the sibling run loop.
        let descr_owning_key = result.rd_loop_token;
        // llmodel.py grab_exc_value: the pending exception captured at
        // guard failure travels with the GuardFailure outcome so the
        // blackhole resume can seed it (blackhole.py:1794).
        let guard_exc = result.exception.exc_value;
        // compile.py `cpu.get_savedata_ref(deadframe)` — fished here
        // while the CompileResult still owns the word, then handed to
        // `ResumeGuardForcedDescr.handle_fail`. Keep the deadframe
        // until `AllVirtuals.show` so `jf_savedata` stays rooted.
        let savedata = result.savedata;
        let deadframe = result.deadframe.take();

        if is_finish {
            let typed_values = std::mem::take(&mut result.typed_values);
            drop(result);
            Self::restore_trace_vable_ptr_at(recording, saved_vable_ptr);
            self.entry_scratch_out(scratch);
            return DetailedDriverRunOutcome::Finished {
                typed_values,
                via_blackhole: false,
                raw_int_result: self.meta_shared.has_raw_int_finish(),
                is_exit_frame_with_exception,
            };
        }

        let descr_arc = descr_arc.expect("a guard exit carries its descr");

        // compile.py handle_fail / must_compile: single tick+check.
        // Guard-failure: decode from the deadframe after the split, for
        // callers that still take `GuardFailure.raw_values` (eval.rs).
        let fd: &dyn majit_ir::FailDescr = descr_arc
            .as_fail_descr()
            .expect("a guard exit carries a FailDescr");
        let raw_values = deadframe
            .as_ref()
            .map(|frame| self.meta_shared.raw_exit_slots_from_deadframe(frame, fd))
            .unwrap_or_default();
        drop(result);
        let fallback_green_key = majit_backend::descr_owning_green_key(fd).unwrap_or(green_key);
        // Carried off the result — see the sibling run loop.
        let owning_key = descr_owning_key.unwrap_or(fallback_green_key);
        // `warmstate.py execute_assembler` passes this driver's
        // `jitdriver_sd` into `handle_fail`.
        let jitdriver_sd = self.index().unwrap_or(0);
        let (must_compile, owning_key) = self.meta_shared.must_compile_with_owning_key(
            &descr_arc,
            &raw_values,
            guard_value_operand,
            owning_key,
            jitdriver_sd,
        );
        // compile.py AbstractResumeGuardDescr.handle_fail:
        // `must_compile and not stack_almost_full`. `no_bridge_enabled()`
        // and `bridge_fuel_take()` are the two diagnostic opt-outs
        // (`MAJIT_NO_BRIDGE`, `MAJIT_MAX_BRIDGES`). A live outer recording
        // does not block a bridge: compile.py `_trace_and_compile_from_bridge`
        // constructs a new MetaInterp, and `trace_and_compile_from_bridge`
        // parks the reused attempt for that inner walk.
        let should_bridge = must_compile
            && !majit_metainterp::MetaInterp::<S::Meta>::stack_almost_full()
            && !no_bridge_enabled()
            && bridge_fuel_take();

        // Same `@@@GUARD` line the sibling loops emit. Without it this loop —
        // the one pyre reaches — had no per-guard-failure trace at all, so
        // identifying a failing guard meant reading the whole `MAJIT_LOG`
        // stream. `resume_pc` is resolved by the caller here, so report the
        // guard's own coordinates instead.
        if guardlog_enabled() {
            let preview: Vec<i64> = raw_values.iter().take(6).copied().collect();
            eprintln!(
                "@@@GUARD key={} descr=0x{:x} bridge={} nvals={} vals={:?}",
                owning_key,
                majit_ir::descr_identity(&descr_arc),
                should_bridge,
                raw_values.len(),
                preview
            );
        }

        // Return raw guard failure data; state restoration is the caller's
        // handle_fail(). Bridge setup reads the live virtualizable off
        // `state.virtualizable_heap_ptr` (`rebuild_state_after_failure`);
        // blackhole resume uses the deadframe. The `sync_before` seed is
        // this portal entry's local (`warmstate.py maybe_compile_and_run`
        // `*args`) and must not outlive the door.
        Self::restore_trace_vable_ptr_at(recording, saved_vable_ptr);
        // `must_compile` / `raw_exit_slots_from_deadframe` allocate;
        // re-read `jf_guard_exc` (`llmodel.py grab_exc_value`).
        let guard_exc = deadframe
            .as_ref()
            .map(|frame| frame.grab_exc_value().0 as i64)
            .filter(|&exc| exc != 0)
            .unwrap_or(guard_exc);
        self.entry_scratch_out(scratch);
        DetailedDriverRunOutcome::GuardFailure {
            descr_arc,
            should_bridge,
            owning_key,
            raw_values,
            guard_exc,
            savedata,
            deadframe,
        }
    }

    /// Invalidate a compiled loop, forcing fallback to interpretation.
    ///
    /// `cpu.invalidate_loop` runs on the token filed on this driver's
    /// WarmEnterState (`JitDriver::index`). Compile-time
    /// `MetaInterp::invalidate_loop` still reads `get_procedure_token`.
    pub fn invalidate_loop(&mut self, green_key: u64) {
        self.meta_shared
            .invalidate_loop_on_driver(self.index().unwrap_or(0), green_key);
    }

    /// Check whether a compiled loop exists for a given green key.
    ///
    /// `warmstate.py maybe_compile_and_run` is bound on this driver's
    /// WarmEnterState (`JitDriver::index`), not leftover portal slot 0.
    #[inline]
    pub fn has_compiled_loop(&self, green_key: u64) -> bool {
        self.meta_shared
            .entry_procedure_token_on_driver(self.index().unwrap_or(0), green_key)
            .is_some()
    }

    /// [`Self::has_compiled_loop`] with both flag reads removed, so an
    /// amplified arm can price the cell lookup and the `Weak::upgrade`/drop
    /// pair without them. A cost probe with a deliberately weaker answer than
    /// the door's -- see `WarmState::probe_cell_token_upgrades`. Nothing may
    /// route on it.
    #[cfg(feature = "__yield-stage-probe")]
    #[inline]
    pub fn probe_cell_token_upgrades(&self, green_key: u64) -> bool {
        self.attempt().meta.probe_cell_token_upgrades(green_key)
    }

    /// Whether the warm-entry runner can actually execute the code at this
    /// green key. Stronger than `has_compiled_loop`: the token must be this
    /// driver's (`history.py JitCellToken.outermost_jitdriver_sd`) and not a
    /// `compile_tmp_callback` stub (`JC_TEMPORARY`).
    ///
    /// `has_compiled_loop` is true whenever the cell's procedure token has a
    /// compiled backend body (`warmstate.py` gates entry on code
    /// presence). That includes a `compile_tmp_callback` token
    /// (`compile.py compile_tmp_callback`): a CALL_ASSEMBLER fallback stub
    /// with a real body. `warmstate.py maybe_compile_and_run` reads
    /// `JC_TEMPORARY` and counts that cell instead of entering it.
    ///
    /// Gating warm-entry dispatch on this predicate lets a tmp-only cell fall
    /// through to the counter tick / trace-start: the back-edge counter keeps
    /// ticking until the real loop compiles and `redirect_call_assembler`
    /// takes over. Entry bridges (`ResumeFromInterpDescr`,
    /// `compile.py ResumeFromInterpDescr.compile_and_attach`) remain
    /// dispatchable because they carry a non-temporary procedure token.
    ///
    /// No typed twin, and unlike [`Self::has_compiled_loop_for_key`] that is
    /// not a gap: the entry path already resolves at the producer
    /// (`back_edge_internal`, `resolve_cell_key`) — after which this
    /// predicate indexes by that one cell key, so the disagreement a twin
    /// existed to prevent can no longer be expressed. `warmstate::tests::
    /// the_entry_decision_and_the_entry_execution_resolve_through_one_cell_key`
    /// is the pin for that.
    ///
    /// The boolean form of [`Self::runnable_procedure_token`] and defined in
    /// terms of it, so a caller that decides through this predicate and a
    /// caller that runs through the token cannot be answering about different
    /// cells or different tokens.
    #[inline]
    pub fn has_runnable_compiled_loop(&self, green_key: u64) -> bool {
        self.runnable_procedure_token(green_key).is_some()
    }

    /// Portal reds for `confirm_enter_jit(*args)` (`warmspot.py`
    /// `_make_hook_graph(..., onlygreens=False)`). Built only when a hook
    /// is installed; the hook is the only reader.
    fn confirm_enter_jit_reds(&self, state: &mut S, env: &S::Env, target_pc: usize) -> Vec<Value> {
        if self.portal_entry.confirm_enter_jit_ptr.get().is_none() {
            return Vec::new();
        }
        let meta = state.build_meta(target_pc, env);
        state.extract_live_values(&meta)
    }

    /// Green types the packing wrapper uses when a hook is installed.
    /// `greenargs` is the portal spec; without it `jitdriver_sd._green_args_spec`
    /// from `MetaInterpStaticData.jitdrivers_sd` (`warmspot.py`
    /// `make_args_specification`). Falls back to this driver's descriptor
    /// when that table has no slot. Empty when no hook is installed, or
    /// when both sources are missing.
    fn confirm_enter_jit_green_types(
        &self,
        greenargs: Option<(&[i64], &[GreenType])>,
    ) -> Vec<GreenType> {
        if self.portal_entry.confirm_enter_jit_ptr.get().is_none() {
            return Vec::new();
        }
        if let Some((_, types)) = greenargs {
            return types.to_vec();
        }
        self.meta_shared
            .staticdata
            .with_jitdriver_sd(self.index().unwrap_or(0), |jd| jd.green_args_spec())
            .or_else(|| self.descriptor.as_ref().map(|d| d.green_args_spec()))
            .unwrap_or_default()
    }

    /// Runnable-loop predicate for an execution door: the cell/token must
    /// exist, then the warm-state entry policy must allow the transition.
    #[inline]
    fn has_confirmed_runnable_compiled_loop(
        &self,
        green_key: u64,
        live_greens: Option<&[i64]>,
        green_types: &[GreenType],
        reds: &[Value],
    ) -> bool {
        self.has_runnable_compiled_loop(green_key)
            && self.confirm_compiled_entry_for_cell_key(green_key, live_greens, green_types, reds)
    }

    /// The compiled-entry veto for the cell `cell_key` on this driver
    /// ([`crate::warmstate::confirm_compiled_entry`]). No warm state refuses.
    /// The hook runs after the shared warm-state borrow ends: it may release
    /// the GIL or re-enter the JIT.
    fn confirm_compiled_entry_for_cell_key(
        &self,
        cell_key: u64,
        live_greens: Option<&[i64]>,
        green_types: &[GreenType],
        reds: &[Value],
    ) -> bool {
        let jd_no = self.index().unwrap_or(0);
        let hook = match self.meta_shared.warm_state_ref_for_driver(jd_no) {
            Some(warm) => warm.confirm_enter_jit_hook(),
            None => return false,
        };
        let Some(hook) = hook else {
            return true;
        };
        crate::warmstate::confirm_compiled_entry(
            hook,
            live_greens,
            || {
                self.meta_shared
                    .warm_state_ref_for_driver(jd_no)
                    .and_then(|warm| warm.cell_confirm_greens(cell_key))
            },
            green_types,
            reds,
        )
    }

    /// The key half of [`Self::resolved_entry_procedure_token`].
    ///
    /// `warmstate.py maybe_compile_and_run` matches the cell (`get_jitcell`)
    /// before it tests `JC_TRACING` or reads `get_procedure_token()`.
    /// [`Self::resolve_cell_key`] is that match; this is the same answer in
    /// the `greenargs` shape the token reader takes. A caller with no
    /// structured greens (`greenargs` is `None`) is the identity lookup
    /// [`MetaInterp::resolve_cell_key_on_driver`] already has.
    #[inline]
    pub fn resolved_entry_cell_key(
        &self,
        green_key_hash: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
    ) -> u64 {
        match greenargs {
            Some((values, types)) => {
                self.resolve_cell_key_with_greenargs(green_key_hash, values, types)
            }
            None => self.meta_shared.resolve_cell_key_on_driver(
                self.index().unwrap_or(0),
                green_key_hash,
                None,
            ),
        }
    }

    /// Token half of [`Self::resolved_entry_procedure_token`] for a key
    /// already produced by [`Self::resolved_entry_cell_key`].
    ///
    /// `warmstate.py maybe_compile_and_run` reads `get_procedure_token()`
    /// on the cell `get_jitcell` returned. The `has_compiled_code` filter
    /// is the one [`MetaInterp::resolved_entry_procedure_token_on_driver`]
    /// applies.
    #[inline]
    pub fn entry_procedure_token_for_cell_key(
        &self,
        cell_key: u64,
    ) -> Option<std::sync::Arc<majit_backend::JitCellToken>> {
        self.meta_shared
            .warm_state_ref_for_driver(self.index().unwrap_or(0))
            .and_then(|warm| warm.cell_procedure_token(cell_key))
            .filter(|token| token.has_compiled_code())
    }

    /// [`Self::resolve_cell_key`] and the whole CELL-OWNED half of
    /// [`Self::runnable_procedure_token`] from one walk of the cell chain.
    ///
    /// The pair is what a door holding a raw bucket hash asks: which cell do my
    /// greens own, and does that cell have code that may be entered. Asked
    /// separately they walked the chain three times for the same cell — once to
    /// resolve, once to read the token, once for `JC_TEMPORARY` — see
    /// [`MetaInterp::resolved_entry_procedure_token`]. The answer is identical
    /// to resolving first and then asking; this only stops paying for the
    /// repeats.
    ///
    /// `JC_TEMPORARY` is part of the answer because a `compile_tmp_callback`
    /// token has a body and must not be entered as the loop it displaced,
    /// matching the flag-first branch of
    /// `WarmEnterState.maybe_compile_and_run`.
    ///
    /// The resolved key travels back so the caller can take it: a door that
    /// goes on to run enters the token, and a door that declines is answered
    /// by the walk alone.
    ///
    /// `greenargs` is `*greenargs` already in hand
    /// (`JitCell.comparekey(*greenargs2)`). Comparison never builds a
    /// `GreenKey`. A unique-hash occupant is still accepted only after
    /// `comparekey` matches.
    #[inline]
    pub fn resolved_entry_procedure_token(
        &self,
        green_key_hash: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
    ) -> (u64, Option<std::sync::Arc<majit_backend::JitCellToken>>) {
        self.meta_shared.resolved_entry_procedure_token_on_driver(
            self.index().unwrap_or(0),
            green_key_hash,
            greenargs,
        )
    }

    /// The token [`Self::has_runnable_compiled_loop`] says yes about, handed
    /// back so a door can carry it into the run instead of resolving the cell a
    /// second time.
    ///
    /// `warmstate.py` reads `procedure_token = cell.get_procedure_token()`
    /// once and `maybe_compile_and_run` carries that object out through
    /// `raise EnterJitAssembler(procedure_token, *execute_args)`; the
    /// executor never asks the cell again. This is the reader that makes
    /// the same carry expressible for a caller outside this crate.
    ///
    /// `entry_procedure_token_on_driver` IS the `has_compiled_loop` half —
    /// that predicate is defined as this token being present, not merely as
    /// something equivalent to it — so binding the token subsumes the
    /// code-presence half exactly. The remaining filters are the cell-owned
    /// `JC_TEMPORARY` flag (`compile.py compile_tmp_callback`) and the
    /// token's `outermost_jitdriver_index` matching this driver
    /// (`history.py JitCellToken.outermost_jitdriver_sd`).
    ///
    /// `warmstate.py maybe_compile_and_run` is bound on this driver's
    /// WarmEnterState (`JitDriver::index`), not leftover portal slot 0.
    ///
    /// `green_key` must already name one cell — see [`Self::resolve_cell_key`],
    /// whose result is what a door should ask this with. A raw bucket hash
    /// answers for whichever cell heads the bucket.
    #[inline]
    pub fn runnable_procedure_token(
        &self,
        green_key: u64,
    ) -> Option<std::sync::Arc<majit_backend::JitCellToken>> {
        let jd_no = self.index().unwrap_or(0);
        self.meta_shared
            .entry_procedure_token_on_driver(jd_no, green_key)
            .filter(|token| {
                !self
                    .meta_shared
                    .warm_state_ref_for_driver(jd_no)
                    .is_some_and(|warm| warm.procedure_token_is_temporary(green_key))
                    && token.outermost_jitdriver_index == Some(jd_no)
            })
    }

    /// The back-edge door's whole answer, from one walk of the cell chain.
    ///
    /// `resolved` is the one `JitCell.get_jitcell` / `lookup_chain` walk
    /// [`Self::resolve_jit_cell`] already did.
    ///
    /// `warmstate.py maybe_compile_and_run` with `increment_threshold` is
    /// bound on this driver's WarmEnterState (`JitDriver::index`).
    #[inline]
    pub fn maybe_compile_and_run_step(
        &mut self,
        resolved: ResolvedJitCell,
        code_slot: usize,
        pc: usize,
        reds: &[Value],
    ) -> (
        crate::warmstate::HotResult,
        u64,
        Option<std::sync::Arc<majit_backend::JitCellToken>>,
    ) {
        self.meta_shared.maybe_compile_and_run_step_on_driver(
            self.index().unwrap_or(0),
            resolved,
            code_slot,
            pc,
            reds,
        )
    }

    /// `warmstate.py maybe_compile_and_run` on `jitdriver_sd.warmstate` for
    /// `jd_no`. WarmEnterState is shared; this does not mint a MetaInterp.
    #[inline]
    pub fn maybe_compile_and_run_step_on_driver(
        &mut self,
        jd_no: usize,
        resolved: ResolvedJitCell,
        code_slot: usize,
        pc: usize,
        reds: &[Value],
    ) -> (
        crate::warmstate::HotResult,
        u64,
        Option<std::sync::Arc<majit_backend::JitCellToken>>,
    ) {
        self.meta_shared
            .maybe_compile_and_run_step_on_driver(jd_no, resolved, code_slot, pc, reds)
    }

    /// The function-entry door's whole answer, from one walk of the cell chain.
    ///
    /// `resolved` is the one `JitCell.get_jitcell` / `lookup_chain` walk
    /// [`Self::resolve_jit_cell`] already did. `green_key_hash` on
    /// that value reconstructs structured greens only when the optional veto
    /// is installed.
    ///
    /// `warmstate.py maybe_compile_and_run` with
    /// `increment_function_threshold` is bound on this driver's
    /// WarmEnterState (`JitDriver::index`).
    pub fn function_entry_step(
        &mut self,
        resolved: ResolvedJitCell,
        code_slot: usize,
        pc: usize,
        reds: &[Value],
    ) -> FunctionEntryStep {
        self.meta_shared.function_entry_step_on_driver(
            self.index().unwrap_or(0),
            resolved,
            code_slot,
            pc,
            None,
            reds,
        )
    }

    /// `warmstate.py maybe_compile_and_run` with
    /// `increment_function_threshold` on `jitdriver_sd.warmstate` for
    /// `jd_no`. WarmEnterState is shared; this does not mint a MetaInterp.
    #[inline]
    pub fn function_entry_step_on_driver(
        &mut self,
        jd_no: usize,
        resolved: ResolvedJitCell,
        code_slot: usize,
        pc: usize,
        greenargs: Option<(&[i64], &[majit_ir::GreenType])>,
        reds: &[Value],
    ) -> FunctionEntryStep {
        self.meta_shared
            .function_entry_step_on_driver(jd_no, resolved, code_slot, pc, greenargs, reds)
    }

    /// `warmspot.py` `ll_portal_runner`: maybe enter from the function's start.
    ///
    /// `maybe_compile_and_run(increment_function_threshold, *args)` then the
    /// interpreter. A runnable procedure token is entered through
    /// [`Self::back_edge_resolved`] so FINISH, deopt and blackhole resume are
    /// the same as a back-edge run. A counter hit arms tracing at `target_pc`
    /// via [`Self::force_start_tracing`] and returns `None` so the caller
    /// falls into the interpreter; the next merge point records.
    ///
    /// Returns `Some(resume_pc)` only when compiled code ran and left a
    /// resume point. FINISH is published on the same latch as
    /// [`Self::back_edge`].
    ///
    /// Not `#[cold]`: this is the interpreter's per-call door, and the
    /// empty-chain arm (`warmstate.py` with
    /// `increment_function_threshold`) is the common path. Compiled-entry
    /// / tracing-start / chained-resolve bodies stay in
    /// `function_entry_internal`, which is `#[inline(never)]` so they do
    /// not land in the portal.
    #[inline]
    pub fn function_entry_structured<G: majit_ir::GreenSpec>(
        &mut self,
        green_key_hash: u64,
        green_values: &[i64],
        green_spec: G,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        caller_pin_save: Option<usize>,
    ) -> Option<usize> {
        match self.function_entry_runner_inner(
            green_key_hash,
            green_values,
            green_spec,
            target_pc,
            state,
            env,
            caller_pin_save,
        ) {
            FunctionEntryRunner::Finished(value) => {
                self.attempt().meta.back_edge_finish_word = Some(value);
                Some(target_pc)
            }
            FunctionEntryRunner::Resume(pc) => Some(pc),
            FunctionEntryRunner::Run => None,
        }
    }

    /// `warmspot.py ll_portal_runner`: the door in front of the portal body.
    ///
    /// Same decisions as [`Self::function_entry_structured`]. The raw compiled
    /// fast path (`warmstate.py execute_assembler`,
    /// `DoneWithThisFrameDescrInt` / `DoneWithThisFrameDescrRef`) returns
    /// [`FunctionEntryRunner::Finished`] and does not write
    /// `back_edge_finish_word`. Tracing, blackhole, the general case and the
    /// typed entry still publish that latch; the runner drains it the way the
    /// inline door does.
    #[inline]
    pub fn function_entry_runner<G: majit_ir::GreenSpec>(
        &mut self,
        green_key_hash: u64,
        green_values: &[i64],
        green_spec: G,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        caller_pin_save: Option<usize>,
    ) -> FunctionEntryRunner {
        self.function_entry_runner_inner(
            green_key_hash,
            green_values,
            green_spec,
            target_pc,
            state,
            env,
            caller_pin_save,
        )
    }

    #[inline]
    fn function_entry_runner_inner<G: majit_ir::GreenSpec>(
        &mut self,
        green_key_hash: u64,
        green_values: &[i64],
        green_spec: G,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        caller_pin_save: Option<usize>,
    ) -> FunctionEntryRunner {
        // `green_uhash_step` / `id_or_identityhash` may collect. The
        // caller's `GreenRefPin` outlives that hash; reload the
        // forwarded wrapper from it (`gctransform/shadowstack.py`).
        let pin = door_ref_pin(state, green_values, G::TYPES, caller_pin_save);
        let mut live = majit_ir::GreenKey::from_greenargs(green_values, G::TYPES);
        pin.reload(&mut live);
        // `warmspot.py ll_portal_runner` enters once per portal call. A
        // prior call's Finish may leave `back_edge_finish_word` /
        // `single_pass_finish` standing when the runner drained one latch
        // and not the other. The next door's `take_back_edge_finish_*`
        // would then return that call's resultbox.
        self.clear_finish_latches();
        pin.reload(&mut live);
        // The raw fast path writes the word here instead of
        // `back_edge_finish_word`, so `execute_assembler`'s register return
        // shape stays intact (`Done(Option<usize>)` still fits one word).
        let mut direct_word = None;
        let entry = self.enter_compiled_function_entry(
            green_key_hash,
            live.values.as_slice(),
            green_spec,
            target_pc,
            state,
            env,
            &mut direct_word,
        );
        if let Some(value) = direct_word {
            return FunctionEntryRunner::Finished(value);
        }
        match entry {
            SteadyCompiledEntry::Done(Some(pc)) => return FunctionEntryRunner::Resume(pc),
            SteadyCompiledEntry::Done(None) => return FunctionEntryRunner::Run,
            SteadyCompiledEntry::Miss => {}
        }
        pin.reload(&mut live);
        if let Some(handled) = self.try_function_entry_cold_tick(
            green_key_hash,
            live.values.as_slice(),
            green_spec,
            target_pc,
            state,
            env,
            caller_pin_save,
        ) {
            return map_runner_resume(handled);
        }
        pin.reload(&mut live);
        map_runner_resume(self.function_entry_internal(
            green_key_hash,
            live.values.as_slice(),
            G::TYPES,
            target_pc,
            state,
            env,
            false,
            caller_pin_save,
            None,
        ))
    }

    /// Sole compiled cell for `hash`, when no confirm hook is installed.
    ///
    /// `increment_function_threshold == 0` ("jit is off") returns before the
    /// lookup, as `maybe_compile_and_run` does.
    ///
    /// `warmstate.py maybe_compile_and_run` is a closure over
    /// `jitcounter = self.warmrunnerdesc.jitcounter` and
    /// `confirm_enter_jit`; it does `cell = jitcounter.lookup_chain(hash)`
    /// then `isinstance(cell, JitCell)` (`cell.jitdriver_sd` of this
    /// driver). Tracing / temporary flags decline. A confirm hook stays
    /// on the occupied door.
    ///
    /// ```python
    /// cell = jitcounter.lookup_chain(hash)
    /// while cell is not None:
    ///     if isinstance(cell, JitCell) and cell.comparekey(*greenargs):
    ///         break    # found
    ///     cell = cell.next
    /// else:
    ///     ... # not found: tick / return
    /// if cell.flags & (JC_TRACING | JC_TEMPORARY):
    ///     return
    /// procedure_token = cell.get_procedure_token()
    /// ```
    #[inline(always)]
    fn compiled_function_token<G: majit_ir::GreenSpec>(
        &self,
        hash: u64,
        green_values: &[i64],
        green_spec: G,
    ) -> Option<(u64, std::sync::Arc<majit_backend::JitCellToken>)> {
        let _ = green_spec;
        let entry = &self.portal_entry;
        if self
            .meta_shared
            .warm_state_ref_for_driver(entry.jd_index)
            .is_some_and(|warm| warm.function_entry_jit_is_off())
        {
            return None;
        }
        if entry.confirm_enter_jit_ptr.get().is_some() {
            return None;
        }
        let cell = self.matched_function_entry_cell(hash, green_values, G::TYPES)?;
        let (cell_key, token) = Self::found_cell_entry(&cell)?;
        if !token.has_compiled_code() {
            return None;
        }
        Some((cell_key, token))
    }

    /// `maybe_compile_and_run`'s `lookup_chain` walk: `isinstance(cell, JitCell)`
    /// (`cell.jitdriver_sd`) then `comparekey(*greenargs)`. Flags and the
    /// procedure token are not read here.
    #[inline(always)]
    fn matched_function_entry_cell(
        &self,
        hash: u64,
        green_values: &[i64],
        green_types: &[GreenType],
    ) -> Option<std::rc::Rc<BaseJitCell>> {
        let jd_index = self.portal_entry.jd_index;
        // `maybe_compile_and_run` reads `warmrunnerdesc.jitcounter`
        // (`MetaInterpStaticData.jitcounter`), not
        // `jitdrivers_sd[jd_no].warmstate`.
        let head = self.meta_shared.staticdata.jitcounter.lookup_chain(hash)?;
        if head.jitdriver_sd == jd_index && head.comparekey(green_values, green_types) {
            return Some(std::rc::Rc::clone(&*head));
        }
        let next = head.next.borrow().clone()?;
        drop(head);
        self.compiled_function_token_chain(next, green_values, green_types)
    }

    #[inline(always)]
    fn found_cell_entry(
        cell: &BaseJitCell,
    ) -> Option<(u64, std::sync::Arc<majit_backend::JitCellToken>)> {
        let token = WarmEnterState::cell_entry_procedure_token(cell)?;
        Some((cell.cell_key.get()?, token))
    }

    /// `maybe_compile_and_run`'s `cell = cell.next` walk after the head missed
    /// `isinstance` / `comparekey(*greenargs)`.
    #[cold]
    #[inline(never)]
    fn compiled_function_token_chain(
        &self,
        next: std::rc::Rc<BaseJitCell>,
        green_values: &[i64],
        green_types: &[GreenType],
    ) -> Option<std::rc::Rc<BaseJitCell>> {
        let jd_index = self.portal_entry.jd_index;
        let mut cell = Some(next);
        while let Some(c) = cell {
            if c.jitdriver_sd == jd_index && c.comparekey(green_values, green_types) {
                return Some(c);
            }
            cell = c.next.borrow().clone();
        }
        None
    }

    /// `warmstate.py maybe_compile_and_run` then `execute_assembler` for a
    /// compiled function-entry token.
    ///
    /// Reds are unspecialized into the driver's scratch (`:503-511`) and the
    /// assembler runs. `execute_assembler` passes those reds straight to
    /// `func_execute_token`. When `vinfo is not None` the only per-entry
    /// touch is `vinfo.clear_vable_token(args[index_of_virtualizable])`;
    /// `index_of_virtualizable` is the value `make_virtualizable_infos`
    /// stored on the driver.
    #[inline(never)]
    fn enter_compiled_function_entry<G: majit_ir::GreenSpec>(
        &mut self,
        green_key_hash: u64,
        green_values: &[i64],
        green_spec: G,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        direct_word: &mut Option<i64>,
    ) -> SteadyCompiledEntry {
        let Some((cell_key, token)) =
            self.compiled_function_token(green_key_hash, green_values, green_spec)
        else {
            return SteadyCompiledEntry::Miss;
        };
        if !state.can_trace() {
            return self.enter_compiled_cannot_trace();
        }
        let mut scratch = self.take_entry_scratch_raw();
        // `warmstate.py maybe_compile_and_run` unspecializes reds to words and
        // `llmodel.py execute_token` stores them by the token's kinds. A state
        // that cannot produce the words takes the typed entry below.
        let raw_entry = state.fill_entry_raw_reds(&mut scratch.raw);
        if !raw_entry {
            return self
                .enter_compiled_typed_entry(cell_key, token, target_pc, state, env, scratch);
        }
        // `execute_assembler` receives the unspecialized reds.
        // `patch_new_loop_to_load_virtualizable_fields` truncates the
        // loop's inputargs to that prefix, so a patched entry's
        // `inputarg_types` match the reds already filled. A longer list was
        // not patched and still needs the extension in `back_edge_resolved`,
        // which reads typed reds.
        let have = scratch.raw.len();
        if token.inputarg_types().len() > have {
            return self
                .enter_compiled_unpatched_reds(cell_key, token, target_pc, state, env, scratch);
        }
        // `warmstate.py execute_assembler`: `if vinfo is not None:
        // virtualizable = args[index_of_virtualizable];
        // vinfo.clear_vable_token(virtualizable)`. Nothing else — no
        // descriptor walk, no field export.
        self.clear_entry_vable_token_raw(&scratch.raw);
        if self.meta_shared.has_on_compiled_entry() {
            self.enter_compiled_entry_hook(cell_key, target_pc);
        }
        // `warmstate.py execute_assembler` selects the poll from
        // `jitdriver_sd.result_type`. Int portals keep `poll_raw_int_finish_raw`.
        let polled = if self.meta_shared.result_type == Type::Ref {
            self.meta_shared
                .poll_raw_ref_finish_raw(&token, cell_key, &scratch.raw)
                .map(|addr| addr as i64)
        } else {
            self.meta_shared
                .poll_raw_int_finish_raw(&token, cell_key, &scratch.raw)
        };
        match polled {
            Ok(value) => {
                self.entry_scratch_out(scratch);
                self.meta_shared.back_edge_finish = None;
                // The thread's innermost attempt can belong to another
                // jitdriver, whose `TraceAttempt` has another layout; clear
                // only this driver's own.
                let own = self.current_attempt_ptr_or_null();
                if !own.is_null() {
                    unsafe {
                        (*own).meta.back_edge_finish = None;
                    }
                }
                // `ll_portal_runner` returns `execute_assembler`'s fast-path word
                // without the latch.
                *direct_word = Some(value);
                SteadyCompiledEntry::Done(None)
            }
            Err(frame) => {
                self.enter_compiled_handle_fail(cell_key, target_pc, state, env, scratch, frame)
            }
        }
    }

    /// `can_trace` declined the compiled entry. The interpreter continues.
    #[cold]
    #[inline(never)]
    fn enter_compiled_cannot_trace(&mut self) -> SteadyCompiledEntry {
        SteadyCompiledEntry::Done(None)
    }

    /// `hooks.on_compiled_entry`, when one is installed.
    #[cold]
    #[inline(never)]
    fn enter_compiled_entry_hook(&self, cell_key: u64, target_pc: usize) {
        self.attempt()
            .meta
            .fire_on_compiled_entry(cell_key, target_pc);
    }

    /// Typed reds: `fill_entry_raw_reds` declined, so `execute_assembler`'s
    /// word path does not apply. Meta is read only when the reds or
    /// `is_compatible` need it; then the same `clear_vable_token`, hook,
    /// `poll_raw_int_finish` and finish latches as the raw path.
    #[cold]
    #[inline(never)]
    fn enter_compiled_typed_entry(
        &mut self,
        cell_key: u64,
        token: std::sync::Arc<majit_backend::JitCellToken>,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        mut scratch: Box<EntryScratch>,
    ) -> SteadyCompiledEntry {
        scratch.clear_typed();
        // `warmstate.py execute_assembler` does not look up a stored meta.
        // The cell already holds the procedure token. A fill that declined
        // still builds meta from the live state so `is_compatible` can run.
        let live_meta;
        let compatible = if state.fill_entry_reds_without_meta(&mut scratch.live_values) {
            true
        } else {
            live_meta = state.build_meta(target_pc, env);
            let compatible = state.is_compatible(&live_meta);
            if compatible {
                state.extract_live_values_into(
                    &live_meta,
                    &mut scratch.live_values,
                    &mut scratch.raw,
                    &mut scratch.types,
                );
            }
            compatible
        };
        if !compatible {
            self.entry_scratch_out(scratch);
            self.invalidate_loop(cell_key);
            return SteadyCompiledEntry::Done(None);
        }
        // Same inputarg-length test as the raw path. This arm did not fill
        // raw words, so `have` is the typed red count. A longer
        // `inputarg_types` list was not patched. `back_edge_resolved` fills
        // the reds again through `extract_live_values_into`.
        let have = scratch.live_values.len();
        if token.inputarg_types().len() > have {
            self.entry_scratch_out(scratch);
            return SteadyCompiledEntry::Done(
                self.back_edge_resolved(cell_key, token, None, target_pc, state, env, || {})
                    .and_then(|resume| self.resume_pc_recycling(resume)),
            );
        }
        self.clear_entry_vable_token(&scratch.live_values);
        self.attempt()
            .meta
            .fire_on_compiled_entry(cell_key, target_pc);
        let polled = if self.attempt().meta.result_type == Type::Ref {
            self.attempt()
                .meta
                .poll_raw_ref_finish(&token, cell_key, &scratch.live_values)
                .map(|addr| addr as i64)
        } else {
            self.attempt()
                .meta
                .poll_raw_int_finish(&token, cell_key, &scratch.live_values)
        };
        match polled {
            Ok(value) => {
                self.entry_scratch_out(scratch);
                self.attempt().meta.back_edge_finish = None;
                self.attempt().meta.back_edge_finish_word = Some(value);
                SteadyCompiledEntry::Done(Some(target_pc))
            }
            Err(frame) => {
                self.enter_compiled_handle_fail(cell_key, target_pc, state, env, scratch, frame)
            }
        }
    }

    /// `inputarg_types` is longer than the unspecialized reds.
    ///
    /// The loop was not patched down to that prefix, so
    /// `back_edge_resolved` extends the typed reds. The discarded fill is
    /// the same call the raw arm made before handing the token on.
    #[cold]
    #[inline(never)]
    fn enter_compiled_unpatched_reds(
        &mut self,
        cell_key: u64,
        token: std::sync::Arc<majit_backend::JitCellToken>,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        mut scratch: Box<EntryScratch>,
    ) -> SteadyCompiledEntry {
        scratch.clear_typed();
        let _ = state.fill_entry_reds_without_meta(&mut scratch.live_values);
        self.entry_scratch_out(scratch);
        SteadyCompiledEntry::Done(
            self.back_edge_resolved(cell_key, token, None, target_pc, state, env, || {})
                .and_then(|resume| self.resume_pc_recycling(resume)),
        )
    }

    /// `poll_raw_int_finish` / `poll_raw_int_finish_raw` returned `Err`.
    ///
    /// The trace already ran; the deadframe is the `Err` value.
    /// `execute_assembler` then takes `fail_descr.handle_fail` via
    /// [`Self::dispatch_handle_fail`].
    #[cold]
    #[inline(never)]
    fn enter_compiled_handle_fail(
        &mut self,
        cell_key: u64,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        scratch: Box<EntryScratch>,
        frame: majit_backend::DeadFrame,
    ) -> SteadyCompiledEntry {
        self.entry_scratch_out(scratch);
        let live_meta = state.build_meta(target_pc, env);
        // This entry did not capture a recording-context frame: the
        // compiled call already returned, and the caller had no saved
        // local. Absent, not a present null — restore clears lengths
        // only in that case.
        let saved_vable = SavedVablePtr::absent();
        SteadyCompiledEntry::Done(
            self.dispatch_handle_fail(
                cell_key,
                target_pc,
                state,
                env,
                frame,
                &live_meta,
                None,
                0,
                portal_rca_enabled(),
                &saved_vable,
            )
            .and_then(|resume| self.resume_pc_recycling(resume)),
        )
    }

    /// `execute_assembler`'s `vinfo.clear_vable_token(args[index_of_virtualizable])`.
    ///
    /// The index is [`JitDriverStaticData::index_of_virtualizable`], fixed
    /// when the driver is set up (`warmspot.py make_virtualizable_infos`).
    /// The red at that slot is the virtualizable pointer. No `Arc` clone
    /// and no allocation: the info is the one already on the metainterp.
    fn clear_entry_vable_token(&self, live_values: &[Value]) {
        let Some(descriptor) = self.descriptor.as_ref() else {
            return;
        };
        let index = descriptor.index_of_virtualizable;
        if index < 0 {
            return;
        }
        let Some(info) = self.this_driver_virtualizable_info() else {
            return;
        };
        let Some(Value::Ref(majit_ir::GcRef(addr))) = live_values.get(index as usize) else {
            return;
        };
        if *addr == 0 {
            return;
        }
        unsafe {
            crate::virtualizable::bh_clear_vable_token(&info, *addr as *mut u8);
        }
    }

    /// [`Self::clear_entry_vable_token`] for an `unspecialize_value` word.
    ///
    /// The word at `index_of_virtualizable` is the virtualizable address
    /// (`warmstate.py execute_assembler` `args[index_of_virtualizable]`).
    ///
    /// A zero `vable_token` is the steady entry (`virtualizable.py
    /// clear_vable_token`). Forcing a live token is
    /// [`Self::force_entry_vable_token_raw`].
    #[inline]
    fn clear_entry_vable_token_raw(&self, raw: &[i64]) {
        let Some(descriptor) = self.descriptor.as_ref() else {
            return;
        };
        let index = descriptor.index_of_virtualizable;
        if index < 0 {
            return;
        }
        let Some(info) = self.this_driver_virtualizable_info() else {
            return;
        };
        let Some(&word) = raw.get(index as usize) else {
            return;
        };
        if word == 0 || !info.has_vable_token() {
            return;
        }
        let token = unsafe {
            let obj = word as usize as *mut u8;
            *(obj.add(info.token_offset) as *const usize)
        };
        if token == 0 {
            return;
        }
        self.force_entry_vable_token_raw(&info, word as usize as *mut u8);
    }

    /// `virtualizable.py clear_vable_token` when the token is live:
    /// `force_now`, then the token is clear.
    #[cold]
    #[inline(never)]
    fn force_entry_vable_token_raw(
        &self,
        info: &crate::virtualizable::VirtualizableInfo,
        obj: *mut u8,
    ) {
        unsafe {
            crate::virtualizable::bh_clear_vable_token(info, obj);
        }
    }

    /// `warmstate.py maybe_compile_and_run` with `increment_function_threshold`:
    /// one `lookup_chain` walk, then `isinstance` / `comparekey(*greenargs)`.
    /// A matched runnable token is entered here. A matched cell that is not
    /// runnable continues into `function_entry_internal` with that cell. A
    /// miss ticks `hash` (`tick_function_entry_empty_chain`); overflow is
    /// `already_ticked` with `ResolvedJitCell::miss(hash)`.
    ///
    /// A `confirm_enter_jit` hook is the `compiled_function_token` early-out:
    /// this path does not enter assembler, and the occupied door confirms.
    ///
    /// `Some(resume)` means this IS that cold case — including `Some(None)`
    /// when the tick did not overflow. A True tick is already consumed here
    /// and is handed to `function_entry_internal` as `already_ticked` so
    /// [`crate::warmstate::WarmEnterState::function_entry_step`] does not
    /// increment a second time.
    #[inline(always)]
    fn try_function_entry_cold_tick<G: majit_ir::GreenSpec>(
        &mut self,
        green_key_hash: u64,
        green_values: &[i64],
        green_spec: G,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        caller_pin_save: Option<usize>,
    ) -> Option<Option<usize>> {
        let _ = green_spec;
        if self.portal_entry.confirm_enter_jit_ptr.get().is_some() {
            return None;
        }
        if let Some(cell) = self.matched_function_entry_cell(green_key_hash, green_values, G::TYPES)
        {
            if let Some((cell_key, token)) = Self::found_cell_entry(&cell)
                && token.has_compiled_code()
            {
                return Some(
                    self.back_edge_resolved(cell_key, token, None, target_pc, state, env, || {})
                        .and_then(|resume| self.resume_pc_recycling(resume)),
                );
            }
            // Matched, not a runnable token: JC_TRACING / JC_TEMPORARY /
            // JC_DONT_TRACE_HERE / a dead token stay on the occupied door
            // (`maybe_compile_and_run` after the comparekey match). Slots
            // 23/65/66 live on `function_entry_step` of that cell.
            return Some(self.function_entry_internal(
                green_key_hash,
                green_values,
                G::TYPES,
                target_pc,
                state,
                env,
                false,
                caller_pin_save,
                Some(ResolvedJitCell::matched(cell, green_key_hash)),
            ));
        }
        if self
            .attempt()
            .meta
            .warm_state_for_driver(self.index().unwrap_or(0))
            .tick_function_entry_empty_chain(green_key_hash)
        {
            return Some(self.function_entry_internal(
                green_key_hash,
                green_values,
                G::TYPES,
                target_pc,
                state,
                env,
                true,
                caller_pin_save,
                Some(ResolvedJitCell::miss(green_key_hash)),
            ));
        }
        Some(None)
    }

    /// Occupied / overflow half of [`Self::function_entry_structured`].
    ///
    /// `already_ticked` is the empty-chain overflow: the counter already
    /// returned True, so this skips [`Self::function_entry_step`] (which
    /// would tick again) and takes the Proceed arm. RunCompiled, chained
    /// `resolve_jit_cell`, confirm + decay + `stack_almost_full` +
    /// `force_start_tracing` all stay here.
    ///
    /// `already_resolved` is the cell the caller's one `lookup_chain` /
    /// `comparekey` walk already named (`ResolvedJitCell::miss` on a
    /// cold overflow). `None` walks here (`confirm_enter_jit` veto).
    ///
    /// `FunctionEntryStep::Proceed` is `warmstate.py bound_reached`:
    /// `confirm_enter_jit` first (no side effects on a refusal), then
    /// `decay_all_counters`, then `stack_almost_full`, then the mark.
    #[inline(never)]
    fn function_entry_internal(
        &mut self,
        green_key_hash: u64,
        green_values: &[i64],
        green_types: &[GreenType],
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        already_ticked: bool,
        caller_pin_save: Option<usize>,
        already_resolved: Option<ResolvedJitCell>,
    ) -> Option<usize> {
        let pin = door_ref_pin(state, green_values, green_types, caller_pin_save);
        let mut live = majit_ir::GreenKey::from_greenargs(green_values, green_types);
        pin.reload(&mut live);
        let resolved = match already_resolved {
            Some(resolved) => resolved,
            None => self.resolve_jit_cell(
                green_key_hash,
                live.values.as_slice(),
                live.types.as_slice(),
            ),
        };
        let matched = Some(resolved.clone());
        let cell_key = resolved.cell_key().unwrap_or(resolved.hash);
        pin.reload(&mut live);
        let step = if already_ticked {
            FunctionEntryStep::Proceed
        } else {
            let confirm_reds = self.confirm_enter_jit_reds(state, env, target_pc);
            pin.reload(&mut live);
            self.attempt().meta.function_entry_step_on_driver(
                self.index().unwrap_or(0),
                resolved,
                pin.save(),
                target_pc,
                Some((live.values.as_slice(), live.types.as_slice())),
                &confirm_reds,
            )
        };
        match step {
            FunctionEntryStep::RunCompiled(token) => self
                .run_confirmed_entry(cell_key, token, target_pc, state, env)
                .and_then(|resume| self.resume_pc_recycling(resume)),
            FunctionEntryStep::Proceed => {
                if !state.can_trace() {
                    return None;
                }
                // warmstate.py bound_reached steps 1-3, then 4-5.
                // A refusal has no side effects. The RunCompiled confirm
                // (before EnterJitAssembler) lives in function_entry_step.
                let confirm_reds = self.confirm_enter_jit_reds(state, env, target_pc);
                pin.reload(&mut live);
                let jd_no = self.index().unwrap_or(0);
                if !self.bound_reached_prelude(jd_no, &live.values, &live.types, &confirm_reds) {
                    return None;
                }
                pin.reload(&mut live);
                // `function_entry_step` already ticked. Incremental drivers
                // have no `NestedTraceGuard`; `MetaInterp::force_start_tracing`
                // refuses the start when an outer attempt is live.
                self.force_start_tracing_with_cell(
                    cell_key,
                    Some((live.values.as_slice(), live.types.as_slice())),
                    pin.save(),
                    target_pc,
                    state,
                    env,
                    matched,
                );
                None
            }
            FunctionEntryStep::NotHot => None,
        }
    }

    /// Turn the raw green-key hash a door arrives with into the key that names
    /// exactly one cell, so the door's decision, its token read and the run it
    /// hands them to are all about that one cell.
    ///
    /// `warmstate.py maybe_compile_and_run` matches greens on this driver's
    /// WarmEnterState (`JitDriver::index`).
    ///
    /// The producer-side half of `MetaInterp::resolve_cell_key`, exposed
    /// because a door outside this crate carries the same obligation as the one
    /// inside it: `warmstate.py` matches the greens with `comparekey`
    /// before `:483` reads anything off the cell. A door that decides on a bare
    /// hash and hands that hash on has matched nothing, and on a chained bucket
    /// can decide about one cell and run another's code.
    ///
    /// `make_green_key` is `JitCell.get_jitcell`'s `*greenargs`: the unique
    /// occupant is still accepted only after `comparekey`.
    #[cfg(test)]
    #[inline]
    pub fn resolve_cell_key(
        &self,
        green_key_hash: u64,
        make_green_key: impl Fn() -> GreenKey,
    ) -> u64 {
        self.meta_shared.resolve_cell_key_on_driver(
            self.index().unwrap_or(0),
            green_key_hash,
            Some(&make_green_key),
        )
    }

    /// [`Self::resolve_cell_key`] for a door that holds the greens:
    /// `JitCell.get_jitcell(*greenargs)` compares them in place.
    #[inline]
    pub fn resolve_cell_key_with_greenargs(
        &self,
        green_key_hash: u64,
        greenargs: &[i64],
        types: &[majit_ir::GreenType],
    ) -> u64 {
        self.meta_shared.resolve_cell_key_with_greenargs_on_driver(
            self.index().unwrap_or(0),
            green_key_hash,
            greenargs,
            types,
        )
    }

    /// `JitCell.get_jitcell(*greenargs)` for a `maybe_compile_and_run` door.
    /// A miss is `None`, not the raw hash standing in as a cell key.
    #[inline]
    pub fn resolve_jit_cell(
        &self,
        green_key_hash: u64,
        greenargs: &[i64],
        types: &[majit_ir::GreenType],
    ) -> ResolvedJitCell {
        self.meta_shared.resolve_jit_cell_on_driver(
            self.index().unwrap_or(0),
            green_key_hash,
            greenargs,
            types,
        )
    }

    /// Typed twin of [`Self::has_compiled_loop`], and the shape upstream
    /// actually has: `warmstate.py maybe_compile_and_run` walks the bucket and
    /// tests `comparekey(*greenargs)` before deciding anything, and only then
    /// reads `cell.get_procedure_token()` and gates on it. The hash form has
    /// no upstream counterpart at all — a bare bucket hash can answer for
    /// whichever cell holds it — so this is the reader to ask wherever the
    /// typed key is in scope at the decision point.
    ///
    /// Bound on this driver's WarmEnterState (`JitDriver::index`), not leftover
    /// portal slot 0.
    ///
    /// Kept as the typed reader API even though its only callers today are
    /// tests: `the_typed_entry_predicate_reads_the_keys_own_cell_not_the_bucket_head`
    /// is what pins the hash/typed disagreement the entry path resolves away,
    /// and a chained bucket is the only state in which the two can differ.
    #[inline]
    pub fn has_compiled_loop_for_key(&self, key: &GreenKey) -> bool {
        self.meta_shared
            .has_compiled_loop_for_key_on_driver(self.index().unwrap_or(0), key)
    }

    /// Actual key the last compile_loop stored under.
    pub fn last_compiled_key(&self) -> Option<u64> {
        let ptr = self.current_attempt_ptr_or_null();
        if !ptr.is_null() {
            return unsafe { (*ptr).meta.last_compiled_key() };
        }
        self.meta_shared.last_compiled_key()
    }

    /// Owning loop token of the last successful loop/bridge artifact.
    pub fn last_compiled_artifact_token(
        &self,
    ) -> Option<std::sync::Arc<majit_backend::JitCellToken>> {
        let ptr = self.current_attempt_ptr_or_null();
        if !ptr.is_null() {
            return unsafe { (*ptr).meta.last_compiled_artifact_token() };
        }
        self.meta_shared.last_compiled_artifact_token()
    }

    pub fn clear_last_compiled_artifact_token(&mut self) {
        self.attempt().meta.clear_last_compiled_artifact_token();
    }

    /// warmstate.py:437-444 starting cell's green_key (the cell on which
    /// TRACING must be cleared in the finally block). Returns None when
    /// no trace is in progress.
    pub fn starting_green_key(&self) -> Option<u64> {
        self.attempt().meta.starting_green_key()
    }

    /// `warmstate.py bound_reached` `cell` of the active attempt.
    pub fn starting_jitcell(&self) -> Option<std::rc::Rc<BaseJitCell>> {
        self.attempt().meta.starting_jitcell()
    }

    /// Move the marked cell out of the live `TraceCtx`.
    /// `warmstate.py bound_reached` `finally` then owns `cell.flags &= ~JC_TRACING`.
    pub fn take_starting_jitcell(&mut self) -> Option<std::rc::Rc<BaseJitCell>> {
        self.attempt().meta.take_starting_jitcell()
    }

    /// interp_jit.py releaseall → memmgr.py release_all_loops.
    ///
    /// memmgr.py release_all_loops → alive_loops.clear().
    ///
    /// RPython: alive_loops holds the only strong references to
    /// LoopTokens. Clearing it makes tokens eligible for GC collection.
    /// JitCells hold weakrefs, so tokens referenced by an active thread
    /// stack survive until the stack unwinds. Tokens are NOT invalidated.
    ///
    /// majit has no GC or weakrefs. `release_all_driver_loops` drops
    /// `MemoryManager.alive_loops`, the sole long-lived strong owner.
    /// Warm-state cells are untouched — they can re-trigger compilation.
    /// Machine code is not invalidated: if a guard failure path still
    /// references a removed entry it will simply miss the lookup and
    /// fall back to the interpreter, matching the RPython "dangling
    /// weakref → re-compile" path.
    /// An in-progress MetaInterp (`tracing`, `framestack`) is left
    /// alone: `pypyjit.releaseall` can run during tracing.
    pub fn mark_all_loops_for_release(&mut self) {
        // `memmgr.py release_all_loops` — the upstream entry
        // point for `jit_hooks.releaseall` (`rlib/jit_hooks.py`)
        // calls `memory_manager.alive_loops.clear()`.
        // `alive_loops` is a strong owner of every running loop, so
        // releasing here is the only path that drops those Arcs.
        self.attempt().meta.release_all_driver_loops();
    }

    /// warmspot.py:449 — set the per-driver result_type.
    pub fn set_result_type(&mut self, tp: Type) {
        // `jd.result_type` and the backend descrs live on the shared
        // staticdata; each live attempt carries a copy of the kind
        // (`MetaInterp::new_for_attempt`).
        self.meta_shared.set_result_type(tp);
        self.for_each_live_attempt(|attempt| attempt.meta.result_type = tp);
    }

    /// `warmspot.py` builds one `cpu` and hands it to `metainterp_sd`;
    /// `pyjitpl.py MetaInterp.__init__` reads `self.cpu = staticdata.cpu`.
    /// The template and every live attempt carry the copy, and
    /// `MetaInterp::new_for_attempt` copies it from the template.
    pub fn set_cpu(&mut self, cpu: std::sync::Arc<dyn crate::cpu::Cpu>) {
        self.meta_shared.set_cpu(std::sync::Arc::clone(&cpu));
        self.for_each_live_attempt(|attempt| attempt.meta.set_cpu(std::sync::Arc::clone(&cpu)));
    }

    /// warmstate.py:385 — whether this driver's portal returns a raw int.
    pub fn has_raw_int_finish(&self) -> bool {
        self.meta_shared.has_raw_int_finish()
    }

    /// Get the loop token number for a compiled loop.
    pub fn get_loop_token_number(&self, green_key: u64) -> Option<i64> {
        self.get_loop_token(green_key).map(|t| t.number())
    }

    /// Get the owning token object for a compiled loop.
    pub fn get_loop_token_arc(
        &self,
        green_key: u64,
    ) -> Option<std::sync::Arc<majit_backend::JitCellToken>> {
        self.get_loop_token(green_key)
    }

    /// Resolve a portal CALL_ASSEMBLER target through an installed loop token
    /// or an RPython tmp callback (`warmstate.py get_assembler_token`,
    /// `compile.py:1101-1150`). The pending token remains only a
    /// trace-in-progress marker for inline decisions.
    pub fn get_or_make_portal_assembler_token_arc(
        &mut self,
        pin: &crate::warmstate::GreenRefPin,
        live: &mut majit_ir::GreenKey,
        greenboxes: &[Value],
        red_arg_types: &[Type],
    ) -> Option<std::sync::Arc<majit_backend::JitCellToken>> {
        self.attempt().meta.get_or_make_portal_assembler_token_arc(
            pin,
            live,
            greenboxes,
            red_arg_types,
        )
    }

    /// Decide how to handle a function call during tracing.
    ///
    /// Returns `Inline` if the callee should be traced through,
    /// `CallAssembler` if it already has compiled code, or
    /// `ResidualCall` if it should be left as an opaque call.
    pub fn should_inline(&mut self, callee_key: u64, callee_raw: (usize, usize)) -> InlineDecision {
        self.attempt().meta.should_inline(callee_key, callee_raw)
    }

    /// Inline decision with externally-held ctx (merge_point callback).
    pub fn should_inline_with_ctx(
        &mut self,
        callee_key: u64,
        callee_raw: (usize, usize),
        ctx: &crate::trace_ctx::TraceCtx,
    ) -> InlineDecision {
        self.attempt()
            .meta
            .should_inline_with_ctx(callee_key, callee_raw, ctx)
    }

    /// Begin inlining a function call during tracing.
    ///
    /// Pushes an inline frame. No ENTER_PORTAL_FRAME is recorded — an inline
    /// call is not a portal transition, and [`MetaInterp::enter_inline_frame`]
    /// carries the reasoning. A recursive PORTAL entry is the shape that does
    /// record one, in `exec_recursive_call`.
    ///
    /// Returns `true` if inlining started successfully.
    pub fn enter_inline_frame(&mut self, callee_raw: (usize, usize)) -> bool {
        self.attempt().meta.enter_inline_frame(callee_raw)
    }

    /// End an inlined function call during tracing.
    ///
    /// Pops the inline frame. No LEAVE_PORTAL_FRAME, for the reason its
    /// [`Self::enter_inline_frame`] counterpart gives.
    pub fn leave_inline_frame(&mut self) {
        self.attempt().meta.leave_inline_frame()
    }

    /// Get the current inlining depth.
    pub fn inline_depth(&self) -> usize {
        self.attempt().meta.inline_depth()
    }

    /// RPython equivalent: `opimpl_hint_force_virtualizable(box)`
    ///
    /// Call during tracing when the interpreter encounters
    /// `hint_force_virtualizable`. Emits IR to flush virtualizable
    /// boxes back to the heap.
    pub fn opimpl_hint_force_virtualizable(&mut self, vable_opref: OpRef) {
        self.attempt()
            .meta
            .opimpl_hint_force_virtualizable(vable_opref);
    }

    pub fn opimpl_getfield_vable_int(
        &mut self,
        pc: usize,
        vable_opref: OpRef,
        vable_struct_ptr: i64,
        fielddescr: DescrRef,
    ) -> (OpRef, Option<Value>) {
        self.attempt()
            .meta
            .opimpl_getfield_vable_int(pc, vable_opref, vable_struct_ptr, fielddescr)
    }

    pub fn opimpl_getfield_vable_ref(
        &mut self,
        pc: usize,
        vable_opref: OpRef,
        vable_struct_ptr: i64,
        fielddescr: DescrRef,
    ) -> (OpRef, Option<Value>) {
        self.attempt()
            .meta
            .opimpl_getfield_vable_ref(pc, vable_opref, vable_struct_ptr, fielddescr)
    }

    pub fn opimpl_getfield_vable_float(
        &mut self,
        pc: usize,
        vable_opref: OpRef,
        vable_struct_ptr: i64,
        fielddescr: DescrRef,
    ) -> (OpRef, Option<Value>) {
        self.attempt().meta.opimpl_getfield_vable_float(
            pc,
            vable_opref,
            vable_struct_ptr,
            fielddescr,
        )
    }

    pub fn opimpl_setfield_vable_int(
        &mut self,
        pc: usize,
        vable_opref: OpRef,
        fielddescr: DescrRef,
        value: OpRef,
        concrete: Value,
    ) {
        self.attempt()
            .meta
            .opimpl_setfield_vable_int(pc, vable_opref, fielddescr, value, concrete);
    }

    pub fn opimpl_setfield_vable_ref(
        &mut self,
        pc: usize,
        vable_opref: OpRef,
        fielddescr: DescrRef,
        value: OpRef,
        concrete: Value,
    ) {
        self.attempt()
            .meta
            .opimpl_setfield_vable_ref(pc, vable_opref, fielddescr, value, concrete);
    }

    pub fn opimpl_setfield_vable_float(
        &mut self,
        pc: usize,
        vable_opref: OpRef,
        fielddescr: DescrRef,
        value: OpRef,
        concrete: Value,
    ) {
        self.attempt().meta.opimpl_setfield_vable_float(
            pc,
            vable_opref,
            fielddescr,
            value,
            concrete,
        );
    }

    pub fn opimpl_getarrayitem_vable_int(
        &mut self,
        pc: usize,
        vable_opref: OpRef,
        index: OpRef,
        index_runtime_value: i64,
        fdescr: DescrRef,
        adescr: DescrRef,
    ) -> (OpRef, Option<Value>) {
        self.attempt().meta.opimpl_getarrayitem_vable_int(
            pc,
            vable_opref,
            index,
            index_runtime_value,
            fdescr,
            adescr,
        )
    }

    pub fn opimpl_getarrayitem_vable_ref(
        &mut self,
        pc: usize,
        vable_opref: OpRef,
        index: OpRef,
        index_runtime_value: i64,
        fdescr: DescrRef,
        adescr: DescrRef,
    ) -> (OpRef, Option<Value>) {
        self.attempt().meta.opimpl_getarrayitem_vable_ref(
            pc,
            vable_opref,
            index,
            index_runtime_value,
            fdescr,
            adescr,
        )
    }

    pub fn opimpl_getarrayitem_vable_float(
        &mut self,
        pc: usize,
        vable_opref: OpRef,
        index: OpRef,
        index_runtime_value: i64,
        fdescr: DescrRef,
        adescr: DescrRef,
    ) -> (OpRef, Option<Value>) {
        self.attempt().meta.opimpl_getarrayitem_vable_float(
            pc,
            vable_opref,
            index,
            index_runtime_value,
            fdescr,
            adescr,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython metainterpreter routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and frame ownership"
    )]
    pub fn opimpl_setarrayitem_vable_int(
        &mut self,
        pc: usize,
        vable_opref: OpRef,
        index: OpRef,
        index_runtime_value: i64,
        value: OpRef,
        concrete: Value,
        fdescr: DescrRef,
        adescr: DescrRef,
    ) {
        self.attempt().meta.opimpl_setarrayitem_vable_int(
            pc,
            vable_opref,
            index,
            index_runtime_value,
            value,
            concrete,
            fdescr,
            adescr,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython metainterpreter routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and frame ownership"
    )]
    pub fn opimpl_setarrayitem_vable_ref(
        &mut self,
        pc: usize,
        vable_opref: OpRef,
        index: OpRef,
        index_runtime_value: i64,
        value: OpRef,
        concrete: Value,
        fdescr: DescrRef,
        adescr: DescrRef,
    ) {
        self.attempt().meta.opimpl_setarrayitem_vable_ref(
            pc,
            vable_opref,
            index,
            index_runtime_value,
            value,
            concrete,
            fdescr,
            adescr,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython metainterpreter routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and frame ownership"
    )]
    pub fn opimpl_setarrayitem_vable_float(
        &mut self,
        pc: usize,
        vable_opref: OpRef,
        index: OpRef,
        index_runtime_value: i64,
        value: OpRef,
        concrete: Value,
        fdescr: DescrRef,
        adescr: DescrRef,
    ) {
        self.attempt().meta.opimpl_setarrayitem_vable_float(
            pc,
            vable_opref,
            index,
            index_runtime_value,
            value,
            concrete,
            fdescr,
            adescr,
        );
    }

    pub fn opimpl_arraylen_vable(
        &mut self,
        pc: usize,
        vable_opref: OpRef,
        vable_struct_ptr: i64,
        fdescr: DescrRef,
        adescr: DescrRef,
    ) -> OpRef {
        self.attempt()
            .meta
            .opimpl_arraylen_vable(pc, vable_opref, vable_struct_ptr, fdescr, adescr)
    }

    /// Start bridge tracing from a guard failure point.
    ///
    /// Uses the compiled loop's stored meta so that the sym's
    /// storage_layout matches the parent loop's inputargs format.
    /// `resume_pc` is where interpretation resumes after the guard failure.
    pub fn start_bridge_tracing(
        &mut self,
        // `pyjitpl.py handle_guard_failure(self, resumedescr,
        // deadframe)` threads the descr (`resumedescr`) as the
        // canonical bridge-source identity.  The descr Arc returned by
        // `cpu.get_latest_descr` (`history.py:125`) plays the same role
        // — `descr_owning_jct(arc).green_key` is the line-by-line reader.
        // Pyre threads `Arc<dyn Descr>` and obtains the `FailDescr`
        // facet via `as_fail_descr()` (sub-trait of `Descr`).
        descr_arc: &std::sync::Arc<dyn majit_ir::Descr>,
        state: &mut S,
        env: &S::Env,
        raw_fail_values: &[i64],
        resume_pc: usize,
        // Which half of `resume.py`'s reader pair the entry needs: true for an
        // entry no direct reader preceded, so the replay must apply each write
        // as `execute_and_record` does as well as record it.
        execute_replay: bool,
        // The objects the direct reader that preceded a recording-only entry
        // allocated, by virtual number (`ResumeDataDirectReader`'s
        // `all_virtuals`). Empty for an applying entry.
        all_virtuals: &[Option<majit_ir::GcRef>],
    ) -> bool {
        // `resume.py virtuals_cache` lives on the DirectReader through
        // `rebuild_from_resumedata` and into the BoxReader that follows.
        // The seed slice is a copy of those GC pointers; root it before
        // `ensure_type_registry_closed` (and the rest of this setup) can
        // collect, then re-read when `BridgeVirtualCache::recording` takes
        // over (`getvirtual_ptr` returns the cache slot).
        let mut seed_roots: Vec<i64> = all_virtuals
            .iter()
            .map(|slot| slot.map(|r| r.as_usize() as i64).unwrap_or(0))
            .collect();
        let seed_present: Vec<bool> = all_virtuals.iter().map(Option::is_some).collect();
        let seed_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
        if !seed_roots.is_empty() {
            unsafe {
                majit_gc::shadow_stack::push_resume_ref_roots(&mut seed_roots);
            }
        }
        // The state's reds are GCREF copies too (`PyreJitState.frame` can be a
        // moving CALL_ASSEMBLER callee frame); root them across the same
        // window so `initialize_sym` reads the forwarded address.
        state.push_red_gcref_roots();
        struct SeedRootsGuard {
            depth: usize,
        }
        impl Drop for SeedRootsGuard {
            fn drop(&mut self) {
                majit_gc::shadow_stack::pop_resume_ref_roots_to(self.depth);
            }
        }
        let _seed_roots_guard = SeedRootsGuard { depth: seed_depth };
        // Same close as `force_start_tracing`: bridge codegen reads
        // `type_info_group` (`gctypelayout.py encode_type_shapes_now`).
        majit_gc::ensure_type_registry_closed();
        majit_metainterp::mc_diag_bump(12); // start_bridge_tracing entered
        // Same reason as the primary trace entry: the bridge compile decodes
        // frame value counts through the per-thread store, so aim it here.
        self.republish_state_field_fvc();
        self.attempt().bridge_attempt_declined = false;
        // compile.py `_trace_and_compile_from_bridge` raises
        // `compile.giveup()` when the descr's owning JitCellToken weakref
        // is dead (memmgr-evicted).  Pyre signals the same outcome by
        // returning false; also returns false if the descr is not a
        // FailDescr at all (e.g. a synthetic terminal-exit Descr).
        let Some(descr_fd) = descr_arc.as_fail_descr() else {
            majit_metainterp::mc_diag_bump(13); // sbt early: descr not FailDescr
            return false;
        };
        let Some(jct) = majit_backend::descr_owning_jct(descr_fd) else {
            majit_metainterp::mc_diag_bump(14); // sbt early: no owning jct
            return false;
        };
        let green_key = jct.green_key();
        // `pyjitpl.py` `raise_continue_running_normally` leaves this
        // path once a bridge is attached. A later `must_compile` FIRED
        // here is a pyre re-entry; walking again can abort setup and
        // terminally decline the working source.
        // The descr's mark answers (`assembler.py patch_jump_for_descr`).
        let already_compiled = self.attempt().meta.backend.bridge_attached(descr_fd);
        if already_compiled {
            return false;
        }
        // compile.py `_trace_and_compile_from_bridge` already gated on
        // `rd_loop_token.loop_token_wref()` (`descr_owning_jct` above).

        if !state.can_trace() {
            majit_metainterp::mc_diag_bump(16); // sbt early: !can_trace
            return false;
        }

        // RPython parity: bridge tracing starts from the state rebuilt after
        // guard failure, not from the original loop-header metadata.
        // compile.py handle_fail -> pyjitpl.handle_guard_failure ->
        // rebuild_state_after_failure() resumes the current interpreter
        // position and traces forward from there.
        let mut trace_meta = state.build_meta(resume_pc, env);

        // `compile.py:855` `_attrs_` parity: bridge inputarg count is the
        // length of the source descr's `fail_arg_types`.  Read directly
        // from `descr_fd` (the Arc already in scope) — no `(green_key,
        // trace_id, fail_index)` reverse lookup.
        let fail_arg_count = descr_fd.fail_arg_types().len();
        let Some(frontend_fail_values) = raw_fail_values.get(..fail_arg_count) else {
            majit_metainterp::mc_diag_bump(17); // sbt early: fail_values too short
            return false;
        };

        // `pyjitpl.py _prepare_exception_resumption` reads
        // `cpu.grab_exc_value(deadframe)` itself. The bridge entry parked
        // that word in `GUARD_EXC_VALUE` (`GuardExcRoot`); this call does
        // not take a copied `i64`.
        let retrace = match self.attempt().meta.handle_guard_failure(
            descr_arc.clone(),
            descr_fd,
            std::sync::Arc::clone(&jct),
            green_key,
            frontend_fail_values,
        ) {
            Some(r) => r,
            None => return false,
        };

        // resume.py rebuild_from_resumedata parity: decode rd_numb
        // to reconstruct the complete frame for bridge tracing.
        // Falls back to update_meta_for_bridge (legacy truncation) when
        // rd_numb is not available.
        //
        // compile.py `ResumeGuardDescr` storage — pass the shared
        // Arc to the decoder so it borrows the guard-owned pool (no
        // clone) and can thread the same handle into
        // `ResumeDataResult`.
        //
        // `pyjitpl.py rebuild_state_after_failure` parity status:
        //
        //   * `ResumeDataResult.virtualref_values` (vref pair stream) is
        //     restored into `TraceCtx.virtualref_boxes` and each pair fires
        //     `vrefinfo.continue_tracing(vref, virtual)`
        //     (`virtualref.py`) in `start_bridge_tracing` after
        //     `rebuild_from_resumedata` and before `setup_bridge_sym` —
        //     `MetaInterp.rebuild_state_after_failure` order
        //     (`consume_virtualref_info` half of `consume_vref_and_vable`,
        //     resume.py).
        //   * `ResumeDataResult.virtualizable_boxes` (vable scalar +
        //     array stream) is restored into `sym` via
        //     `seed_virtualizable_boxes`, populating
        //     `ctx.virtualizable_boxes` / `virtualizable_array_lengths`
        //     from resume-decoded boxes (each box carries its concrete).
        //
        //   * `pyjitpl.py self.synchronize_virtualizable()`, the
        //     routine's closing line, writes those same vable boxes back
        //     onto the live virtualizable. It is
        //     `ctx.synchronize_virtualizable_after_guard_failure()` below,
        //     fired once `setup_bridge_sym` has seeded the boxes and only on
        //     an entry that asked to apply — an entry the blackhole preceded
        //     has already had them written.
        //
        //     A frontend whose own guard-failure recovery performs that
        //     write before bridge tracing starts declares
        //     `JitState::SYNCHRONIZES_VIRTUALIZABLE_AFTER_GUARD_FAILURE` and
        //     is skipped here. That is not a preference: this writer
        //     converts every slot through `value_to_raw_bits`, while a
        //     frontend whose Ref array slots hold boxed integers and floats
        //     needs a field-aware conversion that allocates through its own
        //     object model, which cannot be reached from this crate.
        //     Unifying the two (likely a field-convert trait threaded into
        //     `TraceCtx`) is a separate epic.
        let resume_data_result = S::rebuild_from_resumedata(
            &mut trace_meta,
            &retrace.fail_types,
            retrace.storage.as_ref(),
        );
        if resume_data_result.is_none() {
            if crate::bridge_debug_enabled() {
                eprintln!("[bridgeB] resume data could not be rebuilt — giving up on the bridge",);
            }
            self.attempt()
                .meta
                .stage_abort_reason(AbortReason::Bridge.as_int());
            self.attempt().meta.abort_trace(false);
            self.clear_tracing_session_state();
            self.attempt().resume_data_result = None;
            self.attempt().last_bridge_is_exception_guard = false;
            return false;
        }
        // resume.py `ResumeDataBoxReader.__init__` parks storage, then
        // `AbstractResumeDataReader._prepare` (`_prepare_virtuals` then
        // `_prepare_pendingfields`) runs before `rebuild_from_resumedata`'s
        // `newframe` / `consume_boxes`. `handle_guard_failure` already ran
        // `create_history` (`start_retrace_from_guard` set `self.attempt().meta.tracing`).
        // Park storage on that live ctx first; `prepare_bridge_resume` is
        // `_prepare`; `rebuild_portal_framestack_from_resumedata` is
        // `newframe` + `consume_boxes`; `setup_bridge_sym` fills the
        // frontend after those frames exist.
        if let Some(bfm) = resume_data_result.as_ref() {
            let ctx = self
                .attempt()
                .meta
                .tracing
                .as_mut()
                .expect("bridge: tracing context must be live after start_retrace_from_guard");
            ctx.set_bridge_resume_data(bfm.clone());
        }
        let mut sym = S::create_sym(&trace_meta, resume_pc);
        state.initialize_sym(&mut sym, &trace_meta);
        // `create_sym` numbers the state fields off its own `__offset`, which
        // matches a loop trace's inputargs because `extract_live` walks the
        // same declaration order. This trace's inputargs came from
        // `fail_descr.fail_arg_types()` instead (`start_retrace_from_guard`),
        // so the two orders are unrelated and a surviving mint names whichever
        // failarg happens to sit at that position. `setup_bridge_sym` below is
        // the binding authority here; drop the mints so a field it does not
        // reach reads as unbound rather than as a live reference to a value it
        // never named. The concrete `_value` mirrors `initialize_sym` just
        // seeded are untouched.
        S::clear_sym_inputarg_bindings(&mut sym);
        // Grade the call above, in the one window where it is gradeable.
        //
        // `setup_bridge_sym` rebinds a field to the same value whether it
        // arrived here as `OpRef::NONE` or as the loop-shaped mint
        // `create_sym` left, so every observation taken after it is blind to
        // whether this line ran. Deleting the call is invisible downstream
        // for exactly the kinds that get rebound, which is why two fixtures
        // that once caught it stopped: the repairs made the rebinding
        // unconditional, and an unconditional overwrite erases its target.
        //
        // `None` means the state cannot count and the check is skipped —
        // never that it is clean.
        //
        // Scope. Three conditions have to hold together before this line
        // grades anything, and each is a way for a run to be green without
        // reaching it: `debug_assertions` on, since this is a
        // `debug_assert`; a state that overrides `count_bound_sym_inputargs`,
        // since the `JitState` default returns `None` and only a
        // macro-generated `Sym` carries the override; and a run that forms a
        // bridge and arrives here. Miss any one and the deletion mutant
        // survives with zero firings, so that run says nothing about this
        // line.
        //
        // Do not name a crate here as the place the mutant dies, or as a
        // place it does not. Which crates meet all three conditions is a
        // property of the corpus rather than of this file, so a name reads as
        // a measurement and then goes stale with nothing turning red — which
        // has already happened here in both directions, the second time about
        // this crate's own test targets, some of which do carry a
        // macro-generated `Sym`. Derive the subject from the conditions.
        if let Some(__bound) = S::count_bound_sym_inputargs(&sym) {
            debug_assert_eq!(
                __bound, 0,
                "bridge sym still holds {__bound} loop-shaped OpRef binding(s) \
                 after clear_sym_inputarg_bindings; the recorder numbers a \
                 bridge by the guard's failarg order, so a surviving mint \
                 resolves against whatever that order put at its position \
                 rather than missing"
            );
        }
        self.attempt().sym = Some(Box::new(sym));
        // pyjitpl.py:2890 parity: bridge traces start at resume_pc, not at
        // function entry (pc=0). Set header_pc so init_symbolic correctly
        // detects this is NOT a function-entry trace.
        // pyjitpl.py `handle_guard_failure` runs on a MetaInterp whose
        // `jitdriver_sd` is the guard's owning loop's driver. A bridge trace
        // that reaches a loop header (`jit_merge_point` → `compile_loop`)
        // therefore compiles that loop with the same `jitdriver_sd`, so
        // `send_loop_to_backend` (compile.py) emits the virtualizable
        // field-load preamble (`patch_new_loop_to_load_virtualizable_fields`)
        // and the loop's inputarg contract stays reds-only ([frame, ec]).
        // Without seeding the bridge ctx's driver descriptor, the bridge-trace
        // loop compile sees `driver=None`, skips the patch, and bakes the
        // eager-expanded virtualizable fields into the loop inputargs
        // (`index_of_virtualizable = -1`). A recursive CALL_ASSEMBLER into
        // such a loop only delivers [frame, ec] and cannot fill the expanded
        // inputarg slots, dereferencing null at the loop's GUARD_CLASS.
        let bridge_driver_descriptor = self.driver_descriptor_for(state, &trace_meta);
        // The parent loop (the guard's owning loop, keyed by `green_key`) lives
        // at this header pc; the bridge closes by JUMPing into it there, not at
        // its own `resume_pc`. The cell's greens name that pc
        // (`warmstate.py` `BaseJitCell`, first Int of `_green_args_spec` —
        // the same `mp_green_pc` / `green_int[0]` the merge-point walker
        // already uses). Resolve from the owning JCT's driver, not leftover
        // `active_jitdriver_sd`. Resolve before the `ctx` mutable borrow below.
        let parent_header_pc = self.attempt().meta.merge_point_pc_for_driver_cell(
            jct.outermost_jitdriver_index
                .unwrap_or(self.index().unwrap_or(0)),
            green_key,
        );
        // pyjitpl.py `rebuild_state_after_failure` token reset /
        // `synchronize_virtualizable` unwrap `virtualizable_boxes[-1]`
        // (`resume.py consume_vable_info` `next_ref()`). Keep `info` for
        // `has_vable_token` / `reset_token_gcref`; the pointer is the
        // consume identity, published after decode. Do not follow the
        // host red (`state.virtualizable_heap_ptr` / `PyreJitState.frame`):
        // `start_retrace_from_guard` / `rebuild_from_resumedata` already
        // allocated, and a reused nursery slot is a different object.
        let vable_info = self.attempt().meta.virtualizable_info();
        // `start_retrace_from_guard` above sets `self.attempt().meta.tracing = Some(..)`
        // on success (pyjitpl.py:9415). Fail loud rather than skipping bridge
        // header_pc / is_bridge_trace / has_compiled_targets_fn wiring
        // silently.
        let ctx = self
            .attempt()
            .meta
            .tracing
            .as_mut()
            .expect("bridge: tracing context must be live after start_retrace_from_guard");
        ctx.header_pc = resume_pc;
        // `ResumeGuardDescr._trace_and_compile_from_bridge` keeps the source
        // loop's outermost driver. Only descriptor-less host entries need the
        // state hook; it must not replace a driver recovered from the guard.
        if ctx.driver_descriptor().is_none()
            && let Some(descriptor) = bridge_driver_descriptor
        {
            ctx.set_driver_descriptor(descriptor);
        }
        // pyjitpl.py `if not self.partial_trace:` — bridge
        // entry sets the explicit flag so close-loop consumers
        // can apply bridge-only behavior without overloading
        // `has_compiled_targets_fn` presence.
        ctx.is_bridge_trace = true;
        ctx.set_bridge_source_is_exception_guard(retrace.is_exception_guard);
        ctx.bridge_target_header_pc = parent_header_pc;
        // ResumeAtPosition, has_compiled_targets, compiled_key_for_greens,
        // and portal_call_depth are installed by
        // `apply_state_independent_bridge_resume` once the BoxReader exists
        // (`pyjitpl.py _handle_guard_failure` / `reached_loop_header`).
        // resume.py rebuild_from_resumedata parity: map frame locals to bridge InputArg OpRefs
        // so bridge tracing sees locals as symbolic variables, not concrete values.
        // resume.py getvirtual_ptr parity: when frame.values contains
        // RebuiltValue::Virtual entries, setup_bridge_sym must emit
        // NEW_WITH_VTABLE/SETFIELD_GC ops via the active trace ctx so the
        // bridge has fresh local instances instead of stale vable-array reads.
        if let Some(ref bfm) = resume_data_result {
            // bridgeopt.py deserialize_optimizer_knowledge / resume.py:1260 parity: `Box(n, tp)` in  allow-line-citation
            // `rd_numb` indexes the guard's encoder-time liveboxes, whose
            // runtime values are the backend's raw deadframe (the guard's
            // `fail_args` image). `extract_live` returns the virtualizable
            // array in vable layout order — a different stream with a
            // different length. Pass the raw deadframe values that the
            // caller supplied to this guard-failure entry so
            // `decode_concrete(Box(n, tp))` reads `raw_values[n]` and
            // `fail_types[n]` (length-aligned with `fail_descr.fail_arg_types`).
            // `pending_frontend_boxes` is deliberately compacted to the live
            // history InputArgs, as pyjitpl.py
            // `initialize_state_from_guard_failure` filters its holes. Resume
            // decoding still needs the uncompressed deadframe coordinate
            // space, so keep the positional slice the caller passed.
            //
            // `resume.py` `ResumeDataBoxReader.load_box_from_cpu` reads
            // `cpu.get_ref_value(self.deadframe, num)` at the moment the box
            // is decoded. The deadframe stays a traced root, so a collection
            // inside `allocate_with_vtable` forwards the slot before that
            // read. The recording cache copies the words into `fail_ref_roots`
            // and registers them, matching that deadframe read for TAGBOX
            // `decode_box` during `setfields`. `setup_bridge_sym` still takes
            // this caller-held slice so Int/Float consume and the Box-arm
            // fallback index the same buffer. The caller keeps it on a
            // GC-visible holder for the whole call — the deadframe, or
            // `DeadFrameRefRoots` over the Ref slots.
            // `resume.py` `rebuild_from_resumedata` walks every encoded
            // section: `read_jitcode_pos_pc` then `newframe(jitcode)` then
            // `consume_boxes` with that frame's `get_current_position_info`.
            // Decode each section's live register indices here, where the
            // jitcode table + `liveness_info` are reachable, and stash them
            // on the trace ctx. A JitDriver `setup_bridge_sym` (static,
            // metainterp-blind) reads the root banks back to map each
            // decoded frame value to its sym slot.
            //
            // The frame's `pc` word is a position in the frame's OWN
            // jitcode. A frame resumed inside a runtime-registered jitcode
            // carries a pc the portal jitcode cannot decode, and reading it
            // there yields empty banks: every register of that frame then
            // resumes unset. The dispatch jitcode is only the fallback for
            // a section without an index.
            let bridge_liveness = self
                .attempt()
                .meta
                .staticdata
                .liveness_info()
                .snapshot_arc();
            let bridge_reg_indices = bfm.frames.first().and_then(|frame| {
                let Ok(pc) = usize::try_from(frame.pc) else {
                    return Some(crate::resume::FrameLivenessRegIndices::default());
                };
                let jc = usize::try_from(frame.jitcode_index)
                    .ok()
                    .and_then(|pos| {
                        S::resolve_resume_jitcode(pos)
                            .or_else(|| self.attempt().meta.staticdata.jitcode(pos))
                    })
                    .or_else(|| self.dispatch_jitcode())?;
                Some(crate::resume::read_frame_liveness_reg_indices(
                    &jc,
                    pc,
                    self.attempt().meta.staticdata.op_live() as u8,
                    &bridge_liveness,
                ))
            });
            // Both `self.attempt().sym` (set above via `self.attempt().sym = Some(sym)`) and
            // `self.attempt().meta.tracing` (set by `start_retrace_from_guard`) must be
            // live by construction at this point. Skipping `setup_bridge_sym`
            // silently would leave the bridge sym uninitialized.
            // resume.py `ResumeDataBoxReader.__init__`: one reader object for
            // the whole `rebuild_from_resumedata` — `_prepare`, then
            // `consume_boxes` per frame, then the frontend's
            // `rebuild_state_after_failure` fill — so `virtuals_cache` and
            // the deadframe values are one object's fields. Built inside the
            // caller's deadframe root window, so the roots it registers nest.
            let replay_allocator: Option<&dyn crate::resume::BlackholeAllocator> = if execute_replay
            {
                self.blackhole_allocator
                    .as_deref()
                    .map(|allocator| allocator as &dyn crate::resume::BlackholeAllocator)
            } else {
                None
            };
            let virtual_count = retrace
                .storage
                .as_deref()
                .map_or(0, |storage| storage.rd_virtuals().map_or(0, <[_]>::len));
            let boxes: crate::VrefVableBoxes;
            let mut reader = match replay_allocator {
                Some(allocator) => crate::BridgeVirtualCache::executing(
                    virtual_count,
                    allocator,
                    frontend_fail_values,
                    &retrace.fail_types,
                ),
                None => {
                    let all_virtuals: Vec<Option<majit_ir::GcRef>> = seed_present
                        .iter()
                        .zip(seed_roots.iter())
                        .map(|(&present, &addr)| present.then_some(majit_ir::GcRef(addr as usize)))
                        .collect();
                    crate::BridgeVirtualCache::recording(
                        virtual_count,
                        &all_virtuals,
                        frontend_fail_values,
                        &retrace.fail_types,
                    )
                }
            };
            {
                let ctx = self
                    .attempt()
                    .meta
                    .tracing
                    .as_mut()
                    .expect("bridge: tracing context must be live");
                if let Some(idx) = bridge_reg_indices {
                    ctx.set_bridge_reg_indices(idx);
                }
                // An entry that asked to apply and has no allocator to apply
                // through cannot fall back to recording only: nothing else will
                // write this guard's deferred stores.
                if execute_replay
                    && replay_allocator.is_none()
                    && retrace.storage.as_deref().is_some_and(|storage| {
                        !storage.rd_pendingfields().is_none_or(<[_]>::is_empty)
                            || !storage.rd_virtuals().is_none_or(<[_]>::is_empty)
                    })
                {
                    ctx.mark_bridge_replay_incomplete();
                }
            }
            // Recording-only: the frontend records pendingfields
            // (`PyreJitState::prepare_bridge_resume` /
            // jit_interp `replay_pending_fields`). The executing
            // reader applies them in `apply_state_independent_bridge_resume`
            // (`resume.py AbstractResumeDataReader._prepare`).
            if reader.allocator().is_none() {
                let attempt = self.attempt();
                let ctx = attempt
                    .meta
                    .tracing
                    .as_mut()
                    .expect("bridge: tracing context must be live");
                let sym = attempt
                    .sym
                    .as_mut()
                    .expect("bridge: sym must be live after S::create_sym");
                S::prepare_bridge_resume(
                    sym,
                    ctx,
                    bfm,
                    retrace.storage.as_deref().and_then(|s| s.rd_virtuals()),
                    frontend_fail_values,
                    &retrace.fail_types,
                    &mut reader,
                );
            }
            if !self.attempt().meta.apply_state_independent_bridge_resume(
                descr_arc,
                bfm,
                &mut reader,
            ) {
                drop(reader);
                self.attempt()
                    .meta
                    .stage_abort_reason(AbortReason::Bridge.as_int());
                self.attempt().meta.abort_trace(false);
                self.clear_tracing_session_state();
                self.attempt().resume_data_result = None;
                self.attempt().last_bridge_is_exception_guard = false;
                return false;
            }
            {
                let attempt = self.attempt();
                let ctx = attempt
                    .meta
                    .tracing
                    .as_mut()
                    .expect("bridge: tracing context must be live");
                let sym = attempt
                    .sym
                    .as_mut()
                    .expect("bridge: sym must be live after S::create_sym");
                // `seed_bridge_virtualizable_boxes` (jit_interp consume)
                // compares `ctx.virtualizable_heap_ptr()` to
                // `resume.py consume_vable_info` `next_ref()`. Publish that
                // identity from the resume stream. `VrefVableBoxes` does not
                // exist until this call returns.
                if let Some(ptr) = resume_stream_vable_ptr(bfm, frontend_fail_values) {
                    ctx.set_virtualizable_heap_ptr(ptr);
                }
                // resume.py `rebuild_from_resumedata`:
                // `consume_vref_and_vable_boxes` before the frame loop.
                boxes = S::consume_vref_and_vable_boxes(
                    sym,
                    ctx,
                    bfm,
                    retrace.storage.as_deref().and_then(|s| s.rd_virtuals()),
                    frontend_fail_values,
                    &retrace.fail_types,
                    &mut reader,
                );
            }
            // resume.py `rebuild_from_resumedata`: `newframe(jitcode)` per
            // encoded section then `consume_boxes`. `setup_bridge_sym` is
            // `rebuild_state_after_failure`'s vable / pending / register
            // fill and runs after those frames exist, matching
            // `synchronize_virtualizable` after the newframe loop.
            if self.dispatch_jitcode().is_some() {
                let materialized: Vec<Option<std::sync::Arc<crate::jitcode::JitCode>>> = bfm
                    .frames
                    .iter()
                    .map(|section| {
                        usize::try_from(section.jitcode_index).ok().and_then(|pos| {
                            S::resolve_resume_jitcode(pos)
                                .or_else(|| self.attempt().meta.staticdata.jitcode(pos))
                        })
                    })
                    .collect();
                let liveness = self
                    .attempt()
                    .meta
                    .staticdata
                    .liveness_info()
                    .snapshot_arc();
                let op_live = self.attempt().meta.staticdata.op_live() as u8;
                // `self.attempt().meta` directly: `reader` borrows this driver's
                // allocator for the whole rebuild.
                let rebuilt = self
                    .attempt()
                    .meta
                    .rebuild_portal_framestack_from_resumedata(
                        &bfm.frames,
                        frontend_fail_values,
                        &retrace.fail_types,
                        &materialized,
                        liveness.as_ref(),
                        op_live,
                        &mut reader,
                    );
                if !rebuilt {
                    drop(reader);
                    self.attempt()
                        .meta
                        .stage_abort_reason(AbortReason::Bridge.as_int());
                    self.attempt().meta.abort_trace(false);
                    self.clear_tracing_session_state();
                    self.attempt().resume_data_result = None;
                    self.attempt().last_bridge_is_exception_guard = false;
                    return false;
                }
            }
            {
                let attempt = self.attempt();
                let sym = attempt
                    .sym
                    .as_mut()
                    .expect("bridge: sym must be live after S::create_sym");
                let ctx = attempt
                    .meta
                    .tracing
                    .as_mut()
                    .expect("bridge: tracing context must be live");
                // Consume may have allocated; re-read the pinned identity
                // (`boxes.live_vable(0)`) onto the heap pointer before
                // `setup_bridge_sym`. pyre's `setup_bridge_sym` publishes
                // the same word; jit_interp's seed already used the stream
                // identity above.
                if let Some(addr) = consume_vable_identity_addr(&boxes) {
                    ctx.set_virtualizable_heap_ptr(addr as *const u8);
                }
                // pyjitpl.py `MetaInterp.rebuild_state_after_failure`:
                // `self.virtualref_boxes = virtualref_boxes` then
                // `vrefinfo.continue_tracing(vref, virtual)` per pair,
                // before the virtualizable fill (`setup_bridge_sym`).
                let virtualref_boxes: Vec<(OpRef, usize)> = boxes
                    .virtualref_boxes
                    .iter()
                    .map(|&(op, val)| (op, value_to_usize(&val)))
                    .collect();
                crate::resume_box_reader::reconnect_virtualrefs(ctx, virtualref_boxes, &reader);
                // pyjitpl.py `MetaInterp.rebuild_state_after_failure`.
                // Assembler (virtualizable.py case 4) into tracing (case 2):
                // `virtualizable = unwrap_virtualizable_box(virtualizable_boxes[-1])`
                // then `reset_token_gcref`. `consume_vable_identity_addr` is
                // that last box; `standard_virtualizable_ptr` is not seeded
                // until `setup_bridge_sym`.
                if let Some(info) = &vable_info
                    && info.has_vable_token()
                    && let Some(ptr) = consume_vable_identity_addr(&boxes)
                {
                    unsafe {
                        if info.is_token_nonnull_gcref(ptr as *const u8) {
                            info.reset_token_gcref(ptr as *mut u8);
                        }
                    }
                }
                S::setup_bridge_sym(
                    sym,
                    ctx,
                    bfm,
                    retrace.storage.as_deref().and_then(|s| s.rd_virtuals()),
                    frontend_fail_values,
                    &retrace.fail_types,
                    &mut reader,
                    &boxes,
                );
                if execute_replay && !S::SYNCHRONIZES_VIRTUALIZABLE_AFTER_GUARD_FAILURE {
                    ctx.synchronize_virtualizable_after_guard_failure();
                }
            }
        }
        self.attempt().meta.begin_trace_session(trace_meta);
        // resume.py:1047-1055 parity:
        //   ResumeDataBoxReader.consume_boxes() rebuilds the frame state,
        //   and bridge tracing continues from that restored interpreter
        //   frame.  The authoritative slot metadata is therefore the
        //   state rebuilt by `state.build_meta(resume_pc, env)`, not the
        //   raw `RebuiltFrame.values` section.
        //
        // `RebuiltFrame.values` contains only the frame's register slots;
        // it does NOT have pyre's old synthetic [frame, ni, vsd] bridge
        // header. Reinterpreting those slot values as header-prefixed
        // fail_arg types shifts the frame layout and can mis-bind bridge
        // return values.
        //
        // Keep `trace_meta` as built from the restored state when rd_numb
        // is available; the bridge path should not synthesize a separate
        // header-shaped meta layer.
        //
        // Constants are NOT injected into the pool up-front: resume.py
        // `decode_box` returns live ConstInt/ConstPtr boxes at the moment
        // each tagged value is read, so majit's parity path registers each
        // constant via `ctx.const_int/const_ref/const_float` inside
        // `setup_bridge_sym`'s resolve closure and inside
        // `materialize_bridge_virtual`'s `decode_fieldnum`.
        self.attempt().resume_data_result = resume_data_result;
        let code_ptr = state.code_ptr();
        self.attempt()
            .meta
            .set_bridge_trace_info(crate::pyjitpl::BridgeTraceInfo {
                green_key,
                code_ptr,
                // `pyjitpl.py` `handle_guard_failure(self,
                // resumedescr, deadframe)` parity: thread the source
                // descr Arc obtained from `cpu.get_latest_descr`
                // through the bridge session so `compile_trace_inner`
                // reads it directly (`compute_unique_id(faildescr)` /
                // `descr_identity`).
                source_descr: descr_arc.clone(),
            });
        // RPython pyjitpl.py:2908 — bridge traces start with empty
        // current_merge_points (no loop header to match against).
        let ctx = self
            .attempt()
            .meta
            .tracing
            .as_mut()
            .expect("bridge: tracing context must be live");
        ctx.clear_merge_points();

        // RPython pyjitpl.py _prepare_exception_resumption parity:
        // For exception guard bridges, the caller should emit
        // SAVE_EXC_CLASS + SAVE_EXCEPTION at the trace start.
        // Store the flag so it's accessible to the pyre-jit caller.
        self.attempt().last_bridge_is_exception_guard = retrace.is_exception_guard;

        true
    }
}

/// `ContinueRunningNormally` restore inputs.
///
/// No scalar identity slots: the portal calldescr is `iirrr`, so the
/// int bank is greens (`next_instr`, `is_being_profiled`) and the ref
/// bank leads with the green `pycode`. The red frame is
/// `args.red_ref[0]` (`interp_jit.py` reds `['frame', 'ec']`).
/// Passing the int bank to `restore` stores the green pc as that frame.
///
/// Identity-aligned merge-point reds (`crn_reds_are_identity`) are the
/// state-field identity slots in identity order, so restore reads the
/// exception lists. Otherwise a state-field layout keeps the
/// identity-slot slice of the terminal register file. `terminal` is
/// absent when the chain produced no image; the reds are still the
/// CRN arguments.
fn crn_restore_banks<'a>(
    layout: &crate::blackhole::StateFieldLayout,
    terminal: Option<&'a crate::blackhole::BlackholeTerminalImage>,
    args: &'a crate::jitexc::ContinueRunningNormallyArgs,
) -> (&'a [i64], &'a [i64], &'a [i64]) {
    if layout.has_no_scalar_identity() || layout.crn_reds_are_identity(args) {
        return (&args.red_int, &args.red_ref, &args.red_float);
    }
    match terminal {
        Some(terminal) => abort_blackhole_restore_banks(layout, terminal),
        None => (&args.red_int, &args.red_ref, &args.red_float),
    }
}

fn abort_counter_name(reason: i32) -> &'static str {
    match reason {
        crate::pyjitpl::counters::ABORT_TOO_LONG => "ABORT_TOO_LONG",
        crate::pyjitpl::counters::ABORT_BRIDGE => "ABORT_BRIDGE",
        crate::pyjitpl::counters::ABORT_BAD_LOOP => "ABORT_BAD_LOOP",
        crate::pyjitpl::counters::ABORT_ESCAPE => "ABORT_ESCAPE",
        crate::pyjitpl::counters::ABORT_FORCE_QUASIIMMUT => "ABORT_FORCE_QUASIIMMUT",
        crate::pyjitpl::counters::ABORT_SEGMENTED_TRACE => "ABORT_SEGMENTED_TRACE",
        _ => "ABORT",
    }
}

/// Declaration-order green banks from a register file.
///
/// `blackhole.py bhimpl_jit_merge_point` indexes the merge-point's green
/// operands, not the JitCode register file by position. A loop-carried
/// green lives in its `join_merge` header register.
#[cfg(test)]
fn greens_from_named_registers(
    green_i: &[u8],
    green_r: &[u8],
    green_f: &[u8],
    registers_i: &[i64],
    registers_r: &[i64],
    registers_f: &[i64],
) -> ContinueRunningNormallyArgs {
    let mut args = ContinueRunningNormallyArgs::default();
    args.fill_greens_from_named_registers(
        green_i,
        green_r,
        green_f,
        registers_i,
        registers_r,
        registers_f,
    );
    args
}

fn greens_from_blackhole_registers(
    portal_jitcode: Option<&crate::jitcode::JitCode>,
    terminal: Option<&crate::blackhole::BlackholeTerminalImage>,
) -> ContinueRunningNormallyArgs {
    let jitcode = portal_jitcode.expect(
        "ContinueRunningNormally banks need the portal JitCode \
         (blackhole.py bhimpl_jit_merge_point)",
    );
    let terminal = terminal.expect(
        "ContinueRunningNormally banks need the terminal register file \
         (blackhole.py bhimpl_jit_merge_point)",
    );
    let mut args = ContinueRunningNormallyArgs::default();
    let Some((gi, gr, gf)) = jitcode.merge_point_green_regs() else {
        return args;
    };
    args.fill_greens_from_named_registers(
        gi,
        gr,
        gf,
        &terminal.registers_i,
        &terminal.registers_r,
        &terminal.registers_f,
    );
    args
}

fn continue_at_pc(pc: usize) -> PortalResume {
    PortalResume::ResumeAt(pc)
}

#[cfg(test)]
mod green_bank_mapping_tests {
    use super::greens_from_named_registers;

    /// `greens = [pc, a, kind, b]`: declaration index 2 is `kind`, whose
    /// join_merge register is i1, not i2. Copying the raw int bank would
    /// write `registers_i[2]` into `kind`.
    #[test]
    fn declaration_order_reads_the_join_merge_register() {
        let _test_gil = crate::test_gil();
        let green_i = [0u8, 5, 1, 6];
        let registers_i = vec![10, 99, 7, 8, 9, 70, 90];
        let args = greens_from_named_registers(&green_i, &[], &[], &registers_i, &[], &[]);
        assert_eq!(args.green_int, vec![10, 70, 99, 90]);
        assert_eq!(args.green_int[2], 99);
        assert_ne!(args.green_int[2], registers_i[2]);
    }
}

fn continue_with_args(args: ContinueRunningNormallyArgs) -> PortalResume {
    PortalResume::ContinueRunningNormally(args)
}

fn abort_blackhole_restore_banks<'a>(
    layout: &crate::blackhole::StateFieldLayout,
    terminal: &'a crate::blackhole::BlackholeTerminalImage,
) -> (&'a [i64], &'a [i64], &'a [i64]) {
    let int_base = layout.int_scalar_base.min(terminal.registers_i.len());
    let ref_base = layout.ref_scalar_base.min(terminal.registers_r.len());
    let float_base = layout.float_scalar_base.min(terminal.registers_f.len());
    (
        &terminal.registers_i[int_base..],
        &terminal.registers_r[ref_base..],
        &terminal.registers_f[float_base..],
    )
}

/// First non-finish fail descr at `fail_index` on the compiled token.
/// Walks `asmmemmgr_gcreftracers` the way `assembler.py
/// get_asmmemmgr_gcreftracers` keeps the descrs: dynasm registers a
/// `FailDescrStore`, cranelift a `Vec<DescrRef>`.
#[cfg(test)]
pub(crate) fn compiled_token_guard_descr(
    token: &majit_backend::JitCellToken,
    fail_index: u32,
) -> majit_ir::DescrRef {
    let clt = token.compiled_loop_token_expect();
    let tracers = clt.asmmemmgr_gcreftracers.lock();
    for tracer in tracers.iter() {
        if let Some(store) = tracer.downcast_ref::<majit_ir::FailDescrStore>() {
            if let Some(descr) = store.iter().enumerate().find_map(|(idx, cell)| {
                (idx as u32 == fail_index
                    && cell.descr.as_fail_descr().is_some_and(|fd| !fd.is_finish()))
                .then(|| cell.descr.clone())
            }) {
                return descr;
            }
        } else if let Some(descrs) = tracer.downcast_ref::<Vec<majit_ir::DescrRef>>()
            && let Some(descr) = descrs.iter().enumerate().find_map(|(idx, descr)| {
                (idx as u32 == fail_index
                    && descr.as_fail_descr().is_some_and(|fd| !fd.is_finish()))
                .then(|| descr.clone())
            })
        {
            return descr;
        }
    }
    panic!("compiled guard descr")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_greens::{gk, gk_with_uhash};
    use majit_ir::operand::Operand;

    fn jump_boxes_from_recorder(meta: &mut MetaInterp<()>, oprefs: &[OpRef]) -> Vec<Operand> {
        let rec = &mut meta.trace_ctx().expect("compile_loop test seed").recorder;
        oprefs
            .iter()
            .copied()
            .map(|r| rec.box_for_operand(r))
            .collect()
    }

    fn keys_sharing_index(index_of: impl Fn(u64) -> usize, n: usize) -> Vec<majit_ir::GreenKey> {
        let first = gk(1);
        let idx = index_of(first.get_uhash());
        let mut found = vec![first];
        let mut raw = 2i64;
        while found.len() < n {
            let key = gk(raw);
            raw += 1;
            if index_of(key.get_uhash()) == idx {
                found.push(key);
            }
            assert!(raw < 1_000_000, "could not find {n} keys sharing an index");
        }
        found
    }
    fn back_edge_keyed<S: JitState>(
        driver: &mut JitDriver<S>,
        key: &majit_ir::GreenKey,
        target_pc: usize,
        state: &mut S,
        env: &S::Env,
        pre_run: impl FnOnce(),
    ) -> Option<DetailedDriverRunOutcome> {
        driver.back_edge_or_run_compiled_internal(
            key.get_uhash(),
            Some((&key.values, &key.types)),
            target_pc,
            state,
            env,
            pre_run,
        )
    }

    use majit_ir::{GcRef, GreenSlotInt, GreenSlotRef, GreenType, OpCode, OpRef, Type, Value};
    use std::sync::Arc;

    fn compiled_guard_descr(
        meta: &MetaInterp<()>,
        green_key: u64,
        fail_index: u32,
    ) -> majit_ir::DescrRef {
        let token = meta.get_procedure_token(green_key).expect("compiled token");
        compiled_token_guard_descr(token.as_ref(), fail_index)
    }

    fn start_hash_trace(meta: &mut MetaInterp<()>, key: &majit_ir::GreenKey, live: &[i64]) {
        let live_values: Vec<Value> = live.iter().copied().map(Value::Int).collect();
        assert!(
            matches!(
                {
                    let _zbh_pin =
                        crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
                    meta.force_start_tracing(
                        key.get_uhash(),
                        _zbh_pin.save(),
                        0,
                        Some((&key.values, &key.types)),
                        None,
                        &live_values,
                    )
                },
                BackEdgeAction::StartedTracing
            ),
            "typed force_start_tracing must start tracing at key={:#x}",
            key.get_uhash()
        );
    }

    // `seed_deopt_vinfo_ptr` decides which guard-failure deopts hand the blackhole
    // a non-null `bh.virtualizable_info`. A state-field machine (no `vable_token`)
    // must be seeded so a mid-body vable-array op — the `int_*_jump_if_ovf` overflow
    // guard on a `[int; virt]` field — resolves its vinfo during resume instead of
    // panicking. A real heap virtualizable (e.g. PyFrame) keeps the prior
    // seeded too, so a later `getfield_vable_*` in that resume can run.
    #[test]
    fn seed_deopt_vinfo_ptr_seeds_state_field_and_skips_heap_virtualizable() {
        let _test_gil = crate::test_gil();
        use crate::virtualizable::VirtualizableInfo;

        // no vable_token → seed the reconstructed vinfo pointer (always, since
        // its `bh_clear_vable_token` is inert and cannot corrupt the state struct).
        let state_field = std::sync::Arc::new(VirtualizableInfo::without_vable_token());
        assert_eq!(
            seed_deopt_vinfo_ptr(Some(&state_field)),
            std::sync::Arc::as_ptr(&state_field),
            "a state-field machine with no vable_token must seed a non-null vinfo",
        );

        // No vinfo available → null.
        assert!(seed_deopt_vinfo_ptr(None).is_null());

        // A heap virtualizable is seeded too: a guard that fails before a
        // later `getfield_vable_*` otherwise resumes with a null vinfo.
        let heap_vable = std::sync::Arc::new(VirtualizableInfo::new(8));
        assert_eq!(
            seed_deopt_vinfo_ptr(Some(&heap_vable)),
            std::sync::Arc::as_ptr(&heap_vable),
            "a heap virtualizable deopt must seed vinfo so getfield_vable can run",
        );
    }

    #[test]
    fn portal_iirrr_crn_restore_feeds_red_frame_not_green_pc() {
        let _test_gil = crate::test_gil();
        use crate::blackhole::{BlackholeTerminalImage, StateFieldLayout};
        use crate::jitexc::ContinueRunningNormallyArgs;

        let layout = StateFieldLayout::default();
        let terminal = BlackholeTerminalImage {
            jitcode_index: 0,
            registers_i: vec![34, 0],
            registers_r: vec![0x111, 0x222, 0x333],
            registers_f: Vec::new(),
            position: 0,
            last_opcode_position: 0,
            abort_permanent_bail: false,
            bail_residual: None,
            op_live: 0,
            inner_portal: false,
        };
        let args = ContinueRunningNormallyArgs {
            green_int: vec![34, 0],
            green_ref: vec![0x111],
            red_ref: vec![0xABC0, 0xEC],
            ..ContinueRunningNormallyArgs::default()
        };
        let (ints, refs, floats) = crn_restore_banks(&layout, Some(&terminal), &args);
        assert!(
            ints.is_empty(),
            "green pc must not be the first restored int"
        );
        assert_eq!(refs, &[0xABC0, 0xEC]);
        assert!(floats.is_empty());
        assert_ne!(refs.first().copied(), Some(34));
    }

    #[derive(Default)]
    struct TypedRestoreState {
        live_values: Vec<i64>,
        restored_values: Vec<Value>,
        restore_called: bool,
        build_meta_calls: std::cell::Cell<u32>,
        fill_entry_reds_without_meta_calls: std::cell::Cell<u32>,
        extract_live_values_into_calls: std::cell::Cell<u32>,
    }

    #[derive(Default)]
    struct CountingDoorState {
        build_meta_calls: std::cell::Cell<usize>,
        extract_live_values_calls: std::cell::Cell<usize>,
        code_ptr: usize,
    }

    #[derive(Default)]
    struct TypedInputState {
        raw_live_values: Vec<i64>,
        typed_live_values: Vec<Value>,
        restored_values: Vec<Value>,
        raw_restore_calls: usize,
        typed_restore_calls: usize,
    }

    #[derive(Default)]
    struct NonTraceableState;

    impl JitState for TypedRestoreState {
        type Meta = ();
        type Sym = ();
        type Env = ();

        fn build_meta(&self, _header_pc: usize, _env: &Self::Env) -> Self::Meta {
            self.build_meta_calls.set(self.build_meta_calls.get() + 1);
        }

        fn extract_live(&mut self, _meta: &Self::Meta) -> Vec<i64> {
            self.live_values.clone()
        }

        fn extract_live_values_into(
            &mut self,
            meta: &Self::Meta,
            out: &mut Vec<Value>,
            raw: &mut Vec<i64>,
            types: &mut Vec<Type>,
        ) {
            self.extract_live_values_into_calls
                .set(self.extract_live_values_into_calls.get() + 1);
            let _ = (raw, types);
            out.extend(self.extract_live_values(meta));
        }

        fn fill_entry_reds_without_meta(&mut self, out: &mut Vec<Value>) -> bool {
            self.fill_entry_reds_without_meta_calls
                .set(self.fill_entry_reds_without_meta_calls.get() + 1);
            out.extend(self.live_values.iter().copied().map(Value::Int));
            true
        }

        fn fill_entry_raw_reds(&mut self, out: &mut Vec<i64>) -> bool {
            out.extend_from_slice(&self.live_values);
            true
        }

        fn create_sym(_meta: &Self::Meta, _header_pc: usize) -> Self::Sym {}

        fn is_compatible(&self, _meta: &Self::Meta) -> bool {
            true
        }

        fn restore(&mut self, _meta: &Self::Meta, _values: &[i64]) {
            self.restore_called = true;
        }

        fn restore_values(&mut self, _meta: &Self::Meta, values: &[Value]) {
            self.restored_values = values.to_vec();
        }

        fn collect_jump_args(_sym: &Self::Sym) -> Vec<OpRef> {
            Vec::new()
        }

        fn validate_close(_sym: &Self::Sym, _meta: &Self::Meta) -> bool {
            true
        }
    }

    impl JitState for CountingDoorState {
        type Meta = ();
        type Sym = ();
        type Env = ();

        fn build_meta(&self, _header_pc: usize, _env: &Self::Env) -> Self::Meta {
            self.build_meta_calls.set(self.build_meta_calls.get() + 1);
        }

        fn extract_live(&mut self, _meta: &Self::Meta) -> Vec<i64> {
            Vec::new()
        }

        fn extract_live_values(&mut self, _meta: &Self::Meta) -> Vec<Value> {
            self.extract_live_values_calls
                .set(self.extract_live_values_calls.get() + 1);
            Vec::new()
        }

        fn create_sym(_meta: &Self::Meta, _header_pc: usize) -> Self::Sym {}

        fn is_compatible(&self, _meta: &Self::Meta) -> bool {
            true
        }

        fn restore(&mut self, _meta: &Self::Meta, _values: &[i64]) {}

        fn code_ptr(&self) -> usize {
            self.code_ptr
        }

        fn collect_jump_args(_sym: &Self::Sym) -> Vec<OpRef> {
            Vec::new()
        }

        fn validate_close(_sym: &Self::Sym, _meta: &Self::Meta) -> bool {
            true
        }
    }

    #[derive(Default)]
    struct IncompatibleDoorState;

    impl JitState for IncompatibleDoorState {
        type Meta = ();
        type Sym = ();
        type Env = ();

        fn build_meta(&self, _header_pc: usize, _env: &Self::Env) -> Self::Meta {}

        fn extract_live(&mut self, _meta: &Self::Meta) -> Vec<i64> {
            Vec::new()
        }

        fn create_sym(_meta: &Self::Meta, _header_pc: usize) -> Self::Sym {}

        fn is_compatible(&self, _meta: &Self::Meta) -> bool {
            false
        }

        fn restore(&mut self, _meta: &Self::Meta, _values: &[i64]) {}

        fn collect_jump_args(_sym: &Self::Sym) -> Vec<OpRef> {
            Vec::new()
        }

        fn validate_close(_sym: &Self::Sym, _meta: &Self::Meta) -> bool {
            true
        }
    }

    struct PortalVableState {
        vable: *mut u8,
    }

    impl JitState for PortalVableState {
        type Meta = ();
        type Sym = ();
        type Env = ();

        fn build_meta(&self, _header_pc: usize, _env: &Self::Env) -> Self::Meta {}

        fn extract_live(&mut self, _meta: &Self::Meta) -> Vec<i64> {
            Vec::new()
        }

        fn extract_live_values(&mut self, _meta: &Self::Meta) -> Vec<Value> {
            Vec::new()
        }

        fn create_sym(_meta: &Self::Meta, _header_pc: usize) -> Self::Sym {}

        fn is_compatible(&self, _meta: &Self::Meta) -> bool {
            true
        }

        fn restore(&mut self, _meta: &Self::Meta, _values: &[i64]) {}

        fn collect_jump_args(_sym: &Self::Sym) -> Vec<OpRef> {
            Vec::new()
        }

        fn validate_close(_sym: &Self::Sym, _meta: &Self::Meta) -> bool {
            true
        }

        fn virtualizable_heap_ptr(
            &mut self,
            _meta: &Self::Meta,
            _virtualizable: &str,
            _info: &crate::virtualizable::VirtualizableInfo,
        ) -> Option<*mut u8> {
            Some(self.vable)
        }

        fn __build_virtualizable_info()
        -> Option<std::sync::Arc<crate::virtualizable::VirtualizableInfo>> {
            let mut info = crate::virtualizable::VirtualizableInfo::without_vable_token();
            info.name = "frame".into();
            Some(std::sync::Arc::new(info))
        }

        fn driver_descriptor(&self, _meta: &Self::Meta) -> Option<JitDriverStaticData> {
            Some(JitDriverStaticData::with_virtualizable(
                vec![("pc", Type::Int)],
                vec![("frame", Type::Ref)],
                Some("frame"),
            ))
        }
    }

    /// Compiled-execute sibling of [`PortalVableState`]: the recording
    /// context still has a virtualizable, and the live values match a
    /// compiled loop so `back_edge_internal` actually runs it.
    struct PortalVableExecuteState {
        vable: *mut u8,
        live_values: Vec<Value>,
    }

    impl JitState for PortalVableExecuteState {
        type Meta = ();
        type Sym = ();
        type Env = ();

        fn build_meta(&self, _header_pc: usize, _env: &Self::Env) -> Self::Meta {}

        fn extract_live(&mut self, _meta: &Self::Meta) -> Vec<i64> {
            self.live_values
                .iter()
                .map(|v| match v {
                    Value::Int(i) => *i,
                    Value::Ref(r) => r.as_usize() as i64,
                    Value::Float(f) => f.to_bits() as i64,
                    Value::Void => 0,
                })
                .collect()
        }

        fn extract_live_values(&mut self, _meta: &Self::Meta) -> Vec<Value> {
            self.live_values.clone()
        }

        fn create_sym(_meta: &Self::Meta, _header_pc: usize) -> Self::Sym {}

        fn is_compatible(&self, _meta: &Self::Meta) -> bool {
            true
        }

        fn restore(&mut self, _meta: &Self::Meta, _values: &[i64]) {}

        fn collect_jump_args(_sym: &Self::Sym) -> Vec<OpRef> {
            Vec::new()
        }

        fn validate_close(_sym: &Self::Sym, _meta: &Self::Meta) -> bool {
            true
        }

        fn virtualizable_heap_ptr(
            &mut self,
            _meta: &Self::Meta,
            _virtualizable: &str,
            _info: &crate::virtualizable::VirtualizableInfo,
        ) -> Option<*mut u8> {
            Some(self.vable)
        }

        fn __build_virtualizable_info()
        -> Option<std::sync::Arc<crate::virtualizable::VirtualizableInfo>> {
            let mut info = crate::virtualizable::VirtualizableInfo::without_vable_token();
            info.name = "frame".into();
            Some(std::sync::Arc::new(info))
        }

        fn driver_descriptor(&self, _meta: &Self::Meta) -> Option<JitDriverStaticData> {
            Some(JitDriverStaticData::with_virtualizable(
                vec![("pc", Type::Int)],
                vec![("frame", Type::Ref), ("y", Type::Int)],
                Some("frame"),
            ))
        }
    }

    /// `warmstate.py bound_reached` locals of two jitdrivers share one thread
    /// stack. Each driver reads its own innermost attempt; a second driver's
    /// attempt neither hides nor replaces the first's.
    #[test]
    fn two_drivers_keep_their_own_attempts_on_one_thread() {
        let _test_gil = crate::test_gil();
        let mut a = JitDriver::<CountingDoorState>::new(1);
        let mut b = JitDriver::<CountingDoorState>::new(1);
        a.attempt().meta.portal_call_depth = 5;
        let a_meta = std::ptr::from_ref(a.attempt().meta.as_ref());
        assert_eq!(
            std::ptr::from_ref(b.meta_interp()),
            std::ptr::from_ref(b.meta_shared.as_ref()),
            "no attempt of b yet: b reads its template, not a's attempt"
        );
        b.attempt().meta.portal_call_depth = 7;
        let b_ptr = std::ptr::from_mut(b.attempt());
        assert_eq!(
            b.attempt().header.outer,
            std::ptr::from_mut(a.attempt()) as *mut AttemptHeader,
            "b's attempt encloses a's"
        );
        assert_eq!(std::ptr::from_ref(a.attempt().meta.as_ref()), a_meta);
        assert_eq!(a.attempt().meta.portal_call_depth, 5);
        assert_eq!(a.meta_interp().portal_call_depth, 5);
        assert_eq!(std::ptr::from_mut(b.attempt()), b_ptr);

        a.park_nested_trace();
        assert_eq!(a.attempt().meta.portal_call_depth, 0);
        assert_eq!(b.attempt().meta.portal_call_depth, 7);
        a.restore_nested_trace();
        assert_eq!(std::ptr::from_ref(a.attempt().meta.as_ref()), a_meta);
        assert_eq!(std::ptr::from_mut(b.attempt()), b_ptr);

        b.drop_idle_base_attempt();
        assert_eq!(
            majit_gc::threadlocal::current_trace_attempt(),
            std::ptr::from_mut(a.attempt()) as usize
        );
        drop(b);
        a.release_thread_attempts();
        assert_eq!(majit_gc::threadlocal::current_trace_attempt(), 0);
    }

    /// An attempt belongs to the driver whose live list holds it, wherever the
    /// driver value moves. Swapping two drivers swaps which attempt each reads.
    #[test]
    fn swapped_drivers_read_the_attempts_their_lists_hold() {
        let _test_gil = crate::test_gil();
        let mut a = JitDriver::<CountingDoorState>::new(1);
        let mut b = JitDriver::<CountingDoorState>::new(1);
        let a_ptr = std::ptr::from_mut(a.attempt());
        let b_ptr = std::ptr::from_mut(b.attempt());
        std::mem::swap(&mut a, &mut b);
        assert_eq!(std::ptr::from_mut(a.attempt()), b_ptr);
        assert_eq!(std::ptr::from_mut(b.attempt()), a_ptr);
        drop(a);
        drop(b);
        assert_eq!(majit_gc::threadlocal::current_trace_attempt(), 0);
    }

    /// Dropping a driver while another thread, parked outside the GIL, holds
    /// one of its attempts inside another driver's unlinks that attempt from
    /// the other thread's chain.
    #[test]
    fn dropping_a_driver_unlinks_its_attempt_from_a_parked_thread() {
        struct DriverPtr(usize);
        unsafe impl Send for DriverPtr {}

        majit_gc::rgil::allocate();
        let (outer, inner) = {
            let _gil = majit_gc::rgil::GilGuard::acquire();
            (
                Box::into_raw(Box::new(JitDriver::<CountingDoorState>::new(1))) as usize,
                Box::into_raw(Box::new(JitDriver::<CountingDoorState>::new(1))) as usize,
            )
        };
        let (linked_tx, linked_rx) = std::sync::mpsc::channel::<usize>();
        let (dropped_tx, dropped_rx) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn({
            let outer = DriverPtr(outer);
            let inner = DriverPtr(inner);
            move || {
                majit_gc::shadow_stack::register_mutator();
                majit_gc::gc_sync::register_thread_parked();
                {
                    let _gil = majit_gc::rgil::GilGuard::acquire();
                    let o = unsafe { &mut *(outer.0 as *mut JitDriver<CountingDoorState>) };
                    let i = unsafe { &mut *(inner.0 as *mut JitDriver<CountingDoorState>) };
                    let outer_attempt = std::ptr::from_mut(o.attempt()) as usize;
                    let _ = i.attempt();
                    linked_tx.send(outer_attempt).unwrap();
                }
                dropped_rx.recv().unwrap();
                {
                    let _gil = majit_gc::rgil::GilGuard::acquire();
                    let o = unsafe { &mut *(outer.0 as *mut JitDriver<CountingDoorState>) };
                    assert_eq!(
                        majit_gc::threadlocal::current_trace_attempt(),
                        std::ptr::from_mut(o.attempt()) as usize,
                        "the chain head falls back to the outer driver's attempt"
                    );
                }
                majit_gc::gc_sync::gc_thread_die();
                assert_eq!(majit_gc::threadlocal::current_trace_attempt(), 0);
            }
        });

        let outer_attempt = linked_rx.recv().unwrap();
        {
            let _gil = majit_gc::rgil::GilGuard::acquire();
            unsafe { drop(Box::from_raw(inner as *mut JitDriver<CountingDoorState>)) };
        }
        dropped_tx.send(()).unwrap();
        worker.join().expect("worker thread");
        let _gil = majit_gc::rgil::GilGuard::acquire();
        let o = unsafe { Box::from_raw(outer as *mut JitDriver<CountingDoorState>) };
        assert!(outer_attempt != 0);
        drop(o);
    }

    /// `warmstate.py` `bound_reached` constructs a fresh MetaInterp. Nested
    /// writes to per-attempt fields must not survive restoring the boxed
    /// outer object.
    #[test]
    fn park_nested_trace_restores_outer_attempt() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        let outer_metainterp = std::ptr::from_ref(driver.attempt().meta.as_ref());
        let shared_staticdata = std::sync::Arc::as_ptr(&driver.attempt().meta.staticdata);
        let shared_backend = std::sync::Arc::as_ptr(&driver.attempt().meta.backend);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = CountingDoorState::default();
        let key = gk(2166);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        driver.note_compile_trace_success();
        driver.attempt().last_bridge_is_exception_guard = true;
        driver.attempt().meta.last_exc_value = 0xA000;
        driver.attempt().meta.portal_call_depth = 3;

        driver.park_nested_trace();
        assert_ne!(
            std::ptr::from_ref(driver.attempt().meta.as_ref()),
            outer_metainterp,
            "warmstate.py bound_reached constructs a fresh MetaInterp"
        );
        assert_eq!(
            std::sync::Arc::as_ptr(&driver.attempt().meta.staticdata),
            shared_staticdata,
        );
        let outer = driver.attempt().header.outer as *mut TraceAttempt<CountingDoorState>;
        assert!(!outer.is_null(), "suspended outer MetaInterp");
        assert_eq!(
            unsafe { std::sync::Arc::as_ptr(&(*outer).meta.staticdata) },
            shared_staticdata,
        );
        assert_eq!(
            std::sync::Arc::as_ptr(&driver.attempt().meta.backend),
            shared_backend,
        );
        assert_eq!(
            unsafe { std::sync::Arc::as_ptr(&(*outer).meta.backend) },
            shared_backend,
        );
        assert!(!driver.is_tracing());
        assert!(!driver.compile_trace_success_pending());
        assert!(!driver.attempt().last_bridge_is_exception_guard);
        assert_eq!(driver.attempt().meta.last_exc_value, 0);
        assert_eq!(driver.attempt().meta.portal_call_depth, 0);

        driver.note_compile_trace_success();
        driver.attempt().last_bridge_is_exception_guard = true;
        driver.attempt().meta.last_exc_value = 0xDEAD;
        driver.attempt().meta.portal_call_depth = 9;

        driver.restore_nested_trace();
        assert_eq!(
            std::ptr::from_ref(driver.attempt().meta.as_ref()),
            outer_metainterp
        );
        assert_eq!(
            std::sync::Arc::as_ptr(&driver.attempt().meta.staticdata),
            shared_staticdata,
        );
        assert!(driver.is_tracing());
        assert!(driver.compile_trace_success_pending());
        assert!(driver.attempt().last_bridge_is_exception_guard);
        assert_eq!(driver.attempt().meta.last_exc_value, 0xA000);
        assert_eq!(driver.attempt().meta.portal_call_depth, 3);
    }

    /// Two OS threads under the GIL each keep their own MetaInterp. Thread A
    /// parks a nested attempt, releases the GIL; thread B observes a different
    /// MetaInterp, pushes and pops its own nest; A re-acquires and sees the
    /// same address. `warmstate.py bound_reached` is a local on that thread.
    #[test]
    fn nested_attempts_are_per_thread_under_gil() {
        struct DriverPtr(usize);
        unsafe impl Send for DriverPtr {}

        majit_gc::rgil::allocate();
        let driver = {
            let _gil = majit_gc::rgil::GilGuard::acquire();
            Box::into_raw(Box::new(JitDriver::<CountingDoorState>::new(1))) as usize
        };
        let (a_ready_tx, a_ready_rx) = std::sync::mpsc::channel::<usize>();
        let (b_done_tx, b_done_rx) = std::sync::mpsc::channel::<()>();

        let t_a = std::thread::spawn({
            let driver = DriverPtr(driver);
            move || {
                majit_gc::shadow_stack::register_mutator();
                majit_gc::gc_sync::register_thread_parked();
                let addr = {
                    let _gil = majit_gc::rgil::GilGuard::acquire();
                    let d = unsafe { &mut *(driver.0 as *mut JitDriver<CountingDoorState>) };
                    d.park_nested_trace();
                    let addr = std::ptr::from_ref(d.meta_interp()) as usize;
                    a_ready_tx.send(addr).unwrap();
                    addr
                };
                b_done_rx.recv().unwrap();
                {
                    let _gil = majit_gc::rgil::GilGuard::acquire();
                    let d = unsafe { &mut *(driver.0 as *mut JitDriver<CountingDoorState>) };
                    assert_eq!(std::ptr::from_ref(d.meta_interp()) as usize, addr);
                    d.restore_nested_trace();
                }
                majit_gc::gc_sync::gc_thread_die();
                assert_eq!(majit_gc::threadlocal::current_trace_attempt(), 0);
            }
        });

        let t_b = std::thread::spawn({
            let driver = DriverPtr(driver);
            move || {
                majit_gc::shadow_stack::register_mutator();
                majit_gc::gc_sync::register_thread_parked();
                let a_addr = a_ready_rx.recv().unwrap();
                {
                    let _gil = majit_gc::rgil::GilGuard::acquire();
                    let d = unsafe { &mut *(driver.0 as *mut JitDriver<CountingDoorState>) };
                    let _ = d.attempt();
                    let b_addr = std::ptr::from_ref(d.meta_interp()) as usize;
                    assert_ne!(b_addr, a_addr, "thread B must not reuse A's MetaInterp");
                    d.park_nested_trace();
                    let nested = std::ptr::from_ref(d.meta_interp()) as usize;
                    assert_ne!(nested, b_addr);
                    assert_ne!(nested, a_addr);
                    d.restore_nested_trace();
                    assert_eq!(std::ptr::from_ref(d.meta_interp()) as usize, b_addr);
                }
                majit_gc::gc_sync::gc_thread_die();
                assert_eq!(majit_gc::threadlocal::current_trace_attempt(), 0);
                b_done_tx.send(()).unwrap();
            }
        });

        t_b.join().expect("thread B");
        t_a.join().expect("thread A");
        let _gil = majit_gc::rgil::GilGuard::acquire();
        unsafe { drop(Box::from_raw(driver as *mut JitDriver<CountingDoorState>)) };
    }

    /// `with_trace_ctx_and_framestack` parks the recorder in `compile_tracing`
    /// while a residual runs, so `is_tracing()` is false and the outer
    /// attempt must still park (`warmstate.py bound_reached` is a fresh
    /// MetaInterp).
    #[test]
    fn park_nested_trace_covers_a_recorder_in_compile_tracing() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = CountingDoorState::default();
        let key = gk(2166);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        driver.attempt().meta.compile_tracing = driver.attempt().meta.tracing.take();
        assert!(!driver.is_tracing());
        assert!(driver.trace_attempt_in_progress());
        driver.attempt().meta.pending_vable_ptr = 0x5eed as *const u8;

        driver.park_nested_trace();
        assert!(!driver.trace_attempt_in_progress());
        assert!(driver.attempt().meta.pending_vable_ptr.is_null());
        driver.attempt().meta.pending_vable_ptr = 0xbeef as *const u8;

        driver.restore_nested_trace();
        assert!(driver.attempt().meta.compile_tracing.is_some());
        assert!(driver.trace_attempt_in_progress());
        assert_eq!(driver.attempt().meta.pending_vable_ptr, 0x5eed as *const u8);
    }

    /// `execute_assembler` keeps `virtualizable` live across
    /// `func_execute_token`. After the minor that promotes it, the from-space
    /// stub is smashed the way a later nursery allocation reuses that address.
    /// Restore must publish the promoted object, which is the word the owner
    /// slot holds, and a present null must not clear array lengths the way an
    /// absent capture does.
    ///
    /// `store_singleton` is process-global, so the body runs in a child of
    /// this libtest process.
    #[test]
    fn saved_outer_vable_root_tracks_nursery_promotion() {
        const CHILD: &str = "MAJIT_SAVED_VABLE_ROOT_CHILD";
        const TEST_NAME: &str = "jitdriver::tests::saved_outer_vable_root_tracks_nursery_promotion";
        if std::env::var_os(CHILD).is_none() {
            let exe = std::env::current_exe().expect("test executable");
            let out = std::process::Command::new(exe)
                .args(["--exact", TEST_NAME, "--nocapture"])
                .env(CHILD, "1")
                .env_remove("PYPY_GC_NURSERY_DEBUG")
                .output()
                .expect("spawn saved-vable child");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "child status {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
                out.status
            );
            return;
        }

        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                majit_gc::set_active_gc_owns_object(None);
                majit_gc::shadow_stack::unregister_mutator();
                majit_gc::gc_sync::unregister_thread();
            }
        }

        assert!(
            !majit_gc::gc_sync::is_initialized(),
            "child process must start without a collector"
        );
        majit_gc::gc_sync::store_singleton(Box::new(majit_gc::collector::MiniMarkGC::new()));
        majit_gc::shadow_stack::register_mutator();
        majit_gc::gc_sync::register_thread();
        let _guard = Guard;
        majit_gc::set_active_gc_owns_object(Some(|addr| {
            majit_gc::gc_sync::is_initialized()
                && majit_gc::gc_sync::gc_query_reentrant(|gc| gc.is_managed_heap_object(addr))
        }));

        let driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.set_vable_array_lengths(vec![3]);
        JitDriver::<CountingDoorState>::restore_trace_vable_ptr_at(
            driver.ensure_attempt(),
            &SavedVablePtr::absent(),
        );
        assert!(driver.attempt().meta.pending_vable_ptr.is_null());
        assert!(
            driver.attempt().meta.vable_array_lengths.is_empty(),
            "absent capture clears array lengths"
        );

        driver.attempt().meta.set_vable_array_lengths(vec![4]);
        JitDriver::<CountingDoorState>::restore_trace_vable_ptr_at(
            driver.ensure_attempt(),
            &SavedVablePtr::from_optional(Some(std::ptr::null())),
        );
        assert!(driver.attempt().meta.pending_vable_ptr.is_null());
        assert_eq!(
            driver.attempt().meta.vable_array_lengths,
            &[4],
            "present null keeps array lengths"
        );

        let fake = SavedVablePtr::from_optional(Some(0x5eed as *const u8));
        assert!(
            fake.root.is_none(),
            "a pointer the collector does not own is not planted"
        );
        assert_eq!(fake.current(), Some(0x5eed as *const u8));
        JitDriver::<CountingDoorState>::restore_trace_vable_ptr_at(driver.ensure_attempt(), &fake);
        assert_eq!(driver.attempt().meta.pending_vable_ptr, 0x5eed as *const u8);
        assert_eq!(driver.attempt().meta.vable_array_lengths, &[4]);

        const MAGIC: u64 = 0x5A7E_D00D_11C0;
        let obj = majit_gc::gc_sync::gc_op(|gc| {
            let tid = gc.register_type(majit_gc::trace::TypeInfo::simple(16));
            let obj = gc.alloc_with_type(tid, 16);
            assert_ne!(obj.0, 0, "nursery allocation failed");
            unsafe { std::ptr::write(obj.0 as *mut u64, MAGIC) };
            obj
        });
        assert!(
            majit_gc::gc_is_nursery_object(obj.0),
            "fixture object must start in the nursery"
        );
        let saved = SavedVablePtr::from_optional(Some(obj.0 as *const u8));
        assert!(saved.root.is_some(), "nursery object must be an owner root");

        majit_gc::gc_sync::gc_op(|gc| gc.do_collect_nursery());
        let promoted = saved.current().expect("present root") as usize;
        assert_ne!(
            promoted, obj.0,
            "rooted nursery object must leave the nursery"
        );
        // The first capture is the separate owner that promoted this object.
        // Capturing the stale address now must normalize it immediately.
        let forwarded_capture = SavedVablePtr::from_optional(Some(obj.0 as *const u8));
        assert!(forwarded_capture.root.is_some());
        assert_eq!(forwarded_capture.current(), Some(promoted as *const u8));
        unsafe {
            let hdr = majit_gc::header::header_of(obj.0);
            assert!(
                (*hdr).is_forwarded(),
                "fixture must retain a forwarding stub"
            );
            {
                assert_eq!(
                    majit_gc::header::GcHeader::forwarding_address(hdr),
                    promoted
                );
                // A later bump reuses this address and destroys the stub.
                // Snapping the captured word can no longer find the object.
                (hdr as *mut usize).write(0);
                (obj.0 as *mut usize).write(0);
            }
        }
        assert_eq!(
            saved.current().expect("present root") as usize,
            promoted,
            "the owner slot, not the from-space stub, names the object"
        );
        assert_eq!(unsafe { std::ptr::read(promoted as *const u64) }, MAGIC);

        JitDriver::<CountingDoorState>::restore_trace_vable_ptr_at(driver.ensure_attempt(), &saved);
        assert_eq!(driver.attempt().meta.pending_vable_ptr as usize, promoted);
        assert_eq!(driver.attempt().meta.vable_array_lengths, &[4]);
    }

    fn dummy_abort_framestack() -> crate::pyjitpl::MIFrameStack {
        let mut b = crate::jitcode::JitCodeBuilder::default();
        b.ref_return(0);
        crate::pyjitpl::MIFrameStack::new(crate::pyjitpl::MIFrame::new(Arc::new(b.finish()), 0))
    }

    /// A published latch is one convert image: `0` / `false` are values,
    /// not absent. `blackhole.py convert_and_run_from_pyjitpl` does not
    /// mix the latch with `metainterp.last_exc_value` or the action flag.
    #[test]
    fn pending_abort_blackhole_uses_latched_exc_even_when_zero() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = CountingDoorState::default();
        let key = gk(2166);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        driver.merge_point(|meta, _sym| {
            let ctx = meta.tracing.as_mut().expect("tracing session");
            let stack = dummy_abort_framestack();
            let banks = stack
                .frames
                .iter()
                .map(crate::BlackholeAbortBanks::sized_for)
                .collect();
            ctx.aborted_walk = Some(crate::AbortedWalkImage {
                last_exc_value: 0,
                raising_exception: false,
                banks,
            });
            ctx.aborted_framestack = Some(stack);
            meta.last_exc_value = 0xFEED;
            TraceAction::SwitchToBlackhole(crate::SwitchToBlackhole {
                reason: crate::counters::ABORT_ESCAPE,
                raising_exception: true,
            })
        });
        let pending = driver
            .pending_abort_blackhole_mut()
            .expect("Abort arm staged a convert image");
        assert_eq!(pending.last_exc_value, 0);
        assert!(!pending.raising_exception);
        assert!(pending.abort_banks.is_some());
    }

    /// Without a latched framestack, convert reads `metainterp.last_exc_value`
    /// and the `SwitchToBlackhole` being handled.
    #[test]
    fn pending_abort_blackhole_uses_meta_exc_when_no_latch() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = CountingDoorState::default();
        let key = gk(2166);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        driver.merge_point(|meta, _sym| {
            // `MetaInterp::interpret` (`pyjitpl.py` `_interpret`) owns live
            // frames on `MetaInterp.framestack`.
            meta.interpret_framestack_for_abort = true;
            meta.framestack = dummy_abort_framestack();
            meta.last_exc_value = 0xFEED;
            TraceAction::SwitchToBlackhole(crate::SwitchToBlackhole {
                reason: crate::counters::ABORT_ESCAPE,
                raising_exception: true,
            })
        });
        let pending = driver
            .pending_abort_blackhole_mut()
            .expect("Abort arm staged a convert image");
        assert_eq!(pending.last_exc_value, 0xFEED);
        assert!(pending.raising_exception);
    }

    /// FBW publishes live frames only through `aborted_framestack`. After
    /// `discard_staged_abort` that latch is None and `MetaInterp.framestack`
    /// is the GUARD rebuild (`handle_guard_failure`). `pyjitpl.py
    /// handle_guard_failure` does not convert that stack: no
    /// `SwitchToBlackhole` means `resume_in_blackhole`.
    #[test]
    fn pending_abort_blackhole_skips_guard_rebuild_when_fbw_latch_missing() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = CountingDoorState::default();
        let key = gk(2166);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        driver.merge_point(|meta, _sym| {
            assert!(meta.tracing.as_ref().unwrap().aborted_framestack.is_none());
            assert!(!meta.interpret_framestack_for_abort);
            meta.framestack = dummy_abort_framestack();
            TraceAction::Abort
        });
        assert!(
            driver.pending_abort_blackhole_mut().is_none(),
            "FBW abort without a published latch must not convert MetaInterp.framestack"
        );
    }

    /// A caught panic abort has no executable blackhole continuation
    /// (`run_blackhole_interp_to_cancel_tracing` / `publish_walk_abort_handoff`).
    #[test]
    fn pending_abort_blackhole_skips_when_abort_after_panic() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = CountingDoorState::default();
        let key = gk(2166);
        {
            let pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key.get_uhash(),
                Some((&key.values, &key.types)),
                pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        driver.merge_point(|meta, _sym| {
            meta.interpret_framestack_for_abort = true;
            meta.framestack = dummy_abort_framestack();
            meta.tracing.as_mut().unwrap().abort_after_panic = true;
            TraceAction::Abort
        });
        assert!(
            driver.pending_abort_blackhole_mut().is_none(),
            "panic abort must not stage interpret framestack as a blackhole"
        );
    }

    /// Extra-area `FrontendResrefOwner` captures the distinct MetaInterp.
    /// A nested attempt must resolve the outer area against its recorder
    /// (`history.py RefFrontendOp._resref` lives on that attempt's box).
    #[test]
    fn park_nested_trace_resolves_an_outer_area_against_the_outer_recorder() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = CountingDoorState::default();
        let outer = gk(2166);
        let inner = gk(2167);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&outer.values, &outer.types);
            driver.force_start_tracing(
                outer.get_uhash(),
                Some((&outer.values, &outer.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());

        let ref_a = GcRef(0xA000);
        let outer_opref = driver
            .attempt()
            .meta
            .tracing
            .as_mut()
            .unwrap()
            .record_same_as(OpRef::const_ptr(ref_a), Type::Ref);
        let owner = crate::FrontendResrefOwner::from_metainterp(&driver.attempt().meta);

        driver.park_nested_trace();
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&inner.values, &inner.types);
            driver.force_start_tracing(
                inner.get_uhash(),
                Some((&inner.values, &inner.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());

        let ref_b = GcRef(0xB000);
        let inner_opref = driver
            .attempt()
            .meta
            .tracing
            .as_mut()
            .unwrap()
            .record_same_as(OpRef::const_ptr(ref_b), Type::Ref);
        assert_eq!(
            outer_opref.raw(),
            inner_opref.raw(),
            "indices restart per recorder so the outer OpRef raw names B on the inner recorder"
        );

        let mut seen = Vec::new();
        owner.forward(outer_opref, &mut |r| seen.push(*r));
        assert_eq!(seen, vec![ref_a]);

        let inner_owner = crate::FrontendResrefOwner::from_metainterp(&driver.attempt().meta);
        let mut seen_inner = Vec::new();
        inner_owner.forward(inner_opref, &mut |r| seen_inner.push(*r));
        assert_eq!(seen_inner, vec![ref_b]);

        driver.attempt().meta.abort_trace_live(false);
        assert!(!driver.is_tracing());
        driver.restore_nested_trace();
        let mut seen_restored = Vec::new();
        owner.forward(outer_opref, &mut |r| seen_restored.push(*r));
        assert_eq!(seen_restored, vec![ref_a]);
    }

    /// `warmstate.py bound_reached` retains the outer MetaInterp while the
    /// nested trace runs. Its compile roots and exception fields remain live.
    #[test]
    fn suspended_metainterp_compile_and_exception_roots_are_forwarded() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.last_exc_value = 0xA000;
        driver.attempt().meta.forced_virtualizable = 0xA000;
        let mut snapshot = OpRef::const_ptr(GcRef(0xB000));
        driver
            .attempt()
            .meta
            .compile_snapshot_refs
            .push((&raw mut snapshot) as usize);

        driver.park_nested_trace();
        assert_eq!(driver.attempt().meta.last_exc_value, 0);
        driver.walk_active_trace_refs(|slot| {
            if slot.0 == 0xA000 {
                slot.0 = 0xA100;
            }
        });
        driver.walk_compile_snapshot_refs(|slot| {
            if slot.0 == 0xB000 {
                slot.0 = 0xB100;
            }
        });
        driver.restore_nested_trace();

        assert_eq!(driver.attempt().meta.last_exc_value, 0xA100);
        assert_eq!(driver.attempt().meta.forced_virtualizable, 0xA100);
        assert_eq!(snapshot.as_const_ptr(), Some(GcRef(0xB100)));
    }

    /// `with_trace_ctx_and_framestack` parks History in `compile_tracing`
    /// while `profiler_tracing_active` stays set (`pyjitpl.py`
    /// `compile_and_run_once` keeps `start_tracing` open across
    /// `interpret`). Nested `bound_reached` still parks that attempt.
    #[test]
    fn park_nested_trace_parks_compile_tracing_walk_window() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = CountingDoorState::default();
        let outer = gk(2166);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&outer.values, &outer.types);
            driver.force_start_tracing(
                outer.get_uhash(),
                Some((&outer.values, &outer.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        assert!(driver.attempt().meta.profiler_tracing_active);
        driver.attempt().meta.compile_tracing = driver.attempt().meta.tracing.take();
        assert!(!driver.is_tracing());
        assert!(driver.has_live_metainterp_attempt());

        driver.park_nested_trace();
        assert!(!driver.has_live_metainterp_attempt());
        assert!(!driver.attempt().meta.profiler_tracing_active);
        assert!(driver.attempt().meta.compile_tracing.is_none());

        let inner = gk(2167);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&inner.values, &inner.types);
            driver.force_start_tracing(
                inner.get_uhash(),
                Some((&inner.values, &inner.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        assert!(driver.attempt().meta.profiler_tracing_active);

        let cell = driver.starting_jitcell().expect("attempt marked a cell");
        driver.close_bound_reached_attempt(&cell);
        driver.restore_nested_trace();
        assert!(driver.attempt().meta.compile_tracing.is_some());
        assert!(driver.attempt().meta.profiler_tracing_active);
        assert!(!driver.is_tracing());
    }

    /// `warmstate.py bound_reached` finally drops the throwaway MetaInterp.
    /// A compile_and_run_once that returns while still tracing must not leave
    /// the reused MetaInterp's History as extra roots.
    #[test]
    fn close_bound_reached_attempt_discards_unfinished_tracing() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = CountingDoorState::default();
        let key = gk(2166);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        driver.attempt().meta.single_pass_ref_scalar_values = Some(vec![0xBEEF, 0xF00D]);
        driver.attempt().meta.set_vable_ptr(0xBEEF as *const u8);
        let mut b = crate::jitcode::JitCodeBuilder::default();
        b.ref_return(0);
        let mut frame = crate::pyjitpl::MIFrame::new(Arc::new(b.finish()), 0);
        frame.ref_regs[0] = Some(OpRef::const_ptr(GcRef(0xAAAA)));
        driver.attempt().meta.framestack = crate::pyjitpl::MIFrameStack::new(frame);
        let mut before = 0usize;
        driver.walk_active_trace_refs(|_| before += 1);
        assert!(
            before >= 2,
            "pending_vable_ptr and the MIFrame ConstPtr are extra roots"
        );

        let cell = driver.starting_jitcell().expect("attempt marked a cell");
        driver.close_bound_reached_attempt(&cell);
        assert!(!driver.is_tracing());
        assert!(driver.attempt().sym.is_none());
        assert!(
            driver
                .attempt()
                .meta
                .single_pass_ref_scalar_values
                .is_none()
        );
        assert_eq!(driver.attempt().meta.framestack.len(), 0);
        let mut after = 0usize;
        driver.walk_active_trace_refs(|_| after += 1);
        assert_eq!(
            after, 0,
            "attempt end drops leftover walk_active_trace_refs"
        );
    }

    /// Closing the inner attempt must not drop a parked outer History.
    #[test]
    fn close_bound_reached_attempt_leaves_parked_outer_tracing() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = CountingDoorState::default();
        let outer = gk(2166);
        let inner = gk(2167);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&outer.values, &outer.types);
            driver.force_start_tracing(
                outer.get_uhash(),
                Some((&outer.values, &outer.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        driver.park_nested_trace();
        assert!(!driver.is_tracing());
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&inner.values, &inner.types);
            driver.force_start_tracing(
                inner.get_uhash(),
                Some((&inner.values, &inner.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        let cell = driver.starting_jitcell().expect("attempt marked a cell");
        driver.close_bound_reached_attempt(&cell);
        assert!(!driver.is_tracing());
        driver.restore_nested_trace();
        assert!(driver.is_tracing());
    }

    /// compile.py handle_fail does not refuse a bridge because another
    /// MetaInterp is tracing (`_trace_and_compile_from_bridge` constructs
    /// a new one). The reused driver parks the outer attempt around that
    /// inner walk; after the inner abort, `is_tracing()` is true again and
    /// History.length is unchanged.
    #[test]
    fn park_nested_trace_bridge_abort_leaves_outer_history() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = CountingDoorState::default();
        let outer = gk(2166);
        let inner = gk(2167);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&outer.values, &outer.types);
            driver.force_start_tracing(
                outer.get_uhash(),
                Some((&outer.values, &outer.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        let box_i = driver.attempt().meta.tracing.as_mut().unwrap().const_int(7);
        let _ = driver
            .attempt()
            .meta
            .tracing
            .as_mut()
            .unwrap()
            .record_same_as(box_i, Type::Int);
        let outer_history_len = driver.attempt().meta.tracing.as_ref().unwrap().num_ops();
        assert!(
            outer_history_len > 0,
            "outer History.length must be distinctive"
        );

        driver.park_nested_trace();
        assert!(!driver.is_tracing());
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&inner.values, &inner.types);
            driver.force_start_tracing(
                inner.get_uhash(),
                Some((&inner.values, &inner.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        driver.attempt().meta.abort_trace_live(false);
        assert!(!driver.is_tracing());
        driver.restore_nested_trace();
        assert!(driver.is_tracing());
        assert_eq!(
            driver.attempt().meta.tracing.as_ref().unwrap().num_ops(),
            outer_history_len
        );
    }

    /// `warmstate.py maybe_compile_and_run` `*args` die with the portal
    /// entry. A `sync_before` seed that did not become an attempt must
    /// be gone when that door returns.
    #[test]
    fn pending_vable_ptr_null_after_portal_entry_without_tracing() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<PortalVableState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = PortalVableState {
            vable: 0xBEEF as *mut u8,
        };
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_one((0) as usize);
            driver.force_start_tracing(2166, None, _zbh_pin.save(), 0, &mut state, &())
        };
        assert!(!driver.is_tracing());
        assert!(
            driver.attempt().meta.pending_vable_ptr.is_null(),
            "pending_vable_ptr must not outlive a portal entry that did not start tracing"
        );
        let mut after = 0usize;
        driver.walk_active_trace_refs(|_| after += 1);
        assert_eq!(after, 0);
    }

    /// `compile.py make_and_attach_done_descrs([self, cpu])` runs from
    /// `MetaInterp::new`, which `JitDriver::new` calls, and again from
    /// `finish_setup_descrs_for_jitdrivers` when the descriptor is registered.
    /// The int cell is that singleton's address.
    #[cfg(all(feature = "dynasm", not(feature = "cranelift")))]
    #[test]
    fn driver_setup_publishes_done_int_cell() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        let cell = driver
            .attempt()
            .meta
            .backend()
            .done_with_this_frame_descr_int_cell();
        assert_ne!(cell, 0);
        assert_eq!(
            cell,
            driver
                .attempt()
                .meta
                .backend()
                .attached_done_with_this_frame_descr_int()
        );
        driver.ensure_descriptor_registered();
        assert_eq!(
            driver
                .attempt()
                .meta
                .backend()
                .done_with_this_frame_descr_int_cell(),
            cell
        );
    }

    impl JitState for TypedInputState {
        type Meta = ();
        type Sym = ();
        type Env = ();

        fn build_meta(&self, _header_pc: usize, _env: &Self::Env) -> Self::Meta {}

        fn extract_live(&mut self, _meta: &Self::Meta) -> Vec<i64> {
            self.raw_live_values.clone()
        }

        fn extract_live_values(&mut self, _meta: &Self::Meta) -> Vec<Value> {
            self.typed_live_values.clone()
        }

        fn fill_entry_reds_without_meta(&mut self, out: &mut Vec<Value>) -> bool {
            out.extend_from_slice(&self.typed_live_values);
            true
        }

        fn fill_entry_raw_reds(&mut self, out: &mut Vec<i64>) -> bool {
            out.extend(self.typed_live_values.iter().map(|value| match value {
                Value::Int(v) => *v,
                Value::Ref(r) => r.as_usize() as i64,
                Value::Float(v) => v.to_bits() as i64,
                Value::Void => 0,
            }));
            true
        }

        fn create_sym(_meta: &Self::Meta, _header_pc: usize) -> Self::Sym {}

        fn is_compatible(&self, _meta: &Self::Meta) -> bool {
            true
        }

        fn restore(&mut self, _meta: &Self::Meta, _values: &[i64]) {
            self.raw_restore_calls += 1;
        }

        fn restore_values(&mut self, _meta: &Self::Meta, values: &[Value]) {
            self.typed_restore_calls += 1;
            self.restored_values = values.to_vec();
        }

        fn collect_jump_args(_sym: &Self::Sym) -> Vec<OpRef> {
            Vec::new()
        }

        fn validate_close(_sym: &Self::Sym, _meta: &Self::Meta) -> bool {
            true
        }
    }

    impl JitState for NonTraceableState {
        type Meta = ();
        type Sym = ();
        type Env = ();

        fn can_trace(&self) -> bool {
            false
        }

        fn build_meta(&self, _header_pc: usize, _env: &Self::Env) -> Self::Meta {}

        fn extract_live(&mut self, _meta: &Self::Meta) -> Vec<i64> {
            Vec::new()
        }

        fn create_sym(_meta: &Self::Meta, _header_pc: usize) -> Self::Sym {}

        fn is_compatible(&self, _meta: &Self::Meta) -> bool {
            true
        }

        fn restore(&mut self, _meta: &Self::Meta, _values: &[i64]) {}

        fn collect_jump_args(_sym: &Self::Sym) -> Vec<OpRef> {
            Vec::new()
        }

        fn validate_close(_sym: &Self::Sym, _meta: &Self::Meta) -> bool {
            true
        }
    }

    fn compiled_structured_back_edge_fixture() -> (
        JitDriver<TypedRestoreState>,
        u64,
        GreenKey,
        TypedRestoreState,
    ) {
        let code = 0x7100usize;
        let pc = 19usize;
        let key = GreenKey::with_types(
            vec![pc as i64, 0, code as i64],
            vec![Type::Int, Type::Int, Type::Ref],
        );
        let mut driver = JitDriver::<TypedRestoreState>::new(1);
        driver.declare_schema(
            vec![("pc", Type::Int), ("zero", Type::Int), ("code", Type::Ref)],
            vec![("y", Type::Int)],
        );
        driver.ensure_descriptor_registered();
        // A real frontend constructs its JitDriver before hashing any Ref
        // greens: WarmEnterState::new installs the GC-owned identity-hash
        // resolver.  Keep the fixture in that order too, otherwise `hash`
        // uses raw pointer bits while the compiled-entry door recomputes the
        // same key through the installed, move-stable identity hash.
        let hash = key.get_uhash();
        // `resume.py blackhole_from_resumedata` indexes
        // `metainterp_sd.jitcodes[jitcode_pos]` unconditionally.  The guard
        // snapshot below names jitcode 0, so give the fixture the same
        // codewriter-owned registry a real translated portal always has.
        // Returning the one restored int also lets the synthetic failing
        // guard finish its reconstructed frame normally.
        let mut resume_asm = majit_jitcode::codewriter::assembler::Assembler::new();
        resume_asm.register_insn("live/", crate::jitcode::insns::BC_LIVE);
        resume_asm.register_insn(
            "catch_exception/L",
            crate::jitcode::insns::BC_CATCH_EXCEPTION,
        );
        resume_asm.register_insn("rvmprof_code/ii", crate::jitcode::insns::BC_RVMPROF_CODE);
        let mut resume_builder = crate::JitCodeBuilder::new();
        resume_builder.live(&mut resume_asm, &[0], &[], &[]);
        resume_builder.int_return(0);
        let resume_jitcode = resume_builder.finish();
        resume_jitcode.set_index(0);
        driver.install_canonical_liveness(&resume_asm);
        driver
            .meta_interp_mut()
            .install_jitcodes(vec![Arc::new(resume_jitcode)]);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let live = [Value::Int(1)];
        assert!(matches!(
            {
                let _zbh_pin = crate::warmstate::GreenRefPin::pin_one((code) as usize);
                driver.attempt().meta.on_back_edge_typed(
                    hash,
                    _zbh_pin.save(),
                    pc,
                    None,
                    None,
                    &live,
                )
            },
            BackEdgeAction::StartedTracing,
        ));
        {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("trace starts at threshold 1");
            let i0 = OpRef::input_arg_int(0);
            let guard = ctx.record_guard(OpCode::GuardFalse, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[i0], 0, 0);
            ctx.set_fail_args(guard, &[i0]);
        }
        let jump_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        assert!(driver.has_compiled_loop(hash));
        let state = TypedRestoreState {
            live_values: vec![1],
            ..Default::default()
        };
        (driver, hash, key, state)
    }

    /// `warmstate.py maybe_compile_and_run` consults `confirm_enter_jit`
    /// after finding a procedure token and before raising
    /// `EnterJitAssembler`; the structured back-edge door owes the same veto.
    #[test]
    fn a_confirm_enter_jit_veto_stops_the_structured_back_edge_compiled_door() {
        let _test_gil = crate::test_gil();
        static CONFIRMS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        fn refuse(_args: &[Value]) -> bool {
            CONFIRMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            false
        }

        CONFIRMS.store(0, std::sync::atomic::Ordering::Relaxed);
        let (mut driver, hash, key, mut state) = compiled_structured_back_edge_fixture();
        let compiled_entries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted_entries = Arc::clone(&compiled_entries);
        driver.set_on_compiled_entry(move |_, _| {
            counted_entries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_confirm_enter_jit(Some(refuse));
        let mut pre_ran = false;

        let outcome = driver.back_edge_structured(
            hash,
            &key.values,
            (GreenSlotInt, GreenSlotInt, GreenSlotRef),
            19,
            &mut state,
            &(),
            || pre_ran = true,
            None,
        );

        assert_eq!(outcome, None);
        assert_eq!(CONFIRMS.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert!(!pre_ran, "a veto returns before the compiled-entry pre-run");
        assert_eq!(
            compiled_entries.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "the rejected structured back edge must not enter compiled code",
        );
    }

    /// The positive control distinguishes a working confirmation gate from a
    /// door that never reaches compiled code at all.
    #[test]
    fn a_permissive_confirm_enter_jit_preserves_the_structured_back_edge_compiled_door() {
        let _test_gil = crate::test_gil();
        static CONFIRMS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        fn allow(_args: &[Value]) -> bool {
            CONFIRMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            true
        }

        CONFIRMS.store(0, std::sync::atomic::Ordering::Relaxed);
        let (mut driver, hash, key, mut state) = compiled_structured_back_edge_fixture();
        let compiled_entries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted_entries = Arc::clone(&compiled_entries);
        driver.set_on_compiled_entry(move |_, _| {
            counted_entries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_confirm_enter_jit(Some(allow));
        let mut pre_ran = false;

        let outcome = driver.back_edge_structured(
            hash,
            &key.values,
            (GreenSlotInt, GreenSlotInt, GreenSlotRef),
            19,
            &mut state,
            &(),
            || pre_ran = true,
            None,
        );

        assert!(outcome.is_some(), "the permissive door executes the loop");
        assert_eq!(CONFIRMS.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert!(pre_ran, "the permissive door reaches the compiled pre-run");
        assert_eq!(
            compiled_entries.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "the permissive structured back edge must enter compiled code",
        );
    }

    /// Compiled loop for `test_ajit.py test_confirm_enter_jit`: greens `['x']`,
    /// reds `['y']`. Registers the driver so `jitdrivers_sd._green_args_spec`
    /// is the portal spec a `greenargs = None` door still hands the hook.
    fn confirm_enter_jit_hook_compiled_loop(
        x: i64,
    ) -> (JitDriver<TypedRestoreState>, u64, GreenKey) {
        let key = GreenKey::with_types(vec![x], vec![Type::Int]);
        let mut driver = JitDriver::<TypedRestoreState>::new(1);
        driver.declare_schema(vec![("x", Type::Int)], vec![("y", Type::Int)]);
        driver.ensure_descriptor_registered();
        let hash = key.get_uhash();
        let mut resume_asm = majit_jitcode::codewriter::assembler::Assembler::new();
        resume_asm.register_insn("live/", crate::jitcode::insns::BC_LIVE);
        resume_asm.register_insn(
            "catch_exception/L",
            crate::jitcode::insns::BC_CATCH_EXCEPTION,
        );
        resume_asm.register_insn("rvmprof_code/ii", crate::jitcode::insns::BC_RVMPROF_CODE);
        let mut resume_builder = crate::JitCodeBuilder::new();
        resume_builder.live(&mut resume_asm, &[0], &[], &[]);
        resume_builder.int_return(0);
        let resume_jitcode = resume_builder.finish();
        resume_jitcode.set_index(0);
        driver.install_canonical_liveness(&resume_asm);
        driver
            .meta_interp_mut()
            .install_jitcodes(vec![Arc::new(resume_jitcode)]);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let live = [Value::Int(2)];
        assert!(matches!(
            {
                let _zbh_pin = crate::warmstate::GreenRefPin::pin_one((0) as usize);
                driver.attempt().meta.on_back_edge_typed(
                    hash,
                    _zbh_pin.save(),
                    0,
                    Some(key.clone()),
                    None,
                    &live,
                )
            },
            BackEdgeAction::StartedTracing,
        ));
        {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("trace starts at threshold 1");
            let i0 = OpRef::input_arg_int(0);
            let guard = ctx.record_guard(OpCode::GuardFalse, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[i0], 0, 0);
            ctx.set_fail_args(guard, &[i0]);
        }
        let jump_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        assert!(driver.has_compiled_loop(hash));
        (driver, hash, key)
    }

    /// `test_ajit.py test_confirm_enter_jit`: greens `['x']`, reds `['y']`.
    /// The hook sees both portal arguments and can refuse on the red.
    #[test]
    fn a_confirm_enter_jit_hook_sees_the_green_and_the_red() {
        let _test_gil = crate::test_gil();
        static SEEN_GREEN: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
        static SEEN_RED: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
        fn refuse_odd_red(args: &[Value]) -> bool {
            SEEN_GREEN.store(args[0].as_int(), std::sync::atomic::Ordering::Relaxed);
            SEEN_RED.store(args[1].as_int(), std::sync::atomic::Ordering::Relaxed);
            args[1].as_int() % 2 == 0
        }

        let x = 10i64;
        let (mut driver, hash, key) = confirm_enter_jit_hook_compiled_loop(x);
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_confirm_enter_jit(Some(refuse_odd_red));

        let mut odd_state = TypedRestoreState {
            live_values: vec![3],
            ..Default::default()
        };
        let mut odd_pre_ran = false;
        let odd_outcome = driver.back_edge_structured(
            hash,
            &key.values,
            (GreenSlotInt,),
            19,
            &mut odd_state,
            &(),
            || odd_pre_ran = true,
            None,
        );
        assert_eq!(odd_outcome, None);
        assert!(!odd_pre_ran, "an odd red is refused before compiled entry");
        assert_eq!(SEEN_GREEN.load(std::sync::atomic::Ordering::Relaxed), x);
        assert_eq!(SEEN_RED.load(std::sync::atomic::Ordering::Relaxed), 3);

        let mut even_state = TypedRestoreState {
            live_values: vec![4],
            ..Default::default()
        };
        let mut even_pre_ran = false;
        let even_outcome = driver.back_edge_structured(
            hash,
            &key.values,
            (GreenSlotInt,),
            19,
            &mut even_state,
            &(),
            || even_pre_ran = true,
            None,
        );
        assert!(
            even_outcome.is_some(),
            "an even red is the portal argument the hook accepted"
        );
        assert!(even_pre_ran);
        assert_eq!(SEEN_GREEN.load(std::sync::atomic::Ordering::Relaxed), x);
        assert_eq!(SEEN_RED.load(std::sync::atomic::Ordering::Relaxed), 4);

        let token = driver
            .runnable_procedure_token(hash)
            .expect("the compiled cell still has a procedure token");

        SEEN_GREEN.store(0, std::sync::atomic::Ordering::Relaxed);
        SEEN_RED.store(0, std::sync::atomic::Ordering::Relaxed);
        let mut label_state = TypedRestoreState {
            live_values: vec![3],
            ..Default::default()
        };
        let mut label_pre_ran = false;
        struct UnregisterMutator;
        impl Drop for UnregisterMutator {
            fn drop(&mut self) {
                majit_gc::shadow_stack::unregister_mutator();
            }
        }
        let _mutator = if !majit_gc::shadow_stack::mutator_is_registered() {
            majit_gc::shadow_stack::register_mutator();
            Some(UnregisterMutator)
        } else {
            None
        };
        const LABEL_LIVE_REF: usize = 0xBEEF_0000;
        let label_outcome = driver.back_edge_internal(
            hash,
            None,
            false,
            false,
            Some(token),
            19,
            &mut label_state,
            &(),
            Some(vec![Value::Int(999), Value::Ref(GcRef(LABEL_LIVE_REF))]),
            || label_pre_ran = true,
            None,
        );
        assert_eq!(label_outcome, None);
        assert!(
            !label_pre_ran,
            "an odd portal red is refused before compiled entry"
        );
        assert_eq!(SEEN_GREEN.load(std::sync::atomic::Ordering::Relaxed), x);
        assert_eq!(
            SEEN_RED.load(std::sync::atomic::Ordering::Relaxed),
            3,
            "the hook sees portal reds, not LABEL-ordered direct_live_values"
        );
        let mut label_ref_still_rooted = false;
        majit_gc::shadow_stack::walk_my_extra_areas(|root| {
            if root.0 == LABEL_LIVE_REF {
                label_ref_still_rooted = true;
            }
        });
        assert!(
            !label_ref_still_rooted,
            "confirm extra-area drops before direct_live_values is consumed"
        );
    }

    /// `back_edge_keyed` passes `greenargs = None` into `back_edge_internal`.
    /// The compiled-entry hook still needs `jitdriver_sd._green_args_spec`
    /// (`warmstate.py` `make_entry_point` / `confirm_enter_jit(*args)`).
    #[test]
    fn a_confirm_enter_jit_hook_on_a_keyed_back_edge_gets_the_driver_green_types() {
        let _test_gil = crate::test_gil();
        static SEEN_GREEN: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
        static SEEN_RED: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
        fn refuse_odd_red(args: &[Value]) -> bool {
            SEEN_GREEN.store(args[0].as_int(), std::sync::atomic::Ordering::Relaxed);
            SEEN_RED.store(args[1].as_int(), std::sync::atomic::Ordering::Relaxed);
            args[1].as_int() % 2 == 0
        }

        let x = 10i64;
        let (mut driver, hash, _key) = confirm_enter_jit_hook_compiled_loop(x);
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_confirm_enter_jit(Some(refuse_odd_red));

        let mut odd_state = TypedRestoreState {
            live_values: vec![3],
            ..Default::default()
        };
        let mut odd_pre_ran = false;
        let odd_outcome =
            driver.back_edge_keyed(hash, 19, &mut odd_state, &(), || odd_pre_ran = true);
        assert_eq!(odd_outcome, None);
        assert!(!odd_pre_ran, "an odd red is refused before compiled entry");
        assert_eq!(SEEN_GREEN.load(std::sync::atomic::Ordering::Relaxed), x);
        assert_eq!(SEEN_RED.load(std::sync::atomic::Ordering::Relaxed), 3);

        let mut even_state = TypedRestoreState {
            live_values: vec![4],
            ..Default::default()
        };
        let mut even_pre_ran = false;
        let even_outcome =
            driver.back_edge_keyed(hash, 19, &mut even_state, &(), || even_pre_ran = true);
        assert!(
            even_outcome.is_some(),
            "an even red is the portal argument the hook accepted"
        );
        assert!(even_pre_ran);
        assert_eq!(SEEN_GREEN.load(std::sync::atomic::Ordering::Relaxed), x);
        assert_eq!(SEEN_RED.load(std::sync::atomic::Ordering::Relaxed), 4);

        // function_entry_internal forwards live greens into back_edge_resolved
        // (`warmstate.py maybe_compile_and_run` *args), not cell.current_greens().
        let token = driver
            .runnable_procedure_token(hash)
            .expect("the compiled cell still has a procedure token");
        let live_green = [x.wrapping_neg()];
        SEEN_GREEN.store(0, std::sync::atomic::Ordering::Relaxed);
        SEEN_RED.store(0, std::sync::atomic::Ordering::Relaxed);
        let mut fe_state = TypedRestoreState {
            live_values: vec![4],
            ..Default::default()
        };
        let mut fe_pre_ran = false;
        let fe_outcome = driver.back_edge_resolved(
            hash,
            token,
            Some((&live_green, &[GreenType::Int])),
            19,
            &mut fe_state,
            &(),
            || fe_pre_ran = true,
        );
        assert!(
            fe_outcome.is_some(),
            "function-entry live greens reach compiled entry through back_edge_resolved"
        );
        assert!(fe_pre_ran);
        assert_eq!(
            SEEN_GREEN.load(std::sync::atomic::Ordering::Relaxed),
            live_green[0],
            "the hook sees the live green bits, not the cell's stored word"
        );
        assert_eq!(SEEN_RED.load(std::sync::atomic::Ordering::Relaxed), 4);
    }

    /// `warmstate.py maybe_compile_and_run` calls `confirm_enter_jit(*args)`
    /// once, before `EnterJitAssembler`. Compiled function-entry uses the
    /// invocation's declared greens and must not confirm again in
    /// `back_edge_internal`.
    #[test]
    fn confirm_enter_jit_runs_once_on_compiled_function_entry() {
        let _test_gil = crate::test_gil();
        static CONFIRMS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static SEEN_GREEN: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
        fn allow(args: &[Value]) -> bool {
            CONFIRMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            SEEN_GREEN.store(args[0].as_int(), std::sync::atomic::Ordering::Relaxed);
            true
        }

        CONFIRMS.store(0, std::sync::atomic::Ordering::Relaxed);
        SEEN_GREEN.store(0, std::sync::atomic::Ordering::Relaxed);
        let x = 10i64;
        let (mut driver, hash, key) = confirm_enter_jit_hook_compiled_loop(x);
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_confirm_enter_jit(Some(allow));

        let mut state = TypedRestoreState {
            live_values: vec![4],
            ..Default::default()
        };
        let _outcome = driver.function_entry_structured(
            hash,
            &key.values,
            (GreenSlotInt,),
            0,
            &mut state,
            &(),
            None,
        );
        assert_eq!(
            CONFIRMS.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "confirm_enter_jit runs once per compiled function entry"
        );
        assert_eq!(
            SEEN_GREEN.load(std::sync::atomic::Ordering::Relaxed),
            x,
            "the hook sees the declared green value"
        );
    }

    /// `warmstate.py bound_reached`: `confirm_enter_jit` runs before
    /// `decay_all_counters`. A refusal leaves every other cell's counter
    /// as it was, and the hook fires once (the mark does not consult it
    /// again).
    #[test]
    fn a_confirm_enter_jit_veto_on_function_entry_does_not_decay_counters() {
        let _test_gil = crate::test_gil();
        static CONFIRMS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        fn refuse(_args: &[Value]) -> bool {
            CONFIRMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            false
        }

        CONFIRMS.store(0, std::sync::atomic::Ordering::Relaxed);
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_function_threshold(1);
        driver.attempt().meta.set_trace_eagerness(2);
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_param_decay(1000);
        let guard_hash = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .fetch_next_hash();
        assert!(
            !driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .tick_guard_failure(guard_hash)
        );

        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_confirm_enter_jit(Some(refuse));

        let key = majit_ir::GreenKey::single(0xA11);
        let hash = key.get_uhash();
        let mut state = CountingDoorState::default();
        assert!(
            driver
                .function_entry_structured(
                    hash,
                    &key.values,
                    (GreenSlotInt,),
                    0,
                    &mut state,
                    &(),
                    None
                )
                .is_none()
        );
        assert!(
            !driver.is_tracing(),
            "a refused confirm_enter_jit must not start tracing"
        );
        assert_eq!(
            CONFIRMS.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "the tracing-start veto fires once (warmstate.py bound_reached)"
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .tick_guard_failure(guard_hash),
            "a refused confirm_enter_jit must not decay_all_counters"
        );
    }

    /// Permissive `confirm_enter_jit` on the function-entry tracing start
    /// still fires once: decay ran (the other cell's tick is gone) and the
    /// mark did not consult the hook a second time.
    #[test]
    fn confirm_enter_jit_runs_once_on_function_entry_tracing_start() {
        let _test_gil = crate::test_gil();
        static CONFIRMS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        fn allow(_args: &[Value]) -> bool {
            CONFIRMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            true
        }

        CONFIRMS.store(0, std::sync::atomic::Ordering::Relaxed);
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_function_threshold(1);
        driver.attempt().meta.set_trace_eagerness(2);
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_param_decay(1000);
        let guard_hash = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .fetch_next_hash();
        assert!(
            !driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .tick_guard_failure(guard_hash)
        );

        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_confirm_enter_jit(Some(allow));

        let key = majit_ir::GreenKey::single(0xA12);
        let hash = key.get_uhash();
        let mut state = CountingDoorState::default();
        assert!(
            driver
                .function_entry_structured(
                    hash,
                    &key.values,
                    (GreenSlotInt,),
                    0,
                    &mut state,
                    &(),
                    None
                )
                .is_none()
        );
        assert!(
            driver.is_tracing(),
            "a permissive confirm_enter_jit must start tracing"
        );
        assert_eq!(
            CONFIRMS.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "confirm_enter_jit runs once per function-entry tracing start"
        );
        assert!(
            !driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .tick_guard_failure(guard_hash),
            "a confirmed start must decay_all_counters"
        );
    }

    #[test]
    fn jit_merge_point_only_drives_active_trace() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = gk(123);
        let mut state = TypedRestoreState {
            live_values: vec![1],
            ..Default::default()
        };

        assert!(
            driver
                .jit_merge_point_keyed(
                    key.get_uhash(),
                    7,
                    &mut state,
                    &(),
                    || {},
                    |_meta, _sym| { TraceAction::Continue }
                )
                .is_none()
        );
        assert!(
            !driver.is_tracing(),
            "jit_merge_point must not warm up or start tracing by itself"
        );

        assert!(back_edge_keyed(&mut driver, &key, 7, &mut state, &(), || {}).is_none());
        assert!(!driver.is_tracing(), "first back-edge should only warm up");

        assert!(back_edge_keyed(&mut driver, &key, 7, &mut state, &(), || {}).is_none());
        assert!(
            driver.is_tracing(),
            "back-edge should start tracing once hot"
        );
    }

    #[test]
    fn maybe_start_tracing_bumps_its_entry_counter_on_the_live_path() {
        let _test_gil = crate::test_gil();
        // Slots 62/63 count `commit_start_tracing`'s two refusals and slot 61 is
        // their denominator, so a refusal reading 0 only means "did not fire"
        // once 61 is known to move.  Pin the bump to the live bound_reached
        // path, not to the counter's own definition: an unreachable slot and a
        // correctly-quiet one both read 0.  `MC_DIAG` is process-global and
        // shared with every other test in this binary, so a concurrent bump can
        // only inflate the delta — the assertion below is a lower bound.
        //
        // Cold edges (`warmstate.py`) tick and return without entering
        // this door, so only the overflow that starts tracing is counted.
        let before = crate::mc_diag(61);
        let mut driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = gk(4242);
        let mut state = TypedRestoreState {
            live_values: vec![1],
            ..Default::default()
        };
        // Threshold 2: the first back edge warms up, the second starts tracing.
        for _ in 0..2 {
            assert!(back_edge_keyed(&mut driver, &key, 7, &mut state, &(), || {}).is_none());
        }
        assert!(
            driver.is_tracing(),
            "drive must reach the StartTracing arm so that neither refusal fires"
        );
        assert!(
            crate::mc_diag(61) > before,
            "mst_entered did not move on the back edge that started tracing"
        );
    }

    /// `bound_reached_prelude` runs `confirm_enter_jit` and can collect.
    /// `commit_start_tracing` pins `*greenargs` before that prelude so a
    /// moved Ref is reloaded into `commit_values`
    /// (`gctransform/shadowstack.py`).
    #[test]
    fn commit_start_tracing_pins_greenargs_before_the_prelude() {
        let _test_gil = crate::test_gil();
        const ORIGINAL: usize = 0xCAFE;
        const MOVED: usize = 0xBEEF;
        fn rewrite_ref(_args: &[Value]) -> bool {
            let slot = majit_gc::shadow_stack::shadow_stack_slot();
            let depth = slot.depth();
            for i in 0..depth {
                if slot.get(i).0 == ORIGINAL {
                    slot.set(i, majit_ir::GcRef(MOVED));
                }
            }
            true
        }

        let mut driver = JitDriver::<TypedRestoreState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_confirm_enter_jit(Some(rewrite_ref));
        let values = [0i64, 0, ORIGINAL as i64];
        let types = [GreenType::Int, GreenType::Int, GreenType::Ref];
        let key = GreenKey::from_greenargs(&values, &types);
        let mut state = TypedRestoreState::default();
        assert!(
            driver.commit_start_tracing(
                key.get_uhash(),
                Some((&values, types.as_slice())),
                None,
                0,
                &mut state,
                &(),
                None,
            ),
            "bound_reached commit must start tracing"
        );
        let stored = driver
            .attempt()
            .meta
            .trace_ctx()
            .and_then(|ctx| ctx.green_key_values().cloned())
            .expect("started trace stores green_key_values");
        assert_eq!(
            stored.values.get(2).copied(),
            Some(MOVED as i64),
            "commit_values must reload the Ref after the prelude"
        );
    }

    #[test]
    fn cold_back_edges_do_not_build_frontend_state() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(10);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = gk(4299);
        let mut state = CountingDoorState::default();

        for _ in 0..4 {
            assert!(
                driver
                    .back_edge_or_run_compiled_keyed(key.get_uhash(), 7, &mut state, &(), || {})
                    .is_none()
            );
        }

        assert!(!driver.is_tracing());
        assert_eq!(state.build_meta_calls.get(), 0);
        assert_eq!(state.extract_live_values_calls.get(), 0);
    }

    /// `warmstate.py maybe_compile_and_run` starts a trace without then
    /// running `warmspot.py handle_jitexception`: no exception was raised.
    #[test]
    fn starting_a_trace_does_not_rebuild_portal_metadata() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = gk(4299);
        let mut state = CountingDoorState::default();
        let resume = driver.back_edge_internal(
            key.get_uhash(),
            Some((&key.values, &key.types)),
            false,
            false,
            None,
            7,
            &mut state,
            &(),
            None,
            || {},
            None,
        );
        assert!(driver.is_tracing(), "the trace-start path must be reached");
        assert_eq!(resume.and_then(|resume| resume.resume_pc()), Some(7));
        assert_eq!(
            state.build_meta_calls.get(),
            1,
            "only trace setup builds metadata; ResumeAt carries no exception",
        );
    }

    #[test]
    fn disable_noninlinable_on_a_typed_key_flags_its_one_cell() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let target_pc = 7usize;
        let code_ptr = 0x1234usize;
        let key = GreenKey::with_types(
            vec![target_pc as i64, 0, code_ptr as i64],
            vec![Type::Int, Type::Int, Type::Ref],
        );
        let green_key = key.get_uhash();
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .disable_noninlinable_function_for_key(__p, __l)
        });
        assert_eq!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .get_stats()
                .num_cells,
            1,
            "one green key, one cell",
        );
        let typed = crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .lookup_chain_with_key(__p, __l)
        })
        .expect("the key's cell");
        assert!(
            typed
                .flags
                .get()
                .contains(crate::warmstate::JcFlags::JC_DONT_TRACE_HERE),
            "dont-trace lives on the one cell this green key owns",
        );

        let mut state = CountingDoorState {
            code_ptr,
            ..Default::default()
        };
        assert!(
            driver
                .back_edge_or_run_compiled_keyed(green_key, target_pc, &mut state, &(), || {},)
                .is_none()
        );
        assert!(
            driver.is_tracing(),
            "first post-flag back-edge at threshold=1 is StartTracing",
        );
    }

    #[test]
    fn a_colliding_green_key_in_a_single_cell_bucket_still_ticks_and_traces() {
        let _test_gil = crate::test_gil();
        // Two keys whose hashes share `_get_index` share a table slot and
        // differ everywhere the cell's own bucket is compared.
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let pair = keys_sharing_index(
            |h| driver.attempt().meta.staticdata.jitcounter._get_index(h),
            2,
        );
        let occupant_key = &pair[0];
        let colliding_key = &pair[1];
        let occupant = occupant_key.get_uhash();
        let colliding = colliding_key.get_uhash();
        assert_eq!(
            driver
                .attempt()
                .meta
                .staticdata
                .jitcounter
                ._get_index(occupant),
            driver
                .attempt()
                .meta
                .staticdata
                .jitcounter
                ._get_index(colliding),
            "fixture hashes must share one celltable slot",
        );
        let _ = crate::warmstate::GreenRefPin::with(&occupant_key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .ensure_cell_for_key(__p, __l)
        });
        crate::warmstate::GreenRefPin::with(&occupant_key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .disable_noninlinable_function_for_key(__p, __l)
        });
        let cell = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .lookup_chain(colliding)
            .expect("the colliding hash must see the occupied slot");
        assert!(
            cell.next.borrow().is_none(),
            "the bucket must be a single cell"
        );
        assert_eq!(cell.cell_bucket.get(), occupant);
        assert_ne!(cell.cell_bucket.get(), colliding);
        assert!(
            cell.flags
                .get()
                .contains(crate::warmstate::JcFlags::JC_DONT_TRACE_HERE)
        );

        let increment = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .counter
            .compute_threshold(2);
        assert!(
            !driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .counter
                .would_tick_fire(colliding, increment),
            "the colliding hash has not been counted yet",
        );
        let mut state = CountingDoorState::default();
        assert!(back_edge_keyed(&mut driver, colliding_key, 7, &mut state, &(), || {}).is_none());
        assert!(!driver.is_tracing());
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .counter
                .would_tick_fire(colliding, increment),
            "a stranger in the slot must not swallow this hash's tick",
        );
        assert!(back_edge_keyed(&mut driver, colliding_key, 7, &mut state, &(), || {}).is_none());
        assert!(
            driver.is_tracing(),
            "the colliding hash must trace once its own counter fires",
        );
    }

    #[test]
    fn a_tokenless_dont_trace_here_cell_retries_from_the_back_edge() {
        let _test_gil = crate::test_gil();
        // `disable_noninlinable_function` installs `JC_DONT_TRACE_HERE`
        // with no procedure token. `should_start_dont_trace_here_trace`
        // starts that cell immediately; a later `JC_TRACING_OCCURRED`
        // retries by ticking. Threshold 100 would stay cold if the back
        // edge only counted.
        let mut driver = JitDriver::<CountingDoorState>::new(100);
        driver.register_descriptor(JitDriverStaticData::new(vec![("g0", Type::Int)], vec![]));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = gk(0xD017);
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .disable_noninlinable_function_for_key(__p, __l)
        });
        let cell = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .lookup_chain(key.get_uhash())
            .expect("disable_noninlinable_function_for_key installs a cell");
        assert!(cell.next.borrow().is_none());
        assert_eq!(cell.cell_bucket.get(), key.get_uhash());
        assert!(
            cell.flags
                .get()
                .contains(crate::warmstate::JcFlags::JC_DONT_TRACE_HERE)
        );
        assert!(!cell.has_seen_a_procedure_token());

        let mut state = CountingDoorState::default();
        assert!(
            driver
                .back_edge_or_run_compiled_keyed(key.get_uhash(), 7, &mut state, &(), || {})
                .is_none()
        );
        assert!(
            driver.is_tracing(),
            "a tokenless JC_DONT_TRACE_HERE cell must trace on the first back edge",
        );
    }

    #[test]
    fn function_entry_structured_arms_tracing_on_the_function_threshold() {
        let _test_gil = crate::test_gil();
        // warmspot.py ll_portal_runner: maybe_compile_and_run uses
        // increment_function_threshold, not the back-edge increment.
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_function_threshold(2);
        let key = majit_ir::GreenKey::single(0xA11);
        let hash = key.get_uhash();
        let mut state = CountingDoorState {
            build_meta_calls: std::cell::Cell::new(0),
            extract_live_values_calls: std::cell::Cell::new(0),
            code_ptr: 0,
        };
        assert!(
            driver
                .function_entry_structured(
                    hash,
                    &key.values,
                    (GreenSlotInt,),
                    0,
                    &mut state,
                    &(),
                    None
                )
                .is_none()
        );
        assert!(
            !driver.is_tracing(),
            "a single entry must not arm tracing below the function threshold"
        );
        assert!(
            driver
                .function_entry_structured(
                    hash,
                    &key.values,
                    (GreenSlotInt,),
                    0,
                    &mut state,
                    &(),
                    None
                )
                .is_none()
        );
        assert!(
            driver.is_tracing(),
            "the function-entry door must arm tracing when the function threshold fires"
        );
    }

    /// Incremental `function_entry_internal` has no NestedTraceGuard. A sibling
    /// overflow must not panic while another cell traces, and
    /// `warmstate.py bound_reached` would construct a fresh MetaInterp; pyre
    /// keeps that overflow at 0.98.
    #[test]
    fn function_entry_structured_preserves_overflow_when_another_cell_traces() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<CountingDoorState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_function_threshold(1);
        let mut state = CountingDoorState::default();
        let a_key = gk(0xA001);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&a_key.values, &a_key.types);
            driver.force_start_tracing(
                a_key.get_uhash(),
                Some((&a_key.values, &a_key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        assert!(driver.cell_is_tracing(a_key.get_uhash()));

        let b_key = gk(0xB002);
        let b_hash = b_key.get_uhash();
        let increment = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .counter
            .compute_threshold(1);
        assert!(
            driver
                .function_entry_structured(
                    b_hash,
                    &b_key.values,
                    (GreenSlotInt,),
                    0,
                    &mut state,
                    &(),
                    None
                )
                .is_none()
        );
        assert!(
            !driver.cell_is_tracing(b_hash),
            "incremental function_entry_internal has no NestedTraceGuard; refuse the start"
        );
        assert!(driver.cell_is_tracing(a_key.get_uhash()));
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .counter
                .would_tick_fire(b_hash, increment),
            "the next function-entry tick must still overflow"
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .counter
                .would_tick_fire(b_hash, 0.03),
            "overflow stays at JitCell.trace_next_iteration's 0.98"
        );

        let _ = driver.attempt().meta.tracing.take();
        let _ = driver.attempt().sym.take();
        driver.attempt().meta.clear_trace_session();
        assert!(!driver.trace_attempt_in_progress());
        assert!(
            driver
                .function_entry_structured(
                    b_hash,
                    &b_key.values,
                    (GreenSlotInt,),
                    0,
                    &mut state,
                    &(),
                    None
                )
                .is_none()
        );
        assert!(
            driver.is_tracing(),
            "the preserved overflow must start tracing once the outer attempt ends"
        );
        assert!(driver.cell_is_tracing(b_hash));
    }

    #[test]
    fn function_entry_force_start_installs_comparekey_from_portal_greens() {
        let _test_gil = crate::test_gil();
        // warmstate.py bound_reached: `cell = JitCell(*greenargs)`.
        // CountingDoorState::code_ptr is 0, so `with_typed_decision_key`
        // declines; the portal greens are stored on the cell at construction.
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_function_threshold(2);
        let values = [0i64, 0xabc0];
        let types = [GreenType::Int, GreenType::Ref];
        let hash = GreenKey::from_greenargs(&values, &types).get_uhash();
        let mut state = CountingDoorState {
            build_meta_calls: std::cell::Cell::new(0),
            extract_live_values_calls: std::cell::Cell::new(0),
            code_ptr: 0,
        };
        assert!(
            driver
                .function_entry_structured(
                    hash,
                    &values,
                    (GreenSlotInt, GreenSlotRef),
                    0,
                    &mut state,
                    &(),
                    None
                )
                .is_none()
        );
        assert!(
            driver
                .function_entry_structured(
                    hash,
                    &values,
                    (GreenSlotInt, GreenSlotRef),
                    0,
                    &mut state,
                    &(),
                    None
                )
                .is_none()
        );
        assert!(
            driver.is_tracing(),
            "the function-entry door must start tracing"
        );
        {
            let cell = driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .lookup_chain(hash)
                .expect("function-entry force-start installs a cell");
            assert!(
                cell.comparekey(&values, &types),
                "JitCell(*greenargs) stores comparekey"
            );
            assert!(cell.next.borrow().is_none(), "these greens own one cell");
        }

        let token = std::sync::Arc::new(majit_backend::JitCellToken::new(101));
        token.set_compiled(Box::new(()));
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .memory_manager
            .keep_loop_alive(&token);
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .attach_procedure_to_interp(hash, std::sync::Arc::clone(&token));
        {
            let cell = driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .lookup_chain(hash)
                .expect("function-entry cell");
            assert!(
                cell.flags
                    .get()
                    .contains(crate::warmstate::JcFlags::JC_TRACING),
                "attach_procedure_to_interp does not touch cell.flags"
            );
            // `warmstate.py bound_reached` `finally: cell.flags &= ~JC_TRACING`
            cell.flags
                .set(cell.flags.get() & !crate::warmstate::JcFlags::JC_TRACING);
        }
        let (_cell_key, found) = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .resolved_cell_procedure_token(hash, Some((&values, &types)));
        assert!(
            found.is_some_and(|got| std::sync::Arc::ptr_eq(&got, &token)),
            "resolved_cell_procedure_token(hash, Some(greens)) names the function-entry cell"
        );
    }

    #[test]
    fn compiled_function_token_declines_when_the_function_threshold_is_zero() {
        let _test_gil = crate::test_gil();
        // warmstate.py maybe_compile_and_run: `if increment_threshold == 0:
        // return # jit is off`, before the cell lookup, even for a cell
        // that holds compiled code.
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut sd = JitDriverStaticData::new(vec![], vec![]);
        sd.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx = driver.register_descriptor(sd);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key = GreenKey::new(vec![0x7e15]);
        let hash = key.get_uhash();
        let token = std::sync::Arc::new(majit_backend::JitCellToken::new(75));
        token.set_compiled(Box::new(()));
        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx)
            .memory_manager
            .keep_loop_alive(&token);
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token))
        });
        assert!(
            driver
                .compiled_function_token(hash, &key.values, (GreenSlotInt,))
                .is_some(),
            "the compiled cell is found while the JIT is on"
        );

        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx)
            .set_function_threshold(0);
        assert!(
            driver
                .compiled_function_token(hash, &key.values, (GreenSlotInt,))
                .is_none(),
            "function_threshold 0 is `jit is off`: no compiled entry"
        );
    }

    #[test]
    fn compiled_function_token_reads_the_entry_driver() {
        let _test_gil = crate::test_gil();
        // warmstate.py maybe_compile_and_run with increment_function_threshold
        // is bound on that driver's WarmEnterState.
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut first = JitDriverStaticData::new(vec![], vec![]);
        first.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx0 = driver.register_descriptor(first);
        let mut second = JitDriverStaticData::new(vec![], vec![]);
        second.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx1 = driver.register_descriptor(second);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        assert_eq!(driver.index(), Some(1));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key = GreenKey::new(vec![0x7e14]);
        let hash = key.get_uhash();
        let token = std::sync::Arc::new(majit_backend::JitCellToken::new(74));
        token.set_compiled(Box::new(()));
        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx1)
            .memory_manager
            .keep_loop_alive(&token);
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token))
        });

        let found = driver.compiled_function_token(hash, &key.values, (GreenSlotInt,));
        assert!(
            found.is_some_and(
                |(cell_key, got)| cell_key == hash && std::sync::Arc::ptr_eq(&got, &token)
            ),
            "function-entry compiled lookup on jd1 reads that driver's cell"
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .get_compiled(hash)
                .is_none(),
            "portal slot 0 does not hold jd1's compiled cell"
        );

        // `isinstance(cell, JitCell)`: a lone cell filed by jd0 is the
        // table-slot head `lookup_chain` returns, and is not this driver's.
        // A second cell in that slot would become `cell.next` and the miss
        // would be the chain check, not `jitdriver_sd`. A different slot
        // keeps the head lone.
        let mut foreign_val = 1i64 << 21;
        let mut foreign = GreenKey::new(vec![foreign_val]);
        while driver.attempt().meta.staticdata.jitcounter._get_index(hash)
            == driver
                .attempt()
                .meta
                .staticdata
                .jitcounter
                ._get_index(foreign.get_uhash())
        {
            foreign_val += 1;
            foreign = GreenKey::new(vec![foreign_val]);
        }
        let foreign_hash = foreign.get_uhash();
        assert_ne!(
            driver.attempt().meta.staticdata.jitcounter._get_index(hash),
            driver
                .attempt()
                .meta
                .staticdata
                .jitcounter
                ._get_index(foreign_hash),
            "jd0's cell must be the lone head of a different slot"
        );
        let foreign_token = std::sync::Arc::new(majit_backend::JitCellToken::new(75));
        foreign_token.set_compiled(Box::new(()));
        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx0)
            .memory_manager
            .keep_loop_alive(&foreign_token);
        crate::warmstate::GreenRefPin::with(&foreign, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx0)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&foreign_token))
        });
        {
            let cell = driver
                .attempt()
                .meta
                .staticdata
                .jitcounter
                .lookup_chain(foreign_hash)
                .expect("jd0 filed the slot head");
            assert_eq!(cell.jitdriver_sd, idx0);
            assert!(
                cell.next.borrow().is_none(),
                "the isinstance miss is a lone head, not a chain"
            );
            assert!(
                cell.get_procedure_token()
                    .is_some_and(|got| std::sync::Arc::ptr_eq(&got, &foreign_token)),
                "the slot holds jd0's compiled procedure"
            );
        }
        assert!(
            driver
                .compiled_function_token(hash, &key.values, (GreenSlotInt,))
                .is_some(),
            "jd1's own slot still answers after jd0 files a different slot"
        );
        assert!(
            driver
                .compiled_function_token(foreign_hash, &foreign.values, (GreenSlotInt,))
                .is_none(),
            "function-entry compiled lookup on jd1 skips jd0's cell at that slot"
        );
    }

    #[test]
    fn compiled_function_token_declines_a_confirm_hook_installed_after_register() {
        let _test_gil = crate::test_gil();
        // `set_confirm_enter_jit` after `register_descriptor` must still
        // keep the compiled portal on the occupied door: the capture is
        // another handle to the same cell, not a registration-time copy.
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut jd = JitDriverStaticData::new(vec![], vec![]);
        jd.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx = driver.register_descriptor(jd);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        fn refuse(_args: &[Value]) -> bool {
            false
        }

        let key = GreenKey::new(vec![0xC0F1]);
        let hash = key.get_uhash();
        let token = std::sync::Arc::new(majit_backend::JitCellToken::new(76));
        token.set_compiled(Box::new(()));
        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx)
            .memory_manager
            .keep_loop_alive(&token);
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token))
        });

        assert!(
            driver
                .compiled_function_token(hash, &key.values, (GreenSlotInt,))
                .is_some(),
            "the procedure is attached before the confirm hook"
        );

        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx)
            .set_confirm_enter_jit(Some(refuse));

        assert!(
            driver
                .compiled_function_token(hash, &key.values, (GreenSlotInt,))
                .is_none(),
            "a confirm hook installed after register_descriptor stays on the occupied door"
        );

        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx)
            .set_confirm_enter_jit(None);
        assert!(
            driver
                .compiled_function_token(hash, &key.values, (GreenSlotInt,))
                .is_some(),
            "clearing the hook restores the compiled token"
        );
    }

    #[test]
    fn compiled_function_token_walks_a_comparekey_chain() {
        let _test_gil = crate::test_gil();
        // warmstate.py maybe_compile_and_run: walk lookup_chain until
        // isinstance + comparekey(*greenargs). Closed-form get_uhash
        // collision: Int greens [1, 0] and [2, 13080698639].
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut jd = JitDriverStaticData::new(vec![], vec![]);
        jd.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx = driver.register_descriptor(jd);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key_a = GreenKey::new(vec![1, 0]);
        let key_b = GreenKey::new(vec![2, 13080698639]);
        let hash = key_a.get_uhash();
        assert_eq!(hash, key_b.get_uhash(), "fixture is a full-hash collision");
        assert_eq!(
            driver.attempt().meta.staticdata.jitcounter._get_index(hash),
            driver
                .attempt()
                .meta
                .staticdata
                .jitcounter
                ._get_index(key_b.get_uhash()),
            "the two keys share one lookup_chain slot"
        );

        let token_a = std::sync::Arc::new(majit_backend::JitCellToken::new(201));
        token_a.set_compiled(Box::new(()));
        let token_b = std::sync::Arc::new(majit_backend::JitCellToken::new(202));
        token_b.set_compiled(Box::new(()));
        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx)
            .memory_manager
            .keep_loop_alive(&token_a);
        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx)
            .memory_manager
            .keep_loop_alive(&token_b);
        crate::warmstate::GreenRefPin::with(&key_a, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token_a))
        });
        crate::warmstate::GreenRefPin::with(&key_b, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token_b))
        });
        {
            let cell = driver
                .attempt()
                .meta
                .staticdata
                .jitcounter
                .lookup_chain(hash)
                .expect("slot occupied");
            assert!(
                cell.next.borrow().is_some(),
                "the two keys share one lookup_chain slot"
            );
        }

        let found_a =
            driver.compiled_function_token(hash, &key_a.values, (GreenSlotInt, GreenSlotInt));
        assert!(
            found_a.is_some_and(|(_, got)| std::sync::Arc::ptr_eq(&got, &token_a)),
            "comparekey selects key_a's token"
        );
        let found_b =
            driver.compiled_function_token(hash, &key_b.values, (GreenSlotInt, GreenSlotInt));
        assert!(
            found_b.is_some_and(|(_, got)| std::sync::Arc::ptr_eq(&got, &token_b)),
            "comparekey walk selects key_b's token on the same slot"
        );
        let key_c = GreenKey::new(vec![3, 4]);
        assert!(
            driver
                .compiled_function_token(hash, &key_c.values, (GreenSlotInt, GreenSlotInt))
                .is_none(),
            "a third key's greens match neither cell on the chain"
        );
    }

    /// Closed-form `get_uhash` collision of two two-Int keys. Same pair as
    /// `compiled_function_token_walks_a_comparekey_chain`.
    fn colliding_two_int_keys() -> (GreenKey, GreenKey) {
        let occupant = GreenKey::new(vec![1, 0]);
        let miss = GreenKey::new(vec![2, 13080698639]);
        assert_eq!(
            occupant.get_uhash(),
            miss.get_uhash(),
            "fixture is a full-hash collision"
        );
        (occupant, miss)
    }

    fn function_entry_cold_tick_driver() -> JitDriver<CountingDoorState> {
        let driver = JitDriver::<CountingDoorState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_function_threshold(2);
        driver
    }

    fn cold_tick_for(
        driver: &mut JitDriver<CountingDoorState>,
        key: &GreenKey,
    ) -> Option<Option<usize>> {
        let mut state = CountingDoorState::default();
        driver.try_function_entry_cold_tick(
            key.get_uhash(),
            &key.values,
            (GreenSlotInt, GreenSlotInt),
            0,
            &mut state,
            &(),
            None,
        )
    }

    /// `maybe_compile_and_run`: flags are read only after `comparekey` matches.
    /// A lone occupant of our hash with a different green key is a miss, even
    /// when that occupant is compiled / `JC_TEMPORARY` / `JC_DONT_TRACE_HERE`.
    #[test]
    fn try_function_entry_cold_tick_ticks_a_hash_occupied_by_a_foreign_cell() {
        let _test_gil = crate::test_gil();
        fn assert_miss_ticks(install: impl FnOnce(&mut JitDriver<CountingDoorState>, &GreenKey)) {
            let mut driver = function_entry_cold_tick_driver();
            let (occupant, miss) = colliding_two_int_keys();
            install(&mut driver, &occupant);
            {
                let cell = driver
                    .attempt()
                    .meta
                    .staticdata
                    .jitcounter
                    .lookup_chain(occupant.get_uhash())
                    .expect("occupant filed the slot");
                assert!(cell.next.borrow().is_none(), "fixture: a single occupant");
                assert_eq!(cell.cell_bucket.get(), occupant.get_uhash());
                assert!(
                    !cell.comparekey(&miss.values, &miss.types),
                    "fixture: occupant is a different green key"
                );
            }

            let first = cold_tick_for(&mut driver, &miss);
            assert!(
                matches!(first, Some(None)),
                "a comparekey miss ticks the hash and does not take the occupied door, got {first:?}"
            );
            assert!(
                !driver.is_tracing(),
                "function_threshold=2: the first miss is not overflow"
            );

            let second = cold_tick_for(&mut driver, &miss);
            assert!(
                matches!(second, Some(None)),
                "the overflow miss is already_ticked bound_reached, got {second:?}"
            );
            assert!(
                driver.is_tracing(),
                "the second miss must fire increment_function_threshold"
            );
            let tracing_cell = crate::warmstate::GreenRefPin::with(&miss, |__p, __l| {
                driver
                    .attempt()
                    .meta
                    .warm_state_ref_for_driver(0)
                    .and_then(|warm| warm.get_cell_for_key(__p, __l))
            });
            assert!(
                tracing_cell.is_some_and(
                    |cell| cell.is_tracing() && cell.comparekey(&miss.values, &miss.types)
                ),
                "bound_reached installs JitCell(*greenargs) for the miss, not the occupant"
            );
        }

        assert_miss_ticks(|driver, occupant| {
            let token = std::sync::Arc::new(majit_backend::JitCellToken::new(301));
            token.set_compiled(Box::new(()));
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .memory_manager
                .keep_loop_alive(&token);
            crate::warmstate::GreenRefPin::with(occupant, |__p, __l| {
                driver
                    .attempt()
                    .meta
                    .warm_state_for_driver(0)
                    .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token))
            });
        });
        assert_miss_ticks(|driver, occupant| {
            let token = std::sync::Arc::new(majit_backend::JitCellToken::new(302));
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .memory_manager
                .keep_loop_alive(&token);
            crate::warmstate::GreenRefPin::with(occupant, |__p, __l| {
                let mut ws = driver.attempt().meta.warm_state_for_driver(0);
                ws.ensure_cell_for_key(__p, __l);
                let cell = ws.get_cell_for_key(__p, __l).expect("occupant");
                cell.set_procedure_token(std::sync::Arc::clone(&token), true);
            });
        });
        assert_miss_ticks(|driver, occupant| {
            crate::warmstate::GreenRefPin::with(occupant, |__p, __l| {
                driver
                    .attempt()
                    .meta
                    .warm_state_for_driver(0)
                    .disable_noninlinable_function_for_key(__p, __l)
            });
        });
    }

    /// `cell_is_tracing` is `get_cell(cell_key)`. A miss whose `get_uhash`
    /// equals an occupant's `cell_key` therefore sees that occupant's
    /// `JC_TRACING`. `drive_tuple_hash_trace` must not consult this on a miss.
    #[test]
    fn cell_is_tracing_on_a_colliding_hash_names_the_occupant() {
        let _test_gil = crate::test_gil();
        let mut driver = function_entry_cold_tick_driver();
        let (occupant, miss) = colliding_two_int_keys();
        let hash = occupant.get_uhash();
        let mut state = CountingDoorState::default();
        {
            let _zbh_pin =
                crate::warmstate::GreenRefPin::pin_slices(&occupant.values, &occupant.types);
            driver.force_start_tracing(
                hash,
                Some((&occupant.values, &occupant.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            );
        }
        assert!(driver.cell_is_tracing(hash), "occupant carries JC_TRACING");
        assert_eq!(miss.get_uhash(), hash);
        assert!(
            driver.cell_is_tracing(miss.get_uhash()),
            "get_cell(hash) names the occupant whose cell_key is the hash"
        );
        let resolved = driver.resolve_jit_cell(hash, &miss.values, &miss.types);
        assert!(
            resolved.cell.is_none(),
            "comparekey does not match the occupant"
        );
    }

    #[test]
    fn resume_into_compiled_loop_reads_the_entry_driver() {
        let _test_gil = crate::test_gil();
        // warmstate.py maybe_compile_and_run / cell.get_procedure_token()
        // is bound on that driver's WarmEnterState (`JitDriver::index`).
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut first = JitDriverStaticData::new(vec![], vec![]);
        first.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx0 = driver.register_descriptor(first);
        let mut second = JitDriverStaticData::new(vec![], vec![]);
        second.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx1 = driver.register_descriptor(second);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        assert_eq!(driver.index(), Some(1));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key = gk(0x7e19);
        let token = std::sync::Arc::new(majit_backend::JitCellToken::new(79));
        token.set_compiled(Box::new(()));
        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx1)
            .memory_manager
            .keep_loop_alive(&token);
        let _ = crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .ensure_cell_for_key(__p, __l)
        });
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token))
        });

        assert!(
            driver.has_compiled_loop(key.get_uhash()),
            "compiled-loop resume lookup on jd1 reads that driver's cell"
        );
        assert!(
            driver
                .attempt()
                .meta
                .entry_procedure_token_on_driver(idx1, key.get_uhash())
                .is_some_and(|got| std::sync::Arc::ptr_eq(&got, &token)),
            "entry token on jd1 is the attached compiled token"
        );
        assert!(
            driver
                .attempt()
                .meta
                .entry_procedure_token(key.get_uhash())
                .is_none(),
            "portal slot 0 does not hold jd1's compiled cell"
        );
    }

    #[test]
    fn has_compiled_loop_for_key_reads_the_entry_driver() {
        let _test_gil = crate::test_gil();
        // warmstate.py maybe_compile_and_run / cell.get_procedure_token()
        // via comparekey is bound on that driver's WarmEnterState
        // (`JitDriver::index`).
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut first = JitDriverStaticData::new(vec![], vec![]);
        first.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx0 = driver.register_descriptor(first);
        let mut second = JitDriverStaticData::new(vec![], vec![]);
        second.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx1 = driver.register_descriptor(second);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        assert_eq!(driver.index(), Some(1));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key = GreenKey::new(vec![0x7e1a]);
        let token = std::sync::Arc::new(majit_backend::JitCellToken::new(80));
        token.set_compiled(Box::new(()));
        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx1)
            .memory_manager
            .keep_loop_alive(&token);
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token))
        });

        assert!(
            driver.has_compiled_loop_for_key(&key),
            "typed compiled-loop lookup on jd1 reads that driver's cell"
        );
        assert!(
            !driver.attempt().meta.has_compiled_loop_for_key(&key),
            "portal slot 0 does not hold jd1's compiled cell"
        );
    }

    #[test]
    fn resolve_cell_key_reads_the_entry_driver() {
        let _test_gil = crate::test_gil();
        // warmstate.py maybe_compile_and_run matches greens on that driver's
        // WarmEnterState (`JitDriver::index`).
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut first = JitDriverStaticData::new(vec![], vec![]);
        first.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx0 = driver.register_descriptor(first);
        let mut second = JitDriverStaticData::new(vec![], vec![]);
        second.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx1 = driver.register_descriptor(second);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        assert_eq!(driver.index(), Some(1));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key = GreenKey::with_types(vec![0x7e16], vec![GreenType::Int]);
        let hash = key.get_uhash();
        // Occupy the raw hash so the typed cell mints a distinct identity.
        // A miss on portal 0 also returns `hash`; the minted key is what
        // proves the shipped resolve walked jd1.
        crate::warmstate::GreenRefPin::with(&gk_with_uhash(hash, 1), |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .disable_noninlinable_function_for_key(__p, __l)
        });
        let cell_key = crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .ensure_cell_key(__p, __l)
        });
        assert_ne!(cell_key, hash, "typed cell on jd1 must mint a distinct key");

        let found = driver.resolve_cell_key(hash, || key.clone());
        assert_eq!(
            found, cell_key,
            "function-entry resolve on jd1 reads that driver's cell"
        );
        let make = || key.clone();
        let portal = driver.attempt().meta.resolve_cell_key(hash, Some(&make));
        assert_eq!(
            portal, hash,
            "portal slot 0 does not see jd1's cell and returns the unmatched hash"
        );
    }

    #[test]
    fn invalidate_loop_reads_the_entry_driver() {
        let _test_gil = crate::test_gil();
        // cpu.invalidate_loop runs on the token filed on that driver's
        // WarmEnterState (`JitDriver::index`).
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut first = JitDriverStaticData::new(vec![], vec![]);
        first.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx0 = driver.register_descriptor(first);
        let mut second = JitDriverStaticData::new(vec![], vec![]);
        second.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx1 = driver.register_descriptor(second);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        assert_eq!(driver.index(), Some(1));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key = gk(0x7e17);
        let token = std::sync::Arc::new(majit_backend::JitCellToken::new(77));
        token.set_compiled(Box::new(()));
        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx1)
            .memory_manager
            .keep_loop_alive(&token);
        let _ = crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .ensure_cell_for_key(__p, __l)
        });
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token))
        });

        driver.invalidate_loop(key.get_uhash());
        assert!(
            token.is_invalidated(),
            "invalidate_loop on jd1 hits that driver's token"
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .get_procedure_token(key.get_uhash())
                .is_none(),
            "portal slot 0 has no token"
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .cell_by_key(key.get_uhash())
                .is_none(),
            "portal slot 0 has no cell to invalidate"
        );
    }

    #[test]
    fn back_edge_incompatible_invalidates_the_entry_driver() {
        let _test_gil = crate::test_gil();
        // cpu.invalidate_loop runs on the token filed on that driver's
        // WarmEnterState (`JitDriver::index`).
        let mut driver = JitDriver::<IncompatibleDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut first = JitDriverStaticData::new(vec![], vec![]);
        first.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx0 = driver.register_descriptor(first);
        let mut second = JitDriverStaticData::new(vec![], vec![]);
        second.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx1 = driver.register_descriptor(second);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        assert_eq!(driver.index(), Some(1));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key = gk(0x7e18);
        let token = std::sync::Arc::new(majit_backend::JitCellToken::new(78));
        token.set_compiled(Box::new(()));
        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx1)
            .memory_manager
            .keep_loop_alive(&token);
        let _ = crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .ensure_cell_for_key(__p, __l)
        });
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token))
        });

        let mut state = IncompatibleDoorState;
        let result = driver.back_edge_resolved(
            key.get_uhash(),
            std::sync::Arc::clone(&token),
            None,
            0,
            &mut state,
            &(),
            || {},
        );
        assert!(
            result.is_none(),
            "incompatible compiled entry declines the run"
        );
        assert!(
            token.is_invalidated(),
            "incompatible compiled entry on jd1 invalidates that driver's token"
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .get_procedure_token(key.get_uhash())
                .is_none(),
            "portal slot 0 has no token"
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .cell_by_key(key.get_uhash())
                .is_none(),
            "portal slot 0 has no cell to invalidate"
        );
    }

    #[test]
    fn runnable_procedure_token_reads_the_entry_driver() {
        let _test_gil = crate::test_gil();
        // warmstate.py maybe_compile_and_run is bound on that driver's
        // WarmEnterState (`JitDriver::index`).
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut first = JitDriverStaticData::new(vec![], vec![]);
        first.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx0 = driver.register_descriptor(first);
        let mut second = JitDriverStaticData::new(vec![], vec![]);
        second.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx1 = driver.register_descriptor(second);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        assert_eq!(driver.index(), Some(1));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key = gk(0x7e15);
        let mut token = majit_backend::JitCellToken::new(76);
        token.outermost_jitdriver_index = Some(idx1);
        let token = std::sync::Arc::new(token);
        token.set_compiled(Box::new(()));
        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx1)
            .memory_manager
            .keep_loop_alive(&token);
        let _ = crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .ensure_cell_for_key(__p, __l)
        });
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token))
        });

        let found = driver.runnable_procedure_token(key.get_uhash());
        assert!(
            found.is_some_and(|got| std::sync::Arc::ptr_eq(&got, &token)),
            "runnable_procedure_token on jd1 reads that driver's cell"
        );
        assert!(
            driver
                .attempt()
                .meta
                .entry_procedure_token(key.get_uhash())
                .is_none(),
            "portal slot 0 does not hold jd1's compiled cell"
        );

        let key_no_row = gk(0x7e16);
        let mut token_no_row = majit_backend::JitCellToken::new(77);
        token_no_row.outermost_jitdriver_index = Some(idx1);
        let token_no_row = std::sync::Arc::new(token_no_row);
        token_no_row.set_compiled(Box::new(()));
        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx1)
            .memory_manager
            .keep_loop_alive(&token_no_row);
        let _ = crate::warmstate::GreenRefPin::with(&key_no_row, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .ensure_cell_for_key(__p, __l)
        });
        crate::warmstate::GreenRefPin::with(&key_no_row, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token_no_row))
        });
        let found_no_row = driver.runnable_procedure_token(key_no_row.get_uhash());
        assert!(
            found_no_row.is_some_and(|got| std::sync::Arc::ptr_eq(&got, &token_no_row)),
            "a this-driver token is runnable without a compiled_loops row"
        );
    }

    #[test]
    fn a_runnable_token_enters_without_a_compiled_loops_row() {
        let _test_gil = crate::test_gil();
        // Twin of `runnable_procedure_token_reads_the_entry_driver`'s no-row
        // arm: `warmstate.py maybe_compile_and_run` enters on
        // `cell.get_procedure_token()`. `fill_entry_reds_without_meta` supplies
        // the live reds, so `back_edge_resolved` must not skip the run.
        let (mut driver, hash, _key) = confirm_enter_jit_hook_compiled_loop(10);
        let token = driver
            .runnable_procedure_token(hash)
            .expect("the cell still holds a this-driver token");
        let compiled_entries = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted_entries = std::sync::Arc::clone(&compiled_entries);
        driver.set_on_compiled_entry(move |_, _| {
            counted_entries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });
        let mut state = TypedRestoreState {
            live_values: vec![4],
            ..Default::default()
        };
        let mut pre_ran = false;
        let outcome =
            driver.back_edge_resolved(hash, token, None, 19, &mut state, &(), || pre_ran = true);
        assert!(
            pre_ran,
            "back_edge_resolved reaches compiled entry without a compiled_loops row"
        );
        assert!(
            outcome.is_some(),
            "a runnable token enters through back_edge_resolved without aborting"
        );
        assert_eq!(
            compiled_entries.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "the missing compiled_loops row must not skip execute_assembler"
        );
    }

    #[test]
    fn fill_entry_raw_reds_enters_without_compiled_loops() {
        let _test_gil = crate::test_gil();
        // `enter_compiled_function_entry` unspecializes reds through
        // `fill_entry_raw_reds` (`warmstate.py maybe_compile_and_run`).
        let (mut driver, hash, key) = confirm_enter_jit_hook_compiled_loop(10);
        let compiled_entries = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted_entries = std::sync::Arc::clone(&compiled_entries);
        driver.set_on_compiled_entry(move |_, _| {
            counted_entries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });
        let mut state = TypedRestoreState {
            live_values: vec![4],
            ..Default::default()
        };
        let _outcome = driver.function_entry_structured(
            hash,
            &key.values,
            (GreenSlotInt,),
            19,
            &mut state,
            &(),
            None,
        );
        assert_eq!(
            compiled_entries.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "fill_entry_raw_reds true enters without a compiled_loops row"
        );
    }

    #[test]
    fn fill_entry_raw_reds_enters_compiled_back_edge_without_typed_extract() {
        let _test_gil = crate::test_gil();
        // `warmstate.py maybe_compile_and_run` unspecializes reds to words
        // and `execute_assembler` hands them to the backend.
        let (mut driver, hash, _key) = confirm_enter_jit_hook_compiled_loop(10);
        let token = driver
            .runnable_procedure_token(hash)
            .expect("the cell still holds a this-driver token");
        let mut state = TypedRestoreState {
            live_values: vec![4],
            ..Default::default()
        };
        let outcome = driver.back_edge_resolved(hash, token, None, 19, &mut state, &(), || {});
        assert_eq!(
            outcome,
            Some(PortalResume::DoneWithThisFrame(Some(
                ContinueRunningNormallyArgs::default()
            ))),
            "the fixture token's GuardFalse fail is the compiled finish"
        );
        assert_eq!(
            state.fill_entry_reds_without_meta_calls.get(),
            0,
            "raw red path must not call fill_entry_reds_without_meta"
        );
        assert_eq!(
            state.extract_live_values_into_calls.get(),
            0,
            "raw red path must not call extract_live_values_into"
        );
    }

    #[test]
    fn back_edge_empty_chain_ticks_the_entry_driver() {
        let _test_gil = crate::test_gil();
        // warmstate.py maybe_compile_and_run `:465-469` ticks
        // jitdriver_sd.warmstate's counter.
        let mut driver = JitDriver::<CountingDoorState>::new(100);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut first = JitDriverStaticData::new(vec![], vec![]);
        first.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx0 = driver.register_descriptor(first);
        let mut second = JitDriverStaticData::new(vec![], vec![]);
        second.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx1 = driver.register_descriptor(second);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver
            .attempt()
            .meta
            .warm_state_for_driver(idx1)
            .set_threshold(1);

        let hash = 0xBE11_u64;
        let state = CountingDoorState::default();
        assert!(
            matches!(driver.back_edge_warmth(hash, &state), BackEdgeWarmth::Trace),
            "empty-chain tick on jd1 fires that driver's threshold"
        );
        let increment = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .counter
            .compute_threshold(100);
        assert!(
            !driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .counter
                .would_tick_fire(hash, increment),
            "portal slot 0 must not consume the back-edge tick"
        );
    }

    #[test]
    fn abort_entry_tracing_clears_the_entry_driver() {
        let _test_gil = crate::test_gil();
        // warmstate.py bound_reached finally clears JC_TRACING on
        // that driver's cell, not leftover portal slot 0.
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut first = JitDriverStaticData::new(vec![], vec![]);
        first.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx0 = driver.register_descriptor(first);
        let mut second = JitDriverStaticData::new(vec![], vec![]);
        second.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx1 = driver.register_descriptor(second);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key = GreenKey::new(vec![0xAB07]);
        let hash = key.get_uhash();
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .mark_as_being_traced_for_key(__p, __l)
        });
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .mark_as_being_traced_for_key(__p, __l)
        });
        let extra_cell = {
            let extra = driver
                .attempt()
                .meta
                .warm_state_ref_for_driver(idx1)
                .expect("jd1 warmstate");
            extra.cell_by_key(hash).expect("jd1 cell")
        };
        driver.close_bound_reached_attempt(&extra_cell);
        assert!(
            !extra_cell
                .flags
                .get()
                .contains(crate::warmstate::JcFlags::JC_TRACING),
            "bound_reached finally clears JC_TRACING on that driver's cell"
        );
        assert!(
            !extra_cell
                .flags
                .get()
                .contains(crate::warmstate::JcFlags::JC_DONT_TRACE_HERE),
            "finally does not set JC_DONT_TRACE_HERE"
        );
        let primary_cell = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .cell_by_key(hash)
            .expect("jd0 cell");
        assert!(
            primary_cell
                .flags
                .get()
                .contains(crate::warmstate::JcFlags::JC_TRACING),
            "portal slot 0 keeps its own tracing cell"
        );
    }

    #[test]
    fn cell_is_tracing_reads_the_entry_driver() {
        let _test_gil = crate::test_gil();
        // warmstate.py cell.flags & JC_TRACING is bound on that driver's
        // WarmEnterState (`JitDriver::index`).
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut first = JitDriverStaticData::new(vec![], vec![]);
        first.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx0 = driver.register_descriptor(first);
        let mut second = JitDriverStaticData::new(vec![], vec![]);
        second.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx1 = driver.register_descriptor(second);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        assert_eq!(driver.index(), Some(1));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key = GreenKey::new(vec![0xAB08]);
        let hash = key.get_uhash();
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .mark_as_being_traced_for_key(__p, __l)
        });
        assert!(
            driver.cell_is_tracing(hash),
            "cell_is_tracing on jd1 reads that driver's JC_TRACING"
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .cell_by_key(hash)
                .is_none_or(|cell| !cell
                    .flags
                    .get()
                    .contains(crate::warmstate::JcFlags::JC_TRACING)),
            "portal slot 0 does not hold jd1's tracing cell"
        );
    }

    #[test]
    fn cell_is_tracing_on_driver_reads_driver_1() {
        let _test_gil = crate::test_gil();
        // warmstate.py maybe_compile_and_run: `cell.flags & JC_TRACING`
        // on that driver's WarmEnterState, not JitDriver::index.
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut first = JitDriverStaticData::new(vec![], vec![]);
        first.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx0 = driver.register_descriptor(first);
        let mut second = JitDriverStaticData::new(vec![], vec![]);
        second.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx1 = driver.attempt().meta.register_jitdriver_sd(second);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        assert_eq!(driver.index(), Some(0));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key = GreenKey::new(vec![0xAB0A]);
        let hash = key.get_uhash();
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .mark_as_being_traced_for_key(__p, __l)
        });
        assert!(
            driver.cell_is_tracing_on_driver(idx1, hash),
            "cell_is_tracing_on_driver(1) reads jd1's JC_TRACING"
        );
        assert!(
            !driver.cell_is_tracing_on_driver(idx0, hash),
            "jd0 does not hold jd1's tracing cell"
        );
        assert!(
            !driver.cell_is_tracing(hash),
            "cell_is_tracing follows JitDriver::index (jd0)"
        );
    }

    #[test]
    fn close_bound_reached_attempt_clears_the_started_driver() {
        let _test_gil = crate::test_gil();
        // warmstate.py bound_reached finally: `cell.flags &= ~JC_TRACING`
        // on the cell captured at entry, on that driver's WarmEnterState.
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut first = JitDriverStaticData::new(vec![], vec![]);
        first.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx0 = driver.register_descriptor(first);
        let mut second = JitDriverStaticData::new(vec![], vec![]);
        second.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx1 = driver.attempt().meta.register_jitdriver_sd(second);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        assert_eq!(driver.index(), Some(0));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key = GreenKey::new(vec![0xAB09]);
        let hash = key.get_uhash();
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx0)
                .mark_as_being_traced_for_key(__p, __l)
        });
        let mut descriptor = JitDriverStaticData::new(vec![], vec![]);
        descriptor.portal_runner_adr = portal_runner_helper as *const () as i64;
        descriptor.index = Some(idx1);
        let action = {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.attempt().meta.force_start_tracing(
                hash,
                _zbh_pin.save(),
                0,
                Some((&key.values, &key.types)),
                Some(std::sync::Arc::new(descriptor)),
                &[],
            )
        };
        assert!(matches!(action, BackEdgeAction::StartedTracing));
        assert!(driver.cell_is_tracing_on_driver(idx1, hash));
        assert!(driver.cell_is_tracing_on_driver(idx0, hash));

        let cell = driver.starting_jitcell().expect("attempt marked a cell");
        driver.close_bound_reached_attempt(&cell);

        assert!(
            !driver.cell_is_tracing_on_driver(idx1, hash),
            "close_bound_reached_attempt clears the driver that started the attempt"
        );
        assert!(
            driver.cell_is_tracing_on_driver(idx0, hash),
            "jd0 keeps its own tracing cell"
        );
    }

    #[test]
    fn set_param_writes_the_entry_driver() {
        let _test_gil = crate::test_gil();
        // rlib/jit.py set_param(driver, name, value) writes that
        // driver's WarmEnterState, not leftover portal slot 0.
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut first = JitDriverStaticData::new(vec![], vec![]);
        first.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx0 = driver.register_descriptor(first);
        let mut second = JitDriverStaticData::new(vec![], vec![]);
        second.portal_runner_adr = portal_runner_helper as *const () as i64;
        let idx1 = driver.register_descriptor(second);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let primary_before = driver.attempt().meta.warm_state_for_driver(0).threshold();
        driver.set_param("threshold", 7);
        driver.set_param_enable_opts("intbounds");
        assert_eq!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .threshold(),
            7,
            "set_param on jd1 writes that driver's threshold"
        );
        assert_eq!(
            driver.attempt().meta.warm_state_for_driver(0).threshold(),
            primary_before,
            "portal slot 0 keeps its own threshold"
        );
        assert_eq!(
            driver
                .attempt()
                .meta
                .warm_state_ref_for_driver(idx1)
                .expect("jd1 warmstate")
                .get_enable_opts(),
            &["intbounds".to_string()][..],
            "set_param_enable_opts on jd1 writes that driver's enable_opts"
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .get_enable_opts()
                .iter()
                .any(|opt| opt == "unroll"),
            "portal slot 0 keeps the default unroll pass"
        );
        driver.set_max_unroll_recursion(3);
        assert_eq!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .max_unroll_recursion(),
            3,
            "set_max_unroll_recursion on jd1 writes warmrunnerdesc.memory_manager"
        );
        assert_eq!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .max_unroll_recursion(),
            3,
            "every WarmEnterState reads the one warmrunnerdesc.memory_manager"
        );
        driver.set_threshold(17);
        driver.set_trace_eagerness(4);
        assert_eq!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .threshold(),
            17,
            "set_threshold on jd1 writes that driver's WarmEnterState"
        );
        assert_eq!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(idx1)
                .trace_eagerness(),
            4,
            "set_trace_eagerness on jd1 writes that driver's WarmEnterState"
        );
    }

    #[test]
    fn run_compiled_detailed_keyed_uses_typed_live_inputs() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<TypedInputState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = gk(11);
        // Input 0 is Int (used as GuardFalse condition); inputs 1/2 are
        // Ref/Float so the typed restore path still exercises mixed types.
        // GUARD_TRUE/FALSE in RPython are typed 'i' (resoperation.py
        // arglist_types) — the guard condition must be Int.
        let typed_live_values = vec![Value::Int(1), Value::Ref(GcRef(0x1234)), Value::Float(3.5)];

        let _ = crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .ensure_cell_for_key(__p, __l)
        });
        assert!(matches!(
            {
                let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
                driver.attempt().meta.force_start_tracing(
                    key.get_uhash(),
                    _zbh_pin.save(),
                    0,
                    Some((&key.values, &key.types)),
                    None,
                    &typed_live_values,
                )
            },
            BackEdgeAction::StartedTracing
        ));

        // Input 0 is Int(1) — nonzero so GuardFalse fails at runtime.
        // Optimizer cannot constant-fold an input arg.
        {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("trace ctx should exist");
            let i0 = OpRef::input_arg_int(0);
            let r1 = OpRef::input_arg_ref(1);
            let f2 = OpRef::input_arg_float(2);
            let g = ctx.record_guard(OpCode::GuardFalse, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[i0, r1, f2], 0, 0);
            ctx.set_fail_args(g, &[i0, r1, f2]);
        };
        let jump_boxes = jump_boxes_from_recorder(
            &mut driver.attempt().meta,
            &[
                OpRef::input_arg_int(0),
                OpRef::input_arg_ref(1),
                OpRef::input_arg_float(2),
            ],
        );
        driver.attempt().meta.compile_loop(&jump_boxes);
        assert!(driver.has_compiled_loop(key.get_uhash()));

        let mut state = TypedInputState {
            raw_live_values: vec![1, 0, 0],
            typed_live_values: typed_live_values.clone(),
            ..Default::default()
        };
        match driver.run_compiled_detailed_keyed(key.get_uhash(), 0, &mut state, &(), || {}) {
            DetailedDriverRunOutcome::Jump { via_blackhole, .. } => {
                assert!(!via_blackhole);
            }
            DetailedDriverRunOutcome::Finished { .. } => {
                panic!("expected Jump outcome, got Finished")
            }
            DetailedDriverRunOutcome::GuardFailure { .. } => {
                panic!("expected Jump outcome, got GuardFailure")
            }
            DetailedDriverRunOutcome::Abort { .. } => panic!("expected Jump outcome, got Abort"),
        }
        assert_eq!(state.restored_values, typed_live_values);
        assert_eq!(state.raw_restore_calls, 0);
        assert_eq!(state.typed_restore_calls, 1);
    }

    #[test]
    fn run_compiled_detailed_keyed_reads_the_entry_driver() {
        let _test_gil = crate::test_gil();
        // warmstate.py maybe_compile_and_run / execute_assembler
        // run the cell on jitdriver_sd.warmstate (`JitDriver::index()`),
        // not leftover active_jitdriver_sd / portal 0.
        let driver = JitDriver::<TypedInputState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = gk(12);
        let typed_live_values = vec![Value::Int(1), Value::Ref(GcRef(0x1234)), Value::Float(3.5)];
        let _ = crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .ensure_cell_for_key(__p, __l)
        });
        assert!(matches!(
            {
                let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
                driver.attempt().meta.force_start_tracing(
                    key.get_uhash(),
                    _zbh_pin.save(),
                    0,
                    Some((&key.values, &key.types)),
                    None,
                    &typed_live_values,
                )
            },
            BackEdgeAction::StartedTracing
        ));
        {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("trace ctx should exist");
            let i0 = OpRef::input_arg_int(0);
            let r1 = OpRef::input_arg_ref(1);
            let f2 = OpRef::input_arg_float(2);
            let g = ctx.record_guard(OpCode::GuardFalse, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[i0, r1, f2], 0, 0);
            ctx.set_fail_args(g, &[i0, r1, f2]);
        }
        let jump_boxes = jump_boxes_from_recorder(
            &mut driver.attempt().meta,
            &[
                OpRef::input_arg_int(0),
                OpRef::input_arg_ref(1),
                OpRef::input_arg_float(2),
            ],
        );
        driver.attempt().meta.compile_loop(&jump_boxes);
        let token = driver
            .attempt()
            .meta
            .get_procedure_token_on_driver(0, key.get_uhash())
            .expect("compiled token on the tracing driver");
        driver
            .attempt()
            .meta
            .warm_state_for_driver(1)
            .memory_manager
            .keep_loop_alive(&token);
        let _ = crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(1)
                .ensure_cell_for_key(__p, __l)
        });
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(1)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token))
        });
        driver.attempt().meta.active_jitdriver_sd = Some(0);
        assert!(
            driver
                .attempt()
                .meta
                .run_compiled_detailed_with_values(key.get_uhash(), &typed_live_values)
                .is_some(),
            "portal 0 wrapper enters on driver 0's procedure token without a compiled_loops row"
        );
        let result = driver
            .attempt()
            .meta
            .run_compiled_detailed_with_values_on_driver(1, key.get_uhash(), &typed_live_values, 0)
            .expect("execute_assembler reads jitdriver_sd.warmstate for jd1");
        assert!(!result.is_finish);
    }

    #[test]
    fn test_threshold_1_fires_on_first_tick() {
        let _test_gil = crate::test_gil();
        // counter.py: compute_threshold(1) = 1.0/(1-0.001) ≈ 1.001
        // First tick adds ≈1.001 to 0.0, reaching ≥1.0 immediately.
        let driver = JitDriver::<TypedRestoreState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = gk(500);
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key, &[]),
            BackEdgeAction::StartedTracing
        ));
    }

    /// `declare_flat_entry_contract` fills in the two things a flat entry
    /// cannot say through the red list, on the descriptor the schema call just
    /// built — and re-answers `virtualizable_arg_index` in that model, so the
    /// consumers that read it as a position in the entry arglist see the
    /// virtualizable's slot rather than its position among the reds.
    #[test]
    fn declare_flat_entry_contract_states_the_entry_shape_the_reds_cannot() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<TypedRestoreState>::new(1);
        driver.declare_schema_typed(
            vec![("pc", GreenType::Int), ("program", GreenType::Ref)],
            vec![("state", Type::Ref)],
        );
        let before = driver
            .descriptor
            .as_ref()
            .expect("schema builds a descriptor");
        assert_eq!(before.flat_entry_contract(), None);
        assert_eq!(before.virtualizable_arg_index(), None);

        driver.declare_flat_entry_contract(
            "state",
            FlatEntryContract {
                len: 2,
                index_of_virtualizable: 1,
            },
        );
        let after = driver.descriptor.as_ref().expect("descriptor survives");
        assert_eq!(after.virtualizable.as_deref(), Some("state"));
        assert_eq!(after.flat_entry_contract().map(|f| f.len), Some(2));
        assert_eq!(after.virtualizable_arg_index(), Some(1));
        assert_eq!(after.index_of_virtualizable, 1);
        // The reds still describe the merge-point payload, unchanged.
        assert_eq!(after.num_reds(), 1);
    }

    /// Build a driver whose virtualizable holds one array.
    fn driver_with_one_vable_array() -> JitDriver<TypedRestoreState> {
        let mut driver = JitDriver::<TypedRestoreState>::new(1);
        driver.declare_schema_typed(vec![("pc", GreenType::Int)], vec![("state", Type::Ref)]);
        let mut info = crate::virtualizable::VirtualizableInfo::without_vable_token();
        info.name = "state".to_string();
        info.add_array_field(
            "regs",
            Type::Int,
            0,
            0,
            8,
            majit_ir::descr::make_array_descr(8, 8, Type::Int),
        );
        driver
            .attempt()
            .meta
            .set_virtualizable_info(info.finalize_arc(majit_ir::descr::make_size_descr(16)));
        driver
    }

    /// A virtualizable whose arrays the entry preamble can reload gets armed:
    /// `warmspot.py:520-545` names it on the static data, which is what makes
    /// `compile.py` run.
    #[test]
    fn arming_declares_the_contract_for_a_reloadable_virtualizable() {
        let _test_gil = crate::test_gil();
        let mut driver = driver_with_one_vable_array();
        assert!(driver.arm_flat_entry_contract(FlatEntryContract {
            len: 2,
            index_of_virtualizable: 1,
        }));
        assert_eq!(
            driver.flat_entry_contract(),
            Some(FlatEntryContract {
                len: 2,
                index_of_virtualizable: 1,
            })
        );
        // The name comes from the vinfo the gate was answered about, so the
        // descriptor cannot end up naming a different virtualizable.
        assert_eq!(
            driver.descriptor.as_ref().unwrap().virtualizable.as_deref(),
            Some("state")
        );
    }

    /// With no virtualizable there is nothing for the preamble to reload from,
    /// so there is no contract to declare either.
    #[test]
    fn arming_declines_a_driver_with_no_virtualizable_info() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<TypedRestoreState>::new(1);
        driver.declare_schema_typed(vec![("pc", GreenType::Int)], vec![("state", Type::Ref)]);
        assert!(!driver.arm_flat_entry_contract(FlatEntryContract {
            len: 2,
            index_of_virtualizable: 1,
        }));
        assert_eq!(driver.flat_entry_contract(), None);
    }

    #[test]
    fn test_set_param_threshold() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<TypedRestoreState>::new(10);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        // Initially threshold is 10 — not hot after 2 ticks.
        let key = gk(100);
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key, &[]),
            BackEdgeAction::Interpret
        ));
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key, &[]),
            BackEdgeAction::Interpret
        ));

        // Lower threshold to 2 via set_param — next tick should start tracing.
        // (threshold=1 fires on first tick: increment=1/0.999≈1.001 ≥ 1.0)
        driver.set_param("threshold", 2);
        let key2 = gk(200);
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key2, &[]),
            BackEdgeAction::Interpret
        ));
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key2, &[]),
            BackEdgeAction::StartedTracing
        ));
    }

    #[test]
    fn test_get_stats_after_compile() {
        let _test_gil = crate::test_gil();
        let driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = gk(300);

        // Stats should be zero initially.
        let stats = driver.get_stats();
        assert_eq!(stats.loops_compiled, 0);
        assert_eq!(stats.loops_aborted, 0);

        // Warm up and start tracing. Pass a single live value so that
        // setup_tracing (pyjitpl.rs) registers one inputarg via
        // recorder.record_input_arg — this gives the trace a valid
        // `OpRef::input_arg_int(0)` inputarg that the GuardTrue below references.
        // Without the inputarg, TraceIterator (opencoder.py)
        // correctly rejects a TAGBOX reference to an unseeded cache
        // slot (`_get(i)` asserts `res is not None`).
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key, &[0i64]),
            BackEdgeAction::Interpret
        ));
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key, &[0i64]),
            BackEdgeAction::StartedTracing
        ));

        // Record minimal trace and compile.
        {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("should be tracing");
            let i0 = OpRef::input_arg_int(0);
            ctx.const_int(42);
            let g = ctx.record_guard(OpCode::GuardTrue, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[i0], 0, 0);
            ctx.set_fail_args(g, &[i0]);
        }
        let jump_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        assert!(driver.has_compiled_loop(key.get_uhash()));

        let stats = driver.get_stats();
        assert_eq!(stats.loops_compiled, 1);
        assert_eq!(stats.loops_aborted, 0);
        assert_eq!(stats.bridges_compiled, 0);
    }

    /// State whose walk advances a scalar state field the recover hook cannot
    /// re-derive (a `selected`-style storage index). The Sym carries the
    /// scalar; `collect_scalar_state_field_values` reads it (at close time,
    /// while the sym is live) and `writeback_scalar_state_fields_from_values`
    /// pushes the captured value into native `state`.
    #[derive(Default)]
    struct ScalarWalkState {
        // Native scalar; frozen at trace-start until the close-time write-back.
        selected: i64,
        // Set by the write-back so the test can observe the applied value.
        writeback_applied: Option<Vec<i64>>,
    }

    #[derive(Default)]
    struct ScalarWalkSym {
        // The walk mutates this in the merge-point closure (a
        // BC_STORE_STATE_FIELD analog); native `state.selected` stays frozen.
        selected: i64,
    }

    impl JitState for ScalarWalkState {
        type Meta = ();
        type Sym = ScalarWalkSym;
        type Env = ();

        fn build_meta(&self, _header_pc: usize, _env: &Self::Env) -> Self::Meta {}

        fn extract_live(&mut self, _meta: &Self::Meta) -> Vec<i64> {
            // One inputarg so the trace records a valid input.
            vec![self.selected]
        }

        fn create_sym(_meta: &Self::Meta, _header_pc: usize) -> Self::Sym {
            ScalarWalkSym::default()
        }

        fn initialize_sym(&self, sym: &mut Self::Sym, _meta: &Self::Meta) {
            // Seed the sym's scalar mirror from the trace-start native value.
            sym.selected = self.selected;
        }

        fn is_compatible(&self, _meta: &Self::Meta) -> bool {
            true
        }

        fn restore(&mut self, _meta: &Self::Meta, _values: &[i64]) {}

        fn collect_jump_args(_sym: &Self::Sym) -> Vec<OpRef> {
            Vec::new()
        }

        // The bug: this must observe the walk-final scalar captured while the
        // sym was still live, NOT the trace-start value and NOT a no-op.
        fn collect_scalar_state_field_values(sym: &Self::Sym) -> Vec<i64> {
            vec![sym.selected]
        }

        fn writeback_scalar_state_fields_from_values(&mut self, values: &[i64]) {
            self.selected = values[0];
            self.writeback_applied = Some(values.to_vec());
        }

        // Force the abort branch of the CloseLoop arm — no backend compile is
        // needed to exercise the capture-before-clear / apply-after-clear
        // ordering, which is where the bug lived.
        fn validate_close(_sym: &Self::Sym, _meta: &Self::Meta) -> bool {
            false
        }
    }

    /// `validate_close` accepts, so `CloseLoopWithArgs` reaches
    /// `compile_and_record_loop`.
    #[derive(Default)]
    struct AcceptCloseState {
        selected: i64,
        code_ptr: usize,
    }

    #[derive(Default)]
    struct AcceptCloseSym {
        selected: i64,
    }

    impl JitState for AcceptCloseState {
        type Meta = ();
        type Sym = AcceptCloseSym;
        type Env = ();

        fn build_meta(&self, _header_pc: usize, _env: &Self::Env) -> Self::Meta {}

        fn extract_live(&mut self, _meta: &Self::Meta) -> Vec<i64> {
            vec![self.selected]
        }

        fn create_sym(_meta: &Self::Meta, _header_pc: usize) -> Self::Sym {
            AcceptCloseSym::default()
        }

        fn initialize_sym(&self, sym: &mut Self::Sym, _meta: &Self::Meta) {
            sym.selected = self.selected;
        }

        fn is_compatible(&self, _meta: &Self::Meta) -> bool {
            true
        }

        fn restore(&mut self, _meta: &Self::Meta, _values: &[i64]) {}

        fn code_ptr(&self) -> usize {
            self.code_ptr
        }

        fn collect_jump_args(_sym: &Self::Sym) -> Vec<OpRef> {
            vec![OpRef::input_arg_int(0)]
        }

        fn collect_scalar_state_field_values(_sym: &Self::Sym) -> Vec<i64> {
            Vec::new()
        }

        fn writeback_scalar_state_fields_from_values(&mut self, _values: &[i64]) {}

        fn validate_close(_sym: &Self::Sym, _meta: &Self::Meta) -> bool {
            true
        }
    }

    /// `reached_loop_header` keeps tracing after `compile_retrace` returns
    /// None under the unroll budget. The close arrived as
    /// `CloseLoopWithArgs`; the driver must consume
    /// `keep_tracing_after_close` and leave the walk running.
    #[test]
    fn close_loop_with_args_retrace_cancel_keeps_walk() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<AcceptCloseState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_param("max_unroll_loops", 1);
        let mut state = AcceptCloseState::default();
        let key = gk(42);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        let start = driver
            .attempt()
            .meta
            .trace_ctx()
            .unwrap()
            .current_merge_points[0]
            .position;
        let token = std::sync::Arc::new(majit_backend::JitCellToken::new(9));
        token.set_compiled(Box::new(()));
        token.record_target_token(crate::history::TargetToken::new_loop(1).as_jump_target_descr());
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .memory_manager
            .keep_loop_alive(&token);
        let _ = crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .ensure_cell_for_key(__p, __l)
        });
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token))
        });
        driver.attempt().meta.partial_trace =
            Some(crate::pyjitpl::PartialTrace::new(Vec::new(), Vec::new()));
        driver.attempt().meta.retracing_from = Some(start);
        let calls = std::cell::Cell::new(0u32);
        driver.merge_point(|_meta, _sym| {
            let n = calls.get();
            calls.set(n + 1);
            if n > 0 {
                return TraceAction::Continue;
            }
            TraceAction::CloseLoopWithArgs {
                jump_args: vec![OpRef::input_arg_int(0)],
                loop_header_pc: None,
            }
        });
        assert_eq!(calls.get(), 2, "the close must re-enter the walk");
        assert!(
            driver.attempt().sym.is_some(),
            "the driver walk stays alive"
        );
        assert!(driver.is_tracing());
        assert!(
            !driver.attempt().meta.take_keep_tracing_after_close(),
            "CloseLoopWithArgs must consume the latch"
        );
        assert!(
            driver
                .attempt()
                .meta
                .trace_ctx()
                .unwrap()
                .take_merge_point_resumed()
        );
    }

    /// A root-loop HEADER-CLOSE that cancels after `tracing.take()` must
    /// leave the cell without `JC_TRACING`. `warmstate.py` `bound_reached`
    /// `finally: cell.flags &= ~JC_TRACING`; discarding the tracer while
    /// leaving the cell tracing swallows every later back-edge in
    /// `JitDriver::try_empty_chain_tick`.
    #[test]
    fn close_loop_cancel_after_take_clears_tracing() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<AcceptCloseState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        // Force the simple-loop retry so `normalize_root_loop_entry_contract`
        // sees LABEL(inputargs) against a longer JUMP.
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_param_enable_opts("intbounds:heap");
        let mut state = AcceptCloseState::default();
        let key = gk(42);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        assert!(
            driver.cell_is_tracing(key.get_uhash()),
            "force_start_tracing marks JC_TRACING"
        );
        {
            let ctx = driver.attempt().meta.trace_ctx().expect("tracing");
            let i0 = OpRef::input_arg_int(0);
            let c1 = ctx.const_int(1);
            let sum = ctx.record_op(OpCode::IntAdd, &[i0, c1]);
            let g = ctx.record_guard(OpCode::GuardTrue, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[sum], 0, 0);
            ctx.set_fail_args(g, &[sum]);
        }
        driver.merge_point(|_meta, _sym| TraceAction::CloseLoopWithArgs {
            // One recorded inputarg; two JUMP args fail the LABEL/JUMP contract
            // after `tracing.take()`.
            jump_args: vec![OpRef::input_arg_int(0), OpRef::input_arg_int(0)],
            loop_header_pc: None,
        });
        assert!(
            !driver.has_compiled_loop(key.get_uhash()),
            "the arity mismatch must cancel the compile"
        );
        assert!(
            !driver.is_tracing(),
            "the session must be drained after a post-take cancel"
        );
        assert!(
            !driver.cell_is_tracing(key.get_uhash()),
            "compile_loop / bound_reached finally clears JC_TRACING"
        );
        {
            let cell = driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .cell_by_key(key.get_uhash())
                .expect("the cancelled cell remains");
            assert!(
                !cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE),
                "bound_reached finally does not set JC_DONT_TRACE_HERE"
            );
        }
        assert!(!driver.attempt().meta.take_keep_tracing_after_close());
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(
            driver.is_tracing(),
            "a later trace must be able to start on the same key"
        );
        assert!(driver.cell_is_tracing(key.get_uhash()));
    }

    /// A trace started at A and retargeted to B (`TraceCtx::set_green_key`)
    /// still clears A's `JC_TRACING` on a post-take Cancelled close.
    /// `warmstate.py` `bound_reached` keeps the original `cell` and clears
    /// that cell in `finally`; the live green key is not the start cell.
    #[test]
    fn close_loop_cancel_after_take_clears_start_key_after_retarget() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<AcceptCloseState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_param_enable_opts("intbounds:heap");
        let mut state = AcceptCloseState::default();
        let key_a = gk(42);
        let key_b = gk(99);
        let key = key_a.clone();
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key_a.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        assert!(
            driver.cell_is_tracing(key_a.get_uhash()),
            "force_start_tracing marks JC_TRACING on A"
        );
        {
            let ctx = driver.attempt().meta.trace_ctx().expect("tracing");
            let i0 = OpRef::input_arg_int(0);
            let c1 = ctx.const_int(1);
            let sum = ctx.record_op(OpCode::IntAdd, &[i0, c1]);
            let g = ctx.record_guard(OpCode::GuardTrue, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[sum], 0, 0);
            ctx.set_fail_args(g, &[sum]);
            ctx.set_green_key(key_b.get_uhash(), (0, 1));
        }
        assert_eq!(
            driver.current_trace_green_key(),
            Some(key_b.get_uhash()),
            "set_green_key retargets the live key"
        );
        assert_eq!(
            driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("tracing")
                .root_green_key(),
            key_a.get_uhash(),
            "root_green_key keeps the start cell"
        );
        driver.merge_point(|_meta, _sym| TraceAction::CloseLoopWithArgs {
            jump_args: vec![OpRef::input_arg_int(0), OpRef::input_arg_int(0)],
            loop_header_pc: None,
        });
        assert!(
            !driver.has_compiled_loop(key_a.get_uhash()),
            "the arity mismatch must cancel the compile"
        );
        assert!(
            !driver.is_tracing(),
            "the session must be drained after a post-take cancel"
        );
        assert!(
            !driver.cell_is_tracing(key_a.get_uhash()),
            "Cancelled cleanup must clear JC_TRACING on the start cell A"
        );
        assert!(
            !driver.cell_is_tracing(key_b.get_uhash()),
            "retargeted B was never marked tracing"
        );
        assert!(!driver.attempt().meta.take_keep_tracing_after_close());
        let key = key_a.clone();
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key_a.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(
            driver.is_tracing(),
            "a later trace must be able to start on A"
        );
        assert!(driver.cell_is_tracing(key_a.get_uhash()));
    }

    /// Same post-take Cancelled cleanup as
    /// `close_loop_cancel_after_take_clears_tracing`, but the start cell's
    /// typed key carries a Ref green (`pypyjit` portal `[pc, profiled, code]`).
    /// Cleanup must clear the marked cell object, not a cloned
    /// `GreenKey` whose Ref slot is a raw address.
    #[test]
    fn close_loop_cancel_after_take_clears_tracing_with_ref_green() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<AcceptCloseState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .set_param_enable_opts("intbounds:heap");
        let target_pc = 0usize;
        let code_ptr = 0x1234usize;
        let key = majit_ir::pypyjit_greenkey_uhash(target_pc, false, code_ptr as u64);
        let mut state = AcceptCloseState {
            selected: 0,
            code_ptr,
        };
        // Non-zero `code_ptr` rebuilds the portal greens
        // (`with_typed_decision_key` / `pypyjit_greenkey`); hashing-to
        // greens would drop the Ref slot this test names.
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_one(code_ptr);
            driver.force_start_tracing(key, None, _zbh_pin.save(), target_pc, &mut state, &())
        };
        assert!(driver.is_tracing());
        assert!(
            driver.cell_is_tracing(key),
            "force_start_tracing marks JC_TRACING"
        );
        {
            let ctx = driver.attempt().meta.trace_ctx().expect("tracing");
            let typed = ctx
                .green_key_values()
                .expect("non-zero code_ptr seeds a typed green key");
            assert!(
                typed.types.contains(&GreenType::Ref),
                "the typed start key carries a Ref green"
            );
            let i0 = OpRef::input_arg_int(0);
            let c1 = ctx.const_int(1);
            let sum = ctx.record_op(OpCode::IntAdd, &[i0, c1]);
            let g = ctx.record_guard(OpCode::GuardTrue, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[sum], 0, 0);
            ctx.set_fail_args(g, &[sum]);
        }
        driver.merge_point(|_meta, _sym| TraceAction::CloseLoopWithArgs {
            jump_args: vec![OpRef::input_arg_int(0), OpRef::input_arg_int(0)],
            loop_header_pc: None,
        });
        assert!(
            !driver.has_compiled_loop(key),
            "the arity mismatch must cancel the compile"
        );
        assert!(
            !driver.is_tracing(),
            "the session must be drained after a post-take cancel"
        );
        assert!(
            !driver.cell_is_tracing(key),
            "compile_loop / bound_reached finally clears JC_TRACING on a Ref-green cell"
        );
        assert!(!driver.attempt().meta.take_keep_tracing_after_close());
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_one(code_ptr);
            driver.force_start_tracing(key, None, _zbh_pin.save(), target_pc, &mut state, &())
        };
        assert!(
            driver.is_tracing(),
            "a later trace must be able to start on the same key"
        );
        assert!(driver.cell_is_tracing(key));
    }

    /// Regression: the whole-circuit single-pass CloseLoop arm captures the
    /// walk-final scalar state fields off the still-live sym (into
    /// `single_pass_scalar_values`) BEFORE it clears `self.attempt().sym`, and
    /// `writeback_scalar_state_fields` applies that stash to native `state`
    /// afterward. Previously the write-back read `self.attempt().sym` directly, but the
    /// CloseLoop arm had already set `self.attempt().sym = None`, so the write-back was
    /// always a silent no-op — a program whose walk advanced a scalar (an
    /// instruction switching the selected storage, say) would seed native
    /// state from the stale trace-start value.
    #[test]
    fn single_pass_close_writes_back_walk_final_scalar() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<ScalarWalkState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        // Trace-start native state: selected == 3.
        let mut state = ScalarWalkState {
            selected: 3,
            writeback_applied: None,
        };
        let target_pc = 7usize;
        let key = gk(target_pc as i64);
        // Start a real trace: this seeds `driver.attempt().sym` via create_sym +
        // initialize_sym (sym.selected == 3) and installs the trace session.
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                target_pc,
                &mut state,
                &(),
            )
        };
        assert!(
            driver.is_tracing(),
            "force_start_tracing must start a trace"
        );

        // Drive the merge point to a CloseLoop. The closure stands in for the
        // walk: it advances the scalar on the sym (selected 3 -> 9) and stamps
        // the walk-final pc so the single-pass outcome is published, then
        // closes the loop.
        driver.merge_point(|meta, sym| {
            sym.selected = 9;
            if let Some(ctx) = meta.trace_ctx() {
                ctx.walk_final_pc = Some(target_pc);
                // `reached_loop_header` stashes JUMP boxes; this fixture
                // has no merge-point reds.
                ctx.close_jump_boxes = Some(Vec::new());
            }
            TraceAction::CloseLoop
        });

        // merge_point cleared the sym as part of CloseLoop handling.
        assert!(
            driver.attempt().sym.is_none(),
            "CloseLoop handling must clear the sym before returning",
        );

        // Mimic the `jit_merge_point!(...; state)` macro hook: the walk-final
        // outcome is published, then the write-back applies the captured
        // walk-final scalar into native state.
        let outcome = driver.take_single_pass_outcome();
        assert!(
            outcome.is_some(),
            "CloseLoop must publish the single-pass outcome",
        );
        driver.writeback_scalar_state_fields(&mut state);

        assert_eq!(
            state.selected, 9,
            "native state must receive the walk-final scalar (9), not stay frozen at the trace-start value (3)",
        );
        assert_eq!(
            state.writeback_applied,
            Some(vec![9]),
            "write-back must run with the walk-final captured values, not be a no-op",
        );
    }

    /// Regression: an exception that drains the walk's frame stack must still
    /// be delivered after the FINISH is compiled.
    ///
    /// `dispatch.rs unwind_to_exception_handler` closes the
    /// `BH_LAST_EXC_VALUE` channel when it builds the exception-carrying
    /// FINISH (leaving it set makes an interpreter re-surface the trace's
    /// exception at its next residual-call boundary), and hands the concrete
    /// value over on the action instead.  `#[jit_interp]` clients reach that
    /// action through `merge_point` and have no second carrier, so this arm
    /// re-publishes it — without that, the portal finishes as if the frame had
    /// returned normally and the exception is silently dropped.
    #[test]
    fn finish_with_exception_republishes_the_escaping_exception() {
        let _test_gil = crate::test_gil();
        const ESCAPING_EXC: i64 = 0xc0ff_ee00;

        let mut driver = JitDriver::<ScalarWalkState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let mut state = ScalarWalkState {
            selected: 3,
            writeback_applied: None,
        };
        let target_pc = 7usize;
        let key = gk(target_pc as i64);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                target_pc,
                &mut state,
                &(),
            )
        };
        assert!(
            driver.is_tracing(),
            "force_start_tracing must start a trace"
        );

        // The producer cleared the channel; only the action carries the value.
        crate::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(0));

        driver.merge_point(|meta, _sym| {
            let exc_box = meta
                .trace_ctx()
                .expect("tracing ⇒ trace ctx")
                .const_ref(ESCAPING_EXC);
            TraceAction::Finish {
                finish_args: vec![exc_box],
                finish_arg_types: vec![majit_ir::Type::Ref],
                exit_with_exception: true,
                exc_value: ESCAPING_EXC,
            }
        });

        let delivered = crate::blackhole::BH_LAST_EXC_VALUE.with(|c| c.get());
        crate::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(0));
        assert_eq!(
            delivered, ESCAPING_EXC,
            "the exception the trace finished with must survive the compile half",
        );
    }

    #[test]
    fn cell_is_tracing_is_per_green_key() {
        let _test_gil = crate::test_gil();
        let key_a = gk(11);
        let key_b = gk(22);
        let mut driver = JitDriver::<ScalarWalkState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = ScalarWalkState::default();
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key_a.values, &key_a.types);
            driver.force_start_tracing(
                key_a.get_uhash(),
                Some((&key_a.values, &key_a.types)),
                _zbh_pin.save(),
                11,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        assert!(driver.cell_is_tracing(key_a.get_uhash()));
        assert!(!driver.cell_is_tracing(key_b.get_uhash()));
    }

    #[test]
    fn too_long_unwind_preserves_the_root_spared_by_the_raise_site() {
        let _test_gil = crate::test_gil();
        let root = gk(7);
        let callee = gk(0xa11);
        let mut driver = JitDriver::<ScalarWalkState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = ScalarWalkState::default();
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&root.values, &root.types);
            driver.force_start_tracing(
                root.get_uhash(),
                Some((&root.values, &root.types)),
                _zbh_pin.save(),
                7,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        let _ = crate::warmstate::GreenRefPin::with(&callee, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(driver.index().unwrap_or(0))
                .ensure_cell_for_key(__p, __l)
        });

        driver.merge_point(|meta, _sym| {
            let start = meta.trace_ctx().unwrap().get_trace_position();
            meta.push_portal_trace_position(0, Some((callee.get_uhash(), callee.clone())), start);
            let ctx = meta.tracing.as_mut().unwrap();
            ctx.record_op(
                majit_ir::OpCode::IntAdd,
                &[majit_ir::OpRef::const_int(0), majit_ir::OpRef::const_int(0)],
            );
            let end = ctx.get_trace_position();
            ctx.set_trace_limit(0);
            meta.push_portal_trace_position(0, None, end);
            let reason = meta.blackhole_if_trace_too_long().unwrap();
            assert_eq!(reason, AbortReason::TooLong);
            assert!(meta.portal_trace_positions.is_none());
            assert!(meta.take_pending_abort_reason().is_none());
            TraceAction::SwitchToBlackhole(crate::SwitchToBlackhole {
                reason: reason.as_int(),
                raising_exception: false,
            })
        });

        assert!(!driver.is_tracing());
        {
            let warmstate = driver.attempt().meta.warm_state_for_driver(0);
            assert!(!warmstate.can_inline_callable(callee.get_uhash()));
            assert!(warmstate.can_inline_callable(root.get_uhash()));
            assert!(!warmstate.should_force_finish_tracing(root.get_uhash()));
        }
        // A fresh attempt must remain possible after the callee is disabled.
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&root.values, &root.types);
            driver.force_start_tracing(
                root.get_uhash(),
                Some((&root.values, &root.types)),
                _zbh_pin.save(),
                7,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        assert_eq!(
            driver
                .attempt()
                .meta
                .portal_trace_positions
                .as_ref()
                .map(Vec::len),
            Some(0)
        );
    }

    /// `pyjitpl.py aborted_tracing` does not set `JC_DONT_TRACE_HERE`.
    /// A BRIDGE's green key names the SOURCE LOOP — a loop that already
    /// compiled — and `can_inline_callable` (`warmstate.py`) reads that
    /// flag, so `abort_trace(true)` would additionally make the enclosing
    /// function non-inlinable everywhere. `handle_guard_failure` never
    /// reaches that flag: its unwind ends in
    /// `run_blackhole_interp_to_cancel_tracing` → `aborted_tracing(reason)`.
    #[test]
    fn an_abort_permanent_on_a_bridge_does_not_retire_the_source_loop() {
        let _test_gil = crate::test_gil();
        #[derive(Debug)]
        struct BridgeOriginDescr;
        impl majit_ir::Descr for BridgeOriginDescr {}

        let mut driver = JitDriver::<ScalarWalkState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = ScalarWalkState {
            selected: 3,
            writeback_applied: None,
        };

        let primary_pc = 7usize;
        let primary_key = gk(primary_pc as i64);
        let key = primary_key.clone();
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                primary_key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                primary_pc,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing(), "fixture: the primary trace started");
        driver.merge_point(|_meta, _sym| TraceAction::AbortPermanent);
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .can_inline_callable(primary_key.get_uhash()),
            "a primary AbortPermanent must not stamp JC_DONT_TRACE_HERE",
        );

        let bridge_pc = 11usize;
        let bridge_key = gk(bridge_pc as i64);
        let key = bridge_key.clone();
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                bridge_key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                bridge_pc,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing(), "fixture: the bridge trace started");
        driver
            .attempt()
            .meta
            .set_bridge_trace_info(crate::pyjitpl::BridgeTraceInfo {
                green_key: bridge_key.get_uhash(),
                code_ptr: 0,
                source_descr: std::sync::Arc::new(BridgeOriginDescr),
            });
        let before = crate::mc_diag(82);
        driver.merge_point(|_meta, _sym| TraceAction::AbortPermanent);
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .can_inline_callable(bridge_key.get_uhash()),
            "an AbortPermanent reached from a guard retired the source loop",
        );
        // `MC_DIAG` is a process-wide static, so a concurrent test can only
        // inflate the delta.
        assert!(
            crate::mc_diag(82) > before,
            "the bridge arm must name itself in slot 82",
        );
    }

    /// `pyjitpl.py aborted_tracing` does not set `JC_DONT_TRACE_HERE`.
    /// `disable_noninlinable_function` is only the ABORT_TOO_LONG arm of
    /// `blackhole_if_trace_too_long`. A primary `AbortPermanent` is the
    /// same `SwitchToBlackhole` unwind: clear `JC_TRACING`, leave the
    /// cell inlinable.
    #[test]
    fn an_abort_permanent_on_a_primary_trace_clears_tracing_without_dont_trace_here() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<ScalarWalkState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = ScalarWalkState {
            selected: 3,
            writeback_applied: None,
        };

        let primary_pc = 7usize;
        let primary_key = gk(primary_pc as i64);
        let key = primary_key.clone();
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                primary_key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                primary_pc,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing(), "fixture: the primary trace started");
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .cell_by_key(primary_key.get_uhash())
                .is_some_and(|cell| cell.is_tracing()),
            "force_start_tracing marked JC_TRACING"
        );
        driver.merge_point(|_meta, _sym| TraceAction::AbortPermanent);
        assert!(!driver.is_tracing(), "AbortPermanent ended the session");
        let cell = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .cell_by_key(primary_key.get_uhash())
            .expect("the aborted cell remains");
        assert!(
            !cell
                .flags
                .get()
                .contains(crate::warmstate::JcFlags::JC_TRACING),
            "aborted_tracing clears JC_TRACING"
        );
        assert!(
            !cell
                .flags
                .get()
                .contains(crate::warmstate::JcFlags::JC_DONT_TRACE_HERE),
            "aborted_tracing does not set JC_DONT_TRACE_HERE"
        );
    }

    #[test]
    fn test_set_param_unknown_ignored() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<TypedRestoreState>::new(5);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        // Unknown params should not panic or cause any side effects.
        driver.set_param("nonexistent_param", 999);
        driver.set_param("", 0);
        driver.set_param("enable_opts", 1);

        // Driver should still work normally after unknown params.
        let stats = driver.get_stats();
        assert_eq!(stats.loops_compiled, 0);
    }

    #[test]
    fn test_new_auto_registers_virtualizable_info_from_state() {
        let _test_gil = crate::test_gil();
        #[derive(Default)]
        struct AutoVableState;

        impl JitState for AutoVableState {
            type Meta = ();
            type Sym = ();
            type Env = ();

            fn build_meta(&self, _: usize, _: &()) {}
            fn extract_live(&mut self, _: &()) -> Vec<i64> {
                Vec::new()
            }
            fn create_sym(_: &(), _: usize) {}
            fn is_compatible(&self, _: &()) -> bool {
                true
            }
            fn restore(&mut self, _: &(), _: &[i64]) {}
            fn collect_jump_args(_: &()) -> Vec<OpRef> {
                Vec::new()
            }
            fn validate_close(_: &(), _: &()) -> bool {
                true
            }
            fn __build_virtualizable_info()
            -> Option<std::sync::Arc<crate::virtualizable::VirtualizableInfo>> {
                let mut info = crate::virtualizable::VirtualizableInfo::new(24);
                info.add_field("pc", Type::Int, 8);
                info.add_array_field(
                    "locals_w",
                    Type::Ref,
                    16,
                    0,
                    0,
                    majit_ir::make_array_descr(0, 8, Type::Ref),
                );
                Some(info.finalize_arc(majit_ir::descr::make_size_descr(64)))
            }
        }

        let driver = JitDriver::<AutoVableState>::new(5);
        let info = driver
            .meta_interp()
            .virtualizable_info()
            .expect("driver should auto-register __build_virtualizable_info");
        assert_eq!(info.token_offset, 24);
        assert_eq!(info.static_fields.len(), 1);
        assert_eq!(info.array_fields.len(), 1);
        assert_eq!(info.static_fields[0].name, "pc");
        assert_eq!(info.array_fields[0].name, "locals_w");
    }

    // ── Event-driven JitHookInterface parity tests ──
    // These exercise the full compilation pipeline (tracing → optimize → Cranelift)
    // and verify hooks fire with correct metadata, unlike wiring-only tests that
    // call hook closures directly.

    #[test]
    fn test_hook_on_compile_fires_through_real_pipeline() {
        let _test_gil = crate::test_gil();
        use parking_lot::Mutex;
        use std::sync::Arc;

        let mut driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let compile_events: Arc<Mutex<Vec<(u64, usize, usize)>>> = Arc::new(Mutex::new(Vec::new()));
        let events = compile_events.clone();
        driver.set_on_compile_loop(move |green_key, ops_before, ops_after, _opcodes| {
            events.lock().push((green_key, ops_before, ops_after));
        });

        let key = gk(42);

        // Pass one live value so input_arg_int(0) = i0 is available.
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key, &[0]),
            BackEdgeAction::Interpret
        ));
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key, &[0]),
            BackEdgeAction::StartedTracing
        ));

        // Record a real trace: IntAdd + GuardTrue(input) + JUMP(sum)
        let sum = {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("should be tracing");
            let i0 = OpRef::input_arg_int(0); // input arg from on_back_edge
            let c1 = ctx.const_int(1);
            let sum = ctx.record_op(OpCode::IntAdd, &[i0, c1]);
            let g = ctx.record_guard(OpCode::GuardTrue, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[sum], 0, 0);
            ctx.set_fail_args(g, &[sum]);
            sum
        };

        // Close: JUMP args must match body inputargs after preamble peeling.
        let jump_boxes = jump_boxes_from_recorder(&mut driver.attempt().meta, &[sum]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        assert!(driver.has_compiled_loop(key.get_uhash()));

        let events = compile_events.lock();
        assert_eq!(events.len(), 1, "on_compile_loop should fire exactly once");
        assert_eq!(events[0].0, key.get_uhash(), "green_key should match");
        assert!(events[0].1 > 0, "num_ops_before should be positive");
        assert!(events[0].2 > 0, "num_ops_after should be positive");
    }

    /// Record a straight-line trace of `n_adds` `IntAdd`s closed by a guard.
    /// A longer trace ends at a higher `next_global_opref` high-water.
    /// `n_adds` must be at least 1 — an op-less trace compiles to `Cancelled`.
    fn record_trace_of(driver: &mut JitDriver<TypedRestoreState>, n_adds: usize) -> OpRef {
        let ctx = driver
            .attempt()
            .meta
            .trace_ctx()
            .expect("should be tracing");
        let i0 = OpRef::input_arg_int(0);
        let c1 = ctx.const_int(1);
        let mut sum = i0;
        for _ in 0..n_adds {
            sum = ctx.record_op(OpCode::IntAdd, &[sum, c1]);
        }
        let g = ctx.record_guard(OpCode::GuardTrue, &[i0]);
        ctx.capture_snapshot_for_last_guard(&[sum], 0, 0);
        ctx.set_fail_args(g, &[sum]);
        sum
    }

    /// Drive one compile at `key`: climb the back-edge counter until tracing
    /// starts, record `n_adds` adds, compile.
    fn compile_once_at(
        driver: &mut JitDriver<TypedRestoreState>,
        key: &majit_ir::GreenKey,
        n_adds: usize,
    ) {
        start_hash_trace(&mut driver.attempt().meta, key, &[0]);
        let sum = record_trace_of(driver, n_adds);
        let jump_boxes = jump_boxes_from_recorder(&mut driver.attempt().meta, &[sum]);
        driver.attempt().meta.compile_loop(&jump_boxes);
    }

    /// Compile twice at one green key and hand back both MetaInterp high-waters.
    ///
    /// Both trace-start doors (`on_back_edge`, `force_start_tracing`) refuse a
    /// key whose cell `is_compiled()`, which is `get_procedure_token().is_some()`
    /// filtered on `!is_invalidated()` (`warmstate.rs` `BaseJitCell.is_compiled`).
    /// `invalidate_all` clears the token so tracing re-opens — the same
    /// `warmstate.py BaseJitCell.get_procedure_token` filter quasi-immut
    /// invalidation produces in production.
    ///
    /// Returns `(high-water after first compile, high-water after replacement)`.
    fn compile_twice_at_one_green_key(
        raw: i64,
        first_adds: usize,
        second_adds: usize,
    ) -> (u32, u32) {
        let mut driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = gk(raw);

        compile_once_at(&mut driver, &key, first_adds);
        let first_opref = driver.attempt().meta.next_global_opref();

        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .invalidate_all();

        compile_once_at(&mut driver, &key, second_adds);
        assert_eq!(
            driver.get_stats().loops_compiled,
            2,
            "the second compile did not happen"
        );
        (first_opref, driver.attempt().meta.next_global_opref())
    }

    /// A replacing compile must raise the MetaInterp high-water, never lower
    /// it, so OpRefs minted for a later bridge stay disjoint from those
    /// earlier traces already hold.
    #[test]
    fn a_replacing_compile_does_not_lower_the_opref_high_water() {
        let _test_gil = crate::test_gil();
        // The `max` is only observable when the replacement's own trace ends
        // lower than the first compile's. Measure the short trace's
        // standalone high-water on this tree rather than pinning a constant.
        let mut probe = JitDriver::<TypedRestoreState>::new(2);
        probe.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let probe_key = gk(91);
        compile_once_at(&mut probe, &probe_key, 1);
        let short_alone = probe.attempt().meta.next_global_opref();

        let (first, replacement) = compile_twice_at_one_green_key(77, 8, 1);
        assert!(
            short_alone < first,
            "fixture is not discriminating: a short trace alone reaches \
             {short_alone}, the long first compile reaches {first} — a drop \
             on replace would be indistinguishable from a fresh computation"
        );
        assert!(
            replacement >= first,
            "the MetaInterp OpRef high-water must not decrease across a \
             replacing compile (first={first}, replacement={replacement})"
        );
    }

    /// A bridge's `bridge_inputarg_base` is the MetaInterp high-water (max'd
    /// with the bridge's inputarg count). After compiling traces at different
    /// green keys that base sits at or above every previously recorded
    /// high-water — the analogue of `opencoder.py TraceIterator` minting
    /// fresh `InputArg` objects per trace.
    #[test]
    fn a_bridge_inputarg_base_is_at_least_every_prior_trace_high_water() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let key_a = gk(80);
        compile_once_at(&mut driver, &key_a, 8);
        let high_a = driver.attempt().meta.next_global_opref();
        assert!(high_a > 0, "a compiled trace raises the high-water");

        let key_b = gk(81);
        compile_once_at(&mut driver, &key_b, 1);
        let high_b = driver.attempt().meta.next_global_opref();
        assert!(
            high_b >= high_a,
            "compiling a second loop must not lower the process-wide high-water"
        );

        let fail_index = 0u32;
        let descr_arc = compiled_guard_descr(&driver.attempt().meta, key_b.get_uhash(), fail_index);
        assert!(
            driver
                .attempt()
                .meta
                .start_retrace(descr_arc, key_b.get_uhash(), &[0])
        );
        {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("should be tracing bridge");
            let i0 = OpRef::input_arg_int(0);
            let c2 = ctx.const_int(2);
            ctx.record_op(OpCode::IntAdd, &[i0, c2]);
        }
        let n_bridge_inputs = 1u32;
        let bridge_inputarg_base = driver
            .attempt()
            .meta
            .next_global_opref()
            .max(n_bridge_inputs);
        assert!(
            bridge_inputarg_base >= high_a && bridge_inputarg_base >= high_b,
            "bridge inputarg base {bridge_inputarg_base} must be >= every \
             previously compiled trace's high-water (a={high_a}, b={high_b})"
        );

        let finish_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        assert_eq!(
            driver
                .attempt()
                .meta
                .close_bridge(key_b.get_uhash(), &finish_boxes),
            crate::pyjitpl::BridgeCompileResult::Compiled,
        );
        assert!(
            driver.attempt().meta.next_global_opref() >= bridge_inputarg_base,
            "compiling the bridge must not lower the high-water"
        );
    }

    #[test]
    fn test_hook_get_stats_matches_real_compile_count() {
        let _test_gil = crate::test_gil();
        let driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        // Initially zero.
        let stats = driver.get_stats();
        assert_eq!(stats.loops_compiled, 0);
        assert_eq!(stats.bridges_compiled, 0);

        // Compile two distinct loops.
        for raw in [100i64, 200i64] {
            let key = gk(raw);
            start_hash_trace(&mut driver.attempt().meta, &key, &[0]);
            {
                let ctx = driver
                    .attempt()
                    .meta
                    .trace_ctx()
                    .expect("should be tracing");
                let i0 = OpRef::input_arg_int(0);
                let c1 = ctx.const_int(1);
                let sum = ctx.record_op(OpCode::IntAdd, &[i0, c1]);
                let g = ctx.record_guard(OpCode::GuardTrue, &[i0]);
                ctx.capture_snapshot_for_last_guard(&[sum], 0, 0);
                ctx.set_fail_args(g, &[sum]);
            }
            let jump_boxes =
                jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
            driver.attempt().meta.compile_loop(&jump_boxes);
            assert!(driver.has_compiled_loop(key.get_uhash()));
        }

        let stats = driver.get_stats();
        assert_eq!(stats.loops_compiled, 2);
        assert_eq!(stats.loops_aborted, 0);
    }

    #[test]
    fn test_hook_on_compile_bridge_fires_through_real_pipeline() {
        let _test_gil = crate::test_gil();
        use parking_lot::Mutex;
        use std::sync::Arc;

        let driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let bridge_events: Arc<Mutex<Vec<(u64, usize, usize)>>> = Arc::new(Mutex::new(Vec::new()));
        let ev = bridge_events.clone();
        driver
            .attempt()
            .meta
            .set_on_compile_bridge(move |gk, descr_id, nops| {
                ev.lock().push((gk, descr_id, nops));
            });

        let key = gk(50);

        // Step 1: Compile a loop with a guard on a non-constant condition.
        // The guard must survive optimization, so use an input arg as condition.
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key, &[1]),
            BackEdgeAction::Interpret
        ));
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key, &[1]),
            BackEdgeAction::StartedTracing
        ));
        let sum = {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("should be tracing");
            let i0 = OpRef::input_arg_int(0); // input arg (non-constant = won't be folded)
            let c1 = ctx.const_int(1);
            let sum = ctx.record_op(OpCode::IntAdd, &[i0, c1]);
            let g = ctx.record_guard(OpCode::GuardTrue, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[sum], 0, 0);
            ctx.set_fail_args(g, &[sum]);
            sum
        };
        let jump_boxes = jump_boxes_from_recorder(&mut driver.attempt().meta, &[sum]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        assert!(driver.has_compiled_loop(key.get_uhash()));

        // First guard on the compiled token (`compiled_token_guard_descr`
        // walks `asmmemmgr_gcreftracers` in emission order).
        let fail_index = 0u32;
        let descr_arc = compiled_guard_descr(&driver.attempt().meta, key.get_uhash(), fail_index);

        // Step 2: Start bridge tracing via start_retrace (simulates guard failure path).
        assert!(
            driver
                .attempt()
                .meta
                .start_retrace(descr_arc, key.get_uhash(), &[0])
        );

        // Step 3: Record a bridge trace and compile it via close_bridge.
        {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("should be tracing bridge");
            let i0 = OpRef::input_arg_int(0); // bridge input from start_retrace
            let c2 = ctx.const_int(2);
            ctx.record_op(OpCode::IntAdd, &[i0, c2]);
        }
        let finish_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        let result = driver
            .attempt()
            .meta
            .close_bridge(key.get_uhash(), &finish_boxes);
        assert_eq!(
            result,
            crate::pyjitpl::BridgeCompileResult::Compiled,
            "bridge should compile successfully"
        );

        let events = bridge_events.lock();
        assert_eq!(
            events.len(),
            1,
            "on_compile_bridge should fire exactly once"
        );
        assert_eq!(
            events[0].0,
            key.get_uhash(),
            "bridge green_key should match"
        );
        assert!(events[0].1 != 0, "bridge descr id should be non-zero");
        assert!(events[0].2 > 0, "bridge num_ops should be positive");

        // Stats should reflect 1 loop + 1 bridge.
        let stats = driver.get_stats();
        assert_eq!(stats.loops_compiled, 1);
        assert_eq!(stats.bridges_compiled, 1);
    }

    /// A [`Census`](crate::embed::Census) reading must report the bridge while
    /// the driver that compiled it is STILL ALIVE.
    ///
    /// The census counters are process-global and the bridge tally is not: it
    /// lives on the driver. Reading it only out of drivers already handed to
    /// `Census::absorb` is correct for a one-shot driver and reports zero
    /// forever for a pool, which is the shape every real embedder has — and a
    /// zero there is indistinguishable from "no bridge was compiled". So this
    /// asserts the count with the driver held, and never absorbs it.
    ///
    /// It repeats the pipeline of the test above rather than sharing it,
    /// because what is under test is the OTHER half: that `Census::install`
    /// wires `set_on_compile_bridge` at all. A driver built by that test would
    /// pass this one with the hook missing.
    #[test]
    fn test_census_counts_a_bridge_from_a_live_driver() {
        let _test_gil = crate::test_gil();
        use crate::embed::Census;

        let mut driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        Census::install(&mut driver);

        let census = Census::begin();
        assert_eq!(
            census.counts().bridges_compiled,
            0,
            "the window opens before anything has compiled"
        );

        let key = gk(51);
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key, &[1]),
            BackEdgeAction::Interpret
        ));
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key, &[1]),
            BackEdgeAction::StartedTracing
        ));
        let sum = {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("should be tracing");
            let i0 = OpRef::input_arg_int(0);
            let c1 = ctx.const_int(1);
            let sum = ctx.record_op(OpCode::IntAdd, &[i0, c1]);
            let g = ctx.record_guard(OpCode::GuardTrue, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[sum], 0, 0);
            ctx.set_fail_args(g, &[sum]);
            sum
        };
        let jump_boxes = jump_boxes_from_recorder(&mut driver.attempt().meta, &[sum]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        assert!(driver.has_compiled_loop(key.get_uhash()));

        let fail_index = 0u32;
        let descr_arc = compiled_guard_descr(&driver.attempt().meta, key.get_uhash(), fail_index);
        assert!(
            driver
                .attempt()
                .meta
                .start_retrace(descr_arc, key.get_uhash(), &[0])
        );
        {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("should be tracing bridge");
            let i0 = OpRef::input_arg_int(0);
            let c2 = ctx.const_int(2);
            ctx.record_op(OpCode::IntAdd, &[i0, c2]);
        }
        let finish_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        assert_eq!(
            driver
                .attempt()
                .meta
                .close_bridge(key.get_uhash(), &finish_boxes),
            crate::pyjitpl::BridgeCompileResult::Compiled,
        );

        let counts = census.counts();
        assert_eq!(
            counts.bridges_compiled, 1,
            "the driver is still alive and holds the only bridge tally: {counts}"
        );
        assert_eq!(
            counts.bridges_compiled,
            driver.get_stats().bridges_compiled,
            "the callback count and the driver's own tally are the same number"
        );
    }

    #[test]
    fn test_start_bridge_tracing_skips_non_traceable_state() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<NonTraceableState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let green_key = gk(404);
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&green_key, &[0]),
            BackEdgeAction::Interpret
        ));
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&green_key, &[0]),
            BackEdgeAction::StartedTracing
        ));
        {
            // Use input arg so optimizer cannot fold. Input is 0 (falsy)
            // at runtime → GuardTrue fails.
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("should be tracing");
            let i0 = OpRef::input_arg_int(0);
            let g = ctx.record_guard(OpCode::GuardTrue, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[], 0, 0);
            ctx.set_fail_args(g, &[]);
        }
        let jump_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        assert!(driver.has_compiled_loop(green_key.get_uhash()));
        let failure = driver
            .attempt()
            .meta
            .run_compiled_detailed(green_key.get_uhash(), &[0])
            .expect("guard should fail");
        let fail_values = crate::compile::raw_exit_values(&failure.typed_values);
        let descr_arc = failure
            .descr_arc
            .clone()
            .expect("a guard exit carries its descr");
        drop(failure);

        let started = driver.start_bridge_tracing(
            &descr_arc,
            &mut NonTraceableState,
            &(),
            &fail_values,
            0,
            false,
            &[],
        );
        assert!(!started);
        assert!(!driver.attempt().meta.is_tracing());
    }

    #[test]
    fn bridge_entry_preserves_the_source_driver_through_symbolic_setup() {
        let _test_gil = crate::test_gil();
        struct BridgeState;
        impl JitState for BridgeState {
            type Meta = ();
            type Sym = ();
            type Env = ();
            fn build_meta(&self, _: usize, _: &()) {}
            fn extract_live(&mut self, _: &()) -> Vec<i64> {
                vec![0]
            }
            fn create_sym(_: &(), _: usize) {}
            fn is_compatible(&self, _: &()) -> bool {
                true
            }
            fn restore(&mut self, _: &(), _: &[i64]) {}
            fn collect_jump_args(_: &()) -> Vec<OpRef> {
                vec![]
            }
            fn validate_close(_: &(), _: &()) -> bool {
                true
            }
            fn rebuild_from_resumedata(
                _: &mut (),
                fail_arg_types: &[Type],
                storage: Option<&Arc<crate::resume::ResumeStorage>>,
            ) -> Option<crate::ResumeDataResult> {
                // This guard has no live state to reload. Unlike the default
                // trait stub, the fixture admits the symbolic setup path.
                assert!(fail_arg_types.is_empty());
                Some(crate::ResumeDataResult {
                    frames: vec![].into(),
                    virtualizable_boxes: vec![].into(),
                    virtualref_values: vec![].into(),
                    storage: storage.cloned(),
                    num_failargs: 0,
                    fail_arg_types: vec![].into(),
                })
            }
        }
        let mut driver = JitDriver::<BridgeState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let host_driver = driver
            .register_descriptor(JitDriverStaticData::new(vec![], vec![("value", Type::Int)]));
        let source_driver = driver
            .attempt()
            .meta
            .register_jitdriver_sd(JitDriverStaticData::new(vec![], vec![("value", Type::Int)]));
        assert_ne!(host_driver, source_driver);
        let descriptor = driver
            .attempt()
            .meta
            .staticdata
            .jitdriver_sd(source_driver)
            .expect("source driver");
        let green_key = gk(406);
        let key = green_key.clone();
        assert!(matches!(
            {
                let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
                driver.attempt().meta.force_start_tracing(
                    green_key.get_uhash(),
                    _zbh_pin.save(),
                    0,
                    Some((&key.values, &key.types)),
                    Some(Arc::new(descriptor)),
                    &[Value::Int(0)],
                )
            },
            BackEdgeAction::StartedTracing
        ));
        {
            let ctx = driver.attempt().meta.trace_ctx().unwrap();
            let guard = ctx.record_guard(OpCode::GuardTrue, &[OpRef::input_arg_int(0)]);
            ctx.capture_snapshot_for_last_guard(&[], 0, 0);
            ctx.set_fail_args(guard, &[]);
        }
        let jump_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        // warmstate.py maybe_compile_and_run reads the compiling
        // jitdriver_sd.warmstate cell, not leftover portal 0.
        let failure = driver
            .attempt()
            .meta
            .run_compiled_detailed_with_values_on_driver(
                source_driver,
                green_key.get_uhash(),
                &[Value::Int(0)],
                0,
            )
            .unwrap();
        let fail_values = crate::compile::raw_exit_values(&failure.typed_values);
        let descr = failure.descr_arc.clone().unwrap();
        let mut state = BridgeState;
        assert!(driver.start_bridge_tracing(&descr, &mut state, &(), &fail_values, 0, false, &[]));
        assert_eq!(
            driver.attempt().meta.active_jitdriver_sd,
            Some(source_driver)
        );
        assert_eq!(
            driver
                .attempt()
                .meta
                .trace_ctx()
                .and_then(|ctx| ctx.driver_descriptor())
                .and_then(|descriptor| descriptor.index),
            Some(source_driver),
        );
    }

    #[test]
    fn declined_jump_reads_installed_greenkey_on_active_source_driver() {
        let _test_gil = crate::test_gil();
        struct BridgeState;
        impl JitState for BridgeState {
            type Meta = ();
            type Sym = ();
            type Env = ();
            fn build_meta(&self, _: usize, _: &()) {}
            fn extract_live(&mut self, _: &()) -> Vec<i64> {
                vec![0]
            }
            fn create_sym(_: &(), _: usize) {}
            fn is_compatible(&self, _: &()) -> bool {
                true
            }
            fn restore(&mut self, _: &(), _: &[i64]) {}
            fn collect_jump_args(_: &()) -> Vec<OpRef> {
                vec![]
            }
            fn validate_close(_: &(), _: &()) -> bool {
                true
            }
            fn rebuild_from_resumedata(
                _: &mut (),
                fail_arg_types: &[Type],
                storage: Option<&Arc<crate::resume::ResumeStorage>>,
            ) -> Option<crate::ResumeDataResult> {
                assert!(fail_arg_types.is_empty());
                Some(crate::ResumeDataResult {
                    frames: vec![].into(),
                    virtualizable_boxes: vec![].into(),
                    virtualref_values: vec![].into(),
                    storage: storage.cloned(),
                    num_failargs: 0,
                    fail_arg_types: vec![].into(),
                })
            }
        }
        let mut driver = JitDriver::<BridgeState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let greens = vec![("g0", Type::Int), ("g1", Type::Int)];
        let reds = vec![("value", Type::Int)];
        let host_driver =
            driver.register_descriptor(JitDriverStaticData::new(greens.clone(), reds.clone()));
        let source_driver = driver
            .attempt()
            .meta
            .register_jitdriver_sd(JitDriverStaticData::new(greens, reds));
        assert_ne!(host_driver, source_driver);

        let parked = GreenKey::new(vec![7100, 7200]);
        let parked_bucket = parked.get_uhash();
        let squatter = gk_with_uhash(parked_bucket, 7300);
        assert_ne!(squatter, parked);
        crate::warmstate::GreenRefPin::with(&squatter, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(source_driver)
                .ensure_cell_for_key(__p, __l)
        });
        crate::warmstate::GreenRefPin::with(&parked, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(source_driver)
                .ensure_cell_for_key(__p, __l)
        });
        let minted = crate::warmstate::GreenRefPin::with(&parked, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(source_driver)
                .cell_key_for(__p, __l)
        })
        .expect("colliding squatter forces a minted key");
        assert_ne!(minted, parked_bucket);
        let start_a = gk_with_uhash(minted, 8100);
        assert_eq!(start_a.get_uhash(), minted);
        assert_ne!(start_a, parked);

        let descriptor = driver
            .attempt()
            .meta
            .staticdata
            .jitdriver_sd(source_driver)
            .expect("source driver");
        let green_key = GreenKey::new(vec![406, 0]);
        let key = green_key.clone();
        assert!(matches!(
            {
                let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
                driver.attempt().meta.force_start_tracing(
                    green_key.get_uhash(),
                    _zbh_pin.save(),
                    0,
                    Some((&key.values, &key.types)),
                    Some(Arc::new(descriptor)),
                    &[Value::Int(0)],
                )
            },
            BackEdgeAction::StartedTracing
        ));
        {
            let ctx = driver.attempt().meta.trace_ctx().unwrap();
            let guard = ctx.record_guard(OpCode::GuardTrue, &[OpRef::input_arg_int(0)]);
            ctx.capture_snapshot_for_last_guard(&[], 0, 0);
            ctx.set_fail_args(guard, &[]);
        }
        let jump_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        let failure = driver
            .attempt()
            .meta
            .run_compiled_detailed_with_values_on_driver(
                source_driver,
                green_key.get_uhash(),
                &[Value::Int(0)],
                0,
            )
            .unwrap();
        let fail_values = crate::compile::raw_exit_values(&failure.typed_values);
        let descr = failure.descr_arc.clone().unwrap();
        let mut state = BridgeState;
        assert!(driver.start_bridge_tracing(&descr, &mut state, &(), &fail_values, 0, false, &[]));
        assert_eq!(
            driver.attempt().meta.active_jitdriver_sd,
            Some(source_driver)
        );
        {
            let ctx = driver.attempt().meta.trace_ctx().expect("bridge tracing");
            ctx.set_green_key_values(start_a);
        }
        assert!(
            driver.keep_tracing_after_declined_jump(minted, &[OpRef::input_arg_int(0)]),
            "first visit of the target appends and keeps tracing"
        );
        let mp = driver
            .attempt()
            .meta
            .trace_ctx()
            .expect("tracing")
            .current_merge_points
            .last()
            .expect("declined jump registered a merge point");
        assert!(
            mp.green_key_typed.same_constant(&parked),
            "keep_tracing_after_declined_jump reads the source driver's installed cell"
        );
    }

    #[test]
    fn start_bridge_tracing_starts_when_compiled_loops_misses() {
        let _test_gil = crate::test_gil();
        // compile.py `_trace_and_compile_from_bridge` gates on
        // `rd_loop_token.loop_token_wref()`.
        struct BridgeState;
        impl JitState for BridgeState {
            type Meta = ();
            type Sym = ();
            type Env = ();
            fn build_meta(&self, _: usize, _: &()) {}
            fn extract_live(&mut self, _: &()) -> Vec<i64> {
                vec![0]
            }
            fn create_sym(_: &(), _: usize) {}
            fn is_compatible(&self, _: &()) -> bool {
                true
            }
            fn restore(&mut self, _: &(), _: &[i64]) {}
            fn collect_jump_args(_: &()) -> Vec<OpRef> {
                vec![]
            }
            fn validate_close(_: &(), _: &()) -> bool {
                true
            }
            fn rebuild_from_resumedata(
                _: &mut (),
                fail_arg_types: &[Type],
                storage: Option<&Arc<crate::resume::ResumeStorage>>,
            ) -> Option<crate::ResumeDataResult> {
                assert!(fail_arg_types.is_empty());
                Some(crate::ResumeDataResult {
                    frames: vec![].into(),
                    virtualizable_boxes: vec![].into(),
                    virtualref_values: vec![].into(),
                    storage: storage.cloned(),
                    num_failargs: 0,
                    fail_arg_types: vec![].into(),
                })
            }
        }
        let mut driver = JitDriver::<BridgeState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let source_driver = driver
            .register_descriptor(JitDriverStaticData::new(vec![], vec![("value", Type::Int)]));
        let descriptor = driver
            .attempt()
            .meta
            .staticdata
            .jitdriver_sd(source_driver)
            .expect("source driver");
        let green_key = gk(407);
        let key = green_key.clone();
        assert!(matches!(
            {
                let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
                driver.attempt().meta.force_start_tracing(
                    green_key.get_uhash(),
                    _zbh_pin.save(),
                    0,
                    Some((&key.values, &key.types)),
                    Some(Arc::new(descriptor)),
                    &[Value::Int(0)],
                )
            },
            BackEdgeAction::StartedTracing
        ));
        {
            let ctx = driver.attempt().meta.trace_ctx().unwrap();
            let guard = ctx.record_guard(OpCode::GuardTrue, &[OpRef::input_arg_int(0)]);
            ctx.capture_snapshot_for_last_guard(&[], 0, 0);
            ctx.set_fail_args(guard, &[]);
        }
        let jump_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        let failure = driver
            .attempt()
            .meta
            .run_compiled_detailed_with_values_on_driver(
                source_driver,
                green_key.get_uhash(),
                &[Value::Int(0)],
                0,
            )
            .unwrap();
        let fail_values = crate::compile::raw_exit_values(&failure.typed_values);
        let descr = failure.descr_arc.clone().unwrap();
        let mut state = BridgeState;
        assert!(
            driver.start_bridge_tracing(&descr, &mut state, &(), &fail_values, 0, false, &[]),
            "live loop_token_wref starts a bridge without compiled_loops"
        );
        assert!(driver.attempt().meta.is_tracing());
    }

    #[test]
    fn a_bridge_target_header_pc_is_the_owning_cells_merge_point_pc() {
        let _test_gil = crate::test_gil();
        // The parent loop's merge-point pc is the first Int green on that
        // cell (`warmstate.py` `JitCell`, `mp_green_pc` / `green_int[0]`),
        // read from the guard's owning JCT driver — not declaration-order
        // slot 0, not leftover `active_jitdriver_sd`.
        struct BridgeState;
        impl JitState for BridgeState {
            type Meta = ();
            type Sym = ();
            type Env = ();
            fn build_meta(&self, _: usize, _: &()) {}
            fn extract_live(&mut self, _: &()) -> Vec<i64> {
                vec![0]
            }
            fn create_sym(_: &(), _: usize) {}
            fn is_compatible(&self, _: &()) -> bool {
                true
            }
            fn restore(&mut self, _: &(), _: &[i64]) {}
            fn collect_jump_args(_: &()) -> Vec<OpRef> {
                vec![]
            }
            fn validate_close(_: &(), _: &()) -> bool {
                true
            }
            fn rebuild_from_resumedata(
                _: &mut (),
                fail_arg_types: &[Type],
                storage: Option<&Arc<crate::resume::ResumeStorage>>,
            ) -> Option<crate::ResumeDataResult> {
                assert!(fail_arg_types.is_empty());
                Some(crate::ResumeDataResult {
                    frames: vec![].into(),
                    virtualizable_boxes: vec![].into(),
                    virtualref_values: vec![].into(),
                    storage: storage.cloned(),
                    num_failargs: 0,
                    fail_arg_types: vec![].into(),
                })
            }
        }
        let mut driver = JitDriver::<BridgeState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let schema = || {
            JitDriverStaticData::new(
                vec![("code", Type::Ref), ("pc", Type::Int)],
                vec![("value", Type::Int)],
            )
        };
        let leftover_driver = driver.register_descriptor(schema());
        let source_driver = driver.register_descriptor(schema());
        let descriptor = driver
            .attempt()
            .meta
            .staticdata
            .jitdriver_sd(source_driver)
            .expect("source driver");
        let merge_pc = 4242usize;
        let key = majit_ir::GreenKey::with_types(
            vec![0x1111, merge_pc as i64],
            vec![GreenType::Ref, GreenType::Int],
        );
        assert!(matches!(
            {
                let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
                driver.attempt().meta.force_start_tracing(
                    key.get_uhash(),
                    _zbh_pin.save(),
                    0,
                    Some((&key.values, &key.types)),
                    Some(Arc::new(descriptor)),
                    &[Value::Int(0)],
                )
            },
            BackEdgeAction::StartedTracing
        ));
        {
            let ctx = driver.attempt().meta.trace_ctx().unwrap();
            let guard = ctx.record_guard(OpCode::GuardTrue, &[OpRef::input_arg_int(0)]);
            ctx.capture_snapshot_for_last_guard(&[], 0, 0);
            ctx.set_fail_args(guard, &[]);
        }
        let jump_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        let cell_key = crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(source_driver)
                .cell_key_for(__p, __l)
        })
        .expect("force_start_tracing installed the source cell");
        let failure = driver
            .attempt()
            .meta
            .run_compiled_detailed_with_values_on_driver(
                source_driver,
                cell_key,
                &[Value::Int(0)],
                0,
            )
            .unwrap();
        let fail_values = crate::compile::raw_exit_values(&failure.typed_values);
        let descr = failure.descr_arc.clone().unwrap();
        driver.attempt().meta.active_jitdriver_sd = Some(leftover_driver);
        let mut state = BridgeState;
        assert!(
            driver.start_bridge_tracing(&descr, &mut state, &(), &fail_values, 0, false, &[]),
            "live loop_token_wref starts a bridge"
        );
        let parent_pc = driver
            .attempt()
            .meta
            .trace_ctx()
            .expect("bridge tracing")
            .bridge_target_header_pc;
        assert_eq!(
            parent_pc,
            Some(merge_pc),
            "bridge_target_header_pc is the owning cell's first Int green, \
             not declaration-order slot 0 ({}) and not leftover driver {}",
            key.values[0],
            leftover_driver
        );
    }

    #[test]
    fn setup_bridge_sym_runs_after_rebuild_seats_frames() {
        let _test_gil = crate::test_gil();
        // `rebuild_state_after_failure` runs `newframe` / `consume_boxes`
        // then `synchronize_virtualizable`. `setup_bridge_sym` fills the
        // frontend after those frames exist.
        use std::cell::Cell;

        use majit_ir::resumedata::RebuiltFrame;
        use majit_jitcode::insns::BC_LIVE;
        use majit_jitcode::jitcode::JitCodeBody;

        thread_local! {
            static FRAMESTACK_LEN_AT_PREPARE: Cell<Option<usize>> = const { Cell::new(None) };
            static FRAMESTACK_LEN_AT_SETUP: Cell<Option<usize>> = const { Cell::new(None) };
            static META_PTR: Cell<*const crate::pyjitpl::MetaInterp<()>> =
                const { Cell::new(std::ptr::null()) };
        }

        struct MetaPtrReset;
        impl Drop for MetaPtrReset {
            fn drop(&mut self) {
                META_PTR.with(|p| p.set(std::ptr::null()));
            }
        }

        struct BridgePendingOrderState;
        impl JitState for BridgePendingOrderState {
            type Meta = ();
            type Sym = ();
            type Env = ();
            fn build_meta(&self, _: usize, _: &()) {}
            fn extract_live(&mut self, _: &()) -> Vec<i64> {
                vec![0]
            }
            fn create_sym(_: &(), _: usize) {}
            fn is_compatible(&self, _: &()) -> bool {
                true
            }
            fn restore(&mut self, _: &(), _: &[i64]) {}
            fn collect_jump_args(_: &()) -> Vec<OpRef> {
                vec![]
            }
            fn validate_close(_: &(), _: &()) -> bool {
                true
            }
            fn rebuild_from_resumedata(
                _: &mut (),
                fail_arg_types: &[Type],
                storage: Option<&Arc<crate::resume::ResumeStorage>>,
            ) -> Option<crate::ResumeDataResult> {
                assert!(fail_arg_types.is_empty());
                Some(crate::ResumeDataResult {
                    frames: vec![RebuiltFrame {
                        jitcode_index: 0,
                        pc: 0,
                        values: vec![],
                    }]
                    .into(),
                    virtualizable_boxes: vec![].into(),
                    virtualref_values: vec![].into(),
                    storage: storage.cloned(),
                    num_failargs: 0,
                    fail_arg_types: vec![].into(),
                })
            }
            fn prepare_bridge_resume(
                _: &mut (),
                _: &mut crate::TraceCtx,
                _: &crate::ResumeDataResult,
                _: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
                _: &[i64],
                _: &[Type],
                _: &mut crate::BridgeVirtualCache<'_>,
            ) {
                FRAMESTACK_LEN_AT_PREPARE.with(|c| {
                    c.set(META_PTR.with(|p| {
                        let ptr = p.get();
                        if ptr.is_null() {
                            None
                        } else {
                            Some(unsafe { &*ptr }.framestack.frames.len())
                        }
                    }))
                });
            }
            fn setup_bridge_sym(
                _: &mut (),
                _: &mut crate::TraceCtx,
                _: &crate::ResumeDataResult,
                _: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
                _: &[i64],
                _: &[Type],
                _: &mut crate::BridgeVirtualCache<'_>,
                _: &crate::VrefVableBoxes,
            ) {
                FRAMESTACK_LEN_AT_SETUP.with(|c| {
                    c.set(META_PTR.with(|p| {
                        let ptr = p.get();
                        if ptr.is_null() {
                            None
                        } else {
                            Some(unsafe { &*ptr }.framestack.frames.len())
                        }
                    }))
                });
            }
        }

        FRAMESTACK_LEN_AT_PREPARE.with(|c| c.set(None));
        FRAMESTACK_LEN_AT_SETUP.with(|c| c.set(None));
        let mut driver = JitDriver::<BridgePendingOrderState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver.register_descriptor(JitDriverStaticData::new(vec![], vec![("value", Type::Int)]));

        let jc = crate::jitcode::JitCode::new("bridge-pending-order");
        let mut startpoints = indexmap::IndexSet::new();
        startpoints.insert(0);
        jc.set_body(JitCodeBody {
            code: vec![BC_LIVE, 0, 0, 0],
            startpoints: Some(startpoints),
            ..JitCodeBody::default()
        });
        let jitcode = std::sync::Arc::new(jc);
        {
            driver
                .attempt()
                .meta
                .staticdata
                .set_op_live(i32::from(BC_LIVE));
            driver
                .attempt()
                .meta
                .staticdata
                .push_jitcode(jitcode.clone());
        }
        driver.install_extracted_portal_jitcode(jitcode);

        let green_key = gk(407);
        let key = green_key.clone();
        assert!(matches!(
            {
                let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
                driver.attempt().meta.force_start_tracing(
                    green_key.get_uhash(),
                    _zbh_pin.save(),
                    0,
                    Some((&key.values, &key.types)),
                    None,
                    &[Value::Int(0)],
                )
            },
            BackEdgeAction::StartedTracing
        ));
        {
            let ctx = driver.attempt().meta.trace_ctx().unwrap();
            let guard = ctx.record_guard(OpCode::GuardTrue, &[OpRef::input_arg_int(0)]);
            ctx.capture_snapshot_for_last_guard(&[], 0, 0);
            ctx.set_fail_args(guard, &[]);
        }
        let jump_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        let failure = driver
            .attempt()
            .meta
            .run_compiled_detailed(green_key.get_uhash(), &[0])
            .expect("guard should fail");
        let fail_values = crate::compile::raw_exit_values(&failure.typed_values);
        let descr = failure.descr_arc.clone().unwrap();
        drop(failure);

        META_PTR.with(|p| p.set(driver.attempt().meta.as_ref() as *const _));
        let _reset = MetaPtrReset;
        let mut state = BridgePendingOrderState;
        assert!(driver.start_bridge_tracing(&descr, &mut state, &(), &fail_values, 0, false, &[]));
        assert_eq!(
            FRAMESTACK_LEN_AT_PREPARE.with(|c| c.get()),
            Some(0),
            "_prepare runs while framestack is empty"
        );
        assert_eq!(
            FRAMESTACK_LEN_AT_SETUP.with(|c| c.get()),
            Some(1),
            "setup_bridge_sym runs after rebuild_from_resumedata seats frames"
        );
        assert_eq!(
            driver.attempt().meta.framestack.frames.len(),
            1,
            "rebuild_portal_framestack_from_resumedata seats frames before setup_bridge_sym"
        );
        assert_eq!(
            driver.portal_framestack_len(),
            1,
            "call_jit skips a second rebuild_from_resumedata when frames are already seated"
        );
    }

    #[test]
    fn bridge_reconnects_vrefs_and_resets_token_before_setup_bridge_sym() {
        let _test_gil = crate::test_gil();
        // `rebuild_state_after_failure` reconnects vrefs then resets the
        // vable token, then fills the virtualizable (`setup_bridge_sym`).
        // Token reset is not asserted: this scaffolding has no vable_info.
        use majit_ir::resumedata::RebuiltFrame;
        use majit_jitcode::insns::BC_LIVE;
        use majit_jitcode::jitcode::JitCodeBody;

        struct BridgeVrefOrderState;
        impl JitState for BridgeVrefOrderState {
            type Meta = ();
            type Sym = ();
            type Env = ();
            fn build_meta(&self, _: usize, _: &()) {}
            fn extract_live(&mut self, _: &()) -> Vec<i64> {
                vec![0]
            }
            fn create_sym(_: &(), _: usize) {}
            fn is_compatible(&self, _: &()) -> bool {
                true
            }
            fn restore(&mut self, _: &(), _: &[i64]) {}
            fn collect_jump_args(_: &()) -> Vec<OpRef> {
                vec![]
            }
            fn validate_close(_: &(), _: &()) -> bool {
                true
            }
            fn rebuild_from_resumedata(
                _: &mut (),
                fail_arg_types: &[Type],
                storage: Option<&Arc<crate::resume::ResumeStorage>>,
            ) -> Option<crate::ResumeDataResult> {
                assert!(fail_arg_types.is_empty());
                Some(crate::ResumeDataResult {
                    frames: vec![RebuiltFrame {
                        jitcode_index: 0,
                        pc: 0,
                        values: vec![],
                    }]
                    .into(),
                    virtualizable_boxes: vec![].into(),
                    virtualref_values: vec![].into(),
                    storage: storage.cloned(),
                    num_failargs: 0,
                    fail_arg_types: vec![].into(),
                })
            }
            fn consume_vref_and_vable_boxes(
                _: &mut (),
                _: &mut crate::TraceCtx,
                _: &crate::ResumeDataResult,
                _: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
                _: &[i64],
                _: &[Type],
                _: &mut crate::BridgeVirtualCache<'_>,
            ) -> crate::VrefVableBoxes {
                let mut boxes = crate::VrefVableBoxes::default();
                boxes.virtualref_boxes = vec![
                    (OpRef::NONE, Value::Ref(GcRef(0))),
                    (OpRef::NONE, Value::Ref(GcRef(0))),
                ];
                boxes
            }
            fn setup_bridge_sym(
                _: &mut (),
                ctx: &mut crate::TraceCtx,
                _: &crate::ResumeDataResult,
                _: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
                _: &[i64],
                _: &[Type],
                _: &mut crate::BridgeVirtualCache<'_>,
                _: &crate::VrefVableBoxes,
            ) {
                assert_eq!(
                    ctx.virtualref_boxes_len(),
                    2,
                    "reconnect_virtualrefs must run before setup_bridge_sym"
                );
            }
        }

        let mut driver = JitDriver::<BridgeVrefOrderState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver.register_descriptor(JitDriverStaticData::new(vec![], vec![("value", Type::Int)]));

        let jc = crate::jitcode::JitCode::new("bridge-vref-order");
        let mut startpoints = indexmap::IndexSet::new();
        startpoints.insert(0);
        jc.set_body(JitCodeBody {
            code: vec![BC_LIVE, 0, 0, 0],
            startpoints: Some(startpoints),
            ..JitCodeBody::default()
        });
        let jitcode = std::sync::Arc::new(jc);
        {
            driver
                .attempt()
                .meta
                .staticdata
                .set_op_live(i32::from(BC_LIVE));
            driver
                .attempt()
                .meta
                .staticdata
                .push_jitcode(jitcode.clone());
        }
        driver.install_extracted_portal_jitcode(jitcode);

        let green_key = gk(407);
        let key = green_key.clone();
        assert!(matches!(
            {
                let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
                driver.attempt().meta.force_start_tracing(
                    green_key.get_uhash(),
                    _zbh_pin.save(),
                    0,
                    Some((&key.values, &key.types)),
                    None,
                    &[Value::Int(0)],
                )
            },
            BackEdgeAction::StartedTracing
        ));
        {
            let ctx = driver.attempt().meta.trace_ctx().unwrap();
            let guard = ctx.record_guard(OpCode::GuardTrue, &[OpRef::input_arg_int(0)]);
            ctx.capture_snapshot_for_last_guard(&[], 0, 0);
            ctx.set_fail_args(guard, &[]);
        }
        let jump_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        let failure = driver
            .attempt()
            .meta
            .run_compiled_detailed(green_key.get_uhash(), &[0])
            .expect("guard should fail");
        let fail_values = crate::compile::raw_exit_values(&failure.typed_values);
        let descr = failure.descr_arc.clone().unwrap();
        drop(failure);

        let mut state = BridgeVrefOrderState;
        assert!(driver.start_bridge_tracing(&descr, &mut state, &(), &fail_values, 0, false, &[]));
    }

    // ── Multi-entry point lifecycle tests ──
    // Parity with warmspot.py multi-driver entry semantics: multiple functions
    // can share the same JitDriver and compiled loops via register_entry_point.

    #[test]
    fn test_multi_entry_point_registration() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<TypedRestoreState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        // Initially no entry points.
        assert!(driver.entry_points().is_empty());

        // Register two entry points with different green key schemas.
        driver.register_entry_point("loop_main", &[Type::Int]);
        driver.register_entry_point("loop_helper", &[Type::Int, Type::Ref]);

        assert_eq!(driver.entry_points().len(), 2);

        // Verify first entry point.
        let ep0 = driver
            .find_entry_point("loop_main")
            .expect("should find loop_main");
        assert_eq!(ep0.name, "loop_main");
        assert_eq!(ep0.schema, vec![GreenType::Int]);

        // Verify second entry point.
        let ep1 = driver
            .find_entry_point("loop_helper")
            .expect("should find loop_helper");
        assert_eq!(ep1.name, "loop_helper");
        assert_eq!(ep1.schema, vec![GreenType::Int, GreenType::Ref]);

        // Non-existent entry point returns None.
        assert!(driver.find_entry_point("nonexistent").is_none());
    }

    #[test]
    fn test_multi_entry_points_share_compiled_loops() {
        let _test_gil = crate::test_gil();
        // Two entry points register different functions on the same driver.
        // A loop compiled from one entry point is visible to back_edge calls
        // from any entry point: they share the same MetaInterp and the
        // cell's procedure token (`warmstate.py` `JitCell.get_procedure_token`),
        // keyed by green_key, not by entry point name.
        let mut driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver.register_entry_point("func_a", &[Type::Int]);
        driver.register_entry_point("func_b", &[Type::Int]);

        // Both entry points are registered.
        assert_eq!(driver.entry_points().len(), 2);

        // Compile a loop from "func_a"'s perspective using green_key=10.
        let key = gk(10);
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key, &[0]),
            BackEdgeAction::Interpret
        ));
        assert!(matches!(
            driver.attempt().meta.on_back_edge(&key, &[0]),
            BackEdgeAction::StartedTracing
        ));

        let sum = {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("should be tracing");
            let i0 = OpRef::input_arg_int(0);
            let c1 = ctx.const_int(1);
            let sum = ctx.record_op(OpCode::IntAdd, &[i0, c1]);
            let g = ctx.record_guard(OpCode::GuardTrue, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[sum], 0, 0);
            ctx.set_fail_args(g, &[sum]);
            sum
        };
        let jump_boxes = jump_boxes_from_recorder(&mut driver.attempt().meta, &[sum]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        assert!(driver.has_compiled_loop(key.get_uhash()));

        // "func_b" can see the compiled loop via the same green_key.
        // The compiled loop is shared — it doesn't matter which entry point
        // triggered the compilation.
        assert!(
            driver.has_compiled_loop(key.get_uhash()),
            "compiled loop should be visible from any entry point"
        );

        // A different green key from "func_b" does not see the loop.
        let other_key = gk(20);
        assert!(
            !driver.has_compiled_loop(other_key.get_uhash()),
            "different green_key should not match"
        );

        // The driver stats reflect exactly one compiled loop.
        let stats = driver.get_stats();
        assert_eq!(stats.loops_compiled, 1);
    }

    #[test]
    fn jitdriver_install_canonical_liveness_publishes_macro_emit_composition() {
        let _test_gil = crate::test_gil();
        // Mirrors the body of the macro-emitted
        // `__JitMeta::install_canonical_liveness`
        // (`majit-macros/src/jit_interp/codegen_state.rs`):
        //   1. Build a fresh `Assembler`.
        //   2. Encode the canonical
        //      `live_slots_for_state_field_jit(num_scalars, &lens, num_virt)`
        //      triple via `_encode_liveness`.
        //   3. Forward to `JitDriver::install_canonical_liveness`.
        //
        // RPython parity: `warmspot.py:281-289` →
        // `pyjitpl.py MetaInterpStaticData.finish_setup self.liveness_info = "".join(asm.all_liveness)`
        // — the metainterp-side test
        // (`pyjitpl.rs::metainterp_install_canonical_liveness_publishes_asm_bytes`)
        // exercises the inner layer; this driver-level test guards the
        // pass-through wrapper the macro actually targets.
        use majit_jitcode::codewriter::assembler::Assembler;

        // Build the canonical liveness exactly the way the macro expansion
        // does (orth-6 helper + orth-2 _encode_liveness + insns
        // registration mirroring `assembler.py:222 self.insns[key] = opnum`).
        let (live_i, live_r, live_f) =
            crate::live_slots_for_state_field_jit(2, &[1], 0, 0, 0, 0, 0, 0);
        let mut asm = Assembler::new();
        let mut scratch = Vec::<u8>::new();
        asm._encode_liveness(&live_i, &live_r, &live_f, &mut scratch);
        asm.register_insn("live/", crate::jitcode::insns::BC_LIVE);
        asm.register_insn(
            "catch_exception/L",
            crate::jitcode::insns::BC_CATCH_EXCEPTION,
        );
        asm.register_insn("rvmprof_code/ii", crate::jitcode::insns::BC_RVMPROF_CODE);
        asm.register_insn("int_return/i", crate::jitcode::insns::BC_INT_RETURN);
        asm.register_insn("ref_return/r", crate::jitcode::insns::BC_REF_RETURN);
        asm.register_insn("float_return/f", crate::jitcode::insns::BC_FLOAT_RETURN);
        asm.register_insn("void_return/", crate::jitcode::insns::BC_VOID_RETURN);
        let expected = asm.all_liveness().to_vec();

        let mut driver = JitDriver::<TypedRestoreState>::new(0);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver.install_canonical_liveness(&asm);

        assert_eq!(driver.attempt().meta.staticdata.liveness_info(), expected);
        // `setup_insns(asm.insns())` (`pyjitpl.py`) resolves
        // `op_live` from the `live/` entry the macro registers above
        // — same data flow as RPython where `make_jitcodes()`
        // populates `asm.insns` before `finish_setup(codewriter)`.
        assert_eq!(
            driver.attempt().meta.staticdata.op_live(),
            crate::jitcode::insns::BC_LIVE as i32,
        );
    }

    /// `warmspot.py:663-665` `jd._green_args_spec = [...]` /
    /// `jd.num_green_args = len(jd._green_args_spec)` — spec length
    /// must match the number of green vars on the jd.
    #[test]
    fn green_args_spec_length_matches_num_green_args() {
        let _test_gil = crate::test_gil();
        let sd = JitDriverStaticData::new(
            vec![("g0", Type::Int), ("g1", Type::Ref)],
            vec![("r0", Type::Int)],
        );
        let spec = sd.green_args_spec();
        assert_eq!(spec.len(), sd.num_green_args());
        assert_eq!(spec, vec![GreenType::Int, GreenType::Ref]);
    }

    /// 1 — per-kind partition of greens/reds aligning with
    /// `bhimpl_jit_merge_point`'s `[I, R, F, I, R, F]` payload shape.
    #[test]
    fn green_red_kind_counts_partition_vars_by_ir_type() {
        let _test_gil = crate::test_gil();
        let sd = JitDriverStaticData::new(
            vec![
                ("g_int_a", Type::Int),
                ("g_ref_a", Type::Ref),
                ("g_int_b", Type::Int),
            ],
            vec![
                ("r_float_a", Type::Float),
                ("r_int_a", Type::Int),
                ("r_float_b", Type::Float),
                ("r_ref_a", Type::Ref),
            ],
        );
        assert_eq!(sd.green_kind_counts(), (2, 1, 0));
        assert_eq!(sd.red_kind_counts(), (1, 1, 2));
    }

    #[test]
    fn green_red_kind_counts_skip_void_slots() {
        let _test_gil = crate::test_gil();
        let sd = JitDriverStaticData::new(
            vec![("g_void", Type::Void), ("g_int", Type::Int)],
            vec![("r_void", Type::Void), ("r_ref", Type::Ref)],
        );
        assert_eq!(sd.green_kind_counts(), (1, 0, 0));
        assert_eq!(sd.red_kind_counts(), (0, 1, 0));
    }

    /// `warmstate.py` `make_unwrap_greenkey().unwrap_greenkey(greenkey)`
    /// — the resulting `GreenKey` carries values + types in declaration
    /// order so `comparekey` / `get_uhash` dispatch is type-correct.
    #[test]
    fn unwrap_greenkey_uses_green_args_spec_in_declaration_order() {
        let _test_gil = crate::test_gil();
        let sd = JitDriverStaticData::new(
            vec![("g_int", Type::Int), ("g_ref", Type::Ref)],
            vec![("r_int", Type::Int)],
        );
        let key = sd.unwrap_greenkey(&[42, 0xdeadbeef]);
        assert_eq!(&key.values[..], &[42, 0xdeadbeef]);
        assert_eq!(&key.types[..], &[GreenType::Int, GreenType::Ref]);
    }

    /// `warmstate.py:535-553` — upstream's `unrolling_iterable` loop
    /// implicitly asserts `len(greenkey) == len(_green_args_spec)`. The
    /// pyre helper makes that assertion explicit.
    #[test]
    #[should_panic(expected = "expected 2 green values per _green_args_spec, got 1")]
    fn unwrap_greenkey_panics_when_value_count_mismatches_spec() {
        let _test_gil = crate::test_gil();
        let sd = JitDriverStaticData::new(vec![("g0", Type::Int), ("g1", Type::Int)], vec![]);
        let _ = sd.unwrap_greenkey(&[42]);
    }

    /// `warmspot.py:664` `red_args_types = [history.getkind(TYPE)[0] ...]`.
    /// The IR-type bridge must preserve declaration order and each char
    /// must round-trip to the matching `Type` variant.
    #[test]
    fn red_arg_types_as_ir_types_maps_chars_in_declaration_order() {
        let _test_gil = crate::test_gil();
        let sd = JitDriverStaticData::new(
            vec![],
            vec![("r0", Type::Int), ("r1", Type::Ref), ("r2", Type::Float)],
        );
        let mapped = sd.red_arg_types_as_ir_types();
        assert_eq!(mapped, vec![Type::Int, Type::Ref, Type::Float]);
        assert_eq!(mapped.len(), sd.num_red_args());
    }

    /// `warmspot.py:664` only emits 'i' / 'r' / 'f' / 'v'; an unknown
    /// char indicates corrupted state and must surface immediately.
    #[test]
    #[should_panic(expected = "unknown history kind char")]
    fn red_arg_types_as_ir_types_panics_on_unknown_char() {
        let _test_gil = crate::test_gil();
        let mut sd = JitDriverStaticData::new(vec![], vec![("r0", Type::Int)]);
        sd.red_args_types = vec!['x'];
        let _ = sd.red_arg_types_as_ir_types();
    }

    /// `warmstate.py` `JitCell.comparekey(*greenargs2)` — two
    /// `GreenKey`s built from the same spec + values must compare equal,
    /// and a value mismatch in any position must compare unequal.
    #[test]
    fn unwrap_greenkey_round_trips_through_comparekey_matches() {
        let _test_gil = crate::test_gil();
        use crate::warmstate::BaseJitCell;

        let sd = JitDriverStaticData::new(vec![("g0", Type::Int), ("g1", Type::Ref)], vec![]);
        let key_a = sd.unwrap_greenkey(&[7, 0x1000]);
        let key_b = sd.unwrap_greenkey(&[7, 0x1000]);
        let key_c = sd.unwrap_greenkey(&[7, 0x2000]);

        let cell = {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key_a.values, &key_a.types);
            let mut _zbh_live = majit_ir::GreenKey::from_greenargs(&key_a.values, &key_a.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        assert!(cell.comparekey_matches(&key_b));
        assert!(!cell.comparekey_matches(&key_c));
    }

    #[test]
    fn jit_driver_index_returns_descriptor_index() {
        let _test_gil = crate::test_gil();
        // `JitDriver::index()` must forward `descriptor.index`; returns None
        // before registration stamps it.
        let mut sd = JitDriverStaticData::new(vec![], vec![]);
        sd.index = Some(3);
        let driver = JitDriver::<TypedRestoreState>::with_descriptor(1, sd);
        assert_eq!(driver.index(), Some(3));
    }

    #[test]
    fn jit_driver_index_returns_none_without_descriptor() {
        let _test_gil = crate::test_gil();
        // A driver constructed without a descriptor (threshold-only) must
        // return None from index().
        let driver = JitDriver::<TypedRestoreState>::new(1);
        assert_eq!(driver.index(), None);
    }

    /// Install the cell shape `warmstate.py get_assembler_token` leaves
    /// behind when it has to synthesise a token: a procedure token carrying a
    /// backend body, flagged `JC_TEMPORARY` — MetaInterp never files
    /// frontend meta for a `compile_tmp_callback` stub (`compile.py`).
    /// The cell carries its greens, as `get_assembler_token` files them.
    fn attach_tmp_callback_cell_for_key<S: JitState>(driver: &mut JitDriver<S>, key: &GreenKey) {
        let token = alive_tmp_token(driver);
        crate::warmstate::GreenRefPin::with(key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .get_assembler_token_with_key::<(), _>(__p, __l, |_| Ok(token))
        })
        .expect("tmp callback token");
    }

    fn alive_tmp_token<S: JitState>(
        driver: &mut JitDriver<S>,
    ) -> std::sync::Arc<majit_backend::JitCellToken> {
        let token = std::sync::Arc::new(majit_backend::JitCellToken::new(
            majit_backend::JitCellToken::NUMBER_UNASSIGNED,
        ));
        token.set_compiled(Box::new(()));
        // `compile.py` — `compile_tmp_callback` registers the token
        // with `MemoryManager` before `get_assembler_token` installs it. The
        // cell keeps only a weak handle (`warmstate.py`), so without this
        // the token dies here and the cell reads back as "never compiled".
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .memory_manager
            .keep_loop_alive(&token);
        token
    }

    /// `warmstate.py maybe_compile_and_run`: a cell whose token was
    /// `attached by compile_tmp_callback()` is counted normally, never entered.
    #[test]
    fn a_tmp_callback_only_cell_is_counted_not_entered_at_the_back_edge() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<TypedRestoreState>::new(2);
        driver.register_descriptor(JitDriverStaticData::new(vec![("g0", Type::Int)], vec![]));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = GreenKey::new(vec![4413]);
        let hash = key.get_uhash();
        attach_tmp_callback_cell_for_key(&mut driver, &key);

        assert!(
            driver.has_compiled_loop(hash),
            "the tmp callback token has a body, so the code-presence predicate says yes",
        );
        assert!(
            !driver.has_runnable_compiled_loop(hash),
            "and it is JC_TEMPORARY, so the warm-entry runner cannot enter it",
        );

        // Before this fell through, the back edge unwrapped the absent meta and
        // panicked at the loop header of any driver that can mint a tmp token.
        let mut state = TypedRestoreState::default();
        assert_eq!(
            driver.back_edge_keyed(hash, 0, &mut state, &(), || {}),
            None,
            "nothing ran and nothing was traced on the first tick",
        );
        assert!(
            !driver.attempt().meta.is_tracing(),
            "the first back edge only ticks the counter",
        );

        // The counter keeps ticking, so the real loop still gets traced — the
        // tmp callback delays entry, it does not disable the key.
        driver.back_edge_keyed(hash, 0, &mut state, &(), || {});
        assert!(
            driver.attempt().meta.is_tracing(),
            "the threshold is reached by counting, exactly as for a cell with no token",
        );
    }

    /// `maybe_compile_and_run` calls `bound_reached(hash, cell, *args)` with
    /// the `JC_TEMPORARY` cell it found. A non-zero `code_ptr` takes
    /// `bound_reached`'s typed arm (`force_start_tracing_for_key`); that arm
    /// must set `JC_TRACING` on this cell and not install a second one.
    /// `code_ptr == 0` without greens names an already-installed cell and cannot show the split.
    #[test]
    fn a_temporary_cell_starts_tracing_on_the_found_cell() {
        let _test_gil = crate::test_gil();
        // `WarmEnterState::new` installs the Ref hash resolver. Hash the
        // portal greens after that, or the key will not match the one
        // `with_typed_decision_key` rebuilds.
        let mut driver = JitDriver::<CountingDoorState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let target_pc = 7usize;
        let code_ptr = 0x1234usize;
        let key = GreenKey::with_types(
            vec![target_pc as i64, 0, code_ptr as i64],
            vec![Type::Int, Type::Int, Type::Ref],
        );
        let green_key = majit_ir::pypyjit_greenkey_uhash(target_pc, false, code_ptr as u64);
        assert_eq!(green_key, key.get_uhash());
        attach_tmp_callback_cell_for_key(&mut driver, &key);

        let token_number = {
            let cell = driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .lookup_chain(green_key)
                .expect("the temporary callback installed one cell");
            assert!(
                cell.next.borrow().is_none(),
                "the fast path only owns a lone cell"
            );
            assert_eq!(cell.cell_bucket.get(), green_key);
            assert!(cell.comparekey_matches(&key));
            assert!(
                cell.flags
                    .get()
                    .contains(crate::warmstate::JcFlags::JC_TEMPORARY)
            );
            assert!(!cell.is_tracing());
            cell.get_procedure_token()
                .expect("the callback token is live")
                .number()
        };
        assert_eq!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .get_stats()
                .num_cells,
            1
        );

        let mut state = CountingDoorState {
            code_ptr,
            ..Default::default()
        };
        assert_eq!(
            driver.back_edge_keyed(green_key, target_pc, &mut state, &(), || {}),
            None,
            "the first tick must not start tracing",
        );
        assert!(!driver.attempt().meta.is_tracing());
        assert_eq!(
            driver
                .back_edge_keyed(green_key, target_pc, &mut state, &(), || {})
                .and_then(|resume| resume.resume_pc()),
            Some(target_pc),
        );
        assert!(driver.attempt().meta.is_tracing());
        assert_eq!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .get_stats()
                .num_cells,
            1,
            "bound_reached must mark the found cell, not install another",
        );

        let cell = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .lookup_chain(green_key)
            .expect("the original cell is still the bucket");
        assert!(cell.next.borrow().is_none());
        assert!(cell.is_tracing());
        assert!(
            cell.flags
                .get()
                .contains(crate::warmstate::JcFlags::JC_TEMPORARY)
        );
        assert!(cell.comparekey_matches(&key));
        assert_eq!(cell.cell_key.get(), Some(green_key));
        assert_eq!(
            cell.get_procedure_token()
                .expect("the callback token stays on the found cell")
                .number(),
            token_number,
        );
    }

    /// `warmstate.py` resolves the cell by `comparekey(*greenargs)`
    /// before reading a token off it. On a chained bucket the head is a
    /// different cell, so the hash form and the typed form answer differently
    /// — and the typed one is the one upstream asks.
    #[test]
    fn the_typed_entry_predicate_reads_the_keys_own_cell_not_the_bucket_head() {
        let _test_gil = crate::test_gil();
        let driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = GreenKey::new(vec![1500, 1600]);
        let hash = key.get_uhash();

        // The typed writer files the cell (`JitCell.__init__`) and gives it a
        // code-bearing token.
        let token = std::sync::Arc::new(majit_backend::JitCellToken::new(
            majit_backend::JitCellToken::NUMBER_UNASSIGNED,
        ));
        token.set_compiled(Box::new(()));
        // See `attach_tmp_callback_cell_for_key`: `alive_loops` is the token's only
        // strong owner (`memmgr.py`).
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .memory_manager
            .keep_loop_alive(&token);
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .get_assembler_token_with_key::<(), _>(__p, __l, |_| Ok(token))
        })
        .expect("tmp callback token");
        crate::warmstate::GreenRefPin::with(&key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .disable_noninlinable_function_for_key(__p, __l)
        });

        assert!(
            !driver.attempt().meta.green_key_bucket_is_chained(hash),
            "one green key is one cell",
        );
        assert!(
            driver.has_compiled_loop(hash),
            "the cell holds the code-bearing token",
        );
        assert!(
            driver.has_compiled_loop_for_key(&key),
            "the typed predicate reads that same cell",
        );
    }

    /// The `run_compiled` sibling route makes the same decision.
    #[test]
    fn a_tmp_callback_only_cell_is_not_dispatched_by_back_edge_or_run_compiled() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = GreenKey::new(vec![5161]);
        let hash = key.get_uhash();
        attach_tmp_callback_cell_for_key(&mut driver, &key);

        let mut state = TypedRestoreState::default();
        assert!(
            driver
                .back_edge_or_run_compiled_keyed(hash, 0, &mut state, &(), || {})
                .is_none(),
            "an unenterable cell reports the same `None` as a cell with no code at all",
        );
    }

    /// `warmstate.py maybe_compile_and_run`: `JC_TRACING` returns before
    /// `get_procedure_token()`. A compiled cell that is already being traced
    /// is not entered.
    #[test]
    fn back_edge_does_not_enter_compiled_code_while_cell_is_tracing() {
        let _test_gil = crate::test_gil();
        let (mut driver, hash, key, mut state) = compiled_structured_back_edge_fixture();
        {
            let cell = driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .cell_by_key_mut(hash)
                .expect("fixture installed a compiled cell");
            cell.flags
                .set(cell.flags.get() | crate::warmstate::JcFlags::JC_TRACING);
        }
        assert!(driver.cell_is_tracing(hash));
        assert!(driver.has_compiled_loop(hash));

        let compiled_entries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted_entries = Arc::clone(&compiled_entries);
        driver.set_on_compiled_entry(move |_, _| {
            counted_entries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });

        let outcome = driver.back_edge_structured(
            hash,
            &key.values,
            (GreenSlotInt, GreenSlotInt, GreenSlotRef),
            19,
            &mut state,
            &(),
            || panic!("JC_TRACING must not reach the compiled pre-run"),
            None,
        );
        assert!(
            outcome.is_none(),
            "JC_TRACING returns before get_procedure_token"
        );
        assert_eq!(
            compiled_entries.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "a tracing cell must not enter its procedure token"
        );
    }

    /// `warmstate.py maybe_compile_and_run`: resolve the cell, then
    /// `if cell.flags & JC_TRACING: return`, then `get_procedure_token()`.
    /// A tracing cell with an attached procedure token declines both
    /// `back_edge_internal` arms — unresolved and carried-token.
    ///
    /// Existing hooks cannot observe a `Weak::upgrade` that is dropped
    /// before the call returns, so this asserts the decline rather than
    /// "the token slot was not read".
    #[test]
    fn back_edge_internal_declines_tracing_cell_with_attached_procedure_token() {
        let _test_gil = crate::test_gil();
        let (mut driver, hash, key, mut state) = compiled_structured_back_edge_fixture();
        let token = driver
            .runnable_procedure_token(hash)
            .expect("fixture installed a compiled procedure token");
        {
            let cell = driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .cell_by_key_mut(hash)
                .expect("fixture installed a compiled cell");
            cell.flags
                .set(cell.flags.get() | crate::warmstate::JcFlags::JC_TRACING);
        }
        assert!(driver.cell_is_tracing(hash));

        let compiled_entries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted_entries = Arc::clone(&compiled_entries);
        driver.set_on_compiled_entry(move |_, _| {
            counted_entries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });

        let unresolved = driver.back_edge_internal(
            hash,
            Some((key.values.as_slice(), key.types.as_slice())),
            false,
            false,
            None,
            19,
            &mut state,
            &(),
            None,
            || panic!("JC_TRACING must not reach the compiled pre-run"),
            None,
        );
        assert!(
            unresolved.is_none(),
            "unresolved arm returns before get_procedure_token"
        );

        let carried = driver.back_edge_internal(
            hash,
            None,
            false,
            false,
            Some(token),
            19,
            &mut state,
            &(),
            None,
            || panic!("JC_TRACING must not use a carried procedure token"),
            None,
        );
        assert!(
            carried.is_none(),
            "carried-token arm tests JC_TRACING before using the token"
        );
        assert_eq!(
            compiled_entries.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "a tracing cell with an attached token is not entered"
        );
    }

    /// `warmstate.py maybe_compile_and_run`: only this cell's `JC_TRACING`
    /// returns. A compiled sibling is still entered while a live session
    /// occupies a different key.
    #[test]
    fn back_edge_or_run_compiled_is_per_cell_not_global_tracing() {
        let _test_gil = crate::test_gil();
        let (mut driver, hash, _key, mut state) = compiled_structured_back_edge_fixture();
        let other_key = gk(0x9E37);
        let other = other_key.get_uhash();
        {
            let _zbh_pin =
                crate::warmstate::GreenRefPin::pin_slices(&other_key.values, &other_key.types);
            driver.force_start_tracing(
                other,
                Some((&other_key.values, &other_key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        assert!(driver.cell_is_tracing(other));
        assert!(!driver.cell_is_tracing(hash));
        assert!(driver.has_runnable_compiled_loop(hash));

        let compiled_entries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted_entries = Arc::clone(&compiled_entries);
        driver.set_on_compiled_entry(move |_, _| {
            counted_entries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });

        let outcome = driver.back_edge_or_run_compiled_keyed(hash, 19, &mut state, &(), || {});
        assert!(
            outcome.is_some() || compiled_entries.load(std::sync::atomic::Ordering::Relaxed) > 0,
            "global is_tracing must not suppress a compiled sibling cell"
        );
    }

    /// `warmstate.py maybe_compile_and_run`: a sibling cell still ticks while
    /// another cell traces. Occupied (ii) path: `back_edge_or_run_compiled`
    /// → `maybe_start_tracing` → `maybe_compile_and_run_step_on_driver`. Incremental
    /// drivers have no `NestedTraceGuard`, so overflow refuses the start.
    #[test]
    fn back_edge_or_run_compiled_ticks_a_sibling_while_another_cell_traces() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = GreenKey::new(vec![0x51C2]);
        let sibling = key.get_uhash();
        attach_tmp_callback_cell_for_key(&mut driver, &key);
        let mut state = TypedRestoreState::default();
        let other_key = gk(0x9E37);
        let other = other_key.get_uhash();
        {
            let _zbh_pin =
                crate::warmstate::GreenRefPin::pin_slices(&other_key.values, &other_key.types);
            driver.force_start_tracing(
                other,
                Some((&other_key.values, &other_key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        assert!(driver.cell_is_tracing(other));
        assert!(!driver.cell_is_tracing(sibling));

        let increment = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .counter
            .compute_threshold(2);
        assert!(
            !driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .counter
                .would_tick_fire(sibling, increment),
            "fixture: sibling has not been counted yet"
        );
        assert!(
            driver
                .back_edge_or_run_compiled_keyed(sibling, 19, &mut state, &(), || {})
                .is_none()
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .counter
                .would_tick_fire(sibling, increment),
            "a sibling tmp cell must tick while another cell is tracing"
        );
        assert!(
            driver
                .back_edge_or_run_compiled_keyed(sibling, 19, &mut state, &(), || {})
                .is_none()
        );
        assert!(driver.is_tracing());
        assert!(driver.cell_is_tracing(other));
        assert!(
            !driver.cell_is_tracing(sibling),
            "incremental commit_start_tracing has no NestedTraceGuard; refuse the start"
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .counter
                .would_tick_fire(sibling, increment),
            "overflow stays at JitCell.trace_next_iteration's 0.98"
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .counter
                .would_tick_fire(sibling, 0.03),
            "a reset overflow would stay cold for a 0.03 increment"
        );
    }

    /// Empty-chain `try_empty_chain_tick` → `commit_start_tracing` is a
    /// separate refuse from `force_start_tracing`. A sibling overflow must
    /// stay at 0.98 while another cell traces.
    #[test]
    fn commit_start_tracing_preserves_overflow_when_another_cell_traces() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<TypedRestoreState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let mut state = TypedRestoreState::default();
        let other_key = gk(0x9E39);
        let other = other_key.get_uhash();
        {
            let _zbh_pin =
                crate::warmstate::GreenRefPin::pin_slices(&other_key.values, &other_key.types);
            driver.force_start_tracing(
                other,
                Some((&other_key.values, &other_key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());

        let sibling_key = GreenKey::new(vec![0x51C4]);
        let sibling = sibling_key.get_uhash();
        let increment = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .counter
            .compute_threshold(1);
        assert!(
            driver
                .back_edge_or_run_compiled_keyed(sibling, 19, &mut state, &(), || {})
                .is_none()
        );
        assert!(
            !driver.cell_is_tracing(sibling),
            "incremental commit_start_tracing has no NestedTraceGuard; refuse the start"
        );
        assert!(driver.cell_is_tracing(other));
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .counter
                .would_tick_fire(sibling, increment),
            "the next back-edge tick must still overflow"
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .counter
                .would_tick_fire(sibling, 0.03),
            "overflow stays at JitCell.trace_next_iteration's 0.98"
        );
    }

    /// Same (ii) occupied tick as the `back_edge_or_run_compiled` sibling,
    /// through `can_enter_jit!` / `back_edge_keyed`.
    #[test]
    fn back_edge_keyed_ticks_a_sibling_while_another_cell_traces() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<TypedRestoreState>::new(2);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        let key = GreenKey::new(vec![0x51C3]);
        let sibling = key.get_uhash();
        attach_tmp_callback_cell_for_key(&mut driver, &key);
        let mut state = TypedRestoreState::default();
        let other_key = gk(0x9E38);
        let other = other_key.get_uhash();
        {
            let _zbh_pin =
                crate::warmstate::GreenRefPin::pin_slices(&other_key.values, &other_key.types);
            driver.force_start_tracing(
                other,
                Some((&other_key.values, &other_key.types)),
                _zbh_pin.save(),
                0,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing());
        assert!(!driver.cell_is_tracing(sibling));

        let increment = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .counter
            .compute_threshold(2);
        assert!(
            !driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .counter
                .would_tick_fire(sibling, increment)
        );
        assert!(
            driver
                .back_edge_keyed(sibling, 0, &mut state, &(), || {})
                .is_none()
        );
        assert!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .counter
                .would_tick_fire(sibling, increment),
            "a sibling tmp cell must tick while another cell is tracing"
        );
        assert!(driver.cell_is_tracing(other));
        assert!(!driver.cell_is_tracing(sibling));
    }

    /// `back_edge_internal` may run while another cell is being traced.
    /// `sync_before` writes the callee frame onto that live context;
    /// `pyjitpl.py synchronize_virtualizable` always targets that
    /// MetaInterp's own `virtualizable_boxes[-1]`, so the decline exit
    /// after `sync_before` must put the outer pointer back.
    #[test]
    fn back_edge_internal_restores_outer_trace_vable_ptr_after_sync_before() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<PortalVableState>::new(1);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let compiled_key = gk(0xBACE);
        let token = std::sync::Arc::new(majit_backend::JitCellToken::new(91));
        token.set_compiled(Box::new(()));
        driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .memory_manager
            .keep_loop_alive(&token);
        let _ = crate::warmstate::GreenRefPin::with(&compiled_key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .ensure_cell_for_key(__p, __l)
        });
        crate::warmstate::GreenRefPin::with(&compiled_key, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .attach_procedure_to_interp_for_key(__p, __l, std::sync::Arc::clone(&token))
        });

        let outer_key = gk(0x0A7E);
        assert!(matches!(
            {
                let _zbh_pin =
                    crate::warmstate::GreenRefPin::pin_slices(&outer_key.values, &outer_key.types);
                driver.attempt().meta.force_start_tracing(
                    outer_key.get_uhash(),
                    _zbh_pin.save(),
                    0,
                    Some((&outer_key.values, &outer_key.types)),
                    None,
                    &[Value::Int(0)],
                )
            },
            BackEdgeAction::StartedTracing
        ));
        let p_outer = 0xAAAAu64 as *const u8;
        let p_callee = 0xBBBBu64 as *mut u8;
        driver
            .attempt()
            .meta
            .trace_ctx()
            .expect("outer trace")
            .set_virtualizable_heap_ptr(p_outer);

        let mut state = PortalVableState { vable: p_callee };
        let outcome = driver.back_edge_resolved(
            compiled_key.get_uhash(),
            std::sync::Arc::clone(&token),
            None,
            0,
            &mut state,
            &(),
            || panic!("live-values decline must not reach compiled pre-run"),
        );
        assert!(
            outcome.is_none(),
            "empty live values decline after sync_before"
        );
        assert_eq!(
            driver.attempt().meta.pending_vable_ptr,
            p_outer,
            "the compiled door must have run sync_before and restored the outer pointer"
        );
        assert_eq!(
            driver
                .attempt()
                .meta
                .tracing
                .as_ref()
                .and_then(|ctx| ctx.virtualizable_heap_ptr()),
            Some(p_outer),
            "outer trace must keep its virtualizable pointer"
        );
    }

    /// Same capture as `back_edge_internal_restores_outer_trace_vable_ptr_after_sync_before`,
    /// on the compiled-execution path: `sync_before` writes the callee
    /// frame onto the live recording context, then a compiled sibling that
    /// actually runs and finishes must put the outer pointer back
    /// (`consume_compiled_entry_result` / `dispatch_handle_fail`).
    #[test]
    fn back_edge_internal_restores_outer_trace_vable_ptr_after_compiled_execute() {
        let _test_gil = crate::test_gil();
        let mut driver = JitDriver::<PortalVableExecuteState>::new(1);
        let descriptor = JitDriverStaticData::with_virtualizable(
            vec![("pc", Type::Int)],
            vec![("frame", Type::Ref), ("y", Type::Int)],
            Some("frame"),
        );
        driver.register_descriptor(descriptor.clone());
        let mut resume_asm = majit_jitcode::codewriter::assembler::Assembler::new();
        resume_asm.register_insn("live/", crate::jitcode::insns::BC_LIVE);
        resume_asm.register_insn(
            "catch_exception/L",
            crate::jitcode::insns::BC_CATCH_EXCEPTION,
        );
        resume_asm.register_insn("rvmprof_code/ii", crate::jitcode::insns::BC_RVMPROF_CODE);
        let mut resume_builder = crate::JitCodeBuilder::new();
        resume_builder.live(&mut resume_asm, &[0], &[], &[]);
        resume_builder.int_return(0);
        let resume_jitcode = resume_builder.finish();
        resume_jitcode.set_index(0);
        driver.install_canonical_liveness(&resume_asm);
        driver
            .meta_interp_mut()
            .install_jitcodes(vec![Arc::new(resume_jitcode)]);
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();

        let compiled_key = gk(0xBACE);
        let p_callee = 0xBBBBu64 as *mut u8;
        let live = [Value::Ref(GcRef(p_callee as usize)), Value::Int(1)];
        assert!(matches!(
            {
                let _zbh_pin = crate::warmstate::GreenRefPin::pin_one((0) as usize);
                driver.attempt().meta.on_back_edge_typed(
                    compiled_key.get_uhash(),
                    _zbh_pin.save(),
                    0,
                    Some(compiled_key.clone()),
                    Some(&descriptor),
                    &live,
                )
            },
            BackEdgeAction::StartedTracing,
        ));
        {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("trace starts at threshold 1");
            let i0 = OpRef::input_arg_int(0);
            let guard = ctx.record_guard(OpCode::GuardFalse, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[i0], 0, 0);
            ctx.set_fail_args(guard, &[i0]);
        }
        let jump_boxes = jump_boxes_from_recorder(
            &mut driver.attempt().meta,
            &[OpRef::input_arg_ref(0), OpRef::input_arg_int(0)],
        );
        driver.attempt().meta.compile_loop(&jump_boxes);
        assert!(driver.has_compiled_loop(compiled_key.get_uhash()));
        let token = driver
            .runnable_procedure_token(compiled_key.get_uhash())
            .expect("compiled sibling has a procedure token");

        let outer_key = gk(0x0A7E);
        assert!(matches!(
            {
                let _zbh_pin =
                    crate::warmstate::GreenRefPin::pin_slices(&outer_key.values, &outer_key.types);
                driver.attempt().meta.force_start_tracing(
                    outer_key.get_uhash(),
                    _zbh_pin.save(),
                    0,
                    Some((&outer_key.values, &outer_key.types)),
                    None,
                    &[Value::Int(0)],
                )
            },
            BackEdgeAction::StartedTracing
        ));
        let p_outer = 0xAAAAu64 as *const u8;
        driver
            .attempt()
            .meta
            .trace_ctx()
            .expect("outer trace")
            .set_virtualizable_heap_ptr(p_outer);

        let compiled_entries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted_entries = Arc::clone(&compiled_entries);
        driver.set_on_compiled_entry(move |_, _| {
            counted_entries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });

        let mut state = PortalVableExecuteState {
            vable: p_callee,
            live_values: live.to_vec(),
        };
        let outcome = driver.back_edge_resolved(
            compiled_key.get_uhash(),
            std::sync::Arc::clone(&token),
            None,
            0,
            &mut state,
            &(),
            || {},
        );
        assert!(
            outcome.is_some(),
            "compiled sibling must run to a normal compiled-entry finish"
        );
        assert_eq!(
            compiled_entries.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "the compiled body must actually execute"
        );
        assert_eq!(
            driver
                .attempt()
                .meta
                .tracing
                .as_ref()
                .and_then(|ctx| ctx.virtualizable_heap_ptr()),
            Some(p_outer),
            "outer trace must keep its virtualizable pointer after compiled execute"
        );
    }
}

/// pyjitpl.py:3001-3007's JUMP arm, over the one target class it must not
/// take: a loop stored under a cross-loop cut's inner jitcell token
/// (compile.py:269-270).
#[cfg(test)]
mod cross_loop_cut_close_tests {
    use super::*;
    use crate::test_greens::{gk, gk_with_uhash};
    use majit_ir::operand::Operand;
    use majit_ir::{GreenType, OpCode, OpRef};

    fn jump_boxes_from_recorder(meta: &mut MetaInterp<()>, oprefs: &[OpRef]) -> Vec<Operand> {
        let rec = &mut meta.trace_ctx().expect("compile_loop test seed").recorder;
        oprefs
            .iter()
            .copied()
            .map(|r| rec.box_for_operand(r))
            .collect()
    }

    /// Greens the compiled inner loop is registered under.
    /// Matches `cut_close_driver` `_green_args_spec` / `gk_with_uhash`
    /// (two Int greens). `merge_point_green_key` reads that spec first.
    fn inner_greens() -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<GreenType>) {
        (
            vec![4242, 0],
            vec![],
            vec![],
            vec![GreenType::Int, GreenType::Int],
        )
    }

    /// A trace whose closing JUMP carries ONE int, matching the inner loop's
    /// single inputarg (compile.py:334 `jump.numargs() == label.numargs()`).
    #[derive(Default)]
    struct CutCloseState;

    /// Driver whose `_green_args_spec` matches `gk_with_uhash` (two Int greens)
    /// and whose reds match `CutCloseState::extract_live` (one Int).
    fn cut_close_driver() -> JitDriver<CutCloseState> {
        let mut driver = JitDriver::<CutCloseState>::new(2);
        driver.register_descriptor(JitDriverStaticData::new(
            vec![("g0", Type::Int), ("g1", Type::Int)],
            vec![("r0", Type::Int)],
        ));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver
    }

    /// One Float green: `equal_whatever(Float)` is `f64 ==`, so +0.0 and
    /// -0.0 share a cell while `ConstFloat.same_constant` compares bits.
    fn float_close_driver() -> JitDriver<CutCloseState> {
        let mut driver = JitDriver::<CutCloseState>::new(2);
        driver.register_descriptor(JitDriverStaticData::new(
            vec![("g0", Type::Float)],
            vec![("r0", Type::Int)],
        ));
        driver.attempt().meta.finish_setup_descrs_for_jitdrivers();
        driver
    }

    impl JitState for CutCloseState {
        type Meta = ();
        type Sym = ();
        type Env = ();

        fn build_meta(&self, _header_pc: usize, _env: &Self::Env) -> Self::Meta {}

        fn extract_live(&mut self, _meta: &Self::Meta) -> Vec<i64> {
            vec![0]
        }

        fn create_sym(_meta: &Self::Meta, _header_pc: usize) -> Self::Sym {}

        fn is_compatible(&self, _meta: &Self::Meta) -> bool {
            true
        }

        fn restore(&mut self, _meta: &Self::Meta, _values: &[i64]) {}

        fn collect_jump_args(_sym: &Self::Sym) -> Vec<OpRef> {
            vec![OpRef::input_arg_int(0)]
        }

        fn validate_close(_sym: &Self::Sym, _meta: &Self::Meta) -> bool {
            true
        }
    }

    /// Trace and compile a one-inputarg loop at `key`, registering it under
    /// `inner_greens()`. `cut` routes `compile_loop` through the cross-loop cut
    /// (compile.py:269-270) so the loop is stored under the inner token.
    fn compile_inner_loop(driver: &mut JitDriver<CutCloseState>, key: u64, cut: bool) {
        let typed = gk_with_uhash(key, 1);
        let _ = crate::warmstate::GreenRefPin::with(&typed, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .ensure_cell_for_key(__p, __l)
        });
        assert!(matches!(
            {
                let _zbh_pin =
                    crate::warmstate::GreenRefPin::pin_slices(&typed.values, &typed.types);
                driver.attempt().meta.force_start_tracing(
                    key,
                    _zbh_pin.save(),
                    0,
                    Some((&typed.values, &typed.types)),
                    None,
                    &[Value::Int(0)],
                )
            },
            BackEdgeAction::StartedTracing
        ));
        {
            let ctx = driver
                .attempt()
                .meta
                .trace_ctx()
                .expect("should be tracing");
            let i0 = OpRef::input_arg_int(0);
            let c1 = ctx.const_int(1);
            let sum = ctx.record_op(OpCode::IntAdd, &[i0, c1]);
            // The optimizer rejects a guardless loop.
            let g = ctx.record_guard(OpCode::GuardTrue, &[i0]);
            ctx.capture_snapshot_for_last_guard(&[sum], 0, 0);
            ctx.set_fail_args(g, &[sum]);
            if cut {
                ctx.cut_inner_green_key = Some(typed.clone());
            }
        }
        let jump_boxes =
            jump_boxes_from_recorder(&mut driver.attempt().meta, &[OpRef::input_arg_int(0)]);
        driver.attempt().meta.compile_loop(&jump_boxes);
        assert!(driver.has_compiled_loop(key), "inner loop must compile");
    }

    /// Start an interp-origin trace (pyjitpl.py:2905 `ResumeFromInterpDescr`)
    /// and record one op into it.
    fn start_outer_trace(driver: &mut JitDriver<CutCloseState>, outer_key: u64) {
        let mut state = CutCloseState;
        let key = crate::test_greens::gk(outer_key as i64);
        {
            let _zbh_pin = crate::warmstate::GreenRefPin::pin_slices(&key.values, &key.types);
            driver.force_start_tracing(
                key.get_uhash(),
                Some((&key.values, &key.types)),
                _zbh_pin.save(),
                outer_key as usize,
                &mut state,
                &(),
            )
        };
        assert!(driver.is_tracing(), "outer trace must start");
        assert!(
            driver.attempt().meta.bridge_info().is_none(),
            "force_start_tracing is the interp origin",
        );
        let ctx = driver
            .attempt()
            .meta
            .trace_ctx()
            .expect("tracing ⇒ trace ctx");
        let i0 = OpRef::input_arg_int(0);
        let c2 = ctx.const_int(2);
        let sum = ctx.record_op(OpCode::IntAdd, &[i0, c2]);
        let g = ctx.record_guard(OpCode::GuardTrue, &[i0]);
        ctx.capture_snapshot_for_last_guard(&[sum], 0, 0);
        ctx.set_fail_args(g, &[sum]);
    }

    /// The publish the walker makes at a merge point that already owns a
    /// procedure token (pyjitpl.py `get_procedure_token(greenboxes)`).
    fn close_jumping_into(driver: &mut JitDriver<CutCloseState>, target: u64) {
        driver.merge_point(|meta, _sym| {
            let Some(ctx) = meta.trace_ctx() else {
                return TraceAction::Continue;
            };
            if std::mem::take(&mut ctx.merge_point_resumed) {
                return TraceAction::Continue;
            }
            ctx.close_greens = Some(inner_greens());
            ctx.close_jump_into_key = Some(target);
            ctx.close_jump_boxes = Some(vec![(OpRef::input_arg_int(0), Type::Int)]);
            TraceAction::CloseLoop
        });
    }

    /// A close into a loop compiled at its own header takes the JUMP, and a
    /// successful `compile_trace` ends the trace (`pyjitpl.py`
    /// `raise_if_successful`).
    #[test]
    fn interp_origin_close_takes_a_non_cut_target() {
        let _test_gil = crate::test_gil();
        let mut driver = cut_close_driver();
        let inner_key = gk(7051);
        compile_inner_loop(&mut driver, inner_key.get_uhash(), /* cut */ false);

        start_outer_trace(&mut driver, 7052);
        close_jumping_into(&mut driver, inner_key.get_uhash());

        assert!(
            !driver.is_tracing(),
            "a non-cut target closes: compile_trace raises and tracing ends",
        );
    }

    /// The third outcome the `Declined` arm has to keep apart: closing into a
    /// key that owns no compiled target fails `has_compiled_targets`
    /// (pyjitpl.py `get_procedure_token` returning nothing), so the close
    /// is never evaluated at all.  `result` is still its initializer here, so
    /// this lands in the same `Declined` arm a rejected attempt lands in — and
    /// the two must not report as one event.
    ///
    /// Slot 67 is process-global and this suite runs in parallel, so the
    /// assertion is a before/after bump rather than an absolute count.
    #[test]
    fn interp_origin_close_into_an_uncompiled_target_is_not_a_declined_attempt() {
        let _test_gil = crate::test_gil();
        let mut driver = cut_close_driver();
        // Deliberately never passed to `compile_inner_loop`.
        let never_compiled = 7061u64;
        assert!(
            !driver.has_compiled_loop(never_compiled),
            "the fixture's premise: nothing is compiled at this key",
        );

        let before = crate::mc_diag(67);
        start_outer_trace(&mut driver, 7062);
        close_jumping_into(&mut driver, never_compiled);

        assert!(
            crate::mc_diag(67) > before,
            "a close that was never attempted must be counted under its own slot",
        );
        assert!(
            driver.is_tracing(),
            "the walk keeps recording, as on the declined-attempt path",
        );
    }

    /// `close_jumping_into` with the walk-entry bookkeeping the
    /// `jit_merge_point!` expansion performs, and with a `close_green_pc` the
    /// caller chooses.  Returns the `walk_resume_pc` observed at the top of
    /// each walk — one entry per invocation of the closure, which is what the
    /// macro reads to decide where to seed the walk.
    fn close_jumping_into_observing_resume(
        driver: &mut JitDriver<CutCloseState>,
        target: u64,
        close_pc: Option<i64>,
    ) -> Vec<Option<usize>> {
        let mut observed = Vec::new();
        driver.merge_point(|meta, _sym| {
            let Some(ctx) = meta.trace_ctx() else {
                return TraceAction::Continue;
            };
            observed.push(ctx.walk_resume_pc.take());
            if std::mem::take(&mut ctx.merge_point_resumed) {
                return TraceAction::Continue;
            }
            ctx.close_greens = Some(inner_greens());
            ctx.close_green_pc = close_pc;
            ctx.close_jump_into_key = Some(target);
            ctx.close_jump_boxes = Some(vec![(OpRef::input_arg_int(0), Type::Int)]);
            TraceAction::CloseLoop
        });
        observed
    }

    /// Closing into a key that owns no compiled target declines
    /// (`has_compiled_targets` miss; `result` stays
    /// `BridgeCompileResult::Declined`). Where that declined close re-enters
    /// the walk.
    ///
    /// pyjitpl.py:1571/1574 `saved_pc`: upstream consults one merge point per
    /// `opimpl_jit_merge_point` call, so the position that entered the call and
    /// the position that declined cannot differ.  A pyre walk covers a whole
    /// segment, so they can — and only the second one names the state the walk
    /// is carrying.  The driver hands that pc over; the walk is re-seeded from
    /// it rather than from wherever the segment began.
    ///
    /// `close_jumping_into`, which the rest of this module drives, publishes no
    /// `close_green_pc` at all, so none of those tests can tell the two pcs
    /// apart.
    #[test]
    fn a_declined_close_hands_over_the_pc_that_declined() {
        let _test_gil = crate::test_gil();
        let mut driver = cut_close_driver();
        let inner_key = gk(7081);
        assert!(
            !driver.has_compiled_loop(inner_key.get_uhash()),
            "the close declines because this key owns no compiled target",
        );

        // Deliberately unrelated to the trace's own header, which is what a
        // close reached deeper in the walk than its entry looks like.
        let declining_pc = 385i64;
        start_outer_trace(&mut driver, 7082);
        let seen = close_jumping_into_observing_resume(
            &mut driver,
            inner_key.get_uhash(),
            Some(declining_pc),
        );

        assert!(
            driver.is_tracing(),
            "premise: the decline keeps tracing, so there is a re-entry to check",
        );
        assert_eq!(
            seen.len(),
            2,
            "the declined close re-runs the walk exactly once",
        );
        assert_eq!(
            seen[0], None,
            "the first walk is seeded by its caller; nothing has declined yet",
        );
        assert_eq!(
            seen[1],
            Some(declining_pc as usize),
            "the re-entered walk must be seeded at the merge point that \
             declined. Seeded at the pc that entered the walk instead, it \
             re-executes everything between the two against the state it \
             already advanced past, and closes a loop whose registered green \
             key contradicts the state its own JUMP carries",
        );
    }

    /// The same uncompiled-target decline, with no `close_green_pc`: a close
    /// that names no pc leaves the seed alone, rather than pointing the walk
    /// at 0.  The pc is the merge point's green
    /// (pyjitpl.py:3005), so a driver whose merge point yields none has
    /// nothing to correct and keeps the pc it was called with.
    #[test]
    fn a_declined_close_without_a_pc_hands_over_nothing() {
        let _test_gil = crate::test_gil();
        let mut driver = cut_close_driver();
        let inner_key = gk(7091);
        assert!(
            !driver.has_compiled_loop(inner_key.get_uhash()),
            "the close declines because this key owns no compiled target",
        );

        start_outer_trace(&mut driver, 7092);
        let seen = close_jumping_into_observing_resume(&mut driver, inner_key.get_uhash(), None);

        assert_eq!(
            seen.len(),
            2,
            "the declined close re-runs the walk exactly once"
        );
        assert!(
            seen.iter().all(Option::is_none),
            "with no pc published there is nothing to re-seed from, and the \
             walk keeps the pc its caller passed",
        );
    }

    /// A declined jump's target is the installed cell, not a typed key
    /// whose `get_uhash` equals that cell's minted id.
    #[test]
    fn declined_jump_names_the_installed_cell_not_a_hash_match() {
        let _test_gil = crate::test_gil();
        let mut driver = cut_close_driver();
        let parked = majit_ir::GreenKey::new(vec![7100, 7200]);
        let parked_bucket = parked.get_uhash();
        let squatter = gk_with_uhash(parked_bucket, 7300);
        assert_ne!(squatter, parked);
        crate::warmstate::GreenRefPin::with(&squatter, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .ensure_cell_for_key(__p, __l)
        });
        crate::warmstate::GreenRefPin::with(&parked, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .ensure_cell_for_key(__p, __l)
        });
        let minted = crate::warmstate::GreenRefPin::with(&parked, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .cell_key_for(__p, __l)
        })
        .expect("colliding squatter forces a minted key");
        assert_ne!(minted, parked_bucket);
        let start_a = gk_with_uhash(minted, 8100);
        assert_eq!(start_a.get_uhash(), minted);
        assert_ne!(start_a, parked);

        start_outer_trace(&mut driver, 8110);
        {
            let ctx = driver.attempt().meta.trace_ctx().expect("tracing");
            ctx.set_green_key_values(start_a);
        }
        assert!(
            driver.keep_tracing_after_declined_jump(minted, &[OpRef::input_arg_int(0)]),
            "first visit of the target appends and keeps tracing"
        );
        let mp = driver
            .attempt()
            .meta
            .trace_ctx()
            .expect("tracing")
            .current_merge_points
            .last()
            .expect("declined jump registered a merge point");
        assert!(
            mp.green_key_typed.same_constant(&parked),
            "the merge point stores B's greens, not A's hash-equal start key"
        );
    }

    /// A live close key's constants win over the installed cell's stored
    /// greens when both name the same cell (`pyjitpl.py`
    /// `reached_loop_header` appends the live boxes).
    ///
    /// `equal_whatever(Float)` is `f64 ==` (`warmstate.py`), so +0.0 and
    /// -0.0 share a JitCell; `ConstFloat.same_constant` compares longlong
    /// bits, so they are different merge-point constants.
    #[test]
    fn declined_jump_appends_live_close_constants_not_the_cells_stored_greens() {
        let _test_gil = crate::test_gil();
        let mut driver = float_close_driver();
        let pos =
            majit_ir::GreenKey::with_types(vec![0.0f64.to_bits() as i64], vec![GreenType::Float]);
        let neg = majit_ir::GreenKey::with_types(
            vec![(-0.0f64).to_bits() as i64],
            vec![GreenType::Float],
        );
        assert_ne!(pos.values[0], neg.values[0]);
        assert_eq!(pos.get_uhash(), neg.get_uhash());
        assert_eq!(
            pos, neg,
            "equal_whatever(Float) treats +0.0 and -0.0 as one cell"
        );
        assert!(!pos.same_constant(&neg));
        crate::warmstate::GreenRefPin::with(&pos, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .ensure_cell_for_key(__p, __l)
        });
        let cell_key = crate::warmstate::GreenRefPin::with(&pos, |__p, __l| {
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .cell_key_for(__p, __l)
        })
        .expect("installed +0.0 cell");
        assert_eq!(
            driver
                .attempt()
                .meta
                .warm_state_for_driver(0)
                .resolve_cell_key(neg.get_uhash(), || neg.clone()),
            cell_key,
            "live -0.0 resolves to the +0.0 cell"
        );
        let installed = driver
            .attempt()
            .meta
            .warm_state_for_driver(0)
            .installed_greenkey(cell_key, &[GreenType::Float])
            .expect("cell stores +0.0");
        assert!(installed.same_constant(&pos));
        assert!(!installed.same_constant(&neg));

        start_outer_trace(&mut driver, 8120);
        {
            let ctx = driver.attempt().meta.trace_ctx().expect("tracing");
            ctx.set_close_typed_key(neg.clone());
        }
        assert!(
            driver.keep_tracing_after_declined_jump(cell_key, &[OpRef::input_arg_int(0)]),
            "first visit of the target appends and keeps tracing"
        );
        let mp = driver
            .attempt()
            .meta
            .trace_ctx()
            .expect("tracing")
            .current_merge_points
            .last()
            .expect("declined jump registered a merge point");
        assert!(
            mp.green_key_typed.same_constant(&neg),
            "the merge point stores the live close key's -0.0, not the cell's +0.0"
        );
    }
}

#[cfg(test)]
mod jitcode_registry_tests {
    use super::*;
    use crate::jitcode::{JitCode, RuntimeBhDescr};
    use std::sync::Arc;

    #[derive(Default)]
    struct RegistryState;

    impl JitState for RegistryState {
        type Meta = ();
        type Sym = ();
        type Env = ();

        fn build_meta(&self, _header_pc: usize, _env: &Self::Env) -> Self::Meta {}

        fn extract_live(&mut self, _meta: &Self::Meta) -> Vec<i64> {
            Vec::new()
        }

        fn create_sym(_meta: &Self::Meta, _header_pc: usize) -> Self::Sym {}

        fn is_compatible(&self, _meta: &Self::Meta) -> bool {
            true
        }

        fn restore(&mut self, _meta: &Self::Meta, _values: &[i64]) {}

        fn collect_jump_args(_sym: &Self::Sym) -> Vec<OpRef> {
            Vec::new()
        }

        fn validate_close(_sym: &Self::Sym, _meta: &Self::Meta) -> bool {
            true
        }
    }

    /// The arm a consumer holding only an `Arc` reaches through
    /// `register_dispatch_jitcode_shared`.
    ///
    /// It has to answer for a dispatch it never takes: the seeded case returns
    /// the seed's own entry, and the unnumbered case declines rather than
    /// inventing a position, because appending needs an owned value.
    #[test]
    fn the_seeded_registry_arm_reads_a_dispatch_it_does_not_take() {
        let _test_gil = crate::test_gil();
        let seed = vec![jitcode("other", Some(0)), jitcode("dispatch", Some(1))];
        let shared = Arc::clone(&seed[1]);

        let (registry, adopted) = build_seeded_jitcode_registry(&seed, &shared)
            .expect("a dispatch the seed numbers is adopted from the seed");
        assert_eq!(registry.len(), seed.len(), "nothing is appended");
        assert!(
            Arc::ptr_eq(&adopted, &seed[1]),
            "the adopted portal is the seed's own entry, which is the identity \
             every `j` operand at that index resolves through",
        );

        let unnumbered = jitcode("runtime_built", None);
        assert!(
            build_seeded_jitcode_registry(&seed, &unnumbered).is_none(),
            "a jitcode carrying no index has to be appended, and appending needs ownership",
        );
    }

    /// A jitcode with a committed body, optionally already numbered the way a
    /// build-time table numbers its entries.
    fn jitcode(name: &str, prenumbered: Option<usize>) -> Arc<JitCode> {
        Arc::new(jitcode_value(name, prenumbered))
    }

    fn seeded_portal(name: &str, index: usize, jitdriver_sd: usize) -> Arc<JitCode> {
        let core = majit_jitcode::jitcode::JitCode::new(name);
        core.set_body(majit_jitcode::jitcode::JitCodeBody {
            code: vec![
                majit_jitcode::codewriter::insns::BC_JIT_MERGE_POINT,
                jitdriver_sd as u8,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            jit_merge_point_offset: Some(0),
            ..Default::default()
        });
        core.set_index(index);
        core.set_jitdriver_sd(jitdriver_sd);
        Arc::new(JitCode::from_canonical(core))
    }

    /// The same, by value, for handing `build_jitcode_registry` the graph its
    /// seed already holds.
    ///
    /// `JitCode` is deliberately not `Clone` — the runtime half is per-object
    /// — so the seed's entry and the registered portal are two
    /// `from_canonical` calls over one canonical body. That is exactly the
    /// shape an LLBC embedder arrives with.
    fn jitcode_value(name: &str, prenumbered: Option<usize>) -> JitCode {
        jitcode_value_with_merge_offset(name, prenumbered, None)
    }

    fn jitcode_value_with_merge_offset(
        name: &str,
        prenumbered: Option<usize>,
        jit_merge_point_offset: Option<usize>,
    ) -> JitCode {
        let core = majit_jitcode::jitcode::JitCode::new(name);
        core.set_body(majit_jitcode::jitcode::JitCodeBody {
            jit_merge_point_offset,
            ..Default::default()
        });
        if let Some(index) = prenumbered {
            core.set_index(index);
        }
        JitCode::from_canonical(core)
    }

    /// A dispatch jitcode that inline-calls each of `callees`.
    fn dispatch_calling(callees: &[Arc<JitCode>]) -> JitCode {
        let core = majit_jitcode::jitcode::JitCode::new("dispatch");
        core.set_body(Default::default());
        let mut dispatch = JitCode::from_canonical(core);
        dispatch.exec.descrs = callees
            .iter()
            .map(|callee| RuntimeBhDescr::JitCode(Arc::clone(callee)))
            .collect();
        dispatch
    }

    /// Every entry sits at the index it names — the property
    /// `resume.py:1338-1340` reads the registry with.
    fn assert_self_indexed(registry: &[Arc<JitCode>]) {
        for (position, jitcode) in registry.iter().enumerate() {
            assert_eq!(
                jitcode.try_index(),
                Some(position),
                "`{}` sits at {position} but names {:?}",
                jitcode.name(),
                jitcode.try_index(),
            );
        }
    }

    /// With no build-time table the dispatch jitcode is the root of the list,
    /// exactly as before a seed existed.
    #[test]
    fn an_unseeded_registry_numbers_the_dispatch_jitcode_first() {
        let _test_gil = crate::test_gil();
        let helper = jitcode("helper", None);
        let (registry, dispatch) = build_jitcode_registry(&[], dispatch_calling(&[helper]));
        assert_eq!(dispatch.index(), 0);
        assert_eq!(registry.len(), 2);
        assert_self_indexed(&registry);
    }

    /// The subject: a callee that a build-time table already numbered keeps
    /// that number.
    ///
    /// Renumbering it is not a silent drift — `set_index` is set-once and
    /// asserts — so before the seed existed, inline-calling a build-time
    /// jitcode panicked here rather than tracing.
    /// A seed whose inline-called entry sits at an index the run-time
    /// numbering would otherwise hand to something else. `add` at 2 rather
    /// than at the first free slot is the point: a seed one entry long would
    /// pass this test by coincidence.
    fn seed() -> Vec<Arc<JitCode>> {
        vec![
            jitcode("mainloop", Some(0)),
            jitcode("val_add", Some(1)),
            jitcode("add", Some(2)),
        ]
    }

    #[test]
    fn a_prenumbered_callee_keeps_the_index_its_own_operands_use() {
        let _test_gil = crate::test_gil();
        let seed = seed();
        let (registry, dispatch) = build_jitcode_registry(&seed, dispatch_calling(&seed[2..]));
        assert_eq!(
            seed[2].index(),
            2,
            "the seed's own `j` operands are written against this index",
        );
        assert_eq!(
            dispatch.index(),
            3,
            "the run-time numbering continues above the seed rather than \
             restarting over slots the build already assigned",
        );
        assert_eq!(
            registry.len(),
            4,
            "the callee is seeded, not appended twice"
        );
        assert_self_indexed(&registry);
    }

    /// A seed and a run-time helper in one registry: both numbering authorities
    /// land in one list with no collision and no hole.
    #[test]
    fn a_runtime_helper_is_numbered_above_a_seeded_callee() {
        let _test_gil = crate::test_gil();
        let seed = seed();
        let helper = jitcode("helper", None);
        let (registry, dispatch) = build_jitcode_registry(
            &seed,
            dispatch_calling(&[Arc::clone(&seed[2]), Arc::clone(&helper)]),
        );
        assert_eq!(dispatch.index(), 3);
        assert_eq!(helper.index(), 4);
        assert_eq!(registry.len(), 5);
        assert_self_indexed(&registry);
    }

    /// A table that hands out `JitCode` entries while leaving
    /// `RuntimeDescrTable::jitcodes()` at its default seeds nothing, so the
    /// walk meets a callee the build already numbered.
    ///
    /// This is the case `set_index` structurally cannot catch: the walk hands
    /// the callee the very index it already holds, and a same-value
    /// `set_index` is a documented no-op. It would therefore have produced a
    /// registry whose slot 1 holds this shell rather than the build-time
    /// object a callee's nested frame indices resolve against — silently. The
    /// panic has to come from here, and has to name the missing method.
    #[test]
    #[should_panic(expected = "must implement `jitcodes()`")]
    fn an_incomplete_seed_names_the_method_that_would_have_supplied_it() {
        let _test_gil = crate::test_gil();
        let callee = jitcode("build_time_callee", Some(1));
        build_jitcode_registry(&[], dispatch_calling(&[callee]));
    }

    /// The same defect where the walk order does *not* reproduce the
    /// build-time index. `set_index` would abort here too, but on an internal
    /// set-once invariant that names neither the seed nor the table.
    #[test]
    #[should_panic(expected = "already names index Some(7)")]
    fn an_incomplete_seed_is_reported_before_the_set_once_invariant_trips() {
        let _test_gil = crate::test_gil();
        let callee = jitcode("build_time_callee", Some(7));
        build_jitcode_registry(&[], dispatch_calling(&[callee]));
    }

    /// A portal the build-time table already numbered keeps that number.
    ///
    /// This is the LLBC shape: one lowering pass writes the portal and its
    /// callees into a single table, so the portal arrives already seeded.
    /// Appending it would ask `set_index` to name a second slot for a jitcode
    /// that already names one, which aborts — every such host reached this
    /// function and panicked instead of registering.
    #[test]
    fn a_seeded_dispatch_jitcode_is_adopted_at_the_index_it_names() {
        let _test_gil = crate::test_gil();
        let seed = seed();
        let portal = jitcode_value("mainloop", Some(0));

        let (registry, dispatch) = build_jitcode_registry(&seed, portal);

        assert_eq!(dispatch.index(), 0, "the portal keeps the seed's number");
        assert_eq!(registry.len(), seed.len(), "nothing is appended");
        assert!(
            std::sync::Arc::ptr_eq(&registry[0], &dispatch),
            "`all_jitcodes[jitcode.index] is jitcode` — the driver's portal has \
             to BE the registry entry, not a second object with the same body",
        );
        assert_self_indexed(&registry);
    }

    /// Adoption is keyed on the index the dispatch names, not on it being
    /// first: a table whose driver names a portal in the middle registers the
    /// entry at that position and no other.
    #[test]
    fn a_seeded_dispatch_is_adopted_wherever_the_table_put_it() {
        let _test_gil = crate::test_gil();
        let seed = seed();
        let (registry, dispatch) = build_jitcode_registry(&seed, jitcode_value("add", Some(2)));
        assert_eq!(dispatch.index(), 2);
        assert_eq!(dispatch.name(), "add");
        assert!(std::sync::Arc::ptr_eq(&registry[2], &dispatch));
    }

    /// A build-time portal retains the driver slot the codewriter recorded on
    /// it. The second prepass driver is the first non-coincidental case: a
    /// fresh run-time staticdata table would otherwise allocate slot 0 and try
    /// to overwrite the seed's set-once `jitdriver_sd == 1` relationship.
    #[test]
    fn a_seeded_second_driver_registers_at_its_build_time_descriptor_index() {
        let _test_gil = crate::test_gil();
        let first = jitcode("first_portal", Some(0));
        let second = seeded_portal("second_portal", 1, 1);
        let seed = vec![first, Arc::clone(&second)];
        let mut driver = JitDriver::<RegistryState>::new(2);
        driver.declare_schema(Vec::new(), Vec::new());

        driver.adopt_dispatch_registry(seed, Arc::clone(&second));

        assert_eq!(driver.index(), Some(1));
        assert!(Arc::ptr_eq(
            &driver
                .dispatch_jitcode()
                .expect("registration installs the seeded portal"),
            &second,
        ));
    }

    /// Two graphs claiming one slot is not adoptable: the seed's entry and the
    /// registered portal would be different bodies under one number, and every
    /// `j` operand written against it resolves to whichever the registry holds.
    #[test]
    #[should_panic(expected = "two graphs claim one slot")]
    fn a_seeded_slot_holding_another_graph_is_refused() {
        let _test_gil = crate::test_gil();
        let seed = seed();
        build_jitcode_registry(&seed, jitcode_value("portal", Some(1)));
    }

    /// A name and index are not enough to establish that the registered
    /// dispatch came from the seed's body: the encoder-owned merge-point
    /// offset must identify the same bytecode position as well.
    #[test]
    #[should_panic(expected = "merge-point offset")]
    fn a_same_named_seeded_dispatch_with_a_different_body_is_refused() {
        let _test_gil = crate::test_gil();
        let seed = vec![Arc::new(jitcode_value_with_merge_offset(
            "mainloop",
            Some(0),
            Some(3),
        ))];
        let dispatch = jitcode_value_with_merge_offset("mainloop", Some(0), Some(7));
        build_jitcode_registry(&seed, dispatch);
    }

    /// Name, index, and merge offset can all agree while the bodies do not.
    /// Registration therefore validates the seed entry selected by the
    /// codewriter's indexed object identity, rather than the locator shell the
    /// caller hands over and then drops.
    #[test]
    #[should_panic(expected = "payload slot 0 count 1 disagrees")]
    fn adoption_validates_the_seeded_object_that_it_installs() {
        let _test_gil = crate::test_gil();
        let seeded_core = majit_jitcode::jitcode::JitCode::new("mainloop");
        seeded_core.set_body(majit_jitcode::jitcode::JitCodeBody {
            code: vec![
                majit_jitcode::codewriter::insns::BC_JIT_MERGE_POINT,
                0,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            jit_merge_point_offset: Some(0),
            ..Default::default()
        });
        seeded_core.set_index(0);
        let seed = vec![Arc::new(JitCode::from_canonical(seeded_core))];
        let locator = seeded_portal("mainloop", 0, 0);
        let locator = Arc::try_unwrap(locator).expect("the locator has one owner");
        let (registry, adopted) = build_jitcode_registry(&seed, locator);
        let mut driver = JitDriver::<RegistryState>::new(2);
        driver.declare_schema(Vec::new(), Vec::new());

        driver.adopt_dispatch_registry(registry, adopted);
    }

    /// A dispatch numbered past the end of the seed names the method that
    /// would have supplied the rest of the table.
    #[test]
    #[should_panic(expected = "does not reach")]
    fn a_dispatch_numbered_above_the_seed_names_the_missing_table() {
        let _test_gil = crate::test_gil();
        let seed = seed();
        build_jitcode_registry(&seed, jitcode_value("mainloop", Some(9)));
    }

    /// Adoption drops the caller's copy, so run-time descrs on it would never
    /// be numbered. Refuse rather than lose them.
    #[test]
    #[should_panic(expected = "run-time descrs")]
    fn a_seeded_dispatch_carrying_runtime_callees_is_refused() {
        let _test_gil = crate::test_gil();
        let seed = seed();
        let helper = jitcode("helper", None);
        let mut portal = jitcode_value("mainloop", Some(0));
        portal.exec.descrs = vec![RuntimeBhDescr::JitCode(helper)];
        build_jitcode_registry(&seed, portal);
    }
}
