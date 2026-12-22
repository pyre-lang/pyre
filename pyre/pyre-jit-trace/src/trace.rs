//! Public trace entrypoint for `pyre`'s JIT portal.
//!
//! `trace_bytecode` drives the authoritative full-body walk
//! (`full_body_walk_trace`): the walker-as-tracer that walks the per-CodeObject
//! JitCode body, combining symbolic IR recording
//! with the live virtualizable (`pyjitpl.py` `initialize_virtualizable` /
//! `virtualizable.py` `read_boxes`).  Any location the walk declines
//! re-interprets without JIT (the trait `PyreMetaInterp` interpret loop is
//! retired).

use majit_metainterp::{
    AbortedWalkImage, MetaInterp, MetaInterpStaticData, PendingAbortBlackhole, TraceAction,
    TraceCtx,
};
use pyre_interpreter::CodeObject;
use pyre_interpreter::{locals_w, locals_w_mut};

use crate::state::{PyreMeta, PyreSym, WalkSym};

struct ObjectSlotRoot {
    slot: *mut pyre_object::gc_hook::GCREF,
    registered: bool,
}

impl ObjectSlotRoot {
    fn new(value: &mut pyre_object::PyObjectRef) -> Self {
        let slot = value as *mut pyre_object::PyObjectRef as *mut pyre_object::gc_hook::GCREF;
        let registered = unsafe { pyre_object::gc_hook::try_gc_add_root(slot) };
        Self { slot, registered }
    }
}

impl Drop for ObjectSlotRoot {
    fn drop(&mut self) {
        if self.registered {
            pyre_object::gc_hook::try_gc_remove_root(self.slot);
        }
    }
}

/// Roots every element of an owned `Vec<PyObjectRef>` for the vector's
/// lifetime.  The `Vec` must not be resized while this is alive: the roots are
/// the element addresses, and a realloc would move them.
struct ObjectVecRoot {
    slots: Vec<*mut pyre_object::gc_hook::GCREF>,
}

impl ObjectVecRoot {
    fn new(values: &mut [pyre_object::PyObjectRef]) -> Self {
        let mut slots = Vec::with_capacity(values.len());
        for value in values.iter_mut() {
            let slot = value as *mut pyre_object::PyObjectRef as *mut pyre_object::gc_hook::GCREF;
            if unsafe { pyre_object::gc_hook::try_gc_add_root(slot) } {
                slots.push(slot);
            }
        }
        Self { slots }
    }
}

impl Drop for ObjectVecRoot {
    fn drop(&mut self) {
        for slot in self.slots.drain(..) {
            pyre_object::gc_hook::try_gc_remove_root(slot);
        }
    }
}

/// Roots a stable `i64` slice of frame pointers for `drag_out_root`.
///
/// The slice has to stay put: `push_resume_ref_roots` records its address,
/// and a realloc would leave the collector writing into the freed buffer.
/// Drop pops the registration on return and unwind.
pub struct ResumeRefSliceRoots {
    depth: usize,
}

impl ResumeRefSliceRoots {
    pub fn arm(slots: &mut [i64]) -> Self {
        let depth = majit_gc::shadow_stack::resume_ref_roots_depth();
        if !slots.is_empty() {
            // SAFETY: `slots` is a Rust `Vec` buffer, not a nursery object,
            // and this guard outlives every use of the slice.
            unsafe { majit_gc::shadow_stack::push_resume_ref_roots(slots) };
        }
        Self { depth }
    }
}

impl Drop for ResumeRefSliceRoots {
    fn drop(&mut self) {
        majit_gc::shadow_stack::pop_resume_ref_roots_to(self.depth);
    }
}

/// Rewinds `ROOT_STACK` to the length observed before restore. Keep this
/// alive across the blackhole drive; Drop is `pop_roots` of the restored
/// suffix.
#[must_use]
pub struct LatchedShadowStackRestore {
    saved: usize,
}

impl Drop for LatchedShadowStackRestore {
    fn drop(&mut self) {
        pyre_object::gc_roots::root_scope_close_word(self.saved);
    }
}

/// Push captured slots at absolute indexes `[base, base + len)` so jitcode
/// `shadow_stack_get` matches (`resume.py` `blackhole_from_resumedata`).
/// Slots below `base` stay. `pin_roots` publishes the whole suffix before
/// any forwarding query, so the source slice does not need a second root
/// buffer (`_copy_data_from_miframe` `setarg_r` / `box.getref_base()`).
fn restore_shadow_suffix(
    base: usize,
    slots: &mut [pyre_object::PyObjectRef],
) -> LatchedShadowStackRestore {
    let saved = pyre_object::gc_roots::shadow_stack_len();
    let n = slots.len();
    let target = base.saturating_add(n);
    if saved >= target {
        return LatchedShadowStackRestore { saved };
    }
    while pyre_object::gc_roots::shadow_stack_len() < base {
        let _ = pyre_object::gc_roots::push_shadow_stack_slot(std::ptr::null_mut());
    }
    let start = pyre_object::gc_roots::shadow_stack_len().saturating_sub(base);
    if start < n {
        let _ = pyre_object::gc_roots::pin_roots(&slots[start..]);
    }
    for (i, slot) in slots.iter_mut().enumerate() {
        *slot = pyre_object::gc_roots::shadow_stack_get(base + i);
    }
    LatchedShadowStackRestore { saved }
}

/// Restore a suffix-only encoded image.
/// Host Drop has already truncated to the capture base, so the live length
/// is that base (`resume.py` `blackhole_from_resumedata`).
///
/// Each GCREF word is copied elementwise into a stack buffer so wasm32's
/// 4-byte `PyObjectRef` is not read as an i64, then `pin_roots` publishes
/// the suffix as one livevar set.
#[must_use]
pub fn restore_latched_shadow_stack(slots: &mut [i64]) -> LatchedShadowStackRestore {
    restore_latched_shadow_stack_at(slots, pyre_object::gc_roots::shadow_stack_len())
}

#[must_use]
fn restore_latched_shadow_stack_at(slots: &mut [i64], base: usize) -> LatchedShadowStackRestore {
    let saved = pyre_object::gc_roots::shadow_stack_len();
    let n = slots.len();
    if n == 0 {
        return LatchedShadowStackRestore { saved };
    }
    let target = base.saturating_add(n);
    if saved >= target {
        return LatchedShadowStackRestore { saved };
    }
    const INLINE: usize = 16;
    if n <= INLINE {
        let mut refs = [std::ptr::null_mut(); INLINE];
        for (i, &word) in slots.iter().enumerate() {
            refs[i] = word as pyre_object::PyObjectRef;
        }
        while pyre_object::gc_roots::shadow_stack_len() < base {
            let _ = pyre_object::gc_roots::push_shadow_stack_slot(std::ptr::null_mut());
        }
        let start = pyre_object::gc_roots::shadow_stack_len().saturating_sub(base);
        if start < n {
            let _ = pyre_object::gc_roots::pin_roots(&refs[start..n]);
        }
        for (i, word) in slots.iter_mut().enumerate() {
            *word = pyre_object::gc_roots::shadow_stack_get(base + i) as i64;
        }
        return LatchedShadowStackRestore { saved };
    }
    let mut refs: Vec<pyre_object::PyObjectRef> = slots
        .iter()
        .map(|&word| word as pyre_object::PyObjectRef)
        .collect();
    let restore = restore_shadow_suffix(base, &mut refs);
    for (word, &slot) in slots.iter_mut().zip(refs.iter()) {
        *word = slot as i64;
    }
    restore
}

/// Restore a `PyObjectRef` suffix captured at `base`.
#[must_use]
#[cfg(test)]
pub(crate) fn restore_latched_pyobject_shadow_stack(
    slots: &mut [pyre_object::PyObjectRef],
    base: usize,
) -> LatchedShadowStackRestore {
    restore_shadow_suffix(base, slots)
}

fn copy_forwarded_shadow_stack(shadow_stack: &mut [i64], image_ref_roots: &[i64], start: usize) {
    if shadow_stack.is_empty() {
        return;
    }
    shadow_stack.copy_from_slice(&image_ref_roots[start..start + shadow_stack.len()]);
}

thread_local! {
    /// Which flush leg committed the walk-end flush, recorded so the
    /// per-walk census can name it (the legs differ in what they resume at,
    /// so "committed" alone does not say whether the region re-runs).
    /// See `WalkEndCommitLeg`.
    static WALK_END_COMMIT_LEG: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    /// Set when this walk hands its frame stack to the blackhole (`pyjitpl.py`
    /// `run_blackhole_interp_to_cancel_tracing`: `aborted_tracing`, then
    /// `convert_and_run_from_pyjitpl`); from then on the live frames are the
    /// blackhole's and the walk's boxes are no longer their image.
    static WALK_HANDED_TO_BLACKHOLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// A no-handler exception produced by a committed rebuilt callee.  The
    /// portal consumes it as `LoopResult::Done(Err(..))`; keeping it separate
    /// from `ContinueRunningNormally` mirrors `_exit_frame_with_exception`.
    static WALK_END_PROPAGATED_EXCEPTION: std::cell::RefCell<Option<pyre_interpreter::PyError>> =
        const { std::cell::RefCell::new(None) };
    /// True at portal trace sites that can consume
    /// `WALK_END_PROPAGATED_EXCEPTION`. Bridge tracing leaves this false and
    /// conservatively retains its legacy preflight.
    static WALK_END_PROPAGATE_ALLOWED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Interpreter restart pc for a full-body walk that closes at a JitCode
    /// marker inside a Python opcode. The compiled-loop key stays at the
    /// merge point's green pc, but the interpreter fallback must resume at
    /// the opcode whose entry stack matches the restored live boxes.
    static WALK_END_RESTART_PC: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Walk-end TLS stacked with a nested `compile_and_run_once`.
pub struct ParkedWalkEnd {
    commit_leg: u8,
    propagated_exception: Option<pyre_interpreter::PyError>,
    propagate_allowed: bool,
    restart_pc: Option<usize>,
    handed_to_blackhole: bool,
}

/// Take the outer walk-end TLS so the inner attempt starts clean.
pub fn park_walk_end() {
    let parked = ParkedWalkEnd {
        commit_leg: WALK_END_COMMIT_LEG.with(|c| c.replace(0)),
        propagated_exception: WALK_END_PROPAGATED_EXCEPTION.with(|c| c.borrow_mut().take()),
        propagate_allowed: WALK_END_PROPAGATE_ALLOWED.with(|c| c.replace(false)),
        restart_pc: WALK_END_RESTART_PC.with(|c| c.take()),
        handed_to_blackhole: WALK_HANDED_TO_BLACKHOLE.with(|c| c.replace(false)),
    };
    PARKED_WALK_END_STACK.with(|s| s.borrow_mut().push(parked));
}

/// Restore the outer walk-end TLS after the nested run.
pub fn restore_walk_end() {
    let Some(parked) = PARKED_WALK_END_STACK.with(|s| s.borrow_mut().pop()) else {
        return;
    };
    WALK_END_COMMIT_LEG.with(|c| c.set(parked.commit_leg));
    WALK_END_PROPAGATED_EXCEPTION.with(|c| *c.borrow_mut() = parked.propagated_exception);
    WALK_END_PROPAGATE_ALLOWED.with(|c| c.set(parked.propagate_allowed));
    WALK_END_RESTART_PC.with(|c| c.set(parked.restart_pc));
    WALK_HANDED_TO_BLACKHOLE.with(|c| c.set(parked.handed_to_blackhole));
}

/// True once this walk has handed its live frames to the blackhole.
pub fn walk_handed_to_blackhole() -> bool {
    WALK_HANDED_TO_BLACKHOLE.with(|c| c.get())
}

struct WalkEndRootArea {
    propagated_exception: *const std::cell::RefCell<Option<pyre_interpreter::PyError>>,
    parked_stack: *const std::cell::RefCell<Vec<ParkedWalkEnd>>,
}

thread_local! {
    /// Outer walk-end TLS stacked while a nested `compile_and_run_once` runs.
    /// `park_walk_end` moves the propagated exception out of
    /// `WALK_END_PROPAGATED_EXCEPTION`, so this stack is the collector-visible
    /// owner until `restore_walk_end`.
    static PARKED_WALK_END_STACK: std::cell::RefCell<Vec<ParkedWalkEnd>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Stable addresses for this mutator's walk-end exception carrier and
    /// parked outer-walk stack.
    ///
    /// RPython keeps these values in the translated MIFrame / exception object
    /// graph, which its root walker visits for every mutator
    /// (`rthread.py` `_trace_tlref`). Pyre's trace→portal seam is genuinely
    /// per-thread, but its raw TLS is outside that graph, so the owning
    /// mutator publishes both cell addresses to the collector's STW root-area
    /// registry.
    static WALK_END_ROOT_AREA: WalkEndRootArea = WalkEndRootArea {
        propagated_exception: WALK_END_PROPAGATED_EXCEPTION.with(|value| value as *const _),
        parked_stack: PARKED_WALK_END_STACK.with(|value| value as *const _),
    };
}

/// The flush legs that can commit a walk's end state, in the order they are
/// tried in the epilogue.  Recorded per walk so the census can distinguish
/// them: they resume the interpreter at different pcs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum WalkEndCommitLeg {
    /// Loop-header end flush for a `CloseLoop`/`Terminate` walk.
    LoopHeader = 1,
    /// Force-time escape flush wrote the resume state into the live frame.
    VableEscape = 2,
    /// gh#467 callee-rebuild: resume inside the rebuilt callee frame.
    CalleeRebuild = 4,
    /// Resume at the abort pc itself.
    AbortPc = 5,
    /// Not a flush leg: the portal/CALL_ASSEMBLER `Terminate` no-replay
    /// shortcut.  It keeps the journal like the legs above, but by a different
    /// caller protocol — the caller consumes the walk's concrete result
    /// instead of adopting a resume pc — so it must NOT set the flush
    /// bit [`trace_bytecode`] returns.  Tagged anyway because the census
    /// otherwise reports these walks as `committed=true leg=0`, which reads as
    /// "no leg" when it means "a commit path outside the leg contract".
    TerminateNoReplay = 8,
    /// `SwitchToBlackhole(ABORT_TOO_LONG)`: the post-step MIFrame image was
    /// converted to blackhole frames and run forward, never replayed from the
    /// trace entry.
    TraceTooLong = 9,
    /// A bridge carrier sub-walk stopped on a walker capability gap after
    /// concrete-executing the reconstructed callee: its frames were converted
    /// and run forward instead of the drain rewinding to the guard.
    /// Same stack publication as [`Self::TraceTooLong`] / [`Self::WalkAbort`]:
    /// the paused-CALL OpRef mirror is `_copy_data_from_miframe` of the live
    /// root, so `_run_forever` delivers the callee result into the caller's
    /// pending CALL (`make_result_of_lastop` / `_resume_mainloop`) and runs
    /// the root's remaining body. Publishing the live array instead would
    /// Finish the portal before that body ran.
    CarrierAbort = 10,
    /// An aborting `DispatchError` from the walker capability-gap family
    /// ([`crate::jitcode_dispatch::DispatchError::leaves_complete_image`])
    /// whose mid-opcode MIFrame image was converted to blackhole frames and run
    /// forward.  Same contract as [`Self::TraceTooLong`]; kept a separate leg
    /// so the census can tell a bounded-length abort from a capability gap.
    /// Both legs publish the virtualizable operand stack
    /// (`capture_frame_stack_from_vable`).
    WalkAbort = 11,
    /// `SwitchToBlackhole(ABORT_SEGMENTED_TRACE)`
    /// (`pyjitpl.py _create_segmented_trace_and_blackhole`): the walk cut
    /// itself at a merge point and the image latched before the cut was
    /// converted to blackhole frames and run forward.  Upstream blackholes
    /// here rather than jumping into the segment it just compiled, "because
    /// we are at a really arbitrary place"; single-pass tracing owes the same
    /// forward resume, having already executed everything the segment
    /// records.  The cut refuses unless the image exists, so this leg is
    /// preflighted like [`Self::TraceTooLong`] -- and unconditionally, since
    /// a FOR_ITER consume is exempt from the effect odometer that gates the
    /// too-long half.
    SegmentTrace = 12,
}

fn live_trace_ctx(meta: &mut MetaInterp<PyreMeta>) -> &mut TraceCtx {
    meta.trace_ctx()
        .expect("full-body walk requires live History")
}

/// `pyjitpl.py MetaInterp.run_blackhole_interp_to_cancel_tracing`:
/// `aborted_tracing(stb.reason)` then `convert_and_run_from_pyjitpl`.
/// Drop History so `live_history_mut()` is `None` during the blackhole
/// drive; nested `bound_reached` then flushes nothing.
///
/// `compile_and_run_once` / `handle_guard_failure` close the profiler in
/// `finally` *after* the blackhole. Leave that scope open here so
/// `has_live_metainterp_attempt` still parks leftover driver state for
/// the nested run (pyre's analog of a fresh MetaInterp). The merge_point
/// History-None skip is that `finally`.
///
/// `SegmentTrace` is `pyjitpl.py _create_segmented_trace_and_blackhole`:
/// compile the prefix while History is live, then SwitchToBlackhole,
/// then this abort-and-drive sequence.
fn abort_tracing_before_blackhole_drive(
    meta: &mut MetaInterp<PyreMeta>,
    commit_leg: WalkEndCommitLeg,
) {
    if commit_leg == WalkEndCommitLeg::SegmentTrace {
        meta.compile_segmented_trace_prefix();
    }
    let reason = meta
        .take_pending_abort_reason()
        .unwrap_or_else(|| match commit_leg {
            WalkEndCommitLeg::TraceTooLong => majit_metainterp::counters::ABORT_TOO_LONG,
            WalkEndCommitLeg::SegmentTrace => majit_metainterp::counters::ABORT_SEGMENTED_TRACE,
            WalkEndCommitLeg::VableEscape => majit_metainterp::counters::ABORT_ESCAPE,
            _ => majit_metainterp::counters::ABORT_BRIDGE,
        });
    meta.abort_trace_history(false);
    meta.aborted_tracing(reason);
}

/// Where a committing leg puts the interpreter, relative to the effects the
/// walk already applied.
///
/// Committing does two things at once: it keeps the store journal (instead of
/// rolling it back) AND it hands the caller a resume pc.  Those two must agree,
/// so every leg has to say which side of its applied effects the resume pc
/// falls on.
///
/// Upstream's rule is not "never rewind".  `opimpl_str_guard_value`
/// (`pyjitpl.py`) runs a real `do_residual_call` and then records its
/// guard with `resumepc=orgpc`, an earlier pc; `capture_resumedata` stamps that
/// pc into the frame (`pyjitpl.py`).  What upstream forbids is
/// rewinding past an *effectful* residual, and it decides both the permission
/// and the prohibition STATICALLY — the licence is the codewriter-time
/// `EffectInfo.EF_ELIDABLE_CANNOT_RAISE` registration
/// (`jtransform.py:620-630`), and the ban is by opnum: the four guards that can
/// follow a residual take `after_residual_call`, which pins the resume pc to
/// the POST-call `self.pc` (`pyjitpl.py` → `194-198`).  Upstream's
/// only op counters are profiling-only and gate nothing
/// (`jitprof.py EmptyProfiler.count_ops` is `pass`).
///
/// So this enum discharges an obligation upstream also has, but in a form
/// upstream does not use: a runtime odometer where upstream uses a declared
/// effect class.  That is a tracked deviation, not the end state — the
/// convergence is a static per-callee effect classification.  Separately, the
/// legs that resume the OUTER frame at a CALL (gh#467, gated by #126/#215's
/// missing inner-frame rebuild) have no upstream counterpart at all;
/// `convert_and_run_from_pyjitpl` (`blackhole.py`) gives every frame
/// its own current pc and splices the callee result in PAST the caller's call
/// (`blackhole.py`), which is the [`WalkEndResume::AfterApplied`]
/// shape.
#[derive(Clone, Copy)]
pub(crate) enum WalkEndResume {
    /// The resume pc is the walk terminal: nothing already applied lies ahead
    /// of it, and nothing behind it re-runs.  "Anywhere in the walk" and
    /// "behind the resume point" coincide here, which is why the sticky
    /// unjournaled flags a terminal leg consults are a sufficient gate.
    Terminal,
    /// The resume pc is AHEAD of what the walk applied — a rebuilt callee
    /// resumed at its own abort pc.  Nothing re-runs; committing is what
    /// *keeps* the applied effects, and rolling back would lose them (the
    /// discarded trace was their only carrier).  Needs no effect gate at all,
    /// which is why upstream's version of this leg is unconditional
    /// (`run_blackhole_interp_to_cancel_tracing` ends `assert False`,
    /// `pyjitpl.py`).
    AfterApplied,
}

/// Whether `resume` may be committed — the predicate [`commit_walk_end`]
/// applies.  Exposed separately because a leg whose flush mutates the live
/// frame before it can commit has to consult it FIRST: those flushes have no
/// undo, so declining after one would leave the frame half-adopted.
#[must_use]
pub(crate) fn walk_end_resume_provable(resume: WalkEndResume) -> bool {
    match resume {
        WalkEndResume::Terminal | WalkEndResume::AfterApplied => true,
    }
}

/// Name the path that kept this walk's journal, for the census only.  Every
/// journal-keeping path goes through here so none stays anonymous; the flush
/// legs additionally set the flush bit via [`commit_walk_end`],
/// which is what tells the portal the returned `FrameBox` carries adoptable end
/// state.  A path with a different caller protocol must tag WITHOUT that flag.
#[must_use]
pub(crate) fn record_walk_end_leg(leg: WalkEndCommitLeg, resume: WalkEndResume) -> bool {
    if !walk_end_resume_provable(resume) {
        return false;
    }
    WALK_END_COMMIT_LEG.with(|c| c.set(leg as u8));
    true
}

#[must_use]
pub(crate) fn commit_walk_end(
    flush_committed: &std::cell::Cell<bool>,
    leg: WalkEndCommitLeg,
    resume: WalkEndResume,
) -> bool {
    if !record_walk_end_leg(leg, resume) {
        return false;
    }
    flush_committed.set(true);
    true
}

pub fn take_walk_end_propagated_exception() -> Option<pyre_interpreter::PyError> {
    WALK_END_PROPAGATED_EXCEPTION.with(|c| c.borrow_mut().take())
}

pub fn set_walk_end_propagated_exception(err: pyre_interpreter::PyError) {
    WALK_END_PROPAGATED_EXCEPTION.with(|c| *c.borrow_mut() = Some(err));
}

/// Capture this mutator's raw walk-end carrier address for STW root walking.
pub fn capture_walk_end_root_area() -> *const () {
    WALK_END_ROOT_AREA.with(|area| area as *const _ as *const ())
}

/// Root the no-handler exception parked across the trace→portal boundary until
/// `take_walk_end_propagated_exception` consumes it. Forward its GC refs in
/// place without materialising the lazy-null `exc_object`.
pub fn walk_walk_end_propagated_exception(visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    let data = capture_walk_end_root_area();
    unsafe { walk_walk_end_roots_area(data, visitor) };
}

/// # Safety
/// `data` must come from [`capture_walk_end_root_area`], and the owning
/// mutator must be quiesced when a foreign collector thread calls this.
pub unsafe fn walk_walk_end_roots_area(
    data: *const (),
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    let area = unsafe { &*(data as *const WalkEndRootArea) };
    let exception_cell = unsafe { &*area.propagated_exception };
    // SAFETY: the owner is either synchronously collecting or STW-quiesced;
    // no Rust borrow is live while the collector forwards these raw slots.
    // Every address comes from the registered extra-area `data`, the same
    // ownership `ThreadLocalReference._trace_tlref` (`rthread.py`) gives each
    // mutator's block through `_RPython_ThreadLocals_Enum`.
    let opt = unsafe { &mut *exception_cell.as_ptr() };
    if let Some(err) = opt.as_mut() {
        err.walk_gc_refs(visitor);
    }
    let parked_cell = unsafe { &*area.parked_stack };
    let parked = unsafe { &mut *parked_cell.as_ptr() };
    for parked in parked.iter_mut() {
        if let Some(err) = parked.propagated_exception.as_mut() {
            err.walk_gc_refs(visitor);
        }
    }
}

#[derive(Clone, Copy)]
struct ActiveTrace {
    bundle: *const TraceRootBundle,
}

thread_local! {
    // Current execution-context state only, not a root owner. `bundle` is
    // registered on the owning `TraceRoots` extra area; STW walkers receive
    // the stable `Box<TraceRootBundle>` pointer directly and never read TLS.
    static ACTIVE_TRACE: std::cell::Cell<ActiveTrace> = const {
        std::cell::Cell::new(ActiveTrace {
            bundle: std::ptr::null(),
        })
    };
}

/// Consolidated root bundle for one tracing attempt: the four PyreSym
/// register lists, the two exception cells, and the dynamic stacks of
/// inline-subwalk register banks, register lists and frame states.
///
/// Registering ONE `MutatorExtraAreaGuard` per tracing attempt avoids 6
/// mutator-registry locks on every trace entry and 4 locks + 2 Box allocs
/// on every inline helper call (`InlineRegisterBankGuard` / `InlineFrameStateGuard`).
struct TraceRootBundle {
    owner: majit_metainterp::FrontendResrefOwner,
    register_lists: [crate::jitcode_dispatch::RegisterList; 4],
    /// `None` when the owner's create_sym-armed `exception_roots` already
    /// owns the root (`MetaInterp.last_exc_value`).
    exception_slots: Option<[std::rc::Rc<std::cell::Cell<pyre_object::PyObjectRef>>; 2]>,
    inline_banks: std::cell::RefCell<Vec<Option<crate::jitcode_dispatch::RegisterBank>>>,
    inline_lists: std::cell::RefCell<Vec<Option<crate::jitcode_dispatch::RegisterList>>>,
    inline_states: std::cell::RefCell<Vec<Option<crate::jitcode_dispatch::WalkFrameState>>>,
}

unsafe fn walk_trace_root_bundle(data: *const (), visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    let bundle = unsafe { &*(data as *const TraceRootBundle) };
    for list in &bundle.register_lists {
        list.walk_gc_roots(bundle.owner, visitor);
    }
    for slot in bundle.exception_slots.iter().flatten() {
        walk_exception_cell(slot, visitor);
    }
    for bank in bundle.inline_banks.borrow().iter().flatten() {
        bank.walk_gc_roots(bundle.owner, visitor);
    }
    for list in bundle.inline_lists.borrow().iter().flatten() {
        list.walk_gc_roots(bundle.owner, visitor);
    }
    for state in bundle.inline_states.borrow().iter().flatten() {
        state.walk_gc_roots(bundle.owner, visitor);
    }
}

/// Translated stack roots for a tracing attempt. Nested attempts retain their
/// outer roots without reaching back through a borrowed PyreSym.
/// create_sym-armed `PyreSym.exception_roots` already owns the root
/// (`MetaInterp.last_exc_value`), so TraceRoots plants only for an unarmed
/// owner.
pub struct TraceRoots {
    prev: ActiveTrace,
    // Retire the extra area before releasing the bundle (field drop order).
    _area: majit_gc::shadow_stack::MutatorExtraAreaGuard,
    _bundle: std::rc::Rc<TraceRootBundle>,
}

impl TraceRoots {
    #[cfg(test)]
    pub(crate) fn enter(owner: &PyreSym) -> Self {
        Self::enter_with(owner, majit_metainterp::FrontendResrefOwner::NONE)
    }

    pub(crate) fn enter_with(
        owner: &PyreSym,
        resref: majit_metainterp::FrontendResrefOwner,
    ) -> Self {
        let bundle = std::rc::Rc::new(TraceRootBundle {
            owner: resref,
            register_lists: [
                owner.registers_r.clone(),
                owner.bridge_registers_r.clone(),
                owner.bridge_local_oprefs.clone(),
                owner.bridge_stack_oprefs.clone(),
            ],
            exception_slots: (!owner.exception_roots.is_armed()).then(|| {
                [
                    owner.last_exc_value.clone(),
                    owner.current_exc_value.clone(),
                ]
            }),
            inline_banks: std::cell::RefCell::new(Vec::with_capacity(4)),
            inline_lists: std::cell::RefCell::new(Vec::with_capacity(4)),
            inline_states: std::cell::RefCell::new(Vec::with_capacity(4)),
        });
        let bundle_ptr: *const TraceRootBundle = std::rc::Rc::as_ptr(&bundle);
        let area = unsafe {
            majit_gc::shadow_stack::MutatorExtraAreaGuard::new(
                walk_trace_root_bundle,
                bundle_ptr.cast(),
                "trace_roots",
            )
        };
        let prev = ACTIVE_TRACE.with(|c| c.replace(ActiveTrace { bundle: bundle_ptr }));
        Self {
            prev,
            _area: area,
            _bundle: bundle,
        }
    }
}

impl Drop for TraceRoots {
    fn drop(&mut self) {
        ACTIVE_TRACE.with(|c| c.set(self.prev));
    }
}

/// pyjitpl.py MetaInterp.execute_ll_raised/clear_exception stores the carrier
/// on its owner, where the translated GC reaches it. The native cell keeps
/// that ownership independent of the tracer's exclusive PyreSym borrow.
///
/// `MetaInterp.last_exc_value` is a GC field from `MetaInterp.__init__`.
/// Arm one of these for the whole `PyreSym` lifetime (`create_sym`), not
/// only for `TraceRoots` (`trace_bytecode`): `setup_bridge_sym` /
/// `intern_live_exc` (`history.py` `ConstPtr`) can collect first.
pub(crate) struct ExceptionRoot {
    _area: majit_gc::shadow_stack::MutatorExtraAreaGuard,
    _owner: std::rc::Rc<std::cell::Cell<pyre_object::PyObjectRef>>,
}

impl ExceptionRoot {
    pub(crate) fn new(owner: &std::rc::Rc<std::cell::Cell<pyre_object::PyObjectRef>>) -> Self {
        let area = unsafe {
            // Stable Rc allocation retained until after area retirement.
            majit_gc::shadow_stack::MutatorExtraAreaGuard::new(
                walk_exception_slot,
                std::rc::Rc::as_ptr(owner).cast(),
                "trace_exception",
            )
        };
        Self {
            _area: area,
            _owner: owner.clone(),
        }
    }
}

impl Clone for ExceptionRoot {
    fn clone(&self) -> Self {
        Self::new(&self._owner)
    }
}

/// `PyreSym` is `Clone`; re-plant extra areas for the cloned owner Rcs
/// (`OwnerRoot` does the same). A clone without a registered mutator
/// drops the areas rather than panicking in `register_extra_area`.
#[derive(Default)]
pub(crate) struct ArmedExceptionRoots {
    inner: Option<[ExceptionRoot; 2]>,
}

impl Clone for ArmedExceptionRoots {
    fn clone(&self) -> Self {
        if self.inner.is_none() || !majit_gc::shadow_stack::mutator_is_registered() {
            return Self { inner: None };
        }
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl ArmedExceptionRoots {
    fn is_armed(&self) -> bool {
        self.inner.is_some()
    }

    fn arm(
        last: &std::rc::Rc<std::cell::Cell<pyre_object::PyObjectRef>>,
        current: &std::rc::Rc<std::cell::Cell<pyre_object::PyObjectRef>>,
    ) -> Self {
        Self {
            inner: Some([ExceptionRoot::new(last), ExceptionRoot::new(current)]),
        }
    }
}

/// Root `last_exc_value` / `current_exc_value` for as long as `sym` lives.
///
/// `JitDriver` runs `create_sym` → `initialize_sym` → `setup_bridge_sym`
/// before `trace_bytecode` publishes `TraceRoots`. A `get_current_exception`
/// copy taken in `new_uninit` is otherwise an unrooted nursery word across
/// that window (`intern_live_exc` / `const_ref`).
pub(crate) fn arm_pyresym_exception_roots(sym: &mut crate::state::PyreSym) {
    if sym.exception_roots.is_armed() {
        return;
    }
    if !majit_gc::shadow_stack::mutator_is_registered() {
        return;
    }
    sym.exception_roots = ArmedExceptionRoots::arm(&sym.last_exc_value, &sym.current_exc_value);
}

unsafe fn walk_exception_slot(data: *const (), visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    let slot = unsafe { &*(data as *const std::cell::Cell<pyre_object::PyObjectRef>) };
    walk_exception_cell(slot, visitor);
}

fn walk_exception_cell(
    slot: &std::cell::Cell<pyre_object::PyObjectRef>,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    let p = slot.get();
    if p.is_null() {
        return;
    }
    let mut gcref = majit_ir::GcRef(p as usize);
    visitor(&mut gcref);
    let forwarded = gcref.0 as pyre_object::PyObjectRef;
    slot.set(forwarded);
    // Native exception carriers are oldgen-stable. A minor's bare root visit
    // does not trace their young args/traceback children, so preserve the
    // explicit child traversal of the former active-sym walker.
    unsafe { pyre_interpreter::eval::walk_raw_exception_roots(forwarded, visitor) };
}

/// Root the frame's register list for the lifetime of a sub-walk, including
/// suspension and unwind. Like the translated root of MIFrame.registers_r,
/// publication names the owned list, not the currently selected PyreSym.
///
/// Without a trace in flight this is inert; there are no traced bank roots
/// to publish.
pub(crate) struct InlineRegisterBankGuard {
    bundle: Option<std::rc::Rc<TraceRootBundle>>,
    slot: usize,
}

/// Keep a growable `RegisterList` of live frontend boxes rooted across
/// tracing collections (`walk_trace_root_bundle` -> `walk_frontend_box`),
/// mirroring [`InlineRegisterBankGuard`].
pub(crate) struct InlineRegisterListGuard {
    bundle: Option<std::rc::Rc<TraceRootBundle>>,
    slot: usize,
}

/// Keep the frame's semantic mirrors rooted through both execution and
/// suspension, just like the register bank owned by the same MIFrame.
pub(crate) struct InlineFrameStateGuard {
    bundle: Option<std::rc::Rc<TraceRootBundle>>,
    slot: usize,
}

impl InlineFrameStateGuard {
    pub(crate) fn enter(state: &crate::jitcode_dispatch::WalkFrameState) -> Self {
        let bundle_ptr = ACTIVE_TRACE.with(|c| c.get().bundle);
        if bundle_ptr.is_null() {
            return Self {
                bundle: None,
                slot: 0,
            };
        }
        // SAFETY: `bundle_ptr` came from `Rc::as_ptr` of the enclosing
        // `TraceRoots._bundle`, which is live while `ACTIVE_TRACE` names it.
        let bundle = unsafe {
            std::rc::Rc::increment_strong_count(bundle_ptr);
            std::rc::Rc::from_raw(bundle_ptr)
        };
        let slot = {
            let mut states = bundle.inline_states.borrow_mut();
            let slot = states.len();
            states.push(Some(state.clone()));
            slot
        };
        Self {
            bundle: Some(bundle),
            slot,
        }
    }
}

impl Drop for InlineFrameStateGuard {
    fn drop(&mut self) {
        let Some(bundle) = self.bundle.as_ref() else {
            return;
        };
        let mut states = bundle.inline_states.borrow_mut();
        if let Some(entry) = states.get_mut(self.slot) {
            *entry = None;
        }
        while states.last().is_some_and(Option::is_none) {
            states.pop();
        }
    }
}

impl InlineRegisterBankGuard {
    pub(crate) fn enter(bank: &crate::jitcode_dispatch::RegisterBank) -> Self {
        let bundle_ptr = ACTIVE_TRACE.with(|c| c.get().bundle);
        if bundle_ptr.is_null() || bank.is_empty() {
            return Self {
                bundle: None,
                slot: 0,
            };
        }
        // SAFETY: `bundle_ptr` came from `Rc::as_ptr` of the enclosing
        // `TraceRoots._bundle`, which is live while `ACTIVE_TRACE` names it.
        let bundle = unsafe {
            std::rc::Rc::increment_strong_count(bundle_ptr);
            std::rc::Rc::from_raw(bundle_ptr)
        };
        let slot = {
            let mut banks = bundle.inline_banks.borrow_mut();
            let slot = banks.len();
            banks.push(Some(bank.clone()));
            slot
        };
        Self {
            bundle: Some(bundle),
            slot,
        }
    }
}

impl Drop for InlineRegisterBankGuard {
    fn drop(&mut self) {
        let Some(bundle) = self.bundle.as_ref() else {
            return;
        };
        let mut banks = bundle.inline_banks.borrow_mut();
        if let Some(entry) = banks.get_mut(self.slot) {
            *entry = None;
        }
        while banks.last().is_some_and(Option::is_none) {
            banks.pop();
        }
    }
}

impl InlineRegisterListGuard {
    pub(crate) fn enter(list: &crate::jitcode_dispatch::RegisterList) -> Self {
        let bundle_ptr = ACTIVE_TRACE.with(|c| c.get().bundle);
        if bundle_ptr.is_null() {
            return Self {
                bundle: None,
                slot: 0,
            };
        }
        // SAFETY: `bundle_ptr` came from `Rc::as_ptr` of the enclosing
        // `TraceRoots._bundle`, which is live while `ACTIVE_TRACE` names it.
        let bundle = unsafe {
            std::rc::Rc::increment_strong_count(bundle_ptr);
            std::rc::Rc::from_raw(bundle_ptr)
        };
        let slot = {
            let mut lists = bundle.inline_lists.borrow_mut();
            let slot = lists.len();
            lists.push(Some(list.clone()));
            slot
        };
        Self {
            bundle: Some(bundle),
            slot,
        }
    }
}

impl Drop for InlineRegisterListGuard {
    fn drop(&mut self) {
        let Some(bundle) = self.bundle.as_ref() else {
            return;
        };
        let mut lists = bundle.inline_lists.borrow_mut();
        if let Some(entry) = lists.get_mut(self.slot) {
            *entry = None;
        }
        while lists.last().is_some_and(Option::is_none) {
            lists.pop();
        }
    }
}

pub fn take_walk_end_restart_pc() -> Option<usize> {
    WALK_END_RESTART_PC.with(|c| c.replace(None))
}

/// Copy the walk-accumulated `TraceCtx.reads_module_global` flag into the
/// trace's `PyreMeta.namespace_dependent` at every `trace_bytecode` return
/// path.  This is the sole authority for the finalized value; `build_meta`
/// seeds it `false` at trace start (the walk hasn't run yet) and the
/// entry-bridge fold ORs the live flag mid-walk, so `false` there is the OR
/// identity.  On mid-walk-compile close paths the tracing ctx was already
/// taken, so `trace_ctx()` is `None` and this no-ops exactly as before — the
/// value was folded into the entry bridge's meta by then.
fn finish_trace_namespace_dependency(meta: &mut MetaInterp<PyreMeta>) {
    let namespace_dependent = meta
        .trace_ctx()
        .map(|ctx| ctx.reads_module_global)
        .unwrap_or(false);
    if let Some(trace_meta) = meta.trace_meta_mut() {
        trace_meta.namespace_dependent = namespace_dependent;
    }
}

/// Green keys whose full-body walk deterministically re-reaches a structural
/// walk decline that must skip future walks of the same entry. This set is
/// intentionally narrow: transient walker capability gaps return a plain
/// abort and rely on the normal hotness/abort machinery.
static FBW_DECLINED_KEYS: std::sync::LazyLock<
    majit_gc::rgil::GilCell<std::cell::RefCell<std::collections::HashSet<u64>>>,
> = std::sync::LazyLock::new(|| {
    majit_gc::rgil::GilCell::new(std::cell::RefCell::new(std::collections::HashSet::new()))
});

pub(crate) fn fbw_declined(key: u64) -> bool {
    FBW_DECLINED_KEYS.with(|s| s.borrow().contains(&key))
}

pub(crate) fn fbw_decline(key: u64) {
    FBW_DECLINED_KEYS.with(|s| {
        s.borrow_mut().insert(key);
    });
}

fn p2_drain_abort() -> TraceAction {
    TraceAction::Abort
}

/// `pyjitpl.py` `raise SwitchToBlackhole(ABORT_TOO_LONG)`.
/// `full_body_walk_trace` and the bridge-carrier drain share this signal:
/// `note_root_trace_too_long` already ran `blackhole_if_trace_too_long`'s
/// `find_biggest_function` / `prepare_trace_segmenting` arms, and the
/// driver counts whatever reason this action carries.
fn abort_too_long_action() -> TraceAction {
    TraceAction::SwitchToBlackhole(majit_metainterp::SwitchToBlackhole {
        reason: majit_metainterp::counters::ABORT_TOO_LONG,
        raising_exception: false,
    })
}

/// `pyjitpl.py` `opimpl_jit_force_quasi_immutable` raises
/// `SwitchToBlackhole(ABORT_FORCE_QUASIIMMUT)` after the force ran.
fn abort_force_quasi_immut_action() -> TraceAction {
    TraceAction::SwitchToBlackhole(majit_metainterp::SwitchToBlackhole {
        reason: majit_metainterp::counters::ABORT_FORCE_QUASIIMMUT,
        raising_exception: false,
    })
}

#[derive(Clone, Copy)]
struct MidBodyFlushWords {
    call_py_pc: usize,
    post_call_py_pc: usize,
    callee_py_pc: usize,
}

fn resolve_midbody_flush_words(
    payload: &crate::jitcode_dispatch::MidBodyPayload,
) -> Option<MidBodyFlushWords> {
    let outer = crate::state::pyjitcode_for_jitcode_index(payload.outer_jitcode_index as i32);
    let callee = crate::state::pyjitcode_for_jitcode_index(payload.callee_jitcode_index as i32);
    let outer = outer.filter(|payload| !payload.code_ptr.is_null())?;
    callee.filter(|payload| !payload.code_ptr.is_null())?;
    let call_py_pc = crate::py_coord::resume_py_pc_for_jitcode_word(
        payload.outer_jitcode_index as i32,
        payload.call_jitcode_pc as i32,
    ) as usize;
    // #73 walker-as-tracer: the callee resume py is read from the scalar
    // forward-carried on the MidBodyPayload (`callee_py_pc`, stamped at capture
    // from the same jitcode->py inversion this once performed). The `callee`
    // pjc lookup above stays for its null-code decline (`?`).
    // The midbody callee-rebuild resume path is corpus-cold, so byte-parity
    // rests on encode/resume input identity (same immutable metadata + pc).
    Some(MidBodyFlushWords {
        call_py_pc,
        post_call_py_pc: crate::jitcode_dispatch::skip_python_trivia_forward(
            unsafe { &*outer.code_ptr },
            call_py_pc + 1,
        ),
        callee_py_pc: payload.callee_py_pc,
    })
}

/// Whether the caller's handler for the aborting CALL can be entered from the
/// operand stack this leg can reconstruct.
///
/// `handle_exception` only ever POPS down to the handler's recorded depth
/// (`eval.rs`, `pyopcode.py:151-173`), so restoring the `below` operands the
/// CALL sat on is enough for any handler that wants at most that many.
fn exception_delivery_stack_is_sourceable(
    handler_depth: u32,
    below_len: usize,
    array_len: usize,
    stack_base: usize,
) -> bool {
    handler_depth as usize <= below_len && array_len >= stack_base + below_len + 1
}

/// Why a callee rebuild did not commit — and whether the callee body had
/// already executed when that was decided.
///
/// The distinction is load-bearing, not diagnostic.  After `frame.execute_frame`
/// has run the callee, no rewinding leg may be selected: the callee's effects
/// have no journal undo.  `walk_end_resume_provable` cannot catch it, because
/// the odometer it samples (`FBW_EXECUTED_EFFECT_COUNT`) is walker-side and the
/// plain interpretation inside `execute_frame` never bumps it.
enum MidBodyDecline {
    /// Refused before the callee ran; none of its effects are applied.
    BeforeRun(&'static str),
    /// The callee body already ran.  Its effects are applied and there is no
    /// journal undo for them, so no rewinding leg may be selected.
    AfterRun(&'static str),
}

impl MidBodyDecline {
    fn reason(&self) -> &'static str {
        match self {
            Self::BeforeRun(reason) | Self::AfterRun(reason) => reason,
        }
    }
}

/// Wrapper that names which narrowing kept a rebuild off the CalleeRebuild leg.
fn try_commit_midbody_abort(
    ctx: &TraceCtx,
    cf_addr: usize,
    payload: &crate::jitcode_dispatch::MidBodyPayload,
    words: MidBodyFlushWords,
) -> Result<(), MidBodyDecline> {
    let outcome = try_commit_midbody_abort_inner(ctx, cf_addr, payload, words);
    if let Err(decline) = &outcome
        && crate::jitcode_dispatch::fbw_debug_abort_enabled()
    {
        eprintln!(
            "[fbw-abort-flush] gh#467 callee-rebuild NOT COMMITTED at callee_py_pc={} ({}){}",
            words.callee_py_pc,
            decline.reason(),
            match decline {
                MidBodyDecline::AfterRun(_) => " — callee already ran, no rewinding leg eligible",
                MidBodyDecline::BeforeRun(_) => "",
            },
        );
    }
    outcome
}

fn try_commit_midbody_abort_inner(
    ctx: &TraceCtx,
    cf_addr: usize,
    payload: &crate::jitcode_dispatch::MidBodyPayload,
    words: MidBodyFlushWords,
) -> Result<(), MidBodyDecline> {
    // Read out of a CLONE of the carrier, which the collector does not visit,
    // and everything below here can allocate: root the copy for the whole
    // commit, the way `below_owned` is rooted across the callee's run.
    let mut ctor_instance = payload.constructor_instance;
    let _ctor_instance_root =
        (!ctor_instance.is_null()).then(|| ObjectSlotRoot::new(&mut ctor_instance));
    // An expression-position call sits on top of operands the payload does not
    // record — it counts only the call's own `[callable, null_or_self, args…]`.
    // A non-zero residue below the CALL has no register image here, so the
    // rebuild declines and WalkAbort / `convert_and_run_from_pyjitpl`
    // (`blackhole.py`) continues the live framestack.
    let below = match crate::state::outer_call_operands_below(
        cf_addr,
        words.call_py_pc,
        words.post_call_py_pc,
        payload.call_stack_len,
    ) {
        Some(0) => &[][..],
        Some(_) => {
            return Err(MidBodyDecline::BeforeRun(
                "expression-position call with no reconstructed stack below it",
            ));
        }
        None => {
            return Err(MidBodyDecline::BeforeRun(
                "caller stack depth does not model this call shape",
            ));
        }
    };
    // The callee frame's nursery locals array and a minor collection inside
    // the callee can both move the operands the CALL sat on, so they have to
    // survive as roots rather than as a borrow of the unvisited clone.
    // Re-reading them from the carrier afterwards would work too, but it can
    // fail — and a failure here is `AfterRun`, from which no leg is sound
    // (R8).  Rooting an owned copy cannot fail, which is the point.
    let mut below_owned: Vec<pyre_object::PyObjectRef> = below.to_vec();
    let _below_root = ObjectVecRoot::new(&mut below_owned);
    if !crate::state::can_flush_walk_end_state_after_outer_call(
        ctx,
        cf_addr,
        words.call_py_pc,
        words.post_call_py_pc,
        payload.call_stack_len,
        below,
    ) {
        return Err(MidBodyDecline::BeforeRun(
            "outer call boundary not flushable",
        ));
    }
    let raw = unsafe { pyre_interpreter::w_code_get_ptr(payload.w_code) };
    if raw.is_null() {
        return Err(MidBodyDecline::BeforeRun("null callee code ptr"));
    }
    let code = unsafe { &*raw };
    // Only portal trace sites carry `_exit_frame_with_exception` out of the
    // walk.  Without that licence a raise from the rebuilt callee has nowhere
    // to go, and by then the body has already run — `MidBodyDecline::AfterRun`,
    // from which no rewinding leg is sound (R8).
    //
    // The former preflight admitted a licence-less site whose callee had an
    // empty exception table and an effect-free post-marker region.  Neither
    // implies the body cannot RAISE: a callee with no handler still
    // propagates, so that pair could admit a rebuild that then stranded an
    // effectful Err.  Requiring the licence up front makes the post-run raise
    // unreachable instead of merely unlikely.  Instrumented over
    // pyre/bench/synth, the admitting branch was taken 0 times, so this costs
    // no measured coverage.
    if !WALK_END_PROPAGATE_ALLOWED.with(|c| c.get()) {
        return Err(MidBodyDecline::BeforeRun("no propagate licence"));
    }
    if cf_addr == 0 {
        return Err(MidBodyDecline::BeforeRun("no live caller frame"));
    }
    let ec =
        pyre_interpreter::call::getexecutioncontext() as *mut pyre_interpreter::PyExecutionContext;
    if ec.is_null() {
        return Err(MidBodyDecline::BeforeRun("null execution context"));
    }
    let outer = unsafe { &mut *(cf_addr as *mut pyre_interpreter::PyFrame) };
    let outer_stack_base = outer.stack_base();
    let outer_code = unsafe { &*pyre_interpreter::pyframe_get_pycode(outer) };
    let outer_handler = pyre_interpreter::pycode::lookup_exceptiontable(
        &outer_code.exceptiontable,
        (words.call_py_pc as u32) * 2,
    );
    {
        // This specialization reconstructs only the exact empty
        // operand-stack level used by statement-position calls. A handler
        // preserving any operand below the call remains on legacy replay.
        if let Some((_target, depth, _lasti)) = outer_handler {
            if !exception_delivery_stack_is_sourceable(
                depth,
                below.len(),
                locals_w!(outer).as_slice().len(),
                outer_stack_base,
            ) {
                return Err(MidBodyDecline::BeforeRun(
                    "caller handler wants more operands than the call sat on",
                ));
            }
        }
        // Materialize every outer local before the rebuilt callee can run.
        // `can_flush_walk_end_state_after_outer_call` already proved all
        // shadow entries sourceable, so no post-effect decline remains.
        if !crate::state::write_back_outer_locals(ctx, cf_addr) {
            return Err(MidBodyDecline::BeforeRun(
                "an outer local is not sourceable",
            ));
        }
    }
    let mut w_code = payload.w_code;
    let mut w_globals = payload.w_globals;
    let _w_code_root = ObjectSlotRoot::new(&mut w_code);
    let _w_globals_root = ObjectSlotRoot::new(&mut w_globals);
    // No positional seed: `baseobjspace.py createframe` leaves locals
    // `[None] * size`; every varname slot is rewritten from `live_locals`
    // just below.
    let frame = match pyre_interpreter::PyFrame::try_new_for_call_with_closure_and_globals_obj(
        w_code as *const (),
        w_globals,
        ec,
        pyre_object::PY_NULL,
        pyre_interpreter::pyframe::FrameLocalsArrayAllocation::NurseryGc,
    ) {
        Ok(frame) => frame,
        Err(err) => {
            set_walk_end_propagated_exception(err);
            return Err(MidBodyDecline::BeforeRun("callee frame allocation failed"));
        }
    };
    let mut frame = match pyre_interpreter::pyframe::FrameBox::new(frame) {
        Ok(frame) => frame,
        Err(err) => {
            set_walk_end_propagated_exception(err);
            return Err(MidBodyDecline::BeforeRun("callee frame allocation failed"));
        }
    };
    frame.fix_array_ptrs();
    // `FrameBox::owner_root` already keeps the frame; this pin is the
    // `shadowstack.py` `push_roots` livevar `Function.call_args` holds.
    // `pyframe_object_custom_trace` visits `locals_cells_stack_w`.
    let _frame_locals_root = pyre_interpreter::pyframe::FrameLocalsRoot::new(frame.as_mut_ptr());

    let Some(crate::jitcode_dispatch::InlineAbortCarrier::MidBody(current)) =
        crate::jitcode_dispatch::fbw_abort_carrier_clone()
    else {
        return Err(MidBodyDecline::BeforeRun("carrier is no longer a MidBody"));
    };
    if current.live_locals.len() != code.varnames.len() {
        return Err(MidBodyDecline::BeforeRun(
            "live_locals length does not match varnames",
        ));
    }
    for slot in 0..code.varnames.len() {
        locals_w_mut!(frame).set_ref(slot, pyre_object::PY_NULL);
    }
    // `_copy_data_from_miframe` restores Ref registers before any scalar
    // boxing allocation; once installed, the rooted frame array owns them.
    for (slot, value) in current.live_locals.iter().enumerate() {
        if let Some(crate::state::ConcreteValue::Ref(value)) = value {
            locals_w_mut!(frame).set_ref(slot, *value);
        }
    }
    let stack_base = code.varnames.len() + pyre_interpreter::pyframe::ncells(code);
    for (rel, value) in current.live_stack.iter().enumerate() {
        let crate::state::ConcreteValue::Ref(value) = value else {
            return Err(MidBodyDecline::BeforeRun("live stack slot is not a Ref"));
        };
        locals_w_mut!(frame).set_ref(stack_base + rel, *value);
    }
    // `PyFrame.__init__` creates this as a fresh nursery array.  The barrier
    // helper is harmless for that case and still covers the old-gen spill arm
    // if a full nursery made `malloc_fast` reserve the block there.
    crate::state::frame_array_write_barrier(
        frame.as_mut_ptr() as *mut u8,
        locals_w_mut!(frame) as *mut _,
    );
    for (slot, value) in current.live_locals.iter().enumerate() {
        crate::state::frame_array_write_barrier(
            frame.as_mut_ptr() as *mut u8,
            locals_w_mut!(frame) as *mut _,
        );
        // The loop above already stored each `Ref` into the rooted array.
        // Boxing an `Int` collects; writing `*value` afterwards plants the
        // from-space address over the forwarded slot.
        let Some(word) = (match value {
            Some(crate::state::ConcreteValue::Ref(_)) => None,
            None => Some(pyre_object::PY_NULL),
            Some(crate::state::ConcreteValue::Int(value)) => Some(pyre_object::w_int_new(*value)),
            Some(crate::state::ConcreteValue::Float(value)) => {
                Some(pyre_object::floatobject::w_float_new(*value))
            }
            Some(crate::state::ConcreteValue::Null | crate::state::ConcreteValue::Bool(_)) => {
                return Err(MidBodyDecline::BeforeRun("live local is Null/Bool"));
            }
        }) else {
            continue;
        };
        locals_w_mut!(frame).set_ref(slot, word);
    }
    crate::state::frame_array_write_barrier(
        frame.as_mut_ptr() as *mut u8,
        locals_w_mut!(frame) as *mut _,
    );
    frame.valuestackdepth = stack_base + current.live_stack.len();
    frame.last_instr = words.callee_py_pc as isize - 1;
    // The callee can collect, and the handled exception is restored on the
    // error arm, so the saved word is a GC root (forwarded in place).
    // `ObjectSlotRoot::new` that does not register (no GC hook) leaves
    // behaviour unchanged.
    let mut sys_exc_value_pre = unsafe { (*ec).sys_exc_value() };
    let _sys_exc_value_pre_root = ObjectSlotRoot::new(&mut sys_exc_value_pre);
    // Everything between the preflight above and here — the callee frame
    // allocation, the local writes, the Int/Float boxing — can allocate and
    // therefore collect.  Re-verify immediately before the point of no return
    // so the only window left is the callee's own execution.
    if !crate::state::can_flush_walk_end_state_after_outer_call(
        ctx,
        cf_addr,
        words.call_py_pc,
        words.post_call_py_pc,
        current.call_stack_len,
        &below_owned,
    ) {
        return Err(MidBodyDecline::BeforeRun(
            "outer call boundary stopped being flushable during the rebuild",
        ));
    }
    // A re-entrant trace started inside the rebuilt callee would call
    // `fbw_store_journal_reset`, which clears the abort carrier, the executed
    // effect odometer and every store journal — i.e. exactly the outer walk
    // state this commit depends on.  Worse than losing it: a reset odometer
    // reads back as 0, which `walk_end_resume_provable` can mistake for "no
    // effects since the latch" and treat as proof.  The residual path already
    // suspends continuation across user code for the same reason
    // (`residual_call.rs`); the rebuilt callee is that same situation.
    let ran = {
        let _suspend = majit_metainterp::TraceContinuationSuspendGuard::enter(ctx);
        frame.execute_frame(None)
    };
    // `type_descr_call_impl`'s tail, which this leg has no frame for: discard
    // `__init__`'s result, raise unless it was `None`, and hand the caller the
    // instance.  The recording path substitutes it at the CALL
    // (`inline_call.rs`) and `crate::ctor_continuation` plays the same tail for
    // the blackhole resume; the rebuild resumes the callee directly on the
    // caller, so the caller would otherwise receive `__init__`'s `None`.
    let ran = match ran {
        Ok(retval) if !ctor_instance.is_null() => {
            pyre_interpreter::call::check_init_returned_none(retval).map(|()| ctor_instance)
        }
        other => other,
    };
    let below_now = &below_owned[..];
    match ran {
        Ok(mut retval) => {
            crate::jitcode_dispatch::fbw_abort_carrier_set_return(retval);
            let _retval_root = ObjectSlotRoot::new(&mut retval);
            // The callee has already RUN, so this is the last `AfterRun` a
            // caller could still hit.  Its whole precondition was verified
            // immediately before `execute_frame` and `below` is rooted across
            // it, so a false here means an invariant broke during the callee —
            // not an ordinary decline.  Make that loud where it is safe to be.
            if crate::state::flush_walk_end_state_after_outer_call(
                ctx,
                cf_addr,
                words.call_py_pc,
                words.post_call_py_pc,
                current.call_stack_len,
                below_now,
                retval,
            ) {
                Ok(())
            } else {
                debug_assert!(
                    false,
                    "post-call flush declined after the callee ran, though its \
                     precondition held immediately before `execute_frame`",
                );
                Err(MidBodyDecline::AfterRun(
                    "post-call caller flush declined AFTER the callee ran",
                ))
            }
        }
        Err(mut operr) => {
            // `_resume_mainloop(current_exc)` returns the exception to the
            // caller frame. Restore the caller's pre-CALL handled-exception
            // state first; PUSH_EXC_INFO/POP_EXCEPT will manage it from the
            // selected handler onward.
            unsafe { (*ec).set_sys_exc_info(sys_exc_value_pre) };
            // No licence check here any more: the preflight above refuses a
            // licence-less site outright, so a raise reaching this point always
            // has somewhere to go.  That is what makes this arm infallible —
            // it was the one `AfterRun` that a caller could actually provoke.
            let outer = unsafe { &mut *(cf_addr as *mut pyre_interpreter::PyFrame) };
            // The handler unwinds from the operand level the CALL raised at,
            // which for an expression-position call is not the empty one.
            let arr_ptr = locals_w_mut!(outer) as *mut _;
            for (i, &value) in below_now.iter().enumerate() {
                locals_w_mut!(outer).set_ref(outer_stack_base + i, value);
            }
            crate::state::frame_array_write_barrier(cf_addr as *mut u8, arr_ptr);
            outer.last_instr = words.call_py_pc as isize;
            outer.valuestackdepth = outer_stack_base + below_now.len();
            let next_instr = pyre_interpreter::eval::handle_exception(outer, &mut operr);
            if next_instr >= 0 {
                outer.last_instr = next_instr as isize - 1;
            } else {
                WALK_END_PROPAGATED_EXCEPTION.with(|c| *c.borrow_mut() = Some(operr));
            }
            Ok(())
        }
    }
}

#[cfg(test)]
fn start_pc_is_loop_header(code: &pyre_interpreter::CodeObject, start_pc: usize) -> bool {
    use pyre_interpreter::Instruction as I;
    let mut arg_state = pyre_interpreter::OpArgState::default();
    for (pc, unit) in code.instructions.iter().copied().enumerate() {
        let (instr, op_arg) = arg_state.get(unit);
        let delta = match instr {
            I::JumpBackward { delta } | I::JumpBackwardNoInterrupt { delta } => delta,
            _ => continue,
        };
        if pyre_interpreter::jump_target_backward_decoded(code, pc + 1, delta, op_arg) == start_pc {
            return true;
        }
    }
    false
}

/// Process-startup debug state, read once.
fn dump_perfn_jitcode_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PYRE_DUMP_PERFN_JITCODE").is_some())
}

fn walk_perfn_jitcode_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PYRE_WALK_PERFN_JITCODE").is_some())
}

fn fbw_census_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PYRE_FBW_CENSUS").is_some())
}

/// `Debug` text of `value` up to the first `(`, `{` or space: the variant
/// name `fbw_diag::record` keeps. Formatting stops at that character
/// instead of writing the payload and truncating it.
fn debug_variant_name(value: &dyn std::fmt::Debug) -> String {
    struct Writer(String);
    impl std::fmt::Write for Writer {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            if let Some(at) = s.find(|c: char| matches!(c, '(' | '{' | ' ')) {
                self.0.push_str(&s[..at]);
                Err(std::fmt::Error)
            } else {
                self.0.push_str(s);
                Ok(())
            }
        }
    }
    let mut w = Writer(String::new());
    let _ = std::fmt::write(&mut w, format_args!("{value:?}"));
    w.0
}

/// Trace an entire loop body starting at `start_pc`.
///
/// Drives the authoritative full-body walk (`full_body_walk_trace`): the
/// walker walks the per-CodeObject JitCode body, recording symbolic IR against
/// the live virtualizable (`initialize_virtualizable` / `read_boxes`).  A
/// location the walk declines re-interprets without JIT (the trait
/// `PyreMetaInterp` interpret loop is retired).
///
/// A portal walk (`!TraceCtx.is_bridge_trace`) publishes the abort image
/// onto the aborting `MetaInterp`; a bridge walk drives in place.
pub fn trace_bytecode<Sym: WalkSym>(
    meta: &mut MetaInterp<PyreMeta>,
    sym: &mut Sym,
    _code: &CodeObject,
    start_pc: usize,
    concrete_frame: pyre_interpreter::pyframe::FrameBox,
    live_frame_addr: usize,
    allow_propagate_out: bool,
    prepare_resume_from_failure: bool,
) -> (TraceAction, bool) {
    // A fresh cell: a prior trace on this thread cannot leak into this
    // adoption decision. [`trace_bytecode`] returns it with the action.
    let flush_committed = std::cell::Cell::new(false);
    WALK_END_COMMIT_LEG.with(|c| c.set(0));
    WALK_HANDED_TO_BLACKHOLE.with(|c| c.set(false));
    WALK_END_PROPAGATED_EXCEPTION.with(|c| *c.borrow_mut() = None);
    WALK_END_PROPAGATE_ALLOWED.with(|c| c.set(allow_propagate_out));
    WALK_END_RESTART_PC.with(|c| c.set(None));
    // Drop any escape-flush undo a prior attempt failed to consume:
    // "oldest capture wins" is only correct WITHIN one walk attempt — a
    // leftover here would restore wrong-generation locals onto a frame many
    // iterations ahead.
    crate::jitcode_dispatch::discard_escape_flush_undo();
    // And the record of a frame an earlier walk forced without writing, so it
    // cannot decline this walk's blackhole adopt.
    crate::jitcode_dispatch::reset_unflushed_escaped_callee();
    // `TraceCtx.reads_module_global` needs no reset here: a fresh TraceCtx is
    // built per trace (zero-init `false`), unlike the walk-end TLS flags above.
    // Likewise clear any no-replay finish payload a prior trace left
    // unconsumed. The full-body walk re-clears this in `run_perfn_walk`.
    crate::jitcode_dispatch::fbw_finish_payload_reset();
    // Likewise drop any cross-frame-resume abort request a prior aborted
    // trace left unconsumed.
    let _ = crate::state::take_trace_abort_requested();

    // Root this attempt's owned lists and exception slots through every exit,
    // including nested attempts and unwind, without publishing a PyreSym borrow.
    let _trace_roots =
        sym.enter_trace_roots(majit_metainterp::FrontendResrefOwner::from_metainterp(meta));

    let ctx = live_trace_ctx(meta);
    // A multi-frame bridge carrier overrides the trace-start
    // pc with the OUTERMOST (`frames[0]`) resume pc. The passed `start_pc` is
    // the INNERMOST frame's pc (`decode_and_restore_guard_failure` returns
    // `jit_state.next_instr()`), which belongs to the deepest reconstructed
    // callee — NOT the root. The dedicated carrier walker below starts from
    // the root pc and reconstructs the in-flight inline frames.
    let carrier = ctx.take_bridge_inline_carrier();
    // The carrier just left `walk_active_trace_refs`. Publish its ref
    // copies onto recorder cells before `init_symbolic` can collect.
    if let Some(ref carrier) = carrier {
        crate::state::publish_carrier_recipe_refs(ctx, carrier);
    }
    let start_pc = if let Some(ref c) = carrier {
        c.root_pc
    } else {
        start_pc
    };
    let lasti_pc = if let Some(ref c) = carrier {
        crate::py_coord::resume_py_pc_for_jitcode_word(c.root_jitcode_index, c.root_pc as i32)
            as usize
    } else {
        start_pc
    };
    // `pyjitpl.py MetaInterp._interpret`: the walker is the sole tracer and
    // runs over the live virtualizable (`FrameBox::pin_existing`, or
    // `FrameBox::non_owning` when the collector does not own the frame).
    // STOREs are record-only, and `flush_walk_end_state_to_frame`
    // (`raise_continue_running_normally`) advances the real frame so the
    // interpreter resumes after the walked region.
    //
    // The walk does not stamp `last_instr` here: `pyopcode.py
    // dispatch_bytecode` writes it with a traced `setfield_vable` at each
    // opcode, so the object stays equal to `virtualizable_boxes`
    // (`virtualizable.py check_boxes`).
    // Nursery-born `W_Code` must sit on the extra-area shadow stack
    // before `init_symbolic` intern (`const_ref` of `w_globals` /
    // `id_or_identityhash` / `_allocate_shadow`) and before
    // `make_green_key` (`get_uhash`). Re-read from the slot after every
    // collecting call (`gctransform/shadowstack.py` `push_roots`).
    // Extra-area, not `GreenRefPin`: a walk-duration `majit_gc` pin
    // `pop_to(save)` would truncate later `ExportedState` slots
    // (`unroll.py` `root_all_gcrefs` / `refresh_from_gc`).
    let _trace_code_roots = pyre_object::gc_roots::push_roots();
    let trace_code_slot =
        _trace_code_roots.pin_roots(&[concrete_frame.pycode as pyre_object::PyObjectRef]);
    // Read-only diagnostic: `PYRE_DUMP_PERFN_JITCODE=1` dumps the
    // per-CodeObject JitCode body — the byte stream the walker-as-tracer walks
    // so that `miframe.pc == jitcode_pc`.
    if dump_perfn_jitcode_enabled() {
        dump_perfn_jitcode_for_trace(
            pyre_object::gc_roots::shadow_stack_get(trace_code_slot) as *const (),
            lasti_pc,
        );
    }
    let cf_addr = &*concrete_frame as *const pyre_interpreter::pyframe::PyFrame as usize;
    // `concrete_frame` is the live virtualizable (`FrameBox::pin_existing`
    // / `FrameBox::non_owning`). Publish it before `init_symbolic` so
    // `seed_virtualizable_boxes` bakes the root identity against this
    // same object (`initialize_virtualizable` / `read_boxes`).
    sym.set_live_vable_frame_addr(live_frame_addr);
    // pyjitpl.py MIFrame.__init__: sym fields populated once at frame
    // construction. Callee (inline) frames are set up by `inline_call.rs`'s
    // `setup_call` port and don't call init_symbolic; this path
    // handles the root frame push.
    sym.init_symbolic(ctx, cf_addr);
    // `prepare_resume_from_failure` (`pyjitpl.py`): one-time copy of
    // `cpu.grab_exc_value(deadframe)` onto walker `last_exc_value`. Runs
    // on the first segment only (`prepare_resume_from_failure` precedes
    // `interpret()`; later merge-point segments keep the walker's
    // `last_exc_value`). Both the live-frame walk and the carrier walk
    // start after this call.
    if prepare_resume_from_failure {
        crate::jitcode_dispatch::seed_standing_exception_for_walk(sym, ctx);
    }
    // `init_symbolic` and the standing-exception seed can collect; read the
    // frame back from `concrete_frame`'s root before the walks take it.
    let cf_addr = &*concrete_frame as *const pyre_interpreter::pyframe::PyFrame as usize;
    if ctx.is_bridge_trace && ctx.has_virtualizable_boxes() {
        // `resume.py rebuild_from_resumedata` restores the root virtualizable
        // independently of each MIFrame's resume PC. The interpreter handoff
        // can publish an innermost PC on the live frame; bind this recording
        // copy to the decoded root boxes before resuming the caller. Copying
        // only its resume PC leaves last_instr disagreeing with those boxes.
        ctx.set_virtualizable_heap_ptr(cf_addr as *const u8);
        ctx.synchronize_virtualizable();
    }
    // Portal traces record `eval_loop_jit_portal` on every resume section.
    // FBW `init_symbolic` then attaches the runtime per-CodeObject jitcode.
    // Those are different numbering spaces; walking one body's pc against
    // the other is how `select_recipe_entry` later yields NoCalleeEntry.
    // Decline to the blackhole instead of panicking — the orthodox resume
    // is `rebuild_from_resumedata` + `MetaInterp::interpret`, not FBW.
    if let Some(ref carrier) = carrier {
        let attached = unsafe { (*sym.jitcode()).index as i32 };
        if attached != carrier.root_jitcode_index {
            crate::jitcode_dispatch::census_record("P2Drain::PortalVsPerfnJitcode");
            return (majit_metainterp::TraceAction::Abort, false);
        }
    }
    // Issue #215 item 2: drive the multiframe bridge-carrier resume via the
    // full-body walker (reconstruct the in-flight callee framestack + walk
    // innermost-first) instead of aborting to a no-JIT re-interpret below.
    if let Some(ref carrier) = carrier {
        // Reconstruct the in-flight callee framestack and drive it
        // innermost-first via the drain sub-walk, which compiles the N-deep
        // carrier (recipes 1..=7) or cleanly deopts to the blackhole.
        let action = drive_bridge_carrier_walk(
            meta,
            &flush_committed,
            sym,
            trace_code_slot,
            start_pc,
            cf_addr,
            carrier,
        );
        finish_trace_namespace_dependency(meta);
        return (action, flush_committed.get());
    }
    // Gated diagnostic: `PYRE_WALK_PERFN_JITCODE=1` attempts to walk the
    // per-CodeObject JitCode body via `dispatch_via_miframe` from the resume
    // entry pc, logs how far the symbolic walk gets (terminator outcome vs
    // first `DispatchError` stop), then aborts the trace.  Default-off → zero
    // production change.
    // The generic probe is gated on `carrier.is_none()` because multi-frame
    // bridge resumes are handled by the dedicated carrier walkers above.
    if carrier.is_none() && walk_perfn_jitcode_enabled() {
        probe_walk_perfn_jitcode(
            meta,
            sym,
            pyre_object::gc_roots::shadow_stack_get(trace_code_slot) as *const (),
            start_pc,
            cf_addr,
        );
        finish_trace_namespace_dependency(meta);
        return (TraceAction::Abort, false);
    }
    // The per-CodeObject JitCode body is traced via the authoritative
    // full-body walk — the walker-as-tracer path that makes
    // `miframe.pc == jitcode_pc`.
    //
    // A green key in `FBW_DECLINED_KEYS` had a prior walk fail on a
    // structural walker limitation (the recurring error classes in
    // `full_body_walk_trace`).  `FBW_DECLINED_KEYS` is insert/contains only,
    // so the decline is permanent for this process: retraces bypass the
    // walker and the key re-interprets without JIT instead of being
    // permanently blacklisted (`DONT_TRACE_HERE`).
    if carrier.is_none()
        && !fbw_declined(crate::driver::make_green_key(
            pyre_object::gc_roots::shadow_stack_get(trace_code_slot) as *const (),
            start_pc,
            concrete_frame.get_is_being_profiled(),
        ))
    {
        let action = full_body_walk_trace(
            meta,
            &flush_committed,
            sym,
            pyre_object::gc_roots::shadow_stack_get(trace_code_slot) as *const (),
            start_pc,
            cf_addr,
            WalkJournals::Reset,
            None,
            _trace_code_roots.base(),
        );
        finish_trace_namespace_dependency(meta);
        return (action, flush_committed.get());
    }
    // Any path the walker did not trace above re-interprets without JIT for
    // this key. The location stays trace-eligible (no `DONT_TRACE_HERE`).
    crate::jitcode_dispatch::census_record("Trait::DeclinedAbort");
    let action = TraceAction::Decline;
    finish_trace_namespace_dependency(meta);
    (action, flush_committed.get())
}

/// Read-only walker-as-tracer diagnostic probe.
///
/// Attempts to walk the per-CodeObject JitCode body via
/// [`crate::jitcode_dispatch::dispatch_via_miframe`] from the resume
/// entry pc and logs how far the symbolic walk
/// gets: a terminator outcome (`Finish` / `CloseLoop` / `SubReturn`)
/// or the first `DispatchError` stop with its pc.
///
/// Diagnostic-only: the caller aborts the trace immediately after this
/// returns, so any IR / merge-point / heap-cache mutation the walk
/// records is discarded with the aborted trace.  The recorder is also
/// rolled back via `cut_trace` to keep the discarded trace tidy.
///
/// Purpose: with walk-capability gaps #1/#2/#3 closed (decode table +
/// vable array ops + jit_merge_point/last_exception/abort handlers),
/// this surfaces the next blocker for the full-body walk — the Path A
/// payload-seeding gap (an op reading a register slot the entry never
/// seeded, e.g. a `goto_if_not` over a non-concrete Int produced by an
/// unfolded `residual_call`).
///
/// Operand layout `cIRFIRF` / `iIRFIRF`: opcode + jdindex byte, then six
/// count-prefixed register lists `gi, gr, gf, ri, rr, rf`.
fn decode_jit_merge_point_reg_lists(code: &[u8], mp_pc: usize) -> Option<[Vec<u8>; 6]> {
    let mut cursor = mp_pc + 1 + 1; // opcode byte + jdindex (`c` or `i`)
    let mut lists: [Vec<u8>; 6] = Default::default();
    for slot in lists.iter_mut() {
        let count = *code.get(cursor)? as usize;
        cursor += 1;
        for _ in 0..count {
            slot.push(*code.get(cursor)?);
            cursor += 1;
        }
    }
    Some(lists)
}

/// Decode the loop-header `jit_merge_point` that governs a bridge resume
/// coordinate and return its red-ref (`rr`) register list.
///
/// These name the jitcode register colors the loop body reads its
/// frame/ec (`rr`) from.  A mid-loop walk entering PAST the merge point
/// never executes it, so those colors are left `OpRef::NONE` unless
/// explicitly seeded.  The merge point's greens (`next_instr`, and
/// `pycode`, the `PyFrame.dispatch` argument) are Constants of this
/// per-code JitCode, populated by `copy_constants`.
///
/// Returns `None` when no preceding merge point exists (straight-line
/// resume) or the operand stream is truncated.
///
/// A body-guard bridge enters past its loop's merge point, so the governing
/// op is the last merge point at or before `entry`. Main traces enter past
/// the header merge too but seed from the sidecar through
/// `static_entry_merge_point_green_regs`; this helper stays bridge-only.
pub(crate) fn bridge_resume_merge_point_regs(
    code: &[u8],
    scan: &crate::pyjitcode::LoopScanIndex,
    entry: usize,
) -> Option<Vec<u8>> {
    let mp_pc = scan
        .merge_point_at_or_before(entry)
        .or_else(|| scan.merge_point_at_or_after(entry))?;
    let [_gi, _gr, _gf, _ri, rr, _rf] = decode_jit_merge_point_reg_lists(code, mp_pc)?;
    Some(rr)
}

/// Int-green colors `gi` = `[next_instr, is_being_profiled]` of the
/// `jit_merge_point` at `mp_pc` (`portal_jit_merge_point_graph_args`).
pub(crate) fn merge_point_int_green_regs(code: &[u8], mp_pc: usize) -> Option<Vec<u8>> {
    let [gi, _gr, _gf, _ri, _rr, _rf] = decode_jit_merge_point_reg_lists(code, mp_pc)?;
    Some(gi)
}

/// `warmspot.py WarmRunnerDesc.split_graph_and_record_jitdriver` starts the
/// portal graph at `support.split_before_jit_merge_point`: the merge itself,
/// after the dispatch's `get_is_being_profiled` diamond. The static sidecar
/// can name the diamond's first non-live operation, not just a live marker.
pub(crate) fn static_entry_merge_point(
    code: &[u8],
    scan: &crate::pyjitcode::LoopScanIndex,
    entry: usize,
) -> Option<crate::jitcode_runtime::DecodedOp> {
    crate::jitcode_runtime::decode_op_at(code, scan.merge_point_at_or_after(entry)?)
}

/// Decode the first source `jit_merge_point` at or after a static sidecar
/// entry and return its Int-green register colors.
///
/// RPython starts `_compile_and_run_once` with the concrete green arguments
/// that selected the warm-state cell, and `initialize_state_from_start`
/// hands them to the root MIFrame's registers. A source-translated marker
/// entry must make the Int greens available even when the pre-marker
/// `next_instr` `int_copy` is not on the walked path; `pycode` is a
/// Constant. A green held as a list constant has a color past `num_regs_i`
/// and is populated by `copy_constants` instead. The sidecar
/// enters before the marker, so forward selection (unlike bridge resume's
/// backward selection) identifies the marker owned by this green entry.

pub(crate) fn static_entry_merge_point_green_regs(
    code: &[u8],
    scan: &crate::pyjitcode::LoopScanIndex,
    entry: usize,
) -> Option<Vec<u8>> {
    merge_point_int_green_regs(code, static_entry_merge_point(code, scan, entry)?.pc)
}

type PerfnWalkResult = Result<
    (crate::jitcode_dispatch::DispatchOutcome, usize),
    crate::jitcode_dispatch::DispatchError,
>;

/// Shared per-CodeObject full-body walk used by both the read-only
/// diagnostic probe ([`probe_walk_perfn_jitcode`], `authoritative=false`,
/// trace discarded) and the production full-body tracer
/// ([`full_body_walk_trace`], `authoritative=true`, trace kept).
///
/// Returns `(entry, code_len, walk_result)` or `None` when the
/// per-CodeObject setup is unavailable.  The caller owns the post-walk
/// disposition: the probe captures a trace position beforehand and
/// `cut_trace`s + logs; the production path maps `walk_result` to a
/// `TraceAction` and keeps the recording.
/// Per-frame jitcode dispatch shared by the root full-body walk
/// ([`run_perfn_walk`]) and the multiframe bridge-carrier drain
/// ([`drive_bridge_carrier_walk`]).  Resolves the five terminal descrs off
/// `MetaInterpStaticData`, builds the per-CodeObject descr pool + sub-jitcode
/// lookup off `pjc.jitcode.exec.descrs`, and runs `dispatch_via_miframe` from
/// `entry` with the caller-seeded register banks.  Returns
/// `(code_len, walk_result)`; `None` when the terminal descrs are unwired.
fn dispatch_perfn_frame<Sym: WalkSym>(
    ctx: &mut TraceCtx,
    sym: &mut Sym,
    orgpc: usize,
    session: &std::cell::RefCell<crate::jitcode_dispatch::WalkSession>,
    pjc: &std::sync::Arc<crate::PyJitCode>,
    entry: usize,
    argboxes_r: &[majit_ir::OpRef],
    argboxes_i: &[majit_ir::OpRef],
    argboxes_f: &[majit_ir::OpRef],
    authoritative: bool,
) -> Option<(usize, PerfnWalkResult)> {
    // The walk records no descr itself — the compile consumer picks the
    // terminator descr from `finish_arg_types` (`pyjitpl.rs
    // done_with_this_frame_descr_from_types`).  Still require the five terminal
    // descrs to be wired on MetaInterpStaticData: a missing one means setup
    // never ran, so a Finish this walk produced would have nothing to compile
    // against.  Log and bail rather than walk into that.
    {
        let sd = ctx.metainterp_sd();
        if sd.done_with_this_frame_descr_void.is_none()
            || sd.done_with_this_frame_descr_int.is_none()
            || sd.done_with_this_frame_descr_ref.is_none()
            || sd.done_with_this_frame_descr_float.is_none()
            || sd.exit_frame_with_exception_descr_ref.is_none()
        {
            eprintln!("[walk-perfn] terminal descrs not wired; skipping walk");
            return None;
        }
    }

    // The per-CodeObject body resolves `d`/`j` descr operands through its OWN
    // pool (`pjc.jitcode.exec.descrs`), adapted once per body and carried on the
    // payload (`sub_descr_pool_for_payload`).
    let (perfn_descr_refs, perfn_descrs, sub_jitcode_lookup) =
        crate::state::sub_descr_pool_for_payload(pjc);

    let code = pjc.jitcode.code.as_slice();
    let code_len = code.len();
    let walk_result = crate::jitcode_dispatch::dispatch_via_miframe(
        ctx,
        sym,
        orgpc,
        session,
        code,
        entry,
        perfn_descr_refs,
        crate::jitcode_dispatch::RawDescrPool::PerFn(perfn_descrs),
        // Authoritative concrete execution: `false` for a read-only probe
        // (trace discarded → re-executing would corrupt live state); `true`
        // for the production full-body tracer (the walk IS the execution).
        authoritative,
        sub_jitcode_lookup,
        true,
        pjc.jitcode.num_regs_r() as usize,
        pjc.jitcode.num_regs_i() as usize,
        pjc.jitcode.num_regs_f() as usize,
        pjc.jitcode.constants_r.as_slice(),
        pjc.jitcode.constants_i.as_slice(),
        pjc.jitcode.constants_f.as_slice(),
        argboxes_r,
        argboxes_i,
        argboxes_f,
    );
    Some((code_len, walk_result))
}

/// Select a reconstructed frame's walk-entry JitCode offset: prefer the
/// guard-carried `jitcode_pc` decoded from the resume frame only when it belongs
/// to the same JitCode body that will drive the walk. Pyre permits multiple
/// JitCode bodies per code object, so the carried offset is invalid in another
/// body's coordinate space. Upstream `resume.py:1050-1051` uses the same
/// snapshot-selected jitcode for frame construction and its PC. A missing
/// carried coordinate declines at the caller before a bridge is published.
fn select_recipe_entry(
    jitcode_index: i32,
    body_index: i32,
    carried_jitcode_pc: i32,
) -> Option<usize> {
    (carried_jitcode_pc != majit_ir::resumedata::NO_JITCODE_PC && jitcode_index == body_index)
        .then(|| crate::state::resolve_bridge_walk_entry_at(jitcode_index, carried_jitcode_pc))
        .flatten()
}

/// The pc and result register of the Ref-returning call that ends at
/// `entry`: `make_result_of_lastop` writes `self.bytecode[self.pc - 1]` in
/// the `_result_argcode` bank, whichever call opcode the frame paused in.
pub(crate) fn ref_call_result_before(code: &[u8], entry: usize) -> Option<(usize, usize)> {
    let op = crate::jitcode_runtime::decoded_ops(code).find(|op| op.next_pc == entry)?;
    if op.result_argcode() != 'r' {
        return None;
    }
    let dst = *code.get(entry.checked_sub(1)?)?;
    Some((op.pc, usize::from(dst)))
}

/// `MIFrame.make_result_of_lastop` pushes a completed call's result at the
/// top of the caller's post-call operand stack.  This semantic slot is
/// independent of the post-regalloc result color.
pub(crate) fn pending_call_result_semantic_slot(
    nlocals: usize,
    post_call_depth: usize,
) -> Option<usize> {
    // A 0 twin is the pre-push count at the CALL. After-residual resume
    // skips `pushvalue`, so dest is TOS (`make_result_of_lastop`).
    post_call_depth
        .max(1)
        .checked_sub(1)
        .and_then(|top| nlocals.checked_add(top))
}

/// Issue #215 item 2: drive a multiframe bridge-carrier resume via
/// the full-body walker instead of aborting to a no-JIT re-interpret.
///
/// The carrier reconstructs the in-flight callee framestack
/// (`rebuild_from_resumedata`, resume.py); each callee is rebuilt as
/// a virtualizable the walker can drive (`setup_reconstructed_callee_frame`),
/// then walked innermost-first via [`dispatch_perfn_frame`], threading each
/// frame's return into its parent before the parent walks, until the root
/// walks forward to a terminator.
///
/// Increment 1 (diagnostic): walk only the DEEPEST reconstructed callee
/// (`recipes` is outermost-first, so the last entry is the guard-failing
/// frame), log the outcome, discard the trace, and abort — validates the
/// reconstructed-frame walk plumbing before result-threading + the root walk
/// are wired. The compile leg is unconditional.
/// Thread a reconstructed callee's `SubReturn` value into the root portal's
/// residual-call result register so the subsequent root walk reads it as the
/// call result at `root_pc`.
///
/// `MIFrame.make_result_of_lastop` writes `registers_{i,r,f}[ord(bytecode[pc-1])]`
/// from the result box type. The call ending at `root_pc` is decoded by
/// `call_result_register_in` (`'i'` / `'r'` / `'f'` / `'v'`).
///
/// A Ref result is always mirrored into `bridge_registers_r` for interior-entry
/// bridge walks, whose Ref-bank seed is color-indexed. Opcode-entry bridge
/// walks rebuild slot-indexed locals and operand-stack values from
/// `bridge_local_oprefs` / `bridge_stack_oprefs`.  RPython's
/// `MIFrame.make_result_of_lastop` puts the return value at the top of the
/// caller's post-call operand stack, so derive that semantic slot from the
/// codewriter's after-residual depth twin.  The result is not a live Variable
/// at this coordinate and therefore need not have a pcdep color→slot entry.
/// Treating its post-regalloc color as a localsplus slot corrupts an unrelated
/// local whenever regalloc coalesces the call result.
///
/// An Int or Float dest is a typed register (`registers_i` / `registers_f`),
/// not an operand-stack slot: `_setup_return_value_i` / `_setup_return_value_f`
/// write only that bank. The post-call valuestackdepth is still published,
/// because the residual consumed its arguments. There is no separate concrete
/// register image on the bridge sym; the injected `OpRef` is the box, matching
/// the Ref arm which stores the result box without a companion concrete write.
///
/// Returns `false` (caller declines the compile) when the register or the
/// post-call depth is unresolved.
fn inject_root_call_result<Sym: WalkSym>(
    sym: &mut Sym,
    root_pc: usize,
    result: majit_ir::OpRef,
) -> bool {
    if sym.jitcode().is_null() {
        return false;
    }
    let payload = unsafe { &(*sym.jitcode()).payload };
    let code = payload.jitcode.code.as_slice();
    // `MIFrame.make_result_of_lastop` writes `code[pc - 1]` of the call the
    // frame paused in; a call op that does not decode leaves no register.
    match crate::jitcode_dispatch::call_result_register_in(code, root_pc) {
        crate::jitcode_dispatch::CallResultRegister::Unknown => false,
        dest => {
            let Some(op) =
                crate::jitcode_runtime::decoded_ops(code).find(|op| op.next_pc == root_pc)
            else {
                return false;
            };
            if op.opname.starts_with("inline_call_") {
                // `MIFrame.make_result_of_lastop` and blackhole
                // `_setup_return_value_i` / `_setup_return_value_r` /
                // `_setup_return_value_f` write only the dest register.
                // `Transformer.handle_regular_call` is always
                // `[inline_call, -live-]`; no Python operand-stack depth is
                // touched for an inline call's return.
                return match dest {
                    crate::jitcode_dispatch::CallResultRegister::Void => true,
                    crate::jitcode_dispatch::CallResultRegister::Reg('r', result_reg) => {
                        if let Some(bridge_regs) = sym.bridge_registers_r_mut().as_mut() {
                            if bridge_regs.len() <= result_reg {
                                bridge_regs.resize(result_reg + 1, majit_ir::OpRef::NONE);
                            }
                            bridge_regs.set(result_reg, result);
                        }
                        true
                    }
                    crate::jitcode_dispatch::CallResultRegister::Reg(
                        bank @ ('i' | 'f'),
                        result_reg,
                    ) => {
                        let regs = if bank == 'i' {
                            sym.registers_i_mut()
                        } else {
                            sym.registers_f_mut()
                        };
                        if regs.len() <= result_reg {
                            regs.resize(result_reg + 1, majit_ir::OpRef::NONE);
                        }
                        regs[result_reg] = result;
                        true
                    }
                    crate::jitcode_dispatch::CallResultRegister::Reg(..)
                    | crate::jitcode_dispatch::CallResultRegister::Unknown => false,
                };
            }
            match dest {
                crate::jitcode_dispatch::CallResultRegister::Void => {
                    // `_setup_return_value_v`: a void helper (list setitem) has no
                    // dest. Publish the post-call depth and continue the root.
                    publish_root_post_call_depth(sym, payload, op.pc)
                }
                crate::jitcode_dispatch::CallResultRegister::Reg('r', result_reg) => {
                    let call_pc = op.pc;
                    let nlocals = sym.nlocals();
                    if let Some(bridge_regs) = sym.bridge_registers_r_mut().as_mut() {
                        if bridge_regs.len() <= result_reg {
                            bridge_regs.resize(result_reg + 1, majit_ir::OpRef::NONE);
                        }
                        bridge_regs.set(result_reg, result);
                    }
                    let Some(post_call_depth) = payload
                        .depth_after_residual_for_jitcode_pc(call_pc)
                        .map(usize::from)
                    else {
                        return false;
                    };
                    // An empty post-call operand stack means the Python operation discards
                    // the result: only the register holds it.
                    match pending_call_result_semantic_slot(nlocals, post_call_depth) {
                        None => {}
                        Some(semantic_result_slot) if semantic_result_slot < nlocals => {
                            if let Some(locals) = sym.bridge_local_oprefs_mut().as_mut() {
                                if locals.len() <= semantic_result_slot {
                                    locals.resize(semantic_result_slot + 1, majit_ir::OpRef::NONE);
                                }
                                locals.set(semantic_result_slot, result);
                            }
                        }
                        Some(semantic_result_slot) => {
                            let slot = semantic_result_slot - nlocals;
                            let bridge = sym.bridge_stack_oprefs_mut().get_or_insert_with(Vec::new);
                            if bridge.len() <= slot {
                                bridge.resize(slot + 1, majit_ir::OpRef::NONE);
                            }
                            bridge.set(slot, result);
                        }
                    }
                    // `MIFrame.make_result_of_lastop` both stores the value and advances the
                    // caller's stack pointer.  Without the matching depth update,
                    // `init_symbolic` sizes its resumed stack from the pre-call depth and
                    // truncates the just-injected top slot.
                    sym.set_valuestackdepth(nlocals + post_call_depth);
                    true
                }
                crate::jitcode_dispatch::CallResultRegister::Reg(
                    bank @ ('i' | 'f'),
                    result_reg,
                ) => {
                    // `_setup_return_value_i` / `_setup_return_value_f`: the dest is a
                    // typed register color, not a Python operand-stack slot, so skip the
                    // Ref semantic-slot write into locals/stack. Still publish post-call
                    // valuestackdepth: the residual consumed its args and `init_symbolic`
                    // sizes the resumed stack from this depth.
                    let regs = if bank == 'i' {
                        sym.registers_i_mut()
                    } else {
                        sym.registers_f_mut()
                    };
                    if regs.len() <= result_reg {
                        regs.resize(result_reg + 1, majit_ir::OpRef::NONE);
                    }
                    regs[result_reg] = result;
                    publish_root_post_call_depth(sym, payload, op.pc)
                }
                crate::jitcode_dispatch::CallResultRegister::Reg(..)
                | crate::jitcode_dispatch::CallResultRegister::Unknown => false,
            }
        }
    }
}

// Post-call operand-stack depth for a root inject whose dest is not a Ref
// operand-stack slot (`'i'` / `'f'` / `'v'`).
fn publish_root_post_call_depth<Sym: WalkSym>(
    sym: &mut Sym,
    payload: &crate::PyJitCode,
    call_pc: usize,
) -> bool {
    let Some(post_call_depth) = payload
        .depth_after_residual_for_jitcode_pc(call_pc)
        .map(usize::from)
        .map(|depth| depth.max(1))
    else {
        return false;
    };
    let nlocals = sym.nlocals();
    // `_setup_return_value_i` / `_setup_return_value_f` already stored the
    // typed result register. `MIFrame.make_result_of_lastop` also advances
    // the caller stack pointer, including a zero pre-push depth.
    sym.set_valuestackdepth(nlocals + post_call_depth);
    true
}

/// The paused frame's `except` handler jitcode pc covering its CALL, for the
/// carrier-boundary `finishframe_exception`. The resume pc is the CALL's
/// trailing `-live-`; skip that one live and read the adjacent
/// `catch_exception` (`pyjitpl.py finishframe_exception`).
fn carrier_catch_target(code: &[u8], pc: usize) -> Option<usize> {
    crate::jitcode_dispatch::find_catch_for_exc_resume(code, pc)
}

/// The `PyTraceback` node a paused middle frame contributes as an exception
/// crosses it on the drain's unwind.
///
/// `pyopcode.py handle_operation_error` runs
/// `pytraceback.record_application_traceback` for EVERY frame the exception
/// passes through, not only the one that catches; the walk-level sub-walk arm
/// records it for an inlined callee the same way.  A frame this drain crosses
/// is reconstructed from resume data and never becomes a real `PyFrame`, so
/// nothing downstream would record it — the node has to be emitted here, and at
/// runtime as well as for the recording pass, or a `tb_frame.f_code.co_name`
/// walk comes up one level short on exactly the deopt iterations.
///
/// The recipe carries no materialized frame, so this takes the fabricating
/// hook: it builds one from the promoted code / globals, which is what
/// `record_inline_application_traceback` falls back to for an unseeded level.
/// `false` when the crossed frame's globals cannot be recovered: the
/// caller discards the carrier walk so the blackhole runs the real
/// frame and `pytraceback.record_application_traceback` attaches it.
fn record_carrier_crossed_frame_traceback(
    ctx: &mut TraceCtx,
    recipe: &majit_metainterp::ReconstructRecipe,
    exc: majit_ir::OpRef,
    exc_concrete: crate::state::ConcreteValue,
) -> bool {
    let crate::state::ConcreteValue::Ref(exc_ptr) = exc_concrete else {
        return true;
    };
    if exc_ptr.is_null() {
        return true;
    }
    let w_code = crate::state::recover_inline_callee_code(recipe.jitcode_index);
    // A synthetic frame carries the sentinel or null instead of a real code
    // object; the hook dereferences it, so both checks precede `is_code`, whose
    // type check would deref the sentinel.
    if w_code.is_null() || w_code as usize == usize::MAX {
        return true;
    }
    if !unsafe { pyre_interpreter::pycode::is_code(w_code) } {
        return true;
    }
    let tb_roots = pyre_object::gc_roots::push_roots();
    let code_slot = tb_roots.pin_roots(&[w_code as pyre_object::PyObjectRef]);
    let w_globals = crate::state::recover_inline_callee_globals_from_recipe(ctx, recipe);
    if w_globals.is_null() {
        return false;
    }
    // The recording hook and `const_ref` can collect. Pin the Ref operands
    // before the first call (`gctransform/shadowstack.py` `push_roots`), and
    // reload them from the pinned slots afterward.
    let tb_base = tb_roots.pin_roots(&[
        exc_ptr as pyre_object::PyObjectRef,
        tb_roots.get(code_slot),
        w_globals,
    ]);
    majit_metainterp::record_inline_application_traceback_for_recording(
        tb_roots.get(tb_base) as usize as i64,
        tb_roots.get(tb_base + 1) as i64,
        tb_roots.get(tb_base + 2) as i64,
        recipe.jitcode_index,
        recipe.jitcode_pc,
    );
    let hook = majit_metainterp::record_inline_application_traceback_hook_address();
    if hook.is_null() || exc.is_none() {
        return true;
    }
    let w_code_op = ctx.const_ref(tb_roots.get(tb_base + 1) as i64);
    let w_globals_op = ctx.const_ref(tb_roots.get(tb_base + 2) as i64);
    let jitcode_op = ctx.const_int(i64::from(recipe.jitcode_index));
    let opcode_op = ctx.const_int(i64::from(recipe.jitcode_pc));
    ctx.call_void_typed_with_effect(
        hook,
        &[exc, w_code_op, w_globals_op, jitcode_op, opcode_op],
        &[
            majit_ir::Type::Ref,
            majit_ir::Type::Ref,
            majit_ir::Type::Ref,
            majit_ir::Type::Int,
            majit_ir::Type::Int,
        ],
        majit_metainterp::default_effect_info(),
    );
    true
}

fn carrier_root_catch_target<Sym: WalkSym>(sym: &Sym, root_pc: usize) -> Option<usize> {
    if sym.jitcode().is_null() {
        return None;
    }
    let payload = unsafe { &(*sym.jitcode()).payload };
    carrier_catch_target(payload.jitcode.code.as_slice(), root_pc)
}

fn discard_bridge_carrier_walk<Sym: WalkSym>(
    ctx: &mut TraceCtx,
    sym: &mut Sym,
    entry_depth: usize,
    pre_pos: majit_metainterp::recorder::TracePosition,
    pre_virtualref_boxes: &[(majit_ir::OpRef, usize)],
    close_scopes: bool,
) {
    // `pyframe.py execute_frame` closes exactly the frame entered by
    // that invocation in its `finally: executioncontext.leave(...)`.  Close
    // only scopes this carrier walk opened, while their recorder positions
    // are still live.  If the walk already closed a parent scope, preserve
    // only the snapshot prefix that still survives instead of reopening it.
    // `close_scopes` is false once `SwitchToBlackhole` has already left
    // `_interpret`: recording `virtual_ref_finish` after that raise is the
    // band-aid the abort is not allowed to do. The caller concrete-unwinds
    // when the blackhole adopt did not run.
    let restore_depth = ctx.virtualref_boxes_len().min(entry_depth);
    if close_scopes {
        while ctx.virtualref_boxes_len() > entry_depth {
            let before = ctx.virtualref_boxes_len();
            crate::jitcode_dispatch::carrier_ec_leave(ctx, sym, false);
            if ctx.virtualref_boxes_len() == before {
                break;
            }
        }
    }
    ctx.cut_trace(pre_pos);
    // The cut dropped ops the heap cache may name; `HeapCache.reset`.
    ctx.heap_cache_mut().reset();
    ctx.restore_virtualref_boxes(pre_virtualref_boxes[..restore_depth].to_vec());
}

fn drive_bridge_carrier_walk<Sym: WalkSym>(
    meta: &mut MetaInterp<PyreMeta>,
    flush_committed: &std::cell::Cell<bool>,
    sym: &mut Sym,
    code_slot: usize,
    root_pc: usize,
    cf_addr: usize,
    carrier: &majit_metainterp::BridgeInlineCarrier,
) -> TraceAction {
    let ctx = live_trace_ctx(meta);
    // `prepare_resume_from_failure` already copied the grab onto
    // `sym.last_exc_value` in `trace_bytecode`.
    let entry_depth = ctx.virtualref_boxes_len();
    let pre_virtualref_boxes = ctx.snapshot_virtualref_boxes();
    let pre_pos = ctx.get_trace_position();
    let is_being_profiled = crate::driver::frame_is_being_profiled(cf_addr);
    let session = std::cell::RefCell::new(crate::jitcode_dispatch::WalkSession {
        host_root_save_point: code_slot,
        ..Default::default()
    });
    let _session_roots = crate::jitcode_dispatch::WalkSessionRoots::new(&session);
    crate::jitcode_dispatch::fbw_finish_payload_reset();
    crate::jitcode_dispatch::fbw_store_journal_reset();
    // A prior walk's blackhole image must not be adopted as this drain's
    // continuation; the sub-walks below latch their own.
    crate::jitcode_dispatch::reset_single_frame_blackhole();
    // Odometer baseline for the abort tail: the drain may only rewind to the
    // guard while the reconstructed frames it drove executed nothing
    // irreversible.
    let effects_at_entry = crate::jitcode_dispatch::fbw_executed_effect_count();

    let root_ec = sym.concrete_execution_context();
    let root_ec_box = sym.execution_context();
    let root_frame_box = sym.frame();
    // Portal snapshot the walk seeded. A reconstructed callee must not
    // keep `virtualizable_heap_ptr` after `popframe` (`resume.py`
    // `rebuild_from_resumedata`: the portal vable stays the root frame).
    // Only the fact is kept: the walk below can collect, so the address is
    // re-read from the rooted frame holder at the restore.
    let portal_heap_was_seeded = ctx.virtualizable_heap_ptr().is_some();
    // Live `ec.topframeref` at drain entry.  The sub-walk enters and leaves
    // frames on that slot, so a drain that hands the guard back to the
    // blackhole restores this first: the blackhole resumes the innermost
    // frame with its scope still open.
    let _entry_topframeref_roots = pyre_object::gc_roots::push_roots();
    let entry_topframeref_slot = (!root_ec.is_null()).then(|| {
        let slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(
            unsafe { (*root_ec).topframeref() } as pyre_object::PyObjectRef
        );
        slot
    });
    session.borrow_mut().walk_pin_base = pyre_object::gc_roots::shadow_stack_len();
    let Some(recipe) = carrier.recipes.last() else {
        crate::jitcode_dispatch::census_record("P2Drain::NoRecipes");
        discard_bridge_carrier_walk(ctx, sym, entry_depth, pre_pos, &pre_virtualref_boxes, true);
        return p2_drain_abort();
    };

    let mut exiting_frame = None;
    let helper_innermost = recipe.ctor_tail
        || recipe.len_tail
        || crate::state::recipe_is_helper_mi_frame(recipe)
        || crate::state::jitcode_is_transparent_helper(recipe.jitcode_index);
    let python_recipe_count = carrier
        .recipes
        .iter()
        .filter(|r| {
            !r.ctor_tail
                && !r.len_tail
                && !crate::state::recipe_is_helper_mi_frame(r)
                && !crate::state::jitcode_is_transparent_helper(r.jitcode_index)
        })
        .count() as i32;
    let paused_parents: &[majit_metainterp::ReconstructRecipe] = if carrier.recipes.len() >= 2 {
        &carrier.recipes[..carrier.recipes.len() - 1]
    } else {
        &[]
    };
    let walk = if helper_innermost {
        let _opened = crate::state::note_resume_inline_frames_to_depth(python_recipe_count);
        match drive_innermost_helper_subwalk(ctx, &session, sym, root_pc, recipe, paused_parents) {
            Some(w) => Some(w),
            None => {
                crate::jitcode_dispatch::census_record("P2Drain::HelperInnermostSetup");
                discard_bridge_carrier_walk(
                    ctx,
                    sym,
                    entry_depth,
                    pre_pos,
                    &pre_virtualref_boxes,
                    true,
                );
                return p2_drain_abort();
            }
        }
    } else {
        // `setup_reconstructed_callee_frame` binds the callee frame recorded while
        // the framestack was rebuilt and returns `argboxes_r` seeding the portal
        // reds + in-flight operand-stack temps. The sub-walk drives the callee
        // body off `argboxes_r` and that frame, not a callee MIFrame.
        let Some((pending, argboxes_r)) = crate::state::setup_reconstructed_callee_frame(
            ctx,
            is_being_profiled,
            recipe,
            root_ec,
            root_ec_box,
            Vec::new(),
        ) else {
            discard_bridge_carrier_walk(
                ctx,
                sym,
                entry_depth,
                pre_pos,
                &pre_virtualref_boxes,
                true,
            );
            crate::jitcode_dispatch::census_record("P2Drain::SetupFailed");
            return p2_drain_abort();
        };
        let Some(callee_pjc) = crate::state::pyjitcode_for_jitcode_index(recipe.jitcode_index)
        else {
            discard_bridge_carrier_walk(
                ctx,
                sym,
                entry_depth,
                pre_pos,
                &pre_virtualref_boxes,
                true,
            );
            crate::jitcode_dispatch::census_record("P2Drain::NoCalleePjc");
            return p2_drain_abort();
        };
        let entry = select_recipe_entry(
            recipe.jitcode_index,
            callee_pjc.jitcode.index() as i32,
            recipe.jitcode_pc,
        );
        let Some(entry) = entry else {
            discard_bridge_carrier_walk(
                ctx,
                sym,
                entry_depth,
                pre_pos,
                &pre_virtualref_boxes,
                true,
            );
            crate::jitcode_dispatch::census_record("P2Drain::NoCalleeEntry");
            return p2_drain_abort();
        };
        let raw_callee_code = recipe.code_ptr as *const pyre_interpreter::CodeObject;
        if raw_callee_code.is_null() {
            discard_bridge_carrier_walk(
                ctx,
                sym,
                entry_depth,
                pre_pos,
                &pre_virtualref_boxes,
                true,
            );
            crate::jitcode_dispatch::census_record("P2Drain::NoCalleeCode");
            return p2_drain_abort();
        }

        // The reconstructed callee's local slot concretes (`recipe.concrete_r` is
        // parallel to `registers_r`; locals occupy `[0, nlocals)`), seeded into the
        // sub-walk's local-concrete shadow so a nested self-recursive call's int arg
        // is known.
        let recipe = &ctx.reconstruct_recipe_with_current_refs(recipe);
        let callee_w_globals = crate::state::recover_inline_callee_globals_from_recipe(ctx, recipe);
        if callee_w_globals.is_null() {
            discard_bridge_carrier_walk(
                ctx,
                sym,
                entry_depth,
                pre_pos,
                &pre_virtualref_boxes,
                true,
            );
            crate::jitcode_dispatch::census_record("P2Drain::NoCalleeGlobals");
            return p2_drain_abort();
        }
        let callee_w_globals = callee_w_globals as usize;
        let nlocals = recipe.nlocals.min(recipe.concrete_r.len());
        let local_oprefs = &recipe.registers_r[..nlocals.min(recipe.registers_r.len())];
        let local_concretes = &recipe.concrete_r[..nlocals];
        let (resumed_stack_oprefs, resumed_stack_concretes) =
            crate::state::reconstructed_operand_stack_boxes(ctx, recipe, &argboxes_r);
        // `_prepare_exception_resumption` / `finishframe_exception`: on an
        // exception-guard bridge the deepest callee is the frame whose residual
        // call raised. `Restored` replays the already-recorded exception
        // (`bridge_saved_exc_op` once `prepare_resume_from_failure` ran) and
        // either enters this frame's handler or propagates when it has none.
        // `Caught` would push the trace-time exception constant, and a missing
        // handler would resume the no-exception fallthrough because a prepared
        // resume disables the fallback route.
        //
        // `prepare_resume_from_failure` / `handle_possible_exception`
        // (`pyjitpl.py`): a null `cpu.grab_exc_value(deadframe)` records
        // `GUARD_NO_EXCEPTION` and continues at the resume pc. `Restored` is
        // the ChangeFrame into the catching frame, which only happens when
        // walker `last_exc_value` is non-null after that one-time seed.
        let handler_entry = (ctx.is_bridge_trace
            && ctx.bridge_source_is_exception_guard()
            && !sym.last_exc_value().is_null())
        .then(|| crate::jitcode_dispatch::FrameHandlerEntry::Restored {
            exc_concrete: sym.last_exc_value(),
            catch_target: crate::jitcode_dispatch::find_catch_for_exc_resume(
                callee_pjc.jitcode.code.as_slice(),
                entry,
            ),
        });
        // Increment 2b-i: drive the deepest callee as an inline SUB-WALK rooted on
        // the portal `sym` (is_top_level=false), so its `ref_return` surfaces
        // `SubReturn` instead of the top-level `Finish` pyre's own-portal model
        // rejects.  Diagnostic: log the outcome, then abort (trace discarded).
        //
        // resume.py `rebuild_from_resumedata` `newframe(jitcode)` per inlined
        // section (greenkey=None: depth++, no ENTER_PORTAL_FRAME). Per-CodeObject
        // callee jitcodes have no `jitdriver_sd`, so that rebuild did not bump
        // `portal_call_depth` and the third INT_ITER bridge started mid-`step()`
        // at depth 0 with no `leave_portal_frame`. Open the portal jitcode to the
        // innermost depth before the sub-walk so `debug_merge_point(1, 1, step)`
        // matches PyPy and `opimpl_jit_merge_point` returns at
        // `if portal_call_depth: return` instead of treating `step` as the portal.
        let _opened = crate::state::note_resume_inline_frames_to_depth(python_recipe_count);
        exiting_frame = Some(pending.sym.frame());
        let pending_frame_ptr = crate::state::pending_concrete_frame(ctx, &pending);
        crate::jitcode_dispatch::drive_bridge_carrier_subwalk(
            ctx,
            &session,
            sym,
            root_pc,
            &callee_pjc,
            recipe.code_ptr as usize,
            callee_w_globals,
            entry,
            &argboxes_r,
            &recipe.registers_i,
            &recipe.registers_f,
            local_oprefs,
            local_concretes,
            &resumed_stack_oprefs,
            &resumed_stack_concretes,
            pending_frame_ptr,
            pending.sym.frame(),
            pending.sym.execution_context(),
            paused_parents,
            handler_entry,
        )
    };
    let deepest_got_exception = matches!(
        &walk,
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubRaise { .. },
            _
        )))
    );
    // `execute_frame`'s `finally: ec.leave(...)` runs once the frame has
    // returned or raised. Any other outcome leaves the frame unfinished.
    // `SwitchToBlackhole` already left `_interpret`, so a too-long walk
    // must not record a second leave.
    let deepest_too_long = session.borrow().trace_too_long
        || matches!(
            walk,
            Some(Err(
                crate::jitcode_dispatch::DispatchError::TraceTooLong { .. }
            ))
        );
    let deepest_finished = deepest_got_exception
        || matches!(
            &walk,
            Some(Ok((
                crate::jitcode_dispatch::DispatchOutcome::SubReturn { .. },
                _
            )))
        );
    if deepest_finished && !deepest_too_long && !helper_innermost {
        crate::jitcode_dispatch::carrier_ec_leave_frame(
            ctx,
            sym,
            deepest_got_exception,
            exiting_frame,
        );
        // `finishframe(result, leave_portal_frame=True)` after the
        // reconstructed callee's `ref_return`. The loop-header arm already
        // popped via `finishframe(None, False)` + Leave after CALL_ASSEMBLER;
        // the depth/len guard then no-ops.
        crate::jitcode_dispatch::pop_reconstructed_portal_callee(ctx, true);
        let portal_heap = sym.tracing_vable_frame_addr();
        if portal_heap_was_seeded && portal_heap != 0 {
            ctx.set_virtualizable_heap_ptr(portal_heap as *const u8);
        }
    }
    // 2b-ii: on a clean single-recipe `SubReturn`, thread the callee result
    // into the root's operand-stack result slot and walk the ROOT top-level to
    // compile the bridge (the recorded callee continuation + the root
    // continuation form one bridge body).
    // Other shapes / outcomes log + abort (trace discarded).
    let subwalk_result = match &walk {
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubReturn {
                result: Some(r),
                result_concrete,
            },
            _,
        ))) => Some((*r, *result_concrete)),
        Some(Ok((crate::jitcode_dispatch::DispatchOutcome::SubReturn { result: None, .. }, _)))
            if crate::state::jitcode_is_transparent_helper(recipe.jitcode_index) =>
        {
            Some((majit_ir::OpRef::NONE, crate::state::ConcreteValue::Null))
        }
        _ => None,
    };
    // `finishframe` nulls `last_exc_value` before `make_result_of_lastop`
    // on the caller. Innermost `SubReturn` and a catching middle that then
    // `SubReturn`s both go through `drive_middles_finishframe`, which
    // clears. Keep the same clear here so a later drain abort still sees
    // a consumed grab (`seed_standing_exception_for_walk`).
    if subwalk_result.is_some() {
        finishframe_clear_last_exc(&session, sym);
    }
    if let Some(result) = subwalk_result {
        // Depth-N: after the deepest callee returns cleanly, `finishframe`
        // each paused middle (`make_result_of_lastop` + walk). A middle that
        // then raises is `finishframe_exception` over the remaining shallower
        // frames, not a drain abort — `recur` continues into `check(0)` after
        // an earlier child returns.
        let n = carrier.recipes.len();
        if let Some(action) = drive_middles_finishframe(
            meta,
            flush_committed,
            &session,
            sym,
            code_slot,
            root_pc,
            root_ec,
            root_ec_box,
            root_frame_box,
            carrier,
            &carrier.recipes[..n.saturating_sub(1)],
            result,
        ) {
            return action;
        }
    }

    // `finishframe_exception` at the carrier boundary: the inlined callee's
    // sub-walk raised and had no local handler, so it surfaced `SubRaise`.
    // Walk paused middles deepest-first the way `pyjitpl.py finishframe_exception`
    // walks `while self.framestack`: a frame without `catch_exception` is
    // popped; a frame that has one is entered at the handler (`frame.pc =
    // target; raise ChangeFrame`) and walked from there. A handler that
    // returns is `finishframe` — the result is threaded through remaining
    // shallower middles and the root. A handler that raises continues this
    // walk. When no middle catches, the exception is delivered to the root
    // (`CarrierRaiseSeed`), which is `compile_exit_frame_with_exception` if
    // the root itself has no handler.
    let subwalk_raise = match &walk {
        Some(Ok((crate::jitcode_dispatch::DispatchOutcome::SubRaise { exc, exc_concrete }, _))) => {
            Some((*exc, *exc_concrete))
        }
        _ => None,
    };
    if let Some((exc, exc_concrete)) = subwalk_raise {
        let n = carrier.recipes.len();
        if let Some(action) = drive_carrier_finishframe_exception(
            meta,
            flush_committed,
            &session,
            sym,
            code_slot,
            root_pc,
            root_ec,
            root_ec_box,
            root_frame_box,
            carrier,
            &carrier.recipes[..n.saturating_sub(1)],
            exc,
            exc_concrete,
        ) {
            return action;
        }
    }

    match &walk {
        Some(Ok((_outcome, _end_pc))) => {
            crate::jitcode_dispatch::census_record("P2Drain::SubWalkOk");
        }
        Some(Err(_e)) => {
            crate::jitcode_dispatch::census_record("P2Drain::SubWalkStop");
        }
        None => {
            crate::jitcode_dispatch::census_record("P2Drain::SubWalkSetupNone");
        }
    }

    // `pyjitpl.py run_blackhole_interp_to_cancel_tracing` →
    // `blackhole.py convert_and_run_from_pyjitpl`.  The sub-walk above is
    // the reconstructed callee's ONE real execution (`drive_bridge_frame_subwalk`
    // is an authoritative executor), so once its odometer has moved the drain
    // may not hand the guard back to a blackhole resume from `rd_numb`: the
    // store journal unwinds the eager stores, but nothing unwinds a residual
    // call that wrote the heap or entered a Python frame, and the guard resume
    // re-runs the callee from the same coordinate.  Upstream has no such
    // rewind — `_handle_guard_failure` ends `assert False, "should always
    // raise"` (`pyjitpl.py`).  Drive the frames the sub-walk reached
    // instead; they were latched at its stop coordinate.
    //
    // Ordering: adopt BEFORE `discard_bridge_carrier_walk`, whose
    // `carrier_ec_leave` closes the scopes the chain's frames still belong to.
    // A declined adopt that still has a latched image publishes first
    // (convert against the mutated heap), then discards the recorder.
    let live_root_addr = sym.live_vable_frame_addr();
    // Clear a stash the sub-walk left BEFORE adopting, not after.  An adopted
    // terminal stores the frame's `DoneWithThisFrame*` result here
    // (`try_adopt_blackhole`), and that result IS this drain's answer: the
    // guard's caller takes it as the bridge resolution
    // (`fbw_finish_concrete_take` in `call_jit.rs`).  Clearing after the adopt
    // dropped it, and the drop is silent — the adopt also commits the walk-end
    // state, so the caller neither finds a concrete nor replays through the
    // blackhole, and the frame's return value reaches Python as `None`.
    // Clearing first keeps the same protection against a stale stash while
    // leaving whatever the adopt installs intact.
    crate::jitcode_dispatch::fbw_finish_payload_reset();
    let crossed_inline_subwalk = session.borrow().crossed_inline_subwalk;
    let adopted = crate::jitcode_dispatch::fbw_executed_effect_count() != effects_at_entry
        && try_adopt_blackhole(
            flush_committed,
            meta,
            live_root_addr,
            live_root_addr,
            WalkEndCommitLeg::CarrierAbort,
            crossed_inline_subwalk,
        );
    if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
        eprintln!(
            "[p2-drain-abort] effects={} adopted={adopted}",
            crate::jitcode_dispatch::fbw_executed_effect_count() - effects_at_entry,
        );
    }
    // Re-read: a middle walked after the deepest return can be the frame
    // that crossed `trace_limit`. Its raise must not record another leave,
    // and a failed adopt replays from the guard, so the concrete chain this
    // walk entered has to be back where `enter` found it.
    let trace_too_long = session.borrow().trace_too_long
        || matches!(
            walk,
            Some(Err(
                crate::jitcode_dispatch::DispatchError::TraceTooLong { .. }
            ))
        );
    if adopted {
        // `try_adopt_blackhole` mirrors `convert_and_run_from_pyjitpl` and can
        // finish the root frame with `DoneWithThisFrame*`; it records that
        // terminal in `FBW_FINISH_CONCRETE` for the bridge launcher to raise
        // back to the caller.  Do not erase it while discarding the carrier's
        // tracing-only state.  Doing so adopted a frame positioned after
        // RETURN_VALUE but lost its result, so the interpreter fell through
        // with `None` (`pickletools.optimize` after the carrier abort).
        // The chain ran the callee forward from where the sub-walk stopped, so
        // the eager stores it journaled stand exactly once.  Its iterator
        // advances stand for the same reason, so drop their pre-advance
        // cursors rather than restoring them.
        // History is already gone (`aborted_tracing` before the drive), so
        // `discard_bridge_carrier_walk` has no recorder to cut.
        crate::jitcode_dispatch::fbw_store_journal_commit();
        crate::jitcode_dispatch::fbw_bridge_iter_journal_clear();
    } else if let Some(ctx) = meta.trace_ctx() {
        // `run_blackhole_interp_to_cancel_tracing` (`pyjitpl.py`) converts
        // the live framestack against the current heap, then
        // `aborted_tracing` throws the recorder away. Publish first so
        // convert copies the latched image (pc already past the walk's
        // stores) against those stores; then commit the journals and cut.
        //
        // (a) `carrier_ec_leave` / `unwind_entered_scopes_above` perform
        // concrete `ExecutionContext` leaves (`walker_ec_leave` /
        // `abandon_entered_frame`). Converted blackhole levels run their
        // own leave after `_resume_mainloop` (`on_leave_level` →
        // `finish_per_code_blackhole_level` → `ExecutionContext.leave`).
        // Publishing after those concrete leaves was a double leave; skip
        // them on the publish branch.
        // (b) `publish_latched_abort_framestack` moves the raw register banks
        // and exception state into `TraceCtx.aborted_walk` beside
        // `TraceCtx.aborted_framestack`. `cut_trace` rewinds the recorder and
        // fires the only `cut_observer` (`fbw_gc_store_journal_cut`);
        // `restore_virtualref_boxes` replaces `virtualref_boxes`. Neither
        // invalidates the published abort image.
        // (c) After `fbw_store_journal_commit` the later cut's
        // `fbw_gc_store_journal_cut` finds an empty Gc journal.
        if crate::jitcode_dispatch::publish_latched_abort_framestack(ctx) {
            // convert copies the live image against the heap the walk mutated: keep
            // the walk's stores and iterator advances, like the adopted arm.
            crate::jitcode_dispatch::fbw_finish_payload_reset();
            crate::jitcode_dispatch::fbw_store_journal_commit();
            crate::jitcode_dispatch::fbw_bridge_iter_journal_clear();
            discard_bridge_carrier_walk(
                ctx,
                sym,
                entry_depth,
                pre_pos,
                &pre_virtualref_boxes,
                false,
            );
        } else {
            if trace_too_long {
                crate::jitcode_dispatch::unwind_entered_scopes_above(ctx, sym, entry_depth);
            }
            discard_bridge_carrier_walk(
                ctx,
                sym,
                entry_depth,
                pre_pos,
                &pre_virtualref_boxes,
                !trace_too_long,
            );
            // No blackhole terminal belongs to this walk.  Clear any sub-walk
            // payload before the guard-state replay, as the old unconditional
            // reset did.
            crate::jitcode_dispatch::fbw_finish_payload_reset();
            // Non-commit epilogue: the sub-walk concrete-executed the reconstructed
            // callee, and the blackhole replays it from the guard, so restore the
            // pre-walk heap rather than dropping the journals (which would leave every
            // eager store standing to be applied a second time).  The replay
            // re-executes the sub-walk's FOR_ITER consumes too, so put their
            // cursors back on the same condition.
            crate::jitcode_dispatch::fbw_store_journal_rollback();
            crate::jitcode_dispatch::fbw_bridge_iter_journal_rollback();
            if let Some(slot) = entry_topframeref_slot {
                unsafe {
                    (*(root_ec as *mut pyre_interpreter::PyExecutionContext))
                        .set_topframeref(pyre_object::gc_roots::shadow_stack_get(slot)
                            as *mut pyre_interpreter::PyFrame);
                }
            }
        }
    }
    // An inlined `TraceTooLong` is `SwitchToBlackhole(ABORT_TOO_LONG)` on
    // the outer walk (`full_body_walk_trace`). The carrier drain used to
    // drop that `Result` and return `Abort`, which the driver counted as
    // `AbortReason::Generic` (`mc_diag` 71) because the discarded trace is
    // no longer `is_too_long`. The raise already ran
    // `note_root_trace_too_long`.
    if session.borrow().trace_too_long
        || matches!(
            walk,
            Some(Err(
                crate::jitcode_dispatch::DispatchError::TraceTooLong { .. }
            ))
        )
    {
        return abort_too_long_action();
    }
    p2_drain_abort()
}

/// `pyjitpl.py MetaInterp.finishframe`: `self.last_exc_value = nullptr`
/// before `make_result_of_lastop` on the caller. A catching helper that
/// `SubReturn`s has consumed the grab; leaving it on the portal sym seeds
/// `current_exception_seed` into remaining VALUE-path middles and the
/// root (`drive_bridge_frame_subwalk`), so `check`'s `except OverflowError`
/// compiles instead of `_pow_ovf2long`.
fn finishframe_clear_last_exc<Sym: WalkSym>(
    session: &std::cell::RefCell<crate::jitcode_dispatch::WalkSession>,
    sym: &mut Sym,
) {
    {
        let mut sess = session.borrow_mut();
        sess.last_exc_value = None;
        sess.last_exc_value_concrete = crate::state::ConcreteValue::Null;
    }
    if !sym.last_exc_value().is_null() {
        sym.set_current_exc_value(pyre_object::PY_NULL);
        sym.set_current_exc_box(majit_ir::OpRef::NONE);
        sym.set_last_exc_value(pyre_object::PY_NULL);
        sym.set_last_exc_box(majit_ir::OpRef::NONE);
        sym.set_class_of_last_exc_is_const(false);
    }
    majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(0));
}

/// `pyjitpl.py finishframe` over paused carrier middles after a callee
/// `SubReturn`. Deepest-first: deliver `result` into each middle and walk it.
/// A middle `SubReturn` continues this walk. A middle `SubRaise` is
/// `finishframe_exception` over the remaining shallower frames. Exhausting
/// the middles compiles the root from the outermost result.
#[allow(clippy::too_many_arguments)]
fn drive_middles_finishframe<Sym: WalkSym>(
    meta: &mut MetaInterp<PyreMeta>,
    flush_committed: &std::cell::Cell<bool>,
    session: &std::cell::RefCell<crate::jitcode_dispatch::WalkSession>,
    sym: &mut Sym,
    code_slot: usize,
    root_pc: usize,
    root_ec: *const pyre_interpreter::PyExecutionContext,
    root_ec_box: majit_ir::OpRef,
    root_frame_box: majit_ir::OpRef,
    carrier: &majit_metainterp::BridgeInlineCarrier,
    middles: &[majit_metainterp::ReconstructRecipe],
    mut result: (majit_ir::OpRef, crate::state::ConcreteValue),
) -> Option<TraceAction> {
    finishframe_clear_last_exc(session, sym);
    for i in (0..middles.len()).rev() {
        match drive_middle_frame_and_thread(
            live_trace_ctx(meta),
            session,
            sym,
            root_pc,
            root_ec,
            root_ec_box,
            root_frame_box,
            &middles[i],
            &middles[..i],
            result,
        ) {
            Some(Ok(mid_result)) => {
                if crate::state::portal_call_depth() > 0 {
                    let already_left = live_trace_ctx(meta).last_op_opcode()
                        == Some(majit_ir::OpCode::LeavePortalFrame);
                    crate::state::note_carrier_finishframe(already_left);
                }
                result = mid_result;
            }
            Some(Err((exc, exc_concrete))) => {
                crate::jitcode_dispatch::census_record("P2Drain::MiddleFinishframeException");
                return drive_carrier_finishframe_exception(
                    meta,
                    flush_committed,
                    session,
                    sym,
                    code_slot,
                    root_pc,
                    root_ec,
                    root_ec_box,
                    root_frame_box,
                    carrier,
                    &middles[..i],
                    exc,
                    exc_concrete,
                );
            }
            None => return None,
        }
    }
    compile_root_from_carrier_result(
        meta,
        flush_committed,
        sym,
        code_slot,
        root_pc,
        carrier,
        result.0,
    )
}

/// `pyjitpl.py finishframe_exception` over `middles` (a prefix of the
/// paused carrier recipes; deepest last).
///
/// Deepest-first: skip `descr_call` tails, `popframe` a middle with no
/// `catch_exception`, and `ChangeFrame` into the first middle that has one.
/// A handler `SubReturn` is `finishframe` — remaining shallower middles run
/// the value path, then the root. A handler `SubRaise` continues this walk.
/// Exhausting the middles delivers the exception to the root walk.
#[allow(clippy::too_many_arguments)]
fn drive_carrier_finishframe_exception<Sym: WalkSym>(
    meta: &mut MetaInterp<PyreMeta>,
    flush_committed: &std::cell::Cell<bool>,
    session: &std::cell::RefCell<crate::jitcode_dispatch::WalkSession>,
    sym: &mut Sym,
    code_slot: usize,
    root_pc: usize,
    root_ec: *const pyre_interpreter::PyExecutionContext,
    root_ec_box: majit_ir::OpRef,
    root_frame_box: majit_ir::OpRef,
    carrier: &majit_metainterp::BridgeInlineCarrier,
    middles: &[majit_metainterp::ReconstructRecipe],
    mut exc: majit_ir::OpRef,
    mut exc_concrete: crate::state::ConcreteValue,
) -> Option<TraceAction> {
    // Decline before any `carrier_ec_leave`: the leave is concrete, and a
    // mid-chain decline after a pop would leave `topframeref` one level
    // short for the abort epilogue's blackhole replay. Catching middles
    // also preflight the recipe layout and resume entry that
    // `drive_middle_frame_from_handler` would otherwise reject after
    // deeper uncatching frames have already been popped.
    for middle in middles {
        // Skip only `descr_call` / `len` tails. Helper `MIFrame`s stay in
        // the walk: `pyjitpl.py finishframe_exception` inspects every
        // frame for `catch_exception`. The
        // `jitcode_is_transparent_helper` arm below takes them.
        if middle.ctor_tail || middle.len_tail {
            continue;
        }
        if crate::state::jitcode_is_transparent_helper(middle.jitcode_index) {
            let Some(middle_pjc) = crate::state::pyjitcode_for_jitcode_index(middle.jitcode_index)
            else {
                crate::jitcode_dispatch::census_record("P2Drain::NoMiddlePjc");
                return None;
            };
            if middle.jitcode_pc < 0
                || carrier_catch_target(
                    middle_pjc.jitcode.code.as_slice(),
                    middle.jitcode_pc as usize,
                )
                .is_none()
            {
                continue;
            }
            if select_recipe_entry(
                middle.jitcode_index,
                middle_pjc.jitcode.index() as i32,
                middle.jitcode_pc,
            )
            .is_none()
            {
                crate::jitcode_dispatch::census_record("P2Drain::NoMiddleEntry");
                return None;
            }
            continue;
        }
        let Some(middle_pjc) = crate::state::pyjitcode_for_jitcode_index(middle.jitcode_index)
        else {
            crate::jitcode_dispatch::census_record("P2Drain::NoMiddlePjc");
            return None;
        };
        if carrier_catch_target(
            middle_pjc.jitcode.code.as_slice(),
            middle.jitcode_pc as usize,
        )
        .is_none()
        {
            continue;
        }
        if !crate::state::reconstructed_callee_recipe_is_portable(middle) {
            crate::jitcode_dispatch::census_record("P2Drain::MiddleSetupFailed");
            return None;
        }
        if select_recipe_entry(
            middle.jitcode_index,
            middle_pjc.jitcode.index() as i32,
            middle.jitcode_pc,
        )
        .is_none()
        {
            crate::jitcode_dispatch::census_record("P2Drain::NoMiddleEntry");
            return None;
        }
    }
    for i in (0..middles.len()).rev() {
        let middle = &middles[i];
        if middle.ctor_tail || middle.len_tail {
            continue;
        }
        if crate::state::jitcode_is_transparent_helper(middle.jitcode_index) {
            let middle_pjc = crate::state::pyjitcode_for_jitcode_index(middle.jitcode_index)
                .expect("pre-validated above");
            let catch_target = if middle.jitcode_pc < 0 {
                None
            } else {
                carrier_catch_target(
                    middle_pjc.jitcode.code.as_slice(),
                    middle.jitcode_pc as usize,
                )
            };
            if let Some(catch_target) = catch_target {
                crate::jitcode_dispatch::census_record("P2Drain::ChangeFrameMiddle");
                match walk_transparent_helper_middle_from_handler(
                    live_trace_ctx(meta),
                    session,
                    sym,
                    root_pc,
                    middle,
                    &middles[..i],
                    exc,
                    exc_concrete,
                    catch_target,
                ) {
                    Some(Ok(result)) => {
                        return drive_middles_finishframe(
                            meta,
                            flush_committed,
                            session,
                            sym,
                            code_slot,
                            root_pc,
                            root_ec,
                            root_ec_box,
                            root_frame_box,
                            carrier,
                            &middles[..i],
                            result,
                        );
                    }
                    Some(Err((new_exc, new_concrete))) => {
                        crate::jitcode_dispatch::census_record("P2Drain::MiddleCatchReraise");
                        exc = new_exc;
                        exc_concrete = new_concrete;
                    }
                    None => {
                        crate::jitcode_dispatch::census_record("P2Drain::MiddleCatchDriveFailed");
                        return None;
                    }
                }
            }
            continue;
        }
        let middle_pjc = crate::state::pyjitcode_for_jitcode_index(middle.jitcode_index)
            .expect("pre-validated above");
        if let Some(catch_target) = carrier_catch_target(
            middle_pjc.jitcode.code.as_slice(),
            middle.jitcode_pc as usize,
        ) {
            // `frame.pc = target; raise ChangeFrame`.
            crate::jitcode_dispatch::census_record("P2Drain::ChangeFrameMiddle");
            match drive_middle_frame_from_handler(
                live_trace_ctx(meta),
                session,
                sym,
                root_pc,
                root_ec,
                root_ec_box,
                middle,
                &middles[..i],
                exc,
                exc_concrete,
                catch_target,
            ) {
                Some(Ok(result)) => {
                    return drive_middles_finishframe(
                        meta,
                        flush_committed,
                        session,
                        sym,
                        code_slot,
                        root_pc,
                        root_ec,
                        root_ec_box,
                        root_frame_box,
                        carrier,
                        &middles[..i],
                        result,
                    );
                }
                Some(Err((new_exc, new_concrete))) => {
                    crate::jitcode_dispatch::census_record("P2Drain::MiddleCatchReraise");
                    exc = new_exc;
                    exc_concrete = new_concrete;
                }
                None => {
                    crate::jitcode_dispatch::census_record("P2Drain::MiddleCatchDriveFailed");
                    return None;
                }
            }
        } else {
            if !record_carrier_crossed_frame_traceback(
                live_trace_ctx(meta),
                middle,
                exc,
                exc_concrete,
            ) {
                crate::jitcode_dispatch::census_record("P2Drain::NoCalleeGlobals");
                return None;
            }
            crate::jitcode_dispatch::carrier_ec_leave(live_trace_ctx(meta), sym, true);
            crate::jitcode_dispatch::pop_reconstructed_portal_callee(live_trace_ctx(meta), true);
        }
    }
    let catch_target = carrier_root_catch_target(sym, root_pc);
    crate::jitcode_dispatch::census_record(if catch_target.is_some() {
        "P2Drain::CompileRootRaise"
    } else {
        "P2Drain::CompileRootRaiseEscape"
    });
    let root_py_pc =
        crate::py_coord::resume_py_pc_for_jitcode_word(carrier.root_jitcode_index, root_pc as i32)
            as usize;
    // The sub-walks above ran residual calls; read the root frame back
    // from its root (`gc_restore_root` after a call that can collect).
    let cf_addr = sym.live_vable_frame_addr();
    let action = full_body_walk_trace(
        meta,
        flush_committed,
        sym,
        pyre_object::gc_roots::shadow_stack_get(code_slot) as *const (),
        root_py_pc,
        cf_addr,
        WalkJournals::Keep,
        Some(crate::jitcode_dispatch::CarrierRaiseSeed {
            exc,
            exc_concrete,
            catch_target,
        }),
        code_slot,
    );
    crate::jitcode_dispatch::fbw_store_journal_rollback();
    Some(action)
}

fn compile_root_from_carrier_result<Sym: WalkSym>(
    meta: &mut MetaInterp<PyreMeta>,
    flush_committed: &std::cell::Cell<bool>,
    sym: &mut Sym,
    code_slot: usize,
    root_pc: usize,
    carrier: &majit_metainterp::BridgeInlineCarrier,
    result: majit_ir::OpRef,
) -> Option<TraceAction> {
    if !inject_root_call_result(sym, root_pc, result) {
        crate::jitcode_dispatch::census_record("P2Drain::ResultSlotUnresolved");
        return None;
    }
    let portal_heap = sym.tracing_vable_frame_addr();
    if portal_heap != 0 {
        live_trace_ctx(meta).set_virtualizable_heap_ptr(portal_heap as *const u8);
    }
    crate::jitcode_dispatch::census_record("P2Drain::CompileRoot");
    let root_py_pc =
        crate::py_coord::resume_py_pc_for_jitcode_word(carrier.root_jitcode_index, root_pc as i32)
            as usize;
    // The sub-walks above ran residual calls; read the root frame back
    // from its root (`gc_restore_root` after a call that can collect).
    let cf_addr = sym.live_vable_frame_addr();
    let action = full_body_walk_trace(
        meta,
        flush_committed,
        sym,
        pyre_object::gc_roots::shadow_stack_get(code_slot) as *const (),
        root_py_pc,
        cf_addr,
        WalkJournals::Keep,
        None,
        code_slot,
    );
    crate::jitcode_dispatch::fbw_store_journal_rollback();
    Some(action)
}

type ThreadedBridgeValue = (majit_ir::OpRef, crate::state::ConcreteValue);

/// Reconstruct `middle` and walk it from its `catch_exception` target, the
/// `ChangeFrame` half of `finishframe_exception`. `Ok` is `finishframe`
/// (`SubReturn`); `Err` is a handler that raised again; `None` is a
/// non-portable drive the drain aborts.
#[allow(clippy::too_many_arguments)]
fn drive_middle_frame_from_handler<Sym: WalkSym>(
    ctx: &mut TraceCtx,
    session: &std::cell::RefCell<crate::jitcode_dispatch::WalkSession>,
    sym: &mut Sym,
    root_pc: usize,
    root_ec: *const pyre_interpreter::PyExecutionContext,
    root_ec_box: majit_ir::OpRef,
    middle: &majit_metainterp::ReconstructRecipe,
    paused_parents: &[majit_metainterp::ReconstructRecipe],
    exc: majit_ir::OpRef,
    exc_concrete: crate::state::ConcreteValue,
    catch_target: usize,
) -> Option<Result<ThreadedBridgeValue, ThreadedBridgeValue>> {
    let is_being_profiled =
        crate::jitcode_dispatch::frame_box_is_being_profiled(ctx, session, middle.frame);
    let Some((pending, middle_argboxes_r)) = crate::state::setup_reconstructed_callee_frame(
        ctx,
        is_being_profiled,
        middle,
        root_ec,
        root_ec_box,
        Vec::new(),
    ) else {
        crate::jitcode_dispatch::census_record("P2Drain::MiddleSetupFailed");
        return None;
    };
    let Some(middle_pjc) = crate::state::pyjitcode_for_jitcode_index(middle.jitcode_index) else {
        crate::jitcode_dispatch::census_record("P2Drain::NoMiddlePjc");
        return None;
    };
    let middle_entry = select_recipe_entry(
        middle.jitcode_index,
        middle_pjc.jitcode.index() as i32,
        middle.jitcode_pc,
    );
    let Some(middle_entry) = middle_entry else {
        crate::jitcode_dispatch::census_record("P2Drain::NoMiddleEntry");
        return None;
    };
    let middle = &ctx.reconstruct_recipe_with_current_refs(middle);
    let middle_w_globals = crate::state::recover_inline_callee_globals_from_recipe(ctx, middle);
    if middle_w_globals.is_null() {
        crate::jitcode_dispatch::census_record("P2Drain::NoCalleeGlobals");
        return None;
    }
    let middle_w_globals = middle_w_globals as usize;
    let middle_nlocals = middle.nlocals.min(middle.concrete_r.len());
    let middle_local_oprefs = &middle.registers_r[..middle_nlocals.min(middle.registers_r.len())];
    let middle_local_concretes = &middle.concrete_r[..middle_nlocals];
    let (middle_stack_oprefs, middle_stack_concretes) =
        crate::state::reconstructed_operand_stack_boxes(ctx, middle, &middle_argboxes_r);
    let pending_frame_ptr = crate::state::pending_concrete_frame(ctx, &pending);
    let middle_walk = crate::jitcode_dispatch::drive_bridge_middle_frame_from_handler(
        ctx,
        session,
        sym,
        root_pc,
        &middle_pjc,
        middle.code_ptr as usize,
        middle_w_globals,
        middle_entry,
        &middle_argboxes_r,
        &middle.registers_i,
        &middle.registers_f,
        middle_local_oprefs,
        middle_local_concretes,
        &middle_stack_oprefs,
        &middle_stack_concretes,
        pending_frame_ptr,
        pending.sym.frame(),
        pending.sym.execution_context(),
        paused_parents,
        exc,
        exc_concrete,
        catch_target,
    );
    let got_exception = matches!(
        &middle_walk,
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubRaise { .. },
            _
        )))
    );
    if !matches!(
        middle_walk,
        Some(Err(
            crate::jitcode_dispatch::DispatchError::TraceTooLong { .. }
        ))
    ) {
        crate::jitcode_dispatch::carrier_ec_leave_frame(
            ctx,
            sym,
            got_exception,
            Some(pending.sym.frame()),
        );
        if matches!(
            &middle_walk,
            Some(Ok((
                crate::jitcode_dispatch::DispatchOutcome::SubReturn { .. }
                    | crate::jitcode_dispatch::DispatchOutcome::SubRaise { .. },
                _
            )))
        ) {
            crate::jitcode_dispatch::pop_reconstructed_portal_callee(ctx, true);
        }
    }
    match middle_walk {
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubReturn {
                result: Some(mid_result),
                result_concrete,
            },
            _,
        ))) => Some(Ok((mid_result, result_concrete))),
        // `finishframe` with no result box (`leave_portal_frame=False`
        // records nothing). Same arm as
        // `walk_transparent_helper_middle_from_handler`.
        Some(Ok((crate::jitcode_dispatch::DispatchOutcome::SubReturn { result: None, .. }, _))) => {
            Some(Ok((
                majit_ir::OpRef::NONE,
                crate::state::ConcreteValue::Null,
            )))
        }
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubRaise {
                exc: raised,
                exc_concrete: raised_concrete,
            },
            _,
        ))) => Some(Err((raised, raised_concrete))),
        unmatched => {
            crate::jitcode_dispatch::census_record(match &unmatched {
                None => "P2Drain::MiddleCatchDriveFailed/WalkNone",
                Some(Ok((
                    crate::jitcode_dispatch::DispatchOutcome::SubLoopCalleeCallAssembler { .. },
                    _,
                ))) => "P2Drain::MiddleCatchDriveFailed/SubLoopCalleeCallAssembler",
                Some(Ok((crate::jitcode_dispatch::DispatchOutcome::Continue, _))) => {
                    "P2Drain::MiddleCatchDriveFailed/Continue"
                }
                Some(Ok((crate::jitcode_dispatch::DispatchOutcome::Terminate { .. }, _))) => {
                    "P2Drain::MiddleCatchDriveFailed/Terminate"
                }
                Some(Ok((crate::jitcode_dispatch::DispatchOutcome::CloseLoop { .. }, _))) => {
                    "P2Drain::MiddleCatchDriveFailed/CloseLoop"
                }
                Some(Ok((
                    crate::jitcode_dispatch::DispatchOutcome::SwitchToBlackhole { .. },
                    _,
                ))) => "P2Drain::MiddleCatchDriveFailed/SwitchToBlackhole",
                Some(Ok((
                    crate::jitcode_dispatch::DispatchOutcome::CompileTracePending { .. },
                    _,
                ))) => "P2Drain::MiddleCatchDriveFailed/CompileTracePending",
                Some(Ok((crate::jitcode_dispatch::DispatchOutcome::SegmentTrace { .. }, _))) => {
                    "P2Drain::MiddleCatchDriveFailed/SegmentTrace"
                }
                Some(Err(error)) => {
                    if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                        eprintln!(
                            "[p2-drain] MiddleCatchDriveFailed/Err variant={} pc={}",
                            error.variant_name(),
                            error.stop_pc(),
                        );
                    }
                    "P2Drain::MiddleCatchDriveFailed/Err"
                }
                Some(Ok(_)) => "P2Drain::MiddleCatchDriveFailed",
            });
            None
        }
    }
}

/// Walk a helper-innermost carrier recipe from the failed guard.
///
/// `setup_reconstructed_callee_frame` needs a Python `code_ptr`; a
/// descended helper, and a `descr_call` / `len` continuation tail, have
/// none. `pyjitcode_for_jitcode_index` is the body
/// `blackhole_from_resumedata` re-enters (`_resume_mainloop`).
fn drive_innermost_helper_subwalk<Sym: WalkSym>(
    ctx: &mut TraceCtx,
    session: &std::cell::RefCell<crate::jitcode_dispatch::WalkSession>,
    sym: &mut Sym,
    root_pc: usize,
    recipe: &majit_metainterp::ReconstructRecipe,
    paused_parents: &[majit_metainterp::ReconstructRecipe],
) -> Option<
    Result<
        (crate::jitcode_dispatch::DispatchOutcome, usize),
        crate::jitcode_dispatch::DispatchError,
    >,
> {
    let recipe = ctx.reconstruct_recipe_with_current_refs(recipe);
    let helper_pjc = crate::state::pyjitcode_for_jitcode_index(recipe.jitcode_index)?;
    let entry = select_recipe_entry(
        recipe.jitcode_index,
        helper_pjc.jitcode.index() as i32,
        recipe.jitcode_pc,
    )?;
    // `_prepare_exception_resumption` / `finishframe_exception`: an
    // exception-guard bridge with a grabbed exception restores it into the
    // innermost frame. A helper jitcode is that frame; `Restored` enters its
    // `catch_exception` or surfaces `SubRaise` when it has none so the
    // caller section can catch (`drive_carrier_finishframe_exception`).
    // `prepare_resume_from_failure` already copied the grab onto the
    // walker `last_exc_value`; a null grab leaves it null.
    let handler_entry = (ctx.is_bridge_trace
        && ctx.bridge_source_is_exception_guard()
        && !sym.last_exc_value().is_null())
    .then(|| crate::jitcode_dispatch::FrameHandlerEntry::Restored {
        exc_concrete: sym.last_exc_value(),
        catch_target: crate::jitcode_dispatch::find_catch_for_exc_resume(
            helper_pjc.jitcode.code.as_slice(),
            entry,
        ),
    });
    crate::jitcode_dispatch::drive_bridge_carrier_subwalk(
        ctx,
        session,
        sym,
        root_pc,
        &helper_pjc,
        0,
        0,
        entry,
        &recipe.registers_r,
        &recipe.registers_i,
        &recipe.registers_f,
        &[],
        &[],
        &[],
        &[],
        0,
        // Helper `MIFrame`s have no Python `PyFrame` red
        // (`recipe.code_ptr` is null). Do not collapse onto the portal
        // frame (`pyjitpl.py` `newframe` / `blackhole.py` `_resume_mainloop`).
        majit_ir::OpRef::NONE,
        majit_ir::OpRef::NONE,
        paused_parents,
        handler_entry,
    )
}

/// A helper `MIFrame` paused as a middle: dest cleared, waiting for the
/// child return (`blackhole.py` `_setup_return_value_*`).
fn walk_helper_mi_frame_middle<Sym: WalkSym>(
    ctx: &mut TraceCtx,
    session: &std::cell::RefCell<crate::jitcode_dispatch::WalkSession>,
    sym: &mut Sym,
    root_pc: usize,
    middle: &majit_metainterp::ReconstructRecipe,
    paused_parents: &[majit_metainterp::ReconstructRecipe],
    child_result: ThreadedBridgeValue,
    root_frame_box: majit_ir::OpRef,
    root_ec_box: majit_ir::OpRef,
) -> Option<Result<ThreadedBridgeValue, ThreadedBridgeValue>> {
    let middle_pjc = crate::state::pyjitcode_for_jitcode_index(middle.jitcode_index)?;
    let middle_entry = select_recipe_entry(
        middle.jitcode_index,
        middle_pjc.jitcode.index() as i32,
        middle.jitcode_pc,
    )?;
    let middle_walk = crate::jitcode_dispatch::drive_bridge_middle_frame(
        ctx,
        session,
        sym,
        root_pc,
        &middle_pjc,
        0,
        0,
        middle_entry,
        &middle.registers_r,
        &middle.registers_i,
        &middle.registers_f,
        &[],
        &[],
        &[],
        &[],
        0,
        root_frame_box,
        root_ec_box,
        paused_parents,
        child_result,
    );
    match middle_walk {
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubReturn {
                result: Some(mid_result),
                result_concrete,
            },
            _,
        ))) => Some(Ok((mid_result, result_concrete))),
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubRaise {
                exc: raised,
                exc_concrete: raised_concrete,
            },
            _,
        ))) => Some(Err((raised, raised_concrete))),
        _ => {
            crate::jitcode_dispatch::census_record("P2Drain::HelperWalkFailed");
            None
        }
    }
}

/// `operation.py len` after the inlined `__len__` returns, and the
/// generator `_send_ex` tail after the inlined body returns.
///
/// The tail level's jitcode is `-live-`, `residual_call_r_r bh_*_tail`,
/// `ref_return`. `finishframe` (`pyjitpl.py`) writes the callee result into
/// `code[position - 1]`; walking from the resume pc records that call on the
/// same box, and a raise leaves through the residual's exception guard.
/// Seed the reconstructed registers so a tail that names more than r0
/// (`bh_send_ex_tail`'s generator, Format's receiver) keeps those boxes;
/// `drive_bridge_frame_subwalk` then overwrites the call dest with
/// `child_result`.
fn walk_len_operator_tail<Sym: WalkSym>(
    ctx: &mut TraceCtx,
    session: &std::cell::RefCell<crate::jitcode_dispatch::WalkSession>,
    sym: &mut Sym,
    root_pc: usize,
    middle: &majit_metainterp::ReconstructRecipe,
    paused_parents: &[majit_metainterp::ReconstructRecipe],
    child_result: ThreadedBridgeValue,
) -> Option<Result<ThreadedBridgeValue, ThreadedBridgeValue>> {
    let middle_pjc = crate::state::pyjitcode_for_jitcode_index(middle.jitcode_index)?;
    let middle_entry = select_recipe_entry(
        middle.jitcode_index,
        middle_pjc.jitcode.index() as i32,
        middle.jitcode_pc,
    )?;
    let middle_walk = crate::jitcode_dispatch::drive_bridge_middle_frame(
        ctx,
        session,
        sym,
        root_pc,
        &middle_pjc,
        0,
        0,
        middle_entry,
        &middle.registers_r,
        &middle.registers_i,
        &middle.registers_f,
        &[],
        &[],
        &[],
        &[],
        0,
        majit_ir::OpRef::NONE,
        majit_ir::OpRef::NONE,
        paused_parents,
        child_result,
    );
    match middle_walk {
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubReturn {
                result: Some(mid_result),
                result_concrete,
            },
            _,
        ))) => Some(Ok((mid_result, result_concrete))),
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubRaise {
                exc: raised,
                exc_concrete: raised_concrete,
            },
            _,
        ))) => Some(Err((raised, raised_concrete))),
        _ => {
            crate::jitcode_dispatch::census_record("P2Drain::LenTailWalkFailed");
            None
        }
    }
}

/// A paused helper `MIFrame` after its child returned
/// (`_setup_return_value_*`), and `descr_call`'s tail at the same
/// position. Seed the level's color-indexed banks and walk from the
/// resume pc, with the child's box in the pending dest (`code[position-1]`).
fn walk_transparent_helper_middle<Sym: WalkSym>(
    ctx: &mut TraceCtx,
    session: &std::cell::RefCell<crate::jitcode_dispatch::WalkSession>,
    sym: &mut Sym,
    root_pc: usize,
    middle: &majit_metainterp::ReconstructRecipe,
    paused_parents: &[majit_metainterp::ReconstructRecipe],
    child_result: ThreadedBridgeValue,
) -> Option<Result<ThreadedBridgeValue, ThreadedBridgeValue>> {
    let middle = ctx.reconstruct_recipe_with_current_refs(middle);
    let middle_pjc = crate::state::pyjitcode_for_jitcode_index(middle.jitcode_index)?;
    let middle_entry = select_recipe_entry(
        middle.jitcode_index,
        middle_pjc.jitcode.index() as i32,
        middle.jitcode_pc,
    )?;
    let middle_walk = crate::jitcode_dispatch::drive_bridge_middle_frame(
        ctx,
        session,
        sym,
        root_pc,
        &middle_pjc,
        0,
        0,
        middle_entry,
        &middle.registers_r,
        &middle.registers_i,
        &middle.registers_f,
        &[],
        &[],
        &[],
        &[],
        0,
        majit_ir::OpRef::NONE,
        majit_ir::OpRef::NONE,
        paused_parents,
        child_result,
    );
    match middle_walk {
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubReturn {
                result: Some(mid_result),
                result_concrete,
            },
            _,
        ))) => Some(Ok((mid_result, result_concrete))),
        Some(Ok((crate::jitcode_dispatch::DispatchOutcome::SubReturn { result: None, .. }, _))) => {
            Some(Ok((
                majit_ir::OpRef::NONE,
                crate::state::ConcreteValue::Null,
            )))
        }
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubRaise {
                exc: raised,
                exc_concrete: raised_concrete,
            },
            _,
        ))) => Some(Err((raised, raised_concrete))),
        _ => {
            crate::jitcode_dispatch::census_record("P2Drain::HelperMiddleWalkFailed");
            None
        }
    }
}

/// Reconstruct a helper middle and walk it from its `catch_exception`
/// target. `finishframe_exception` checks every frame's jitcode, helper
/// jitcodes included (`handle_exception_in_frame`).
fn walk_transparent_helper_middle_from_handler<Sym: WalkSym>(
    ctx: &mut TraceCtx,
    session: &std::cell::RefCell<crate::jitcode_dispatch::WalkSession>,
    sym: &mut Sym,
    root_pc: usize,
    middle: &majit_metainterp::ReconstructRecipe,
    paused_parents: &[majit_metainterp::ReconstructRecipe],
    exc: majit_ir::OpRef,
    exc_concrete: crate::state::ConcreteValue,
    catch_target: usize,
) -> Option<Result<ThreadedBridgeValue, ThreadedBridgeValue>> {
    let middle = ctx.reconstruct_recipe_with_current_refs(middle);
    let middle_pjc = crate::state::pyjitcode_for_jitcode_index(middle.jitcode_index)?;
    let middle_entry = select_recipe_entry(
        middle.jitcode_index,
        middle_pjc.jitcode.index() as i32,
        middle.jitcode_pc,
    )?;
    let middle_walk = crate::jitcode_dispatch::drive_bridge_middle_frame_from_handler(
        ctx,
        session,
        sym,
        root_pc,
        &middle_pjc,
        0,
        0,
        middle_entry,
        &middle.registers_r,
        &middle.registers_i,
        &middle.registers_f,
        &[],
        &[],
        &[],
        &[],
        0,
        majit_ir::OpRef::NONE,
        majit_ir::OpRef::NONE,
        paused_parents,
        exc,
        exc_concrete,
        catch_target,
    );
    match middle_walk {
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubReturn {
                result: Some(mid_result),
                result_concrete,
            },
            _,
        ))) => Some(Ok((mid_result, result_concrete))),
        Some(Ok((crate::jitcode_dispatch::DispatchOutcome::SubReturn { result: None, .. }, _))) => {
            Some(Ok((
                majit_ir::OpRef::NONE,
                crate::state::ConcreteValue::Null,
            )))
        }
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubRaise {
                exc: raised,
                exc_concrete: raised_concrete,
            },
            _,
        ))) => Some(Err((raised, raised_concrete))),
        _ => {
            crate::jitcode_dispatch::census_record("P2Drain::HelperMiddleCatchDriveFailed");
            None
        }
    }
}

/// Middle-frame drive for the DEFAULT drain: reconstruct one paused middle frame
/// (`middle`), deliver its callee's `child_result` into its residual-call return
/// register (`make_result_of_lastop`), and walk it forward.  `paused_parents`
/// are the frames shallower than `middle` (root sits above them) so its
/// in-callee guard snapshots encode the full paused chain.
///
/// `Some(Ok)` is `finishframe` (`SubReturn`). `Some(Err)` is a raise from
/// this frame after the child returned — `finishframe_exception` from here
/// (`popframe` via `pop_reconstructed_portal_callee` after `carrier_ec_leave`).
/// `None` is a
/// non-portable shape (recording a `P2Drain::*` census) so the caller falls
/// through to the drain's journal-rollback abort epilogue.
///
/// The failure arms do NOT cut/reset the journal here: the drain's epilogue
/// rolls it back (every driven frame's eager stores) for the blackhole replay,
/// so a reset would leave those stores double-applied.  Mirrors resume.py
/// `finishframe` delivering the child result into the parent's dst.
#[allow(clippy::too_many_arguments)]
fn drive_middle_frame_and_thread<Sym: WalkSym>(
    ctx: &mut TraceCtx,
    session: &std::cell::RefCell<crate::jitcode_dispatch::WalkSession>,
    sym: &mut Sym,
    root_pc: usize,
    root_ec: *const pyre_interpreter::PyExecutionContext,
    root_ec_box: majit_ir::OpRef,
    root_frame_box: majit_ir::OpRef,
    middle: &majit_metainterp::ReconstructRecipe,
    paused_parents: &[majit_metainterp::ReconstructRecipe],
    child_result: ThreadedBridgeValue,
) -> Option<Result<ThreadedBridgeValue, ThreadedBridgeValue>> {
    let is_being_profiled =
        crate::jitcode_dispatch::frame_box_is_being_profiled(ctx, session, middle.frame);
    if middle.len_tail {
        // `operation.py len` after `_len`. The tail is its own jitcode
        // (`operator_continuation`); walk it from the resume pc with the
        // child's box in the pending result register.
        return walk_len_operator_tail(
            ctx,
            session,
            sym,
            root_pc,
            middle,
            paused_parents,
            child_result,
        );
    }
    if middle.ctor_tail || crate::state::jitcode_is_transparent_helper(middle.jitcode_index) {
        // `descr_call`'s tail seeds r0 (instance) from the section and
        // writes `__init__`'s result into r1 (`_setup_return_value_r`);
        // a paused helper does the same with its color-indexed banks.
        return walk_transparent_helper_middle(
            ctx,
            session,
            sym,
            root_pc,
            middle,
            paused_parents,
            child_result,
        );
    }
    if crate::state::recipe_is_helper_mi_frame(middle) {
        return walk_helper_mi_frame_middle(
            ctx,
            session,
            sym,
            root_pc,
            middle,
            paused_parents,
            child_result,
            root_frame_box,
            root_ec_box,
        );
    }
    let Some((pending, middle_argboxes_r)) = crate::state::setup_reconstructed_callee_frame(
        ctx,
        is_being_profiled,
        middle,
        root_ec,
        root_ec_box,
        Vec::new(),
    ) else {
        crate::jitcode_dispatch::census_record("P2Drain::MiddleSetupFailed");
        return None;
    };
    let Some(middle_pjc) = crate::state::pyjitcode_for_jitcode_index(middle.jitcode_index) else {
        crate::jitcode_dispatch::census_record("P2Drain::NoMiddlePjc");
        return None;
    };
    let middle_entry = select_recipe_entry(
        middle.jitcode_index,
        middle_pjc.jitcode.index() as i32,
        middle.jitcode_pc,
    );
    let Some(middle_entry) = middle_entry else {
        crate::jitcode_dispatch::census_record("P2Drain::NoMiddleEntry");
        return None;
    };
    let middle = &ctx.reconstruct_recipe_with_current_refs(middle);
    let middle_w_globals = crate::state::recover_inline_callee_globals_from_recipe(ctx, middle);
    if middle_w_globals.is_null() {
        crate::jitcode_dispatch::census_record("P2Drain::NoCalleeGlobals");
        return None;
    }
    let middle_w_globals = middle_w_globals as usize;
    let middle_nlocals = middle.nlocals.min(middle.concrete_r.len());
    let middle_local_oprefs = &middle.registers_r[..middle_nlocals.min(middle.registers_r.len())];
    let middle_local_concretes = &middle.concrete_r[..middle_nlocals];
    let (middle_stack_oprefs, middle_stack_concretes) =
        crate::state::reconstructed_operand_stack_boxes(ctx, middle, &middle_argboxes_r);
    let pending_frame_ptr = crate::state::pending_concrete_frame(ctx, &pending);
    let middle_walk = crate::jitcode_dispatch::drive_bridge_middle_frame(
        ctx,
        session,
        sym,
        root_pc,
        &middle_pjc,
        middle.code_ptr as usize,
        middle_w_globals,
        middle_entry,
        &middle_argboxes_r,
        &middle.registers_i,
        &middle.registers_f,
        middle_local_oprefs,
        middle_local_concretes,
        &middle_stack_oprefs,
        &middle_stack_concretes,
        pending_frame_ptr,
        pending.sym.frame(),
        pending.sym.execution_context(),
        paused_parents,
        child_result,
    );
    let got_exception = matches!(
        &middle_walk,
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubRaise { .. },
            _
        )))
    );
    if !matches!(
        middle_walk,
        Some(Err(
            crate::jitcode_dispatch::DispatchError::TraceTooLong { .. }
        ))
    ) {
        crate::jitcode_dispatch::carrier_ec_leave_frame(
            ctx,
            sym,
            got_exception,
            Some(pending.sym.frame()),
        );
        if matches!(
            &middle_walk,
            Some(Ok((
                crate::jitcode_dispatch::DispatchOutcome::SubReturn { .. }
                    | crate::jitcode_dispatch::DispatchOutcome::SubRaise { .. },
                _
            )))
        ) {
            crate::jitcode_dispatch::pop_reconstructed_portal_callee(ctx, true);
        }
    }
    match middle_walk {
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubReturn {
                result: Some(mid_result),
                result_concrete,
            },
            _,
        ))) => Some(Ok((mid_result, result_concrete))),
        Some(Ok((
            crate::jitcode_dispatch::DispatchOutcome::SubRaise {
                exc: raised,
                exc_concrete: raised_concrete,
            },
            _,
        ))) => Some(Err((raised, raised_concrete))),
        Some(Ok((crate::jitcode_dispatch::DispatchOutcome::SubReturn { result: None, .. }, _))) => {
            crate::jitcode_dispatch::census_record("P2Drain::MiddleDriveVoid");
            None
        }
        Some(Err(_)) => {
            crate::jitcode_dispatch::census_record("P2Drain::MiddleDriveErr");
            None
        }
        Some(Ok(_)) => {
            crate::jitcode_dispatch::census_record("P2Drain::MiddleDriveFailed");
            None
        }
        None => {
            crate::jitcode_dispatch::census_record("P2Drain::MiddleDriveNone");
            None
        }
    }
}

fn seed_loop_entry_ref_slots(
    pcdep: &[(u8, u16, u16)],
    num_vable_scalars: usize,
    mut box_at: impl FnMut(usize) -> Option<majit_ir::OpRef>,
    mut seed: impl FnMut(u8, u16, majit_ir::OpRef),
) {
    for &(bank, color, slot) in pcdep {
        if bank != 1 {
            continue;
        }
        if let Some(opref) = box_at(num_vable_scalars + slot as usize)
            && !opref.is_none()
        {
            seed(color as u8, slot, opref);
        }
    }
}

/// The pc the interpreter resumes `frame` at, read back out of the frame the
/// blackhole left: `PyFrame::next_instr`.  For `last_instr >= 0` that is
/// `last_instr + 1`; an unstarted generator (`last_instr == -1`) rests on
/// the `POP_TOP` after `RETURN_GENERATOR`.
///
/// Used by the bail arms, which have no green list to take a coordinate from
/// and do not need one — the frame already carries its own.
fn frame_resume_py_pc(frame: usize) -> usize {
    unsafe { (*(frame as *const pyre_interpreter::PyFrame)).next_instr() }
}

/// Stamp the CRN resume coordinate on the frame the blackhole wrote.
///
/// `handle_jitexception` (`warmspot.py`) re-enters the portal with the
/// greens and reds the exception carries; the frame is among the reds, and
/// nothing reconstructs its contents.  It can afford that because the
/// blackhole's virtualizable ops are write-through —
/// `bhimpl_setarrayitem_vable_r` and `bhimpl_setfield_vable_i`
/// (`blackhole.py`) fetch the array out of the virtualizable and
/// store into it — so by the time `bhimpl_jit_merge_point` raises
/// (`blackhole.py`) the frame already holds the driven region's
/// result.  That raise only fires at the bottommost level, which is the portal
/// frame: `convert_and_run_from_pyjitpl` links `framestack[0]` last, so
/// `nextblackholeinterp is None` names the root and no other.
///
/// The drive's vable ops address the frame held in the jitcode's own
/// frame register, which the caller gates to be the live virtualizable
/// (`initialize_virtualizable` / `read_boxes`). Portal and bridge walks
/// pin or borrow that same object (`FrameBox::pin_existing` /
/// `FrameBox::non_owning`).
///
/// `last_instr` is the one coordinate the drive does not leave resume-ready: it
/// stops at the merge point having recorded the pc it is AT, and resuming there
/// needs the pc before it.  Stamping without this normalization resumes one
/// opcode past the loop header — measured on
/// `getframe_root_loop_force_blackhole_crn` and
/// `getframe_root_loop_force_while_merge`, which then produce no output at all.
/// The adopt stores `last_instr = resume_py_pc - 1`. It does not recompute
/// `valuestackdepth` or clear the stack.
///
/// ⭐Infallible, and that is the whole point.  The register-image rebuild this
/// replaces had to validate pcdep coverage, register-bank bounds and NULL Refs,
/// and every one of those checks could only fail AFTER the drive had already
/// executed the region — a decline that hands an executed region back to a
/// replay that runs it again.  Upstream has no such path, and neither does
/// this.
fn adopt_blackhole_crn(frame: usize, resume_py_pc: usize) {
    unsafe {
        (*(frame as *mut pyre_interpreter::PyFrame)).set_last_instr_from_next_instr(resume_py_pc);
        // `handle_jitexception` (`warmspot.py`) ContinueRunningNormally calls
        // `portal_ptr(*args)`. It neither recomputes `valuestackdepth` nor
        // clears the stack: `bhimpl_setfield_vable_i` /
        // `bhimpl_setarrayitem_vable_r` (`blackhole.py`) already wrote those
        // vable fields, and `dispatch` (`interp_jit.py`) promotes the live
        // `valuestackdepth`.
    }
}

/// Canonical `CodeObject*` for the live portal frame, matching
/// `MetaInterpStaticData::canonical_code_key_opt`: the frame's `PyCode`
/// wrapper unwraps through `w_code_get_ptr`.
fn live_root_code_key(root_addr: usize) -> Option<usize> {
    if root_addr == 0 {
        return None;
    }
    // SAFETY: `root_addr` is the live portal `PyFrame` the walk and the
    // adopter identity gate already named.
    let pycode = unsafe { (*(root_addr as *const pyre_interpreter::PyFrame)).pycode };
    if pycode.is_null() {
        return None;
    }
    #[cfg(debug_assertions)]
    debug_assert!(
        unsafe { pyre_interpreter::pycode::is_code(pycode as pyre_object::PyObjectRef) },
        "live_root_code_key `pycode` must be a PyCode wrapper"
    );
    let raw = unsafe { pyre_interpreter::w_code_get_ptr(pycode as pyre_object::PyObjectRef) };
    if raw.is_null() {
        None
    } else {
        Some(raw as usize)
    }
}

/// True when `latched_index` is a jitcode of the live root's own code object.
///
/// Portal and per-fn jitcodes of one function share that code object, so
/// comparing jitcode indices would refuse a valid root image.
/// `convert_and_run_from_pyjitpl` / `_run_forever` only raise
/// `DoneWithThisFrame*` from the outermost (portal) frame.  A latched image
/// whose first Python level is any other function's code would stash that
/// frame's return as the bridge result before the root's remaining body ran.
fn latched_is_live_root_code(latched_index: usize, root_addr: usize) -> bool {
    let Ok(index) = i32::try_from(latched_index) else {
        return false;
    };
    let Some(latched) = crate::state::pyjitcode_for_jitcode_index(index) else {
        return false;
    };
    if latched.code_ptr.is_null() {
        return false;
    }
    live_root_code_key(root_addr) == Some(latched.code_ptr as usize)
}

/// In-place (bridge) path stamps the CRN resume coordinate on the walk's
/// live frame and records a restart pc. Portal cash has already
/// dropped that handle: the net of that round trip is `last_instr` on
/// the live root, and `WALK_END_RESTART_PC` stays empty.
fn apply_blackhole_crn_outcome(cf_addr: Option<usize>, live_root: usize, resume_py_pc: usize) {
    adopt_blackhole_crn(cf_addr.unwrap_or(live_root), resume_py_pc);
    if cf_addr.is_some() {
        WALK_END_RESTART_PC.with(|slot| slot.set(Some(resume_py_pc)));
    }
}

/// The walk's open root brackets, back at their own root-stack indices while
/// the blackhole runs the frames that hold those indices.
///
/// Slots above the image's base belong to scopes of the driving native frames
/// (they were pushed after the walk rewound the stack). They are set aside for
/// the drive and written back when it ends.
pub struct ReopenedRootBrackets {
    depth: usize,
    displaced: majit_metainterp::blackhole::OpenRootBrackets,
}

impl ReopenedRootBrackets {
    #[must_use = "dropping the guard closes the brackets"]
    pub fn reopen(image: majit_metainterp::blackhole::OpenRootBrackets) -> Option<Self> {
        if image.is_empty() {
            return None;
        }
        let depth = pyre_object::gc_roots::shadow_stack_len();
        let displaced = crate::jitcode_dispatch::copy_root_stack_from(image.base);
        rewind_root_stack(image.base);
        // Slots between the live depth and the base belonged to scopes the
        // walk opened for itself; nothing reads them again.
        let words: Vec<pyre_object::PyObjectRef> = (depth..image.base)
            .map(|_| 0)
            .chain(image.words())
            .map(|word| word as pyre_object::PyObjectRef)
            .collect();
        pyre_object::gc_roots::publish_roots(&words);
        Some(Self { depth, displaced })
    }
}

impl Drop for ReopenedRootBrackets {
    fn drop(&mut self) {
        rewind_root_stack(self.depth.min(self.displaced.base));
        let words: Vec<pyre_object::PyObjectRef> = self
            .displaced
            .words()
            .map(|word| word as pyre_object::PyObjectRef)
            .collect();
        pyre_object::gc_roots::publish_roots(&words);
    }
}

fn rewind_root_stack(depth: usize) {
    let cell = pyre_object::gc_roots::shadow_stack_cell();
    pyre_object::gc_roots::shadow_stack_cell_truncate(cell, depth);
}

struct SingleFrameBlackholeCash {
    miframe: majit_metainterp::MIFrame,
    banks: majit_metainterp::BlackholeAbortBanks,
    last_exc_value: i64,
    raising_exception: bool,
    virtualizable_info: std::sync::Arc<majit_metainterp::virtualizable::VirtualizableInfo>,
    stack_base: usize,
    commit_leg: WalkEndCommitLeg,
    root_brackets: majit_metainterp::blackhole::OpenRootBrackets,
    cpu: *const dyn majit_backend::Backend,
    metainterp_sd: std::sync::Arc<MetaInterpStaticData>,
    jitcode_index: i32,
    shadow_stack_base: usize,
    shadow_stack: Vec<i64>,
}

struct MultiFrameBlackholeCash {
    framestack: majit_metainterp::MIFrameStack,
    banks: Vec<majit_metainterp::BlackholeAbortBanks>,
    last_exc_value: i64,
    raising_exception: bool,
    virtualizable_info: std::sync::Arc<majit_metainterp::virtualizable::VirtualizableInfo>,
    stack_base: usize,
    per_level: Vec<(u16, usize)>,
    commit_leg: WalkEndCommitLeg,
    root_brackets: majit_metainterp::blackhole::OpenRootBrackets,
    cpu: *const dyn majit_backend::Backend,
    metainterp_sd: std::sync::Arc<MetaInterpStaticData>,
    shadow_stack_base: usize,
    shadow_stack: Vec<i64>,
}

/// Drive a staged single-frame blackhole and publish its outcome.
///
/// `cf_addr` is the walk's concrete virtualizable (the live `PyFrame`).
/// The portal cash path has already torn its handle down
/// (`run_blackhole_interp_to_cancel_tracing` order: `aborted_tracing`
/// then `convert_and_run_from_pyjitpl`), so it passes `None` and writes
/// the resume coordinate onto the live root directly.
fn cash_single_frame_blackhole(
    mut staged: SingleFrameBlackholeCash,
    live_frame: *mut pyre_interpreter::PyFrame,
    cf_addr: Option<usize>,
    flush_committed: Option<&std::cell::Cell<bool>>,
) -> bool {
    macro_rules! sfdbg {
        ($($a:tt)*) => {
            if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                eprintln!("[s1-adopt] {}", format!($($a)*));
            }
        };
    }
    // SAFETY: `staged.cpu` is the pointer `TraceCtx::blackhole_cpu` held;
    // `MetaInterp.backend` outlives `abort_trace_live`.
    let cpu = unsafe { &*staged.cpu };
    let virtualizable_info = std::sync::Arc::as_ptr(&staged.virtualizable_info);
    let _restore =
        restore_latched_shadow_stack_at(&mut staged.shadow_stack, staged.shadow_stack_base);
    WALK_HANDED_TO_BLACKHOLE.with(|c| c.set(true));
    let reopened = ReopenedRootBrackets::reopen(std::mem::take(&mut staged.root_brackets));
    let terminal = majit_metainterp::drive_single_frame_blackhole(
        &mut staged.miframe,
        cpu,
        majit_metainterp::blackhole::StateFieldLayout::default(),
        virtualizable_info,
        live_frame as i64,
        staged.stack_base,
        staged.metainterp_sd.as_ref(),
        staged.last_exc_value,
        staged.raising_exception,
        Some(&mut staged.banks),
    );
    drop(reopened);
    // The blackhole roots and forwards both its Ref bank and the virtualizable
    // in place. A collection during the drive can therefore move the live frame
    // away from the pre-drive identity, so the post-drive identity
    // has to come from one of those forwarded channels.
    //
    // The frame red is not that channel. The `-live-` marker hook clears every
    // Ref register the marker's live set omits, so the register reads 0 as soon
    // as the drive stops past that register's last use — which is the ordinary
    // shape for a frame that ran to its return. The driver roots the frame
    // address separately for exactly this reason; read it there.
    let forwarded_root_addr = terminal.virtualizable_ptr as usize;
    assert!(
        forwarded_root_addr != 0,
        "post-blackhole drive returned no virtualizable for a preflighted frame"
    );
    // Its own prefix: this is not a decline, and reading it as one is exactly
    // the confusion that made the CRN arm look unreachable.
    if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
        eprintln!(
            "[s1-drive-outcome] {}",
            match terminal.outcome {
                majit_metainterp::jitexc::JitException::ContinueRunningNormally(_) =>
                    "ContinueRunningNormally",
                majit_metainterp::jitexc::JitException::DoneWithThisFrameVoid =>
                    "DoneWithThisFrameVoid",
                majit_metainterp::jitexc::JitException::DoneWithThisFrameInt(_) =>
                    "DoneWithThisFrameInt",
                majit_metainterp::jitexc::JitException::DoneWithThisFrameRef(_) =>
                    "DoneWithThisFrameRef",
                majit_metainterp::jitexc::JitException::DoneWithThisFrameFloat(_) =>
                    "DoneWithThisFrameFloat",
                majit_metainterp::jitexc::JitException::ExitFrameWithExceptionRef(_) =>
                    "ExitFrameWithExceptionRef",
                majit_metainterp::jitexc::JitException::BailToInterpreter => "BailToInterpreter",
            }
        );
    }
    match terminal.outcome {
        majit_metainterp::jitexc::JitException::ContinueRunningNormally(ref args) => {
            // The portal's `jit_merge_point` carries `py_pc` as its first int
            // green. Upstream indexes that green unconditionally
            // (`warmspot.py`); a missing one is a codewriter invariant
            // failure, never a licence to replay an already-driven region.
            let &resume_py_pc = args.green_int.first().expect(
                "post-blackhole ContinueRunningNormally has no resume pc; \
                 replay is forbidden after blackhole effects",
            );
            let resume_py_pc = resume_py_pc as usize;
            apply_blackhole_crn_outcome(cf_addr, forwarded_root_addr, resume_py_pc);
            sfdbg!("adopted with green resume_py_pc={resume_py_pc}");
        }
        // pyre-only (`JitException::BailToInterpreter`): the chain stopped
        // on an `abort_permanent` marker or on a callee whose address never
        // resolved.  The frame produced no value and must not be given one —
        // routing this through the void arm made the aborted statement's
        // result a Python-visible `None`.
        //
        // An abort that reaches a running blackhole is resumable only if it
        // stopped on a Python opcode boundary with the frame's own resume
        // coordinate already stamped; then the handoff is the CRN one with the
        // coordinate read back out of the frame instead of out of the green
        // list.  Declining is not available after the drive — see this path's
        // note on post-drive declines — so the condition is asserted instead.
        //
        // `abort_permanent` is the abort that stamps such a coordinate, and
        // `abort` itself never reaches dispatch (`PyJitCode::has_abort_opcode`
        // gates the jitcode out at resolution).  `reject_unresolved_call` is
        // the third producer and it stops wherever the declined call sat,
        // which is a jitcode position inside an instruction, not at its
        // boundary: whatever this run applied between the last stamped
        // boundary and the reject — an earlier residual in the same span, or
        // residuals inside an inlined callee subtree — is applied a second
        // time when the interpreter re-runs from the stamped pc.  That is the
        // cost #326 removed the rollback snapshot to stop paying.
        //
        // `call_jit.rs` already refuses this state on the guard-failure resume
        // path.  Asserting it here puts both consumers of `aborted` on one
        // contract; before this, the consumer that absorbed the abort cited
        // the consumer that panics on it as its authority.
        majit_metainterp::jitexc::JitException::BailToInterpreter => {
            // Reported on the way through, alongside the multi-frame arm's
            // report of the same handoff: a census that speaks only when the
            // coordinate is wrong cannot separate `never wrong` from `never
            // reached`, and only the single-frame arm can say the chain had one
            // level and therefore no coordinate to get wrong.
            if majit_metainterp::majit_log_enabled() {
                eprintln!("[blackhole-resume] single-frame bail");
            }
            assert!(
                terminal.abort_permanent_bail,
                "single-frame blackhole bailed without an abort_permanent \
                 marker at position {} (last opcode {}); the stamped resume \
                 coordinate names an earlier boundary, so adopting it replays \
                 whatever this run already applied past it",
                terminal.position, terminal.last_opcode_position,
            );
            let resume_py_pc = frame_resume_py_pc(forwarded_root_addr);
            apply_blackhole_crn_outcome(cf_addr, forwarded_root_addr, resume_py_pc);
            sfdbg!("adopted bail with resume_py_pc={resume_py_pc}");
        }
        majit_metainterp::jitexc::JitException::DoneWithThisFrameVoid => {
            crate::jitcode_dispatch::fbw_finish_concrete_set(crate::state::ConcreteValue::Null);
        }
        majit_metainterp::jitexc::JitException::DoneWithThisFrameInt(value) => {
            crate::jitcode_dispatch::fbw_finish_concrete_set(crate::state::ConcreteValue::Int(
                value,
            ));
        }
        majit_metainterp::jitexc::JitException::DoneWithThisFrameRef(value) => {
            crate::jitcode_dispatch::fbw_finish_concrete_set(crate::state::ConcreteValue::Ref(
                value.as_usize() as pyre_object::PyObjectRef,
            ));
        }
        majit_metainterp::jitexc::JitException::DoneWithThisFrameFloat(value) => {
            crate::jitcode_dispatch::fbw_finish_concrete_set(crate::state::ConcreteValue::Float(
                value,
            ));
        }
        majit_metainterp::jitexc::JitException::ExitFrameWithExceptionRef(value) => {
            if let Some(cf_addr) = cf_addr {
                publish_terminal_raise_coordinate(
                    staged.jitcode_index,
                    terminal.last_opcode_position,
                    &[cf_addr, forwarded_root_addr],
                );
            } else {
                publish_terminal_raise_coordinate(
                    staged.jitcode_index,
                    terminal.last_opcode_position,
                    &[forwarded_root_addr],
                );
            }
            // A raise that reaches this terminal came out of a residual
            // helper that published into the backend `_store_exception`
            // cells as well (`publish_residual_call_exception`); the
            // blackhole's in-frame catch (`route_to_catch`) drains those
            // cells, but a raise that leaves the frame keeps them.  From
            // here the exception lives in the walk's finish-raise channel
            // only, so drain the cells — a survivor is read by the next
            // compiled trace's `must_save_exception` guard and delivered
            // as that frame's own raise.
            if let Some(cb) = crate::callbacks::try_get() {
                (cb.drain_backend_jit_exc)();
            }
            crate::jitcode_dispatch::fbw_finish_raise_set(crate::state::ConcreteValue::Ref(
                value.as_usize() as pyre_object::PyObjectRef,
            ));
        }
    }
    crate::jitcode_dispatch::discard_escape_flush_undo();
    crate::jitcode_dispatch::fbw_foriter_inflight_clear();
    if let Some(flush_committed) = flush_committed {
        let _ = commit_walk_end(flush_committed, staged.commit_leg, WalkEndResume::Terminal);
    }
    fbw_diag::bump(fbw_diag::BLACKHOLE_ADOPTED_SINGLE_FRAME);
    if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
        eprintln!(
            "[fbw-blackhole] adopted single-frame terminal at jitcode_index={} \
             position={} last_opcode_position={}",
            staged.jitcode_index, terminal.position, terminal.last_opcode_position,
        );
    }
    majit_metainterp::recycle_standalone_frame(staged.miframe);
    true
}

/// Drive a staged multi-frame blackhole and publish its outcome.
///
/// Enter/leave closures, recursion guards, `ec.topframeref`, and the
/// builder belong here (`convert_and_run_from_pyjitpl`), not in the walk
/// that only staged the image.
fn cash_multi_frame_blackhole(
    mut staged: MultiFrameBlackholeCash,
    live_frame: *mut pyre_interpreter::PyFrame,
    cf_addr: Option<usize>,
    flush_committed: Option<&std::cell::Cell<bool>>,
) -> bool {
    let live_root_addr = live_frame as usize;
    // FBW abort banks are a host Vec. `_copy_data_from_miframe` boxes are
    // GC fields; root the same words before `enter_recursive_frame`
    // (`shadowstack.py` `push_roots`).
    majit_metainterp::blackhole::fill_abort_bank_ref_fallbacks(
        &mut staged.banks,
        &staged.framestack,
    );
    let mut packed_bank_refs =
        majit_metainterp::blackhole::pack_abort_banks_ref_words(&staged.banks);
    let bank_exc_index = (staged.last_exc_value != 0).then(|| {
        let index = packed_bank_refs.len();
        packed_bank_refs.push(staged.last_exc_value);
        index
    });
    let _bank_ref_roots = ResumeRefSliceRoots::arm(&mut packed_bank_refs);
    majit_metainterp::blackhole::apply_abort_banks_ref_words(
        &mut staged.banks,
        bank_exc_index
            .map(|index| &packed_bank_refs[..index])
            .unwrap_or(&packed_bank_refs),
    );
    if let Some(index) = bank_exc_index {
        staged.last_exc_value = packed_bank_refs[index];
    }
    let mut per_frame: Vec<(i64, usize)> = staged
        .per_level
        .iter()
        .enumerate()
        .map(|(i, &(frame_reg, nlocals_base))| {
            if frame_reg == u16::MAX {
                (0, 0)
            } else if i == 0 {
                (live_root_addr as i64, nlocals_base)
            } else {
                let ptr = staged
                    .banks
                    .get(i)
                    .and_then(|frame_banks| frame_banks.ref_word(frame_reg as usize))
                    .unwrap_or(0);
                (ptr, nlocals_base)
            }
        })
        .collect();
    let mut frame_ptrs: Vec<i64> = per_frame.iter().map(|&(ptr, _)| ptr).collect();
    let _frame_ptr_roots = ResumeRefSliceRoots::arm(&mut frame_ptrs);
    let ec =
        pyre_interpreter::call::getexecutioncontext() as *mut pyre_interpreter::PyExecutionContext;
    // Rooted for the whole drive: once the tracer stores a `JitVirtualRef` in
    // the chain the displaced value is a nursery object, and a collection
    // inside the drive would leave the restore below writing back a pre-move
    // pointer.
    let saved_root =
        majit_gc::shadow_stack::push(majit_ir::GcRef(unsafe { (*ec).topframeref() } as usize));
    // The live frame is rooted for the same window and for a stronger reason:
    // a compiled trace allocates an inlined callee's `PyFrame` with its own
    // `NewWithVtable`, which the GC rewriter lowers to a nursery allocation,
    // so the first minor collection the chain triggers moves it.  Every read
    // of the live root below the drive — the CRN handoff, the raise
    // coordinate — would otherwise take
    // the vacated block,
    // whose `valuestackdepth` and locals are free nursery space.  This is the
    // same recovery the single-frame path makes from its post-drive frame
    // register, and the same hazard `resume_mainloop` roots each level's
    // `virtualizable_ptr` slot against.
    let live_root = majit_gc::shadow_stack::push(majit_ir::GcRef(frame_ptrs[0] as usize));
    // `enter`: publish `ec.topframeref = <this level's frame>` before it runs.
    let set_topframeref = |frame_ptr: i64| {
        if frame_ptr == 0 {
            // Codeless continuation: no PyFrame to publish. `finish_level`
            // already restored `topframeref` to the leaving callee's
            // `f_backref` (`executioncontext.py leave`).
            return;
        }
        unsafe {
            (*ec).set_topframeref(frame_ptr as *mut pyre_interpreter::PyFrame);
        }
    };
    // `pyopcode.py RETURN_VALUE` / `pyopcode.py
    // handle_operation_error`: mark each level finished as it returns to its
    // caller, the store the walker performs at the `*_return` jitcode ops.
    //
    // A frame costs exactly one recursion unit however it runs
    // (`enter_recursive_frame`), and driving one here is the fourth way, the
    // one that charges nothing on its own: every level below the root was
    // minted by the walk rather than by an interpreter activation.  Charge
    // them for the drive and give each unit back as its level returns, so a
    // recursion that bottoms out inside the drive sees the budget it would
    // have seen interpreted -- otherwise `sys.setrecursionlimit`'s cutoff
    // moves by the chain's depth on exactly the round an abort is adopted.
    // The root is already accounted and never reaches the leave callback, so
    // omit it: the vector then contains exactly one guard for every callback
    // pop, in outer-to-inner order.
    // `frame_ptrs` was forwarded across the publish above. `per_frame` still
    // holds the pre-move addresses the drive would bind as virtualizables.
    for (slot, &ptr) in per_frame.iter_mut().zip(frame_ptrs.iter()) {
        slot.0 = ptr;
    }
    let level_recursion = std::cell::RefCell::new(
        per_frame
            .iter()
            .skip(1)
            .filter_map(|&(frame_ptr, _)| {
                (frame_ptr != 0).then(|| {
                    pyre_interpreter::call::enter_recursive_frame(
                        frame_ptr as *const pyre_interpreter::PyFrame,
                    )
                })
            })
            .collect::<Vec<_>>(),
    );
    // `enter_recursive_frame` can collect; write the forwarded words back
    // before the banks reach `convert_and_run_from_pyjitpl`.
    majit_metainterp::blackhole::apply_abort_banks_ref_words(
        &mut staged.banks,
        bank_exc_index
            .map(|index| &packed_bank_refs[..index])
            .unwrap_or(&packed_bank_refs),
    );
    if let Some(index) = bank_exc_index {
        staged.last_exc_value = packed_bank_refs[index];
    }

    if per_frame.iter().any(|&(ptr, _)| ptr == 0) {
        crate::jitcode_dispatch::census_record("CodelessContinuationAdopted");
        if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            eprintln!("[s2-adopt-state] codeless continuation kept in framestack");
        }
    }
    // `pyjitpl.py finish_setup` stores one `BlackholeInterpBuilder` on
    // `metainterp_sd.blackholeinterpbuilder`; `convert_and_run_from_pyjitpl`
    // acquires each level's interpreter from that pool.
    // SAFETY: GIL held; the guard is a statement temporary for debug_assert_cpu and no other builder guard is live.
    // SAFETY: `staged.cpu` is the pointer `TraceCtx::blackhole_cpu` held;
    // `MetaInterp.backend` outlives `abort_trace_live`.
    unsafe { staged.metainterp_sd.blackholeinterpbuilder.borrow_mut() }
        .debug_assert_cpu(unsafe { &*staged.cpu });
    let metainterp_sd = std::sync::Arc::clone(&staged.metainterp_sd);
    let mut mf_builder =
        majit_metainterp::SharedBlackholeInterpPool::new(&metainterp_sd.blackholeinterpbuilder);
    // `frame_ptrs` is what `drag_out_root` updates. Copy it again right before
    // the drive so it binds those addresses.
    for (slot, &ptr) in per_frame.iter_mut().zip(frame_ptrs.iter()) {
        slot.0 = ptr;
    }
    // Adopted inner levels now finish through `bh_portal_runner_c`
    // (`portal_ptr`, no second `enter`/`call_trace`) and their
    // `execute_frame` finally (`return_trace`, `leave`) runs here, as in
    // convert.
    let portal_frame = per_frame.first().map(|&(p, _)| p).unwrap_or(0);
    let finish_level = |frame_ptr: i64, exit: majit_metainterp::blackhole::LevelExit| {
        let replaced = crate::state::finish_blackhole_level(frame_ptr, portal_frame, ec, exit);
        if frame_ptr != 0 {
            level_recursion.borrow_mut().pop();
        }
        replaced
    };
    let virtualizable_info = std::sync::Arc::as_ptr(&staged.virtualizable_info);
    let drive_vable = cf_addr.unwrap_or(live_root_addr) as i64;
    let _restore =
        restore_latched_shadow_stack_at(&mut staged.shadow_stack, staged.shadow_stack_base);
    WALK_HANDED_TO_BLACKHOLE.with(|c| c.set(true));
    let reopened = ReopenedRootBrackets::reopen(std::mem::take(&mut staged.root_brackets));
    let majit_metainterp::MultiFrameBlackholeResult {
        outcome,
        terminal: mf_terminal,
    } = majit_metainterp::drive_multi_frame_blackhole(
        &mut mf_builder,
        &mut staged.framestack,
        majit_metainterp::blackhole::StateFieldLayout::default(),
        virtualizable_info,
        // `per_frame` is `Some` just below, and `convert_and_run_from_pyjitpl`
        // then overrides every level's `virtualizable_ptr` /
        // `virtualizable_stack_base` from it (`blackhole.rs`), so this pair
        // never reaches a blackhole level.  Frame 0's vable writes land on
        // `per_frame[0]` — the live frame — which is also what `on_enter_level`
        // publishes as `ec.topframeref`.
        drive_vable,
        staged.stack_base,
        staged.metainterp_sd.as_ref(),
        staged.last_exc_value,
        staged.raising_exception,
        Some(per_frame.as_slice()),
        Some(&set_topframeref as &dyn Fn(i64)),
        Some(&finish_level as &dyn Fn(i64, majit_metainterp::blackhole::LevelExit) -> Option<i64>),
        Some(crate::state::python_portal_bh_jitdrivers_sd(
            staged.metainterp_sd.as_ref(),
        )),
        Some(staged.banks.as_mut_slice()),
    );
    drop(reopened);
    // `leave`: restore `ec.topframeref` to the portal after the inline chain,
    // reading the root back so an in-place forward during the drive is kept.
    let saved_topframeref =
        majit_gc::shadow_stack::get(saved_root).0 as *mut pyre_interpreter::PyFrame;
    // The authoritative post-drive identity of the frame the chain ran on.
    let root_addr = majit_gc::shadow_stack::get(live_root).0;
    // A bail stops the chain without returning through the remaining levels,
    // so their recursion units are still charged.  Each guard owns a
    // shadow-stack slot above `saved_root`: release them innermost first,
    // before that root is popped.
    while let Some(level) = level_recursion.borrow_mut().pop() {
        drop(level);
    }
    majit_gc::shadow_stack::pop_to(saved_root);
    unsafe {
        (*ec).set_topframeref(saved_topframeref);
    }
    // Frame 0's blackhole level ran against `per_frame[0]`, the LIVE frame,
    // because `convert_and_run_from_pyjitpl` overrides each level's
    // `virtualizable_ptr` from `per_frame`. That is also the walk's
    // concrete virtualizable (`initialize_virtualizable` / `read_boxes`).
    match outcome {
        majit_metainterp::jitexc::JitException::ContinueRunningNormally(ref args) => {
            let &resume_py_pc = args.green_int.first().expect(
                "post-blackhole ContinueRunningNormally has no resume pc; \
                 replay is forbidden after blackhole effects",
            );
            let resume_py_pc = resume_py_pc as usize;
            // `resume_py_pc` is deliberately NOT checked.  It is a
            // `depth_at_py_pc` index written through to
            // `frame.last_instr = resume_py_pc - 1`, so 0 is an ordinary
            // coordinate — the single-frame arm hands it to the CRN handoff
            // unfiltered.  Rejecting it here would also decline *after* the
            // chain has been driven, returning to a legacy replay that
            // re-executes what the chain already committed.
            //
            // `cf_addr` needs no check either: the pre-drive
            // `concrete_nlocals(cf_addr)` above already returns `None` for a
            // zero frame (`state.rs` `(frame != 0).then_some(..)?`).  The
            // decline that used to sit here was unreachable AND post-drive,
            // i.e. it could only ever have been an instance of the hazard the
            // comment above names.
            debug_assert!(
                cf_addr != Some(0),
                "pre-drive concrete_nlocals admitted a zero frame"
            );
            // Same handoff as the single-frame arm, for the same reason: the
            // chain's levels wrote their frames through the blackhole's
            // write-through vable ops, and a CRN is raised only at the
            // bottommost level, which `convert_and_run_from_pyjitpl` makes the
            // portal frame.  So the frame already holds the driven result and
            // nothing has to be rebuilt from the terminal register banks.
            // Only the resume coordinate is left to set.
            //
            // This retires three post-drive declines at once — the absent
            // terminal image, the out-of-range terminal jitcode index, and the
            // register-image rebuild's own rejection — each of which handed a
            // chain that had already run back to a replay.
            apply_blackhole_crn_outcome(cf_addr, root_addr, resume_py_pc);
        }
        // pyre-only (`JitException::BailToInterpreter`): the chain stopped
        // on an `abort_permanent` marker or on a callee whose address never
        // resolved.  The frame produced no value and must not be given one —
        // routing this through the void arm made the aborted statement's
        // result a Python-visible `None`.
        //
        // An abort that reaches a running blackhole is resumable only if it
        // stopped on a Python opcode boundary with the frame's own resume
        // coordinate already stamped; then the handoff is the CRN one with the
        // coordinate read back out of the frame instead of out of the green
        // list.  Declining is not available after the drive — see this path's
        // note on post-drive declines — so the condition is asserted instead.
        //
        // `abort_permanent` is the abort that stamps such a coordinate, and
        // `abort` itself never reaches dispatch (`PyJitCode::has_abort_opcode`
        // gates the jitcode out at resolution).  `reject_unresolved_call` is
        // the third producer and it stops wherever the declined call sat,
        // which is a jitcode position inside an instruction, not at its
        // boundary: whatever this run applied between the last stamped
        // boundary and the reject — an earlier residual in the same span, or
        // residuals inside an inlined callee subtree — is applied a second
        // time when the interpreter re-runs from the stamped pc.  That is the
        // cost #326 removed the rollback snapshot to stop paying.
        //
        // `call_jit.rs` already refuses this state on the guard-failure resume
        // path.  Asserting it here puts both consumers of `aborted` on one
        // contract; before this, the consumer that absorbed the abort cited
        // the consumer that panics on it as its authority.
        //
        // The coordinate is the ROOT's.  Unlike the raise arm below, a bail
        // does not walk the chain to the portal before taking its terminal
        // image (`blackhole.rs handle_jitexception` refuses one ahead of that
        // walk), so the terminal is whichever level stopped — and a level
        // below the root leaves the root stamped at its own CALL.  Resuming
        // there re-enters a callee that has already run part of its body.
        // Handing the chain back instead of the root alone is a handoff pyre
        // does not have, so the mismatch is reported rather than repaired:
        // the same shape, and the same reporting, as the portal CRN/frame
        // identity mismatch `eval.rs pyre_portal_runner` logs.
        majit_metainterp::jitexc::JitException::BailToInterpreter => {
            // The arrival, ahead of the mismatch report below, so a run that
            // never mismatches still says whether it ever got here.
            if majit_metainterp::majit_log_enabled() {
                eprintln!("[blackhole-resume] multi-frame bail");
            }
            // An absent image is the chain reporting no terminal at all, which
            // the arm below already treats as "nothing to check against the
            // root"; there is no flag to read and nothing this assert can say.
            if let Some(image) = mf_terminal.as_ref() {
                assert!(
                    image.abort_permanent_bail,
                    "multi-frame blackhole bailed without an abort_permanent \
                     marker: terminal jitcode={} position={} (last opcode {})",
                    image.jitcode_index, image.position, image.last_opcode_position,
                );
            }
            // Preflight must have refused a non-root remaining body that can
            // `reject_unresolved_call`. A terminal whose pycode is not the
            // root's is that hole surviving into the drive: the root stays
            // stamped at its CALL. Compute the mismatch even when the majit
            // log is off; `jit_strict_mode` panics, otherwise the existing
            // log line and the existing root-coordinate resume stay.
            let terminal_mismatch = mf_terminal.as_ref().and_then(|image| {
                let index = i32::try_from(image.jitcode_index).ok()?;
                let terminal = crate::state::pyjitcode_for_jitcode_index(index)?;
                if terminal.code_ptr.is_null() {
                    return None;
                }
                let root_code =
                    unsafe { (*(root_addr as *const pyre_interpreter::PyFrame)).pycode };
                if std::ptr::eq(terminal.code_ptr as *const (), root_code) {
                    None
                } else {
                    Some((image.jitcode_index, terminal.code_ptr, root_code))
                }
            });
            if let Some((jitcode_index, terminal_code, root_code)) = terminal_mismatch {
                if majit_metainterp::jit_strict_mode() {
                    panic!(
                        "[blackhole-resume] bail terminal is not the root frame: \
                         terminal jitcode={jitcode_index} code={terminal_code:p} \
                         root code={root_code:p} — the root's stamped coordinate \
                         names its own CALL, not where the chain stopped"
                    );
                }
                if majit_metainterp::majit_log_enabled() {
                    eprintln!(
                        "[blackhole-resume] bail terminal is not the root frame: \
                         terminal jitcode={jitcode_index} code={terminal_code:p} \
                         root code={root_code:p} — the root's stamped coordinate \
                         names its own CALL, not where the chain stopped"
                    );
                }
            }
            let resume_py_pc = frame_resume_py_pc(root_addr);
            apply_blackhole_crn_outcome(cf_addr, root_addr, resume_py_pc);
        }
        majit_metainterp::jitexc::JitException::DoneWithThisFrameVoid => {
            crate::jitcode_dispatch::fbw_finish_concrete_set(crate::state::ConcreteValue::Null);
        }
        majit_metainterp::jitexc::JitException::DoneWithThisFrameInt(value) => {
            crate::jitcode_dispatch::fbw_finish_concrete_set(crate::state::ConcreteValue::Int(
                value,
            ));
        }
        majit_metainterp::jitexc::JitException::DoneWithThisFrameRef(value) => {
            crate::jitcode_dispatch::fbw_finish_concrete_set(crate::state::ConcreteValue::Ref(
                value.as_usize() as pyre_object::PyObjectRef,
            ));
        }
        majit_metainterp::jitexc::JitException::DoneWithThisFrameFloat(value) => {
            crate::jitcode_dispatch::fbw_finish_concrete_set(crate::state::ConcreteValue::Float(
                value,
            ));
        }
        majit_metainterp::jitexc::JitException::ExitFrameWithExceptionRef(value) => {
            // The terminal image is the BOTTOMMOST level, which
            // `convert_and_run_from_pyjitpl` made the portal frame — i.e. the
            // one `cf_addr` / `root_addr` represent, the frame the raise is
            // about to leave.  Same publication as the single-frame arm.
            if let Some(image) = mf_terminal.as_ref()
                && let Ok(jitcode_index) = i32::try_from(image.jitcode_index)
            {
                if let Some(cf_addr) = cf_addr {
                    publish_terminal_raise_coordinate(
                        jitcode_index,
                        image.last_opcode_position,
                        &[cf_addr, root_addr],
                    );
                } else {
                    publish_terminal_raise_coordinate(
                        jitcode_index,
                        image.last_opcode_position,
                        &[root_addr],
                    );
                }
            }
            // Same cell drain as the single-frame arm, for the same reason:
            // the raise leaves the blackhole without an in-frame catch, so
            // nothing downstream drains the backend `_store_exception`
            // cells the raising helper published into.
            if let Some(cb) = crate::callbacks::try_get() {
                (cb.drain_backend_jit_exc)();
            }
            crate::jitcode_dispatch::fbw_finish_raise_set(crate::state::ConcreteValue::Ref(
                value.as_usize() as pyre_object::PyObjectRef,
            ));
        }
    }
    crate::jitcode_dispatch::discard_escape_flush_undo();
    crate::jitcode_dispatch::fbw_foriter_inflight_clear();
    if let Some(flush_committed) = flush_committed {
        let _ = commit_walk_end(flush_committed, staged.commit_leg, WalkEndResume::Terminal);
    }
    fbw_diag::bump(fbw_diag::BLACKHOLE_ADOPTED_MULTI_FRAME);
    if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
        eprintln!(
            "[fbw-blackhole] adopted multi-frame terminal depth={}",
            staged.framestack.len()
        );
    }
    true
}

/// Rebuild the portal cash's per-level `(frame_reg, nlocals_base)` vector
/// with the same functions the adopt step uses (`portal_red_regs_at`,
/// `BlackholeAbortBanks::ref_word`, `concrete_nlocals`). A failure after adopt
/// committed is an invariant break, not a silent skip.
fn portal_cash_stack_base_and_levels(
    live_frame: *mut pyre_interpreter::PyFrame,
    framestack: &majit_metainterp::MIFrameStack,
    banks: &[majit_metainterp::BlackholeAbortBanks],
) -> (usize, Vec<(u16, usize)>) {
    let stack_base = crate::state::concrete_nlocals(live_frame as usize)
        .unwrap_or_else(|| panic!("portal abort cash: live frame has no concrete nlocals"));
    let mut per_level = Vec::with_capacity(framestack.frames.len());
    for (index, frame) in framestack.frames.iter().enumerate() {
        let jitcode_index = i32::try_from(frame.jitcode.index()).unwrap_or_else(|_| {
            panic!(
                "portal abort cash: frame {index} jitcode index {} out of range",
                frame.jitcode.index()
            )
        });
        let frame_reg = crate::state::portal_red_regs_at(jitcode_index).0;
        if frame_reg == u16::MAX {
            per_level.push((u16::MAX, 0));
            continue;
        }
        let Some(frame_ptr) = banks
            .get(index)
            .and_then(|frame_banks| frame_banks.ref_word(frame_reg as usize))
        else {
            panic!("portal abort cash: frame {index} reg {frame_reg} unstamped");
        };
        if frame_ptr == 0 {
            panic!("portal abort cash: frame {index} reg {frame_reg} is null");
        }
        let Some(frame_stack_base) = crate::state::concrete_nlocals(frame_ptr as usize) else {
            panic!("portal abort cash: frame {index} {frame_ptr:#x} has no concrete nlocals");
        };
        per_level.push((frame_reg, frame_stack_base));
    }
    (stack_base, per_level)
}

/// Cash a portal-walker blackhole after `aborted_tracing`.
///
/// The image lives on the aborting `MetaInterp` (`TraceCtx.aborted_framestack`,
/// then `pending_abort_blackhole`), as `run_blackhole_interp_to_cancel_tracing`
/// reads `metainterp.framestack`; a stash left by an earlier abort is dropped
/// at the next `merge_point` like the interpret path's. The live root is the
/// portal frame `compile_and_run_once` still holds; every other frame address
/// is re-read from the payload's rooted MIFrame registers.
pub fn run_staged_walker_blackhole(
    live_frame: *mut pyre_interpreter::PyFrame,
    pending: PendingAbortBlackhole,
    cpu: *const dyn majit_backend::Backend,
    metainterp_sd: std::sync::Arc<MetaInterpStaticData>,
) -> bool {
    let PendingAbortBlackhole {
        mut framestack,
        last_exc_value,
        raising_exception,
        abort_banks,
        mut shadow_stack,
        ..
    } = pending;
    // Host Drop already truncated to the capture base; restore the suffix
    // here so cash's pyobject restore is a no-op (`resume.py`
    // `blackhole_from_resumedata`).
    let _restore = restore_latched_shadow_stack(&mut shadow_stack);
    match framestack.len() {
        0 => false,
        1 => {
            let mut banks = abort_banks
                .expect("portal abort cash: walker-published image must carry abort banks");
            assert_eq!(
                banks.len(),
                1,
                "portal abort cash: single-frame stack must carry one abort bank"
            );
            let banks = banks
                .pop()
                .expect("portal abort cash: single-frame banks were empty");
            let miframe = framestack
                .pop()
                .expect("portal abort cash: single-frame stack was empty");
            let jitcode_index = i32::try_from(miframe.jitcode.index()).unwrap_or_else(|_| {
                panic!(
                    "portal abort cash: jitcode index {} no longer fits i32",
                    miframe.jitcode.index()
                )
            });
            let stack_base = crate::state::concrete_nlocals(live_frame as usize)
                .unwrap_or_else(|| panic!("portal abort cash: live frame has no concrete nlocals"));
            cash_single_frame_blackhole(
                SingleFrameBlackholeCash {
                    miframe,
                    banks,
                    last_exc_value,
                    raising_exception,
                    virtualizable_info: crate::frame_layout::build_pyframe_virtualizable_info(),
                    stack_base,
                    commit_leg: WalkEndCommitLeg::WalkAbort,
                    root_brackets,
                    cpu,
                    metainterp_sd,
                    jitcode_index,
                    shadow_stack_base: 0,
                    shadow_stack: Vec::new(),
                },
                live_frame,
                None,
                None,
            )
        }
        _ => {
            let banks = abort_banks
                .expect("portal abort cash: walker-published image must carry abort banks");
            let (stack_base, per_level) =
                portal_cash_stack_base_and_levels(live_frame, &framestack, &banks);
            cash_multi_frame_blackhole(
                MultiFrameBlackholeCash {
                    framestack,
                    banks,
                    last_exc_value,
                    raising_exception,
                    virtualizable_info: crate::frame_layout::build_pyframe_virtualizable_info(),
                    stack_base,
                    per_level,
                    commit_leg: WalkEndCommitLeg::WalkAbort,
                    root_brackets,
                    cpu,
                    metainterp_sd,
                    shadow_stack_base: 0,
                    shadow_stack: Vec::new(),
                },
                live_frame,
                None,
                None,
            )
        }
    }
}

/// Publish the portal walker's abort image onto the aborting `TraceCtx`.
///
/// The image lives on the aborting `MetaInterp` (`TraceCtx.aborted_framestack`,
/// then `pending_abort_blackhole`), as `run_blackhole_interp_to_cancel_tracing`
/// reads `metainterp.framestack`; a stash left by an earlier abort is dropped
/// at the next `merge_point` like the interpret path's.
fn publish_portal_abort_image(
    ctx: &mut TraceCtx,
    stack: majit_metainterp::MIFrameStack,
    last_exc_value: i64,
    raising_exception: bool,
    banks: Vec<majit_metainterp::BlackholeAbortBanks>,
    shadow_stack: Vec<i64>,
) {
    assert!(
        ctx.aborted_framestack.is_none(),
        "portal walk abort found a leftover aborted_framestack; it must be empty when a portal walk aborts"
    );
    ctx.aborted_walk = Some(AbortedWalkImage {
        last_exc_value,
        raising_exception,
        banks,
        shadow_stack,
    });
    ctx.aborted_framestack = Some(stack);
    // The blackhole holds in-flight FOR_ITER items in registers
    // (`_copy_data_from_miframe`); the legacy deliver in `eval.rs` must
    // not re-apply them.
    crate::jitcode_dispatch::fbw_foriter_inflight_clear();
}

/// ⚠️`drive_single_frame_blackhole` **executes** — `bh.resume_mainloop()`
/// (`jitdriver.rs`) runs the region, allocating and calling.  So every decline
/// AFTER the drive discards work that already happened and returns to a caller
/// that replays it: `try_adopt_force_blackhole` reports `false`, and
/// `run_perfn_walk`'s epilogue then takes the committed escape pc or the legacy
/// replay, both of which re-enter the region.  The locals publish below carries
/// its own undo for exactly that reason; the `mfdbg!` sibling names the same
/// hazard at the multi-frame `resume_py_pc` check as the reason not to add a
/// check there.
///
/// The portal walker (`!ctx.is_bridge_trace`) publishes onto the aborting
/// `MetaInterp` (`TraceCtx.aborted_framestack`, then `pending_abort_blackhole`)
/// as `run_blackhole_interp_to_cancel_tracing` reads `metainterp.framestack`.
/// The bridge walker still drives in place.
///
/// Declines therefore split at the drive:
/// - BEFORE it are free — nothing has run.
/// - AFTER it are the double-apply class, and worse than "a lost
///   optimization": the undo the publish below carries restores the frame, but
///   the region's residual calls already mutated the heap and no undo reaches
///   that.  Measured with the CRN arm forced to decline on
///   `getframe_root_loop_force_blackhole_crn_nonidempotent`: the accumulator
///   comes back right at 199990000 and the list holds 20005 entries for 20000
///   iterations, one extra per declined drive.
///
/// ⭐So this path now has NO post-drive decline, which is what makes it safe to
/// drive loop-bearing bodies at all.  Every arm adopts: `DoneWithThisFrame*`
/// and `ExitFrameWithExceptionRef` record a concrete frame result, and
/// `ContinueRunningNormally` hands the frame over through
/// [`adopt_blackhole_crn`], which validates nothing because it rebuilds
/// nothing. An empty green list is a codewriter contract violation with no
/// upstream counterpart, so it fails loudly instead of returning to replay
/// after the drive has executed.
///
/// Over `pyre/bench/synth` that is 50 frame-terminal adoptions plus 15 CRN
/// adoptions (five each from the three `getframe_root_loop_force_*` fixtures),
/// zero declines, and no corpus file's output differing from the
/// interpreter's.
fn try_adopt_single_frame_blackhole(
    flush_committed: &std::cell::Cell<bool>,
    meta: &mut MetaInterp<PyreMeta>,
    cf_addr: usize,
    live_root_addr: usize,
    commit_leg: WalkEndCommitLeg,
    crossed_inline_subwalk: bool,
) -> bool {
    macro_rules! sfdbg {
        ($($a:tt)*) => {
            if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                eprintln!("[s1-adopt] {}", format!($($a)*));
            }
        };
    }
    // `convert_and_run_from_pyjitpl` copies live `MIFrame` boxes
    // (`blackhole.py` `_copy_data_from_miframe`). An error that crossed
    // an inline sub-walk still names the callee pc, while the latched
    // image is the caller at the call and its banks were not written
    // for that call. Do not adopt that image; drop it here so convert
    // cannot copy it. `handle_guard_failure` then resumes from the
    // guard deadframe (`resume_in_blackhole`).
    if crossed_inline_subwalk {
        sfdbg!("decline leg={commit_leg:?} crossed-inline-subwalk");
        crate::jitcode_dispatch::reset_single_frame_blackhole();
        return false;
    }
    // A zero-effect overlong walk deliberately permits entry replay even when
    // no blackhole image was representable. Only an effectful TraceTooLong
    // carries the irrevocable, fully preflighted adoption contract.
    let preflighted = (commit_leg == WalkEndCommitLeg::TraceTooLong
        && crate::jitcode_dispatch::fbw_executed_effect_count() != 0)
        || commit_leg == WalkEndCommitLeg::SegmentTrace;
    // The full-image legs resume the blackhole at a pc it may leave by
    // arbitrary control flow, including back around a loop header where the
    // jitcode reloads operands from the virtualizable array.  The root operand
    // stack therefore has to be published with the locals
    // (`fill_trace_too_long_register_banks`) for each leg.  `CarrierAbort`
    // joins them: `convert_and_run_from_pyjitpl` copies the paused-CALL
    // banks (`_copy_data_from_miframe`) so `_run_forever` can run the live
    // root's remaining body after the reconstructed callee returns.
    //
    // `WalkAbort` deliberately does NOT join `preflighted` above: that flag
    // promotes a post-latch decline to a release assert, which the too-long arm
    // earns by aborting only once `latch_abort_blackhole` has succeeded
    // (`trace_too_long_abort_safe`).  A capability-gap abort fires regardless of
    // the latch, so its adopt must still be able to decline into legacy replay.
    let publishes_root_stack = commit_leg == WalkEndCommitLeg::TraceTooLong
        || commit_leg == WalkEndCommitLeg::WalkAbort
        || commit_leg == WalkEndCommitLeg::VableEscape
        || commit_leg == WalkEndCommitLeg::SegmentTrace
        || commit_leg == WalkEndCommitLeg::CarrierAbort;
    let Some(mut latched) = crate::jitcode_dispatch::take_single_frame_blackhole() else {
        assert!(
            !preflighted,
            "preflighted blackhole image disappeared before adoption"
        );
        return false;
    };
    // Name the image's producer alongside its resume coordinate.  Each latch
    // derives that coordinate from a different source, and one that lands
    // inside an operand payload stays invisible until the drive decodes the
    // payload byte as an opcode — arbitrarily far from the latch that wrote it.
    if crate::jitcode_dispatch::fbw_debug_abort_enabled() || majit_metainterp::bh_debug_enabled() {
        eprintln!(
            "[s1-adopt] origin={} leg={commit_leg:?} jitcode={} name={:?} pc={} boundary={}",
            latched.origin,
            latched.miframe.jitcode.index(),
            latched.miframe.jitcode.name,
            latched.miframe.pc,
            latched
                .miframe
                .jitcode
                .is_valid_startpoint(latched.miframe.pc),
        );
    }
    let jitcode_index = match i32::try_from(latched.miframe.jitcode.index()) {
        Ok(index) => index,
        Err(_) => {
            assert!(
                !preflighted,
                "preflighted blackhole jitcode index no longer fits i32"
            );
            crate::jitcode_dispatch::relatch_single_frame_blackhole(latched);
            return false;
        }
    };
    if live_trace_ctx(meta).virtualizable_info().is_none() {
        assert!(
            !preflighted,
            "preflighted blackhole virtualizable info disappeared"
        );
        crate::jitcode_dispatch::relatch_single_frame_blackhole(latched);
        return false;
    }
    // The resumed jitcodes operate on `PyFrame`, regardless of which
    // translator-state vinfo happens to remain installed on `TraceCtx` at the
    // walk epilogue.  RPython gets this from each vable field descriptor's
    // `get_vinfo()`; retain the canonical PyFrame Arc for the whole drive.
    let pyframe_vinfo = crate::frame_layout::build_pyframe_virtualizable_info();
    let Some(stack_base) = crate::state::concrete_nlocals(cf_addr) else {
        assert!(
            !preflighted,
            "preflighted blackhole frame lost its concrete locals base"
        );
        crate::jitcode_dispatch::relatch_single_frame_blackhole(latched);
        return false;
    };
    // Two gates used to sit here, and both were scaffolding around a decline
    // that no longer exists.
    //
    // One refused to drive any body containing a loop header, so that no drive
    // could reach a `jit_merge_point` and hence the `ContinueRunningNormally`
    // arm — the only arm that could reject the image.  The other pre-checked
    // pcdep trivia purely to pre-empt the pcdep lookup the register-image
    // rebuild did, deciding before the drive what would otherwise have been
    // decided after the region had already run.  The CRN arm rejects nothing now
    // ([`adopt_blackhole_crn`]) and reads no pcdep, so all either gate could do
    // is refuse an adopt that would have succeeded.
    //
    // Worth recording why gating was never the answer: a post-drive decline is
    // unsound in a way no undo can repair.  The publish below carries an undo,
    // and it restores the frame exactly — but the drive also ran the region's
    // residual calls, and their heap effects are not frame state.  Measured
    // with the CRN arm forced to decline on
    // `getframe_root_loop_force_blackhole_crn_nonidempotent`: `total` comes
    // back correct at 199990000 while the list holds 20005 entries for 20000
    // iterations, one extra per declined drive.  The undo makes that failure
    // QUIETER, not smaller — before it the accumulator was visibly wrong too.
    // So the decline had to go, not be gated around.
    //
    // The LOCALS half of the adopt is not
    // optional: every LOAD_FAST lowers to
    // `getarrayitem_vable_r` on the frame the latched image's register names,
    // so without it the drive reads whatever that frame held before the walk
    // began, and a local the walk assigned comes back null.  Publish that half
    // here, and withdraw it if it cannot complete — the withdrawal is honest
    // only because nothing has run at that point.
    //
    // Trace-too-long is also post-step: its MIFrame `resume_pc` and concrete
    // banks already describe the next jitcode instruction. The live
    // virtualizable owns the matching active operand stack and Python-frame
    // coordinate. RPython's MIFrame and red frame are one coherent per-call
    // state at this boundary; publish that stack onto the same live red
    // frame before driving instead of leaving only `valuestackdepth` to
    // advance over null slots.
    //
    // The walked frame is the live virtualizable
    // (`initialize_virtualizable` / `read_boxes`). `live_root_addr` is
    // that object's GC-forwarded identity; `cf_addr` is the walk handle.
    // Production portal/bridge walks pin or borrow the same object, so
    // the fallback is only a missing-identity default.
    // The register is recovered the same way `try_adopt_multi_frame_blackhole`
    // recovers `per_frame[0]`, and `seed_virtualizable_boxes` bakes that root
    // vable identity against the live address whenever there is one.
    // Code-object equality would not do: two invocations of one function
    // share a code object, and the shadow belongs to exactly one of them.
    let root_addr = if live_root_addr != 0 {
        live_root_addr
    } else {
        cf_addr
    };
    let (frame_reg, _) = crate::state::portal_red_regs_at(jitcode_index);
    let vable_frame = latched.banks.ref_word(frame_reg as usize).unwrap_or(0) as usize;
    if vable_frame == 0 || vable_frame != root_addr {
        assert!(
            !preflighted,
            "preflighted blackhole frame identity changed before adoption"
        );
        // Drop the image so `convert_and_run_from_pyjitpl` cannot copy it.
        return false;
    }
    // Pointer identity names which invocation; code-object identity names
    // which function (portal and per-fn jitcodes of one function share a
    // code object).  `convert_and_run_from_pyjitpl` copies the whole
    // framestack and `_run_forever` raises `DoneWithThisFrame*` only from
    // the outermost (portal) frame (`_handle_jitexception_in_portal` / the
    // bottommost `nextblackholeinterp is None` walk).  A collapsed callee
    // whose frame red holds the live root would pass the pointer check with
    // the callee's code, and `fbw_finish_concrete_set` would stash that
    // callee's return as the bridge result before the root's remaining body
    // ran.  Decline into the non-adopt epilogue;
    // `run_blackhole_interp_to_cancel_tracing` then resumes from `rd_numb`.
    if !latched_is_live_root_code(latched.miframe.jitcode.index(), root_addr) {
        assert!(
            !preflighted,
            "preflighted blackhole jitcode is not the live root"
        );
        sfdbg!(
            "decline leg={commit_leg:?} latched jitcode={} is not the live root",
            latched.miframe.jitcode.index()
        );
        return false;
    }
    // Portal tracing that pinned the live virtualizable already wrote
    // locals through `write_box_at` on `virtualizable_heap_ptr`.
    // Publishing them again is a live→live copy (`write_back_outer_locals`).
    let already_on_live = !live_trace_ctx(meta).is_bridge_trace;
    let mut locals_undo = if already_on_live {
        Vec::new()
    } else {
        let Some(undo) = crate::state::capture_frame_locals(vable_frame) else {
            assert!(
                !preflighted,
                "preflighted blackhole frame locals became uncapturable"
            );
            crate::jitcode_dispatch::relatch_single_frame_blackhole(latched);
            return false;
        };
        undo
    };
    let mut captured_stack = if publishes_root_stack {
        // The two sources side by side, so the reason this leg has its own is
        // checkable at runtime rather than argued.  Measured on the one adopt
        // in `list_length_hint_validate`: `snapshot-array=[0]` where
        // `mirror=[0x99651ab18]` — the array reads NULL, the mirror holds the
        // live operand.  The same hole lands on `ABORT_TOO_LONG` of a root
        // walk (`trace_too_long_inline_multiframe`: snapshot-array `[x, 0]`,
        // mirror `[x, iter]`): a root walk keeps the virtualizable symbolic
        // (`capture_frame_stack_from_vable`), so the array is still the
        // pre-walk stack.  RPython has no such split — `_copy_data_from_miframe`
        // copies the live MIFrame banks after every `run_one_step`.  The
        // virtualizable boxes are that stack at the latched jitcode pc
        // (`synchronize_virtualizable` / `write_box_at`).
        // `WalkAbort` / `VableEscape` stop INSIDE an opcode; `SegmentTrace`
        // stops at a merge point whose array is equally unrefreshed.  Take
        // the image the latch resolved while the concrete side tables were
        // still live.
        let takes_mirror = commit_leg == WalkEndCommitLeg::WalkAbort
            || commit_leg == WalkEndCommitLeg::VableEscape
            || commit_leg == WalkEndCommitLeg::SegmentTrace
            || commit_leg == WalkEndCommitLeg::TraceTooLong
            || commit_leg == WalkEndCommitLeg::CarrierAbort;
        if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            let from_array = crate::state::capture_frame_stack_for_publish(cf_addr, vable_frame)
                .map(|stack| stack.roots_snapshot());
            let from_mirror = latched.mirror_stack.as_ref().map(|mirror| {
                (
                    mirror.py_pc,
                    mirror.last_instr,
                    mirror.valuestackdepth,
                    mirror.slots.clone(),
                )
            });
            let source = if takes_mirror {
                "mirror"
            } else {
                "snapshot-array"
            };
            eprintln!(
                "[adopt-stack] leg={commit_leg:?} source={source} \
                 snapshot-array={from_array:x?} mirror={from_mirror:x?}"
            );
        }
        let captured = if takes_mirror {
            latched
                .mirror_stack
                .as_ref()
                .and_then(|mirror| mirror.capture_for(vable_frame))
        } else {
            crate::state::capture_frame_stack_for_publish(cf_addr, vable_frame)
        };
        match captured {
            Some(stack) => Some(stack),
            None => {
                assert!(
                    !preflighted,
                    "preflighted blackhole operand stack became uncapturable"
                );
                if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                    eprintln!(
                        "[fbw-blackhole] single-frame operand stack not capturable \
                         (leg={commit_leg:?}) — legacy replay kept"
                    );
                }
                crate::jitcode_dispatch::relatch_single_frame_blackhole(latched);
                return false;
            }
        }
    } else {
        None
    };
    // `take_single_frame_blackhole` removed the image from the TLS root
    // walker. `write_back_outer_locals` may box Int/Float locals and collect
    // before the blackhole driver installs its own packed roots. Bridge that
    // interval explicitly, including the detached snapshot's active operand
    // stack, and copy forwarding updates into the abort banks.
    let mut image_ref_locations: Vec<usize> = Vec::with_capacity(latched.banks.registers_r.len());
    let mut image_ref_roots: Vec<i64> = Vec::with_capacity(latched.banks.registers_r.len());
    for (index, slot) in latched.banks.registers_r.iter().enumerate() {
        if let Some(value) = *slot {
            image_ref_locations.push(index);
            image_ref_roots.push(value);
        }
    }
    let image_exception_root = (latched.last_exc_value != 0).then(|| {
        let index = image_ref_roots.len();
        image_ref_roots.push(latched.last_exc_value);
        index
    });
    let shadow_root_start = image_ref_roots.len();
    image_ref_roots.extend_from_slice(&latched.shadow_stack);
    let root_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
    unsafe {
        majit_gc::shadow_stack::push_resume_ref_roots(image_ref_roots.as_mut_slice());
        majit_gc::shadow_stack::push_resume_ref_roots(locals_undo.as_mut_slice());
        if let Some(stack) = captured_stack.as_mut() {
            majit_gc::shadow_stack::push_resume_ref_roots(stack.roots_mut());
        }
    }
    if !already_on_live && !crate::state::write_back_outer_locals(live_trace_ctx(meta), vable_frame)
    {
        copy_forwarded_shadow_stack(
            &mut latched.shadow_stack,
            &image_ref_roots,
            shadow_root_start,
        );
        crate::state::restore_frame_locals(vable_frame, &locals_undo);
        majit_gc::shadow_stack::pop_resume_ref_roots_to(root_depth);
        assert!(
            !preflighted,
            "preflighted blackhole locals publication declined"
        );
        if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            eprintln!("[fbw-blackhole] single-frame locals publish declined — legacy replay kept");
        }
        crate::jitcode_dispatch::relatch_single_frame_blackhole(latched);
        return false;
    }
    for (&index, &forwarded) in image_ref_locations.iter().zip(&image_ref_roots) {
        latched.banks.registers_r[index] = Some(forwarded);
    }
    if let Some(index) = image_exception_root {
        latched.last_exc_value = image_ref_roots[index];
    }
    copy_forwarded_shadow_stack(
        &mut latched.shadow_stack,
        &image_ref_roots,
        shadow_root_start,
    );
    let mut committed_root_addr = latched
        .banks
        .ref_word(frame_reg as usize)
        .expect("preflighted frame register disappeared after forwarding")
        as usize;
    if let Some(stack) = captured_stack.as_ref() {
        if !crate::state::publish_captured_frame_stack(committed_root_addr, stack) {
            copy_forwarded_shadow_stack(
                &mut latched.shadow_stack,
                &image_ref_roots,
                shadow_root_start,
            );
            crate::state::restore_frame_locals(committed_root_addr, &locals_undo);
            majit_gc::shadow_stack::pop_resume_ref_roots_to(root_depth);
            assert!(
                !preflighted,
                "preflighted blackhole operand-stack publication declined"
            );
            crate::jitcode_dispatch::relatch_single_frame_blackhole(latched);
            return false;
        }
    }
    for (&index, &forwarded) in image_ref_locations.iter().zip(&image_ref_roots) {
        latched.banks.registers_r[index] = Some(forwarded);
    }
    if let Some(index) = image_exception_root {
        latched.last_exc_value = image_ref_roots[index];
    }
    copy_forwarded_shadow_stack(
        &mut latched.shadow_stack,
        &image_ref_roots,
        shadow_root_start,
    );
    // Locals plus the no-allocation stack publication are the last recoverable
    // adoption gates. Their undo image only needs rooting through this point,
    // including the abort; after it the blackhole may execute irreversible
    // effects and the handoff must commit or fail loudly, never return to
    // trace-entry replay.
    if !live_trace_ctx(meta).is_bridge_trace {
        majit_gc::shadow_stack::pop_resume_ref_roots_to(root_depth);
        drop(locals_undo);
        drop(image_ref_roots);
        drop(captured_stack);
        publish_portal_abort_image(
            live_trace_ctx(meta),
            majit_metainterp::MIFrameStack::new(latched.miframe),
            latched.last_exc_value,
            latched.raising_exception,
            vec![latched.banks],
            latched.shadow_stack,
        );
        let _ = commit_walk_end(flush_committed, commit_leg, WalkEndResume::Terminal);
        return true;
    }
    let cpu = live_trace_ctx(meta)
        .blackhole_cpu_ptr()
        .expect("blackhole adoption requires the tracing MetaInterp CPU");
    let metainterp_sd = std::sync::Arc::clone(live_trace_ctx(meta).metainterp_sd());
    abort_tracing_before_blackhole_drive(meta, commit_leg);
    for (&index, &forwarded) in image_ref_locations.iter().zip(&image_ref_roots) {
        latched.banks.registers_r[index] = Some(forwarded);
    }
    if let Some(index) = image_exception_root {
        latched.last_exc_value = image_ref_roots[index];
    }
    copy_forwarded_shadow_stack(
        &mut latched.shadow_stack,
        &image_ref_roots,
        shadow_root_start,
    );
    committed_root_addr = latched
        .banks
        .ref_word(frame_reg as usize)
        .expect("preflighted frame register disappeared after forwarding")
        as usize;
    majit_gc::shadow_stack::pop_resume_ref_roots_to(root_depth);
    drop(locals_undo);
    drop(image_ref_roots);
    drop(captured_stack);
    let staged = SingleFrameBlackholeCash {
        miframe: latched.miframe,
        banks: latched.banks,
        last_exc_value: latched.last_exc_value,
        raising_exception: latched.raising_exception,
        virtualizable_info: pyframe_vinfo,
        stack_base,
        commit_leg,
        root_brackets: latched.root_brackets,
        cpu,
        metainterp_sd,
        jitcode_index,
        shadow_stack_base: latched.shadow_stack_base,
        shadow_stack: latched.shadow_stack,
    };
    cash_single_frame_blackhole(
        staged,
        committed_root_addr as *mut pyre_interpreter::PyFrame,
        Some(cf_addr),
        Some(flush_committed),
    )
}

fn try_adopt_multi_frame_blackhole(
    flush_committed: &std::cell::Cell<bool>,
    meta: &mut MetaInterp<PyreMeta>,
    cf_addr: usize,
    live_root_addr: usize,
    commit_leg: WalkEndCommitLeg,
) -> bool {
    // Every arm below returns to the legacy escape/replay path.  Name each one
    // under `PYRE_FBW_DEBUG_ABORT`, the way `build_multi_frame_miframe`'s
    // `s2dbg!` names its own: a silent decline is indistinguishable from the
    // adopt never being reached, and the two want different fixes.
    //
    // ⚠️The declines are NOT interchangeable — see
    // [`try_adopt_single_frame_blackhole`].  Those before
    // `drive_multi_frame_blackhole` are free; those after it discard a chain
    // that already ran and hand back to a caller that replays it, and no undo
    // reaches the heap effects that chain committed.
    //
    // The portal walker publishes onto the aborting `MetaInterp`
    // (`TraceCtx.aborted_framestack`, then `pending_abort_blackhole`) as
    // `run_blackhole_interp_to_cancel_tracing` reads `metainterp.framestack`.
    // The bridge walker still drives in place.
    //
    // No post-drive decline survives here. An empty `green_int` is a codewriter
    // invariant failure rather than a runtime outcome; the three checks that
    // used to sit beside it existed only for the retired register-image
    // rebuild.
    //
    // Note that they could not have been hoisted instead.  The rebuild's index
    // here is `terminal.jitcode_index` = `bh.jitcode.index()` of whichever
    // interpreter the chain ended in (`BlackholeTerminalImage::take_from`), and
    // the run can enter jitcodes that are not levels of `latched.framestack`,
    // so pre-checking the levels would have added a decline without discharging
    // the post-drive one.  Retiring the rebuild is what discharged them.
    macro_rules! mfdbg {
        ($($a:tt)*) => {
            if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                eprintln!("[s2-adopt-decline] {}", format!($($a)*));
            }
        };
    }
    // Same gate, for a line that reports recovered state rather than a refusal.
    // A census groups these lines by their tag, so a report emitted under the
    // decline tag is counted as one.
    macro_rules! mfstate {
        ($($a:tt)*) => {
            if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                eprintln!("[s2-adopt-state] {}", format!($($a)*));
            }
        };
    }
    let Some(mut latched) = crate::jitcode_dispatch::take_multi_frame_blackhole() else {
        // `try_adopt_blackhole` tries this arm first and the single-frame arm
        // second, so an absent multi-frame image is the ordinary dispatch
        // fallthrough for every single-frame latch, not a capability gap.
        mfdbg!("no latched multi-frame image; single-frame adopt follows");
        return false;
    };
    // Per-frame counterpart of the single-frame `[s1-adopt]` line: name the
    // producer and check each level's resume coordinate against its OWN
    // jitcode's instruction boundaries.  A level built from one frame's pc and
    // another's jitcode only shows up here.
    if crate::jitcode_dispatch::fbw_debug_abort_enabled() || majit_metainterp::bh_debug_enabled() {
        for (index, frame) in latched.framestack.frames.iter().enumerate() {
            eprintln!(
                "[mf-adopt] origin={} leg={commit_leg:?} frame={index} jitcode={} name={:?} \
                 pc={} boundary={}",
                latched.origin,
                frame.jitcode.index(),
                frame.jitcode.name,
                frame.pc,
                frame.jitcode.is_valid_startpoint(frame.pc),
            );
        }
    }
    if live_trace_ctx(meta).virtualizable_info().is_none() {
        mfdbg!("no virtualizable_info");
        crate::jitcode_dispatch::relatch_multi_frame_blackhole(latched);
        return false;
    }
    let pyframe_vinfo = crate::frame_layout::build_pyframe_virtualizable_info();
    let Some(stack_base) = crate::state::concrete_nlocals(cf_addr) else {
        mfdbg!("cf_addr {cf_addr:#x} has no concrete nlocals");
        crate::jitcode_dispatch::relatch_multi_frame_blackhole(latched);
        return false;
    };
    // Recover each level's concrete PyFrame ptr and its own fastlocals base.
    // `build_multi_frame_miframe` emits one frame per inline level's CALLER
    // plus the innermost callee, so `frames.last()` is the frame being
    // sub-walked and `frames[0]` is either the walked frame `cf_addr` itself
    // or — when the inline sits inside a residual call the walk descended
    // into — that intermediate frame.  Any level whose frame register is not
    // a concrete PyFrame declines the adopt (legacy replay handles it).
    let mut per_frame: Vec<(i64, usize)> = Vec::with_capacity(latched.framestack.frames.len());
    let mut recovery_declined = false;
    let mut per_level: Vec<(u16, usize)> = Vec::with_capacity(latched.framestack.frames.len());
    for (index, frame) in latched.framestack.frames.iter().enumerate() {
        let Ok(jitcode_index) = i32::try_from(frame.jitcode.index()) else {
            mfdbg!(
                "frame {index}: jitcode index {} out of range",
                frame.jitcode.index()
            );
            recovery_declined = true;
            break;
        };
        let frame_reg = crate::state::portal_red_regs_at(jitcode_index).0;
        if frame_reg == u16::MAX {
            // Codeless continuation (`ctor_continuation`, `OperatorTail`):
            // no portal red frame, so no PyFrame to validate. Keep a
            // `(0, 0)` slot aligned with the framestack so
            // `convert_and_run_from_pyjitpl` (`blackhole.py`) still has
            // the level for `_setup_return_value_r`. Same skip as
            // `multi_frame_blackhole_preflight`.
            mfdbg!("frame {index}: jitcode {jitcode_index} codeless continuation");
            per_frame.push((0, 0));
            per_level.push((u16::MAX, 0));
            continue;
        }
        let Some(frame_ptr) = latched
            .banks
            .get(index)
            .and_then(|frame_banks| frame_banks.ref_word(frame_reg as usize))
        else {
            mfdbg!("frame {index}: reg {frame_reg} unstamped");
            recovery_declined = true;
            break;
        };
        if frame_ptr == 0 {
            mfdbg!("frame {index}: reg {frame_reg} is null");
            recovery_declined = true;
            break;
        }
        let Some(frame_stack_base) = crate::state::concrete_nlocals(frame_ptr as usize) else {
            mfdbg!("frame {index}: {frame_ptr:#x} has no concrete nlocals");
            recovery_declined = true;
            break;
        };
        per_frame.push((frame_ptr, frame_stack_base));
        per_level.push((frame_reg, frame_stack_base));
    }
    if recovery_declined {
        crate::jitcode_dispatch::relatch_multi_frame_blackhole(latched);
        return false;
    }
    // A level whose frame a residual forced WITHOUT writing cannot be resumed.
    // `flush_active_frame_escape` matches two disjuncts — the traced
    // virtualizable itself, and an inline callee published on the execution
    // context — and its own flush is keyed on the traced virtualizable, so for
    // the second disjunct it writes the callee's locals region from that
    // level's `CalleeLocalsShadow` instead.  When the shadow cannot supply the
    // whole region the frame is recorded here, and the array keeps whatever it
    // held before the compiled trace ran: every local the trace was holding in
    // a register for that frame is absent, and a level resumed on it reads
    // those slots as Python NULL.  The witness is an `f_locals` write in the
    // resumed tail of a recursive callee, where the following `LOAD_FAST` of a
    // local assigned one line earlier lowers to `getarrayitem_vable_r` and
    // answers NULL (`TypeError: comparison on null operand`).
    //
    // `virtualizable.py write_boxes` has no decline, so upstream never reaches
    // this state; declining is the sound answer for the residue. Drop the
    // taken latch so convert (`convert_and_run_from_pyjitpl`) cannot copy a
    // frame whose locals were never flushed. The walk keeps the legacy
    // escape/replay path, which re-runs the region in the interpreter.
    let unflushed = crate::jitcode_dispatch::unflushed_escaped_callee();
    if unflushed != 0
        && let Some(index) = per_frame
            .iter()
            .position(|&(frame_ptr, _)| frame_ptr as usize == unflushed)
    {
        mfdbg!("frame {index}: {unflushed:#x} was forced without a locals write");
        return false;
    }
    // The walked frame is the live virtualizable
    // (`initialize_virtualizable` / `read_boxes`). `live_root_addr` is
    // that object's GC-forwarded identity; `cf_addr` is the walk handle.
    // Production portal/bridge walks pin or borrow the same object.
    // `per_frame[0]` is recovered from the trace's frame register, and
    // `seed_virtualizable_boxes` bakes that root vable identity against
    // the live address whenever there is one (`state.rs`).
    let root_addr = if live_root_addr != 0 {
        live_root_addr
    } else {
        cf_addr
    };
    // Frame-identity collapse guard.  Every level must be a distinct frame and
    // only `frames[0]` may be the walked frame: a level whose frame register
    // resolved to the root would make the relink below write a `f_backref`
    // cycle and run an inner level against the root's own virtualizable.  No
    // producer is known — an unseeded inline level has no frame object, so its
    // register never resolves to a concrete `PyFrame` and the recovery loop
    // above declines it — but the failure mode is silent, so decline rather
    // than rely on the absence.  The chain is two or three levels, so the
    // pairwise scan is free.
    for i in 0..per_frame.len() {
        if per_frame[i].0 == 0 {
            continue;
        }
        if i > 0 && per_frame[i].0 == root_addr as i64 {
            mfdbg!("frame {i}: is the walked frame {root_addr:#x}");
            // Drop the image so `convert_and_run_from_pyjitpl` cannot copy it.
            return false;
        }
        if per_frame[..i]
            .iter()
            .any(|&(ptr, _)| ptr != 0 && ptr == per_frame[i].0)
        {
            mfdbg!("frame {i}: {:#x} repeats an earlier level", per_frame[i].0);
            // Drop the image so `convert_and_run_from_pyjitpl` cannot copy it.
            return false;
        }
    }
    // Identity gate: the recovered chain has to be rooted at the frame this
    // walk is stepping.  A chain rooted at an intermediate frame means the walk
    // descended into a residual call and inlined inside it, and then
    // `resume_py_pc` is a coordinate in `frames[0]`'s code while the restart
    // moves the frame.  There is no upstream counterpart to imitate:
    // `convert_and_run_from_pyjitpl` converts the whole framestack
    // unconditionally, and its `frames[0]` is always the portal frame, so this
    // shape cannot arise there.
    //
    // Passing this gate is not by itself sufficient for the adopt to be right.
    // The walker executes residuals CONCRETELY while an inline push never runs
    // the interpreter's call sequence, so `ec.topframeref` used to still name
    // the CALLER while an inlined callee body ran: a `sys._getframe` that is
    // itself the escaping residual read the wrong frame at walk time, and
    // adopting committed that answer where the legacy escape/replay path
    // discarded it.  `walker_ec_enter` / `walker_ec_leave` publish the callee
    // frame on the execution context at the inlined-call push, and
    // `ResidualFrameChainGuard` brackets the residual itself, which closes that
    // hole; a `sys._getframe` executed later, inside the blackhole, was already
    // correct because each level is published as it runs.
    // `synth/getframe_while_escaping_read_frame_identity` guards both readings.
    // The root gate stays regardless: a residual-intermediate chain is not an
    // MIFrame stack rooted at this portal and cannot reuse this walk's restart
    // coordinate.
    mfstate!(
        "chain root={root_addr:#x} cf_addr={cf_addr:#x} levels=[{}]",
        per_frame
            .iter()
            .map(|&(p, b)| format!("{p:#x}/nl{b}"))
            .collect::<Vec<_>>()
            .join(", "),
    );
    let first_pyframe = per_frame
        .iter()
        .find(|&&(ptr, _)| ptr != 0)
        .map(|&(p, _)| p);
    if first_pyframe != Some(root_addr as i64) {
        mfdbg!(
            "chain rooted at {:#x}, not the walked frame {root_addr:#x}",
            first_pyframe.unwrap_or(0),
        );
        // Drop the image so `convert_and_run_from_pyjitpl` cannot copy it.
        return false;
    }
    // Same code-object gate as the single-frame arm: `_run_forever` raises
    // `DoneWithThisFrame*` from the outermost Python level
    // (`convert_and_run_from_pyjitpl`).  If that level is a callee whose
    // frame red collapsed onto the live root, the pointer check above
    // passes and the callee's return becomes the bridge result before the
    // root's remaining body ran.  Decline; `run_blackhole_interp_to_cancel_tracing`
    // resumes from `rd_numb`.
    if let Some(index) = per_frame.iter().position(|&(ptr, _)| ptr != 0)
        && !latched_is_live_root_code(latched.framestack.frames[index].jitcode.index(), root_addr)
    {
        mfdbg!(
            "frame {index}: jitcode {} is not the live root",
            latched.framestack.frames[index].jitcode.index()
        );
        return false;
    }
    // `ExecutionContext::enter` parity for the resumed chain:
    // `frames[i].f_backref = frames[i - 1]`.  The blackhole re-executes each
    // level's residual `sys._getframe` against `ec.topframeref`/`f_backref`, so
    // the chain must be live before the run; it also stays live afterwards for
    // a frame the residual captured.  `frames[0]` is the walked frame, already
    // entered by its own caller, so the `ptr::eq` skip leaves its `f_backref`
    // alone — which is why the root operand is `root_addr`, the live
    // virtualizable the walk traces.
    //
    // The links are recorded as they are overwritten, because they only hold
    // for a chain that is actually driven.  An adopt keeps them; every decline
    // below returns to legacy escape/replay, which never entered these levels,
    // so leaving a synthetic `f_back` behind would show the abandoned chain to
    // anything that still reaches one of these frames — a `sys._getframe().f_back`
    // walk or a traceback the walk handed out.
    let relink_barrier = |callee: *mut pyre_interpreter::PyFrame| {
        // `enter` stores into a frame whose allocation barrier is still in
        // effect; these frames were built many collections ago, so each
        // store needs its own remembered-set entry. `gc_write_barrier`
        // runs before the store, matching `ExecutionContext::enter`.
        if pyre_object::gc_hook::try_gc_owns_object(callee as pyre_object::gc_hook::GCREF) {
            pyre_object::gc_hook::try_gc_write_barrier(callee as pyre_object::gc_hook::GCREF);
        }
    };
    // Frame addresses the later drive and the decline restore both consume.
    // `write_back_outer_locals` boxes slots and can minor-collect, and a
    // young inlined callee (`NewWithVtable`) moves. The raw `per_frame`
    // copies would then name the vacated block.
    let mut frame_ptrs: Vec<i64> = per_frame.iter().map(|&(ptr, _)| ptr).collect();
    let _frame_ptr_roots = ResumeRefSliceRoots::arm(&mut frame_ptrs);
    // Pairs of (callee, previous f_backref). A decline writes the previous
    // value back. Held as raw pointers, that value is the pre-move nursery
    // address once `write_back_outer_locals` or
    // `publish_captured_frame_stack` collects, and the barrier then
    // remembers the old frame with a stale interior. `drag_out_root`
    // rewrites both slots. The buffer must not reallocate after `arm`.
    let mut saved_links: Vec<i64> = Vec::with_capacity(per_frame.len() * 2);
    unsafe {
        for i in 0..per_frame.len() {
            if frame_ptrs[i] == 0 {
                continue;
            }
            let callee = frame_ptrs[i] as *mut pyre_interpreter::PyFrame;
            let f_back = frame_ptrs[..i]
                .iter()
                .rev()
                .find(|&&ptr| ptr != 0)
                .copied()
                .unwrap_or(root_addr as i64)
                as *mut pyre_interpreter::PyFrame;
            if std::ptr::eq(callee, f_back) {
                continue;
            }
            saved_links.push(callee as i64);
            saved_links.push((*callee).f_backref as i64);
            relink_barrier(callee);
            majit_gc::bh_probe_note_store(
                callee as usize,
                crate::frame_layout::PYFRAME_F_BACKREF_OFFSET,
                5,
            );
            (*callee).f_backref = f_back;
        }
    }
    let _saved_link_roots = ResumeRefSliceRoots::arm(&mut saved_links);
    let restore_links = |saved: &[i64]| {
        for pair in saved.as_chunks::<2>().0 {
            let callee = pair[0] as *mut pyre_interpreter::PyFrame;
            let f_back = pair[1] as *mut pyre_interpreter::PyFrame;
            relink_barrier(callee);
            majit_gc::bh_probe_note_store(
                callee as usize,
                crate::frame_layout::PYFRAME_F_BACKREF_OFFSET,
                6,
            );
            unsafe {
                (*callee).f_backref = f_back;
            }
        }
    };
    // Frame 0 is the walked frame, and the escape flush that ran ahead of the
    // forcing residual declined — that decline is what the latch is gated on.
    // Its LOCALS half is not optional for frame 0's level either: every
    // LOAD_FAST lowers to `getarrayitem_vable_r` on `per_frame[0]`, so without
    // it the level reads what the live frame held before the walk began.  Same
    // publish and same withdrawal as the single-frame arm.
    //
    // Every INNER level already owns the concrete red frame created at the
    // inline push.  Its standard-vable writes are mirrored directly onto that
    // frame while walking, matching RPython's one-red-frame-per-MIFrame shape;
    // no slot side-table or root-frame anchor is involved.  Frame 0 is the
    // live virtualizable the walk traces, so the explicit publish below
    // captures that same object.
    let Some(mut locals_undo) = crate::state::capture_frame_locals(frame_ptrs[0] as usize) else {
        mfdbg!("frame 0: {:#x} locals not capturable", frame_ptrs[0]);
        restore_links(&saved_links);
        crate::jitcode_dispatch::relatch_multi_frame_blackhole(latched);
        return false;
    };
    // Same split as the single-frame arm: RPython copies the live MIFrame
    // banks (`_copy_data_from_miframe`); the walker's OpRef mirror is that
    // bank.  `WalkAbort` / `VableEscape` stop INSIDE an opcode;
    // `ABORT_TOO_LONG` / `CarrierAbort` stop after the reconstructed
    // callee has run.  Multi-frame latches publish frame 0 from the
    // portal virtualizable's boxes (`capture_root_vable_stack_image`,
    // `synchronize_virtualizable`); `ctx` being the innermost callee does
    // not change which boxes those are.  A latch that could not build one
    // leaves no mirror here, which declines the adopt and keeps the
    // legacy replay.  The published stack is what lets `_resume_mainloop`
    // deliver the callee result and run the root's remaining body.
    let captured = if commit_leg == WalkEndCommitLeg::WalkAbort
        || commit_leg == WalkEndCommitLeg::VableEscape
        || commit_leg == WalkEndCommitLeg::TraceTooLong
        || commit_leg == WalkEndCommitLeg::CarrierAbort
    {
        latched
            .mirror_stack
            .as_ref()
            .and_then(|mirror| mirror.capture_for(frame_ptrs[0] as usize))
    } else {
        crate::state::capture_frame_stack_for_publish(cf_addr, frame_ptrs[0] as usize)
    };
    let Some(mut root_stack) = captured else {
        mfdbg!(
            "frame 0: active stack not capturable (leg={commit_leg:?} mirror={:?})",
            latched.mirror_stack.as_ref().map(|mirror| (
                mirror.py_pc,
                mirror.last_instr,
                mirror.valuestackdepth,
                mirror.slots.len()
            ))
        );
        restore_links(&saved_links);
        crate::jitcode_dispatch::relatch_multi_frame_blackhole(latched);
        return false;
    };
    // Taking the latch removes it from the TLS extra-root walker.  Root every
    // abort-bank Ref word and the pending exception across root-locals boxing,
    // then copy forwarding updates back before the blackhole copies the banks.
    // This is the multi-frame counterpart of the packed image roots in
    // `try_adopt_single_frame_blackhole`.
    let image_ref_locations: Vec<(usize, usize)> = latched
        .banks
        .iter()
        .enumerate()
        .flat_map(|(frame_index, frame_banks)| {
            frame_banks
                .registers_r
                .iter()
                .enumerate()
                .filter_map(move |(reg_index, slot)| slot.map(|_| (frame_index, reg_index)))
        })
        .collect();
    let mut image_ref_roots: Vec<i64> = image_ref_locations
        .iter()
        .map(|&(frame_index, reg_index)| {
            latched.banks[frame_index].registers_r[reg_index]
                .expect("location came from abort ref bank")
        })
        .collect();
    let image_exception_root = (latched.last_exc_value != 0).then(|| {
        let index = image_ref_roots.len();
        image_ref_roots.push(latched.last_exc_value);
        index
    });
    let shadow_root_start = image_ref_roots.len();
    image_ref_roots.extend_from_slice(&latched.shadow_stack);
    let undo_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
    unsafe {
        majit_gc::shadow_stack::push_resume_ref_roots(image_ref_roots.as_mut_slice());
        majit_gc::shadow_stack::push_resume_ref_roots(locals_undo.as_mut_slice());
        majit_gc::shadow_stack::push_resume_ref_roots(root_stack.roots_mut());
    }
    if !crate::state::write_back_outer_locals(live_trace_ctx(meta), frame_ptrs[0] as usize) {
        copy_forwarded_shadow_stack(
            &mut latched.shadow_stack,
            &image_ref_roots,
            shadow_root_start,
        );
        crate::state::restore_frame_locals(frame_ptrs[0] as usize, &locals_undo);
        majit_gc::shadow_stack::pop_resume_ref_roots_to(undo_depth);
        restore_links(&saved_links);
        mfdbg!("frame 0: {:#x} locals publish declined", frame_ptrs[0]);
        crate::jitcode_dispatch::relatch_multi_frame_blackhole(latched);
        return false;
    }
    if !crate::state::publish_captured_frame_stack(frame_ptrs[0] as usize, &root_stack) {
        copy_forwarded_shadow_stack(
            &mut latched.shadow_stack,
            &image_ref_roots,
            shadow_root_start,
        );
        crate::state::restore_frame_locals(frame_ptrs[0] as usize, &locals_undo);
        majit_gc::shadow_stack::pop_resume_ref_roots_to(undo_depth);
        restore_links(&saved_links);
        mfdbg!("frame 0: active stack publish declined");
        crate::jitcode_dispatch::relatch_multi_frame_blackhole(latched);
        return false;
    }
    // `publish_captured_frame_stack` can collect as well as
    // `write_back_outer_locals`, so copy the forwarded values back only after
    // both, while the roots are still registered. Keep the roots across
    // `abort_tracing_before_blackhole_drive` (`pyjitpl.py`
    // `run_blackhole_interp_to_cancel_tracing`: `aborted_tracing` then
    // `convert_and_run_from_pyjitpl`); the post-abort copy below rereads them.
    for (&(frame_index, reg_index), &forwarded) in image_ref_locations.iter().zip(&image_ref_roots)
    {
        latched.banks[frame_index].registers_r[reg_index] = Some(forwarded);
    }
    if let Some(index) = image_exception_root {
        latched.last_exc_value = image_ref_roots[index];
    }
    copy_forwarded_shadow_stack(
        &mut latched.shadow_stack,
        &image_ref_roots,
        shadow_root_start,
    );
    // As in the single-frame path, locals publication is the final recoverable
    // gate. Once the roots are released and the chain starts running, adoption
    // is irrevocable.
    if !live_trace_ctx(meta).is_bridge_trace {
        majit_gc::shadow_stack::pop_resume_ref_roots_to(undo_depth);
        drop(locals_undo);
        drop(image_ref_roots);
        drop(root_stack);
        publish_portal_abort_image(
            live_trace_ctx(meta),
            latched.framestack,
            latched.last_exc_value,
            latched.raising_exception,
            latched.banks,
            latched.shadow_stack,
        );
        let _ = commit_walk_end(flush_committed, commit_leg, WalkEndResume::Terminal);
        return true;
    }
    let cpu = live_trace_ctx(meta)
        .blackhole_cpu_ptr()
        .expect("multi-frame blackhole requires the tracing MetaInterp CPU");
    let metainterp_sd = std::sync::Arc::clone(live_trace_ctx(meta).metainterp_sd());
    abort_tracing_before_blackhole_drive(meta, commit_leg);
    for (&(frame_index, reg_index), &forwarded) in image_ref_locations.iter().zip(&image_ref_roots)
    {
        latched.banks[frame_index].registers_r[reg_index] = Some(forwarded);
    }
    if let Some(index) = image_exception_root {
        latched.last_exc_value = image_ref_roots[index];
    }
    copy_forwarded_shadow_stack(
        &mut latched.shadow_stack,
        &image_ref_roots,
        shadow_root_start,
    );
    for (slot, &ptr) in per_frame.iter_mut().zip(frame_ptrs.iter()) {
        slot.0 = ptr;
    }
    majit_gc::shadow_stack::pop_resume_ref_roots_to(undo_depth);
    drop(locals_undo);
    drop(image_ref_roots);
    drop(root_stack);
    let staged = MultiFrameBlackholeCash {
        framestack: latched.framestack,
        banks: latched.banks,
        last_exc_value: latched.last_exc_value,
        raising_exception: latched.raising_exception,
        virtualizable_info: pyframe_vinfo,
        stack_base,
        per_level,
        commit_leg,
        root_brackets: latched.root_brackets,
        cpu,
        metainterp_sd,
        shadow_stack_base: latched.shadow_stack_base,
        shadow_stack: latched.shadow_stack,
    };
    cash_multi_frame_blackhole(
        staged,
        frame_ptrs[0] as *mut pyre_interpreter::PyFrame,
        Some(cf_addr),
        Some(flush_committed),
    )
}

fn publish_terminal_raise_coordinate(
    jitcode_index: i32,
    last_opcode_position: usize,
    frames: &[usize],
) {
    let Ok(position) = i32::try_from(last_opcode_position) else {
        return;
    };
    let Some(py_pc) =
        crate::py_coord::containing_py_pc_for_jitcode_pc_public(jitcode_index, position)
    else {
        return;
    };
    for &addr in frames {
        if addr != 0 {
            // SAFETY: every address here is a live `PyFrame` the adoption just
            // published its register image into.
            unsafe {
                (*(addr as *mut pyre_interpreter::PyFrame)).last_instr = py_pc as isize;
            }
        }
    }
}

/// Kill switch for the `WalkAbort` leg: `PYRE_WALKABORT_OFF=1` puts every
/// capability-gap abort back on the legacy entry replay.
///
/// Kept because this leg's blast radius is every non-carrier walk abort and it
/// commits irrevocably once the blackhole runs, so an operator needs a way to
/// take it out without a rebuild.  It is also the cheap A/B for a class of bug
/// this leg sits in the middle of: one binary, one env var, no layout variable
/// — the same shape as the `PYRE_ANCHOR_STRICT` probe.
fn walk_abort_leg_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PYRE_WALKABORT_OFF").is_none())
}

fn try_adopt_blackhole(
    flush_committed: &std::cell::Cell<bool>,
    meta: &mut MetaInterp<PyreMeta>,
    cf_addr: usize,
    live_root_addr: usize,
    commit_leg: WalkEndCommitLeg,
    crossed_inline_subwalk: bool,
) -> bool {
    // `convert_and_run_from_pyjitpl` copies every frame from the stop
    // coordinate out to the portal; `_run_forever` only raises
    // `DoneWithThisFrame*` from that outermost frame.  Both arms below
    // refuse a latched image whose first Python level is not the live
    // root's own code object, so `fbw_finish_concrete_set` cannot record a
    // callee return as the bridge result.  A multi-frame image is the whole
    // handoff.
    // `try_adopt_multi_frame_blackhole` takes it, and a decline there must
    // not fall through: the single-frame arm treats a missing image on an
    // effectful too-long leg as a lost latch and aborts the process.
    if crate::jitcode_dispatch::multi_frame_blackhole_is_latched() {
        return try_adopt_multi_frame_blackhole(
            flush_committed,
            meta,
            cf_addr,
            live_root_addr,
            commit_leg,
        );
    }
    try_adopt_single_frame_blackhole(
        flush_committed,
        meta,
        cf_addr,
        live_root_addr,
        commit_leg,
        crossed_inline_subwalk,
    )
}

fn blackhole_terminal_error(error: &crate::jitcode_dispatch::DispatchError) -> bool {
    matches!(
        error,
        crate::jitcode_dispatch::DispatchError::VableEscapedDuringResidualCall { .. }
            | crate::jitcode_dispatch::DispatchError::TraceTooLong { .. }
    ) || error.can_convert_seeded_inline()
}

/// Whether `marker` is the portal dispatch-top merge sandwich at `header_pc`.
///
/// `jtransform.py Transformer.handle_jit_marker__jit_merge_point` emits
/// `[op3=-live-, jit_merge_point, op2=-live-]`. Guard resume lands on op2,
/// so `loop_header_marker_jit_pc` is op2, not `merge_entry_for` (op3).
/// `containing_py_pc_for_jitcode_pc(op2)` can name `header_pc + 1` when the
/// next instruction's floor or block-head starts at op2; that is still the
/// header merge (`interp_jit.py PyFrame.dispatch`), not a marker inside a
/// super-instruction. Check the sandwich before attributing the marker to a
/// later Python PC.
fn portal_dispatch_merge_sandwich_contains(
    pjc: &crate::pyjitcode::PyJitCode,
    header_pc: usize,
    marker: usize,
) -> bool {
    let code = pjc.jitcode.code.as_slice();
    if live_follows_portal_merge(code, marker) {
        return true;
    }
    let Some(entry) = pjc.merge_entry_for(header_pc) else {
        return false;
    };
    if marker == entry {
        return true;
    }
    if pjc.resume_marker_for_jitcode_pc(entry) == Some(marker) {
        return true;
    }
    let Some(op3) = crate::jitcode_runtime::decode_op_at(code, entry) else {
        return false;
    };
    if op3.opname != "live" {
        return false;
    }
    let mut pc = op3.next_pc;
    loop {
        let Some(op) = crate::jitcode_runtime::decode_op_at(code, pc) else {
            return false;
        };
        if op.opname == "live" {
            return false;
        }
        if op.opname == "jit_merge_point" {
            let hi = crate::jitcode_runtime::decode_op_at(code, op.next_pc)
                .filter(|op2| op2.opname == "live")
                .map(|op2| op2.pc)
                .unwrap_or(op.pc);
            let lo = entry.min(hi);
            let hi = entry.max(hi);
            return marker >= lo && marker <= hi;
        }
        if op.next_pc <= pc {
            return false;
        }
        pc = op.next_pc;
    }
}

/// Guard-resume op2 sits immediately after `jit_merge_point`. A body merge
/// the header-table path does not name still has the sandwich in the byte
/// stream. The dispatch-loop head (`interp_jit.py PyFrame.dispatch`) may
/// put vsd promote / debugdata ops after the merge instead of a trailing
/// `-live-`; the merge itself is still the close site for that green.
fn live_follows_portal_merge(code: &[u8], marker: usize) -> bool {
    let mut pc = 0;
    while pc < code.len() {
        let Some(op) = crate::jitcode_runtime::decode_op_at(code, pc) else {
            break;
        };
        if op.opname == "jit_merge_point" {
            if op.pc == marker || op.next_pc == marker {
                return true;
            }
            if let Some(op2) = crate::jitcode_runtime::decode_op_at(code, op.next_pc)
                && op2.opname == "live"
                && op2.pc == marker
            {
                return true;
            }
        }
        if op.next_pc <= pc {
            break;
        }
        pc = op.next_pc;
    }
    false
}

/// Whether a FunctionEntry sidecar offset is a valid walk start for `start_pc`.
///
/// Truncation-carry of an unlowered py_pc through `first_op_offset`
/// floors to an earlier opcode (`abort_permanent` block).
/// Walking from that offset rewinds the live frame. The round-trip
/// `containing_py_pc_for_jitcode_pc` + `skip_python_trivia_forward` rejects
/// that carry.
///
/// A non-generator portal (`interp_jit.py PyFrame.dispatch`) maps every
/// instruction-start green onto the one loop head, so the same floor is py 0
/// for every `start_pc`. `merge_entry_by_green` already named this offset
/// for this green; accept it without the round-trip.
fn sidecar_offset_encodes_start_pc(pjc: &crate::PyJitCode, off: usize, start_pc: usize) -> bool {
    if pjc.merge_entry_for(start_pc) == Some(off) {
        return true;
    }
    let landed = crate::py_coord::containing_py_pc_for_jitcode_pc(&pjc.metadata, off) as usize;
    let landed = if pjc.code_ptr.is_null() {
        landed
    } else {
        crate::jitcode_dispatch::skip_python_trivia_forward(unsafe { &*pjc.code_ptr }, landed)
    };
    landed >= start_pc
}

fn run_perfn_walk<Sym: WalkSym>(
    meta: &mut MetaInterp<PyreMeta>,
    flush_committed: &std::cell::Cell<bool>,
    sym: &mut Sym,
    w_code: *const (),
    start_pc: usize,
    cf_addr: usize,
    is_being_profiled: bool,
    authoritative: bool,
    carrier_raise_seed: Option<crate::jitcode_dispatch::CarrierRaiseSeed>,
    host_root_save_point: usize,
) -> Option<(usize, usize, PerfnWalkResult)> {
    // Extra-area, not `GreenRefPin`: this walk can `compile_trace` /
    // `compile_retrace`, and a `majit_gc` pin `pop_to(save)` would
    // truncate later `ExportedState` slots (`unroll.py` `root_all_gcrefs`).
    let _perfn_code_roots = pyre_object::gc_roots::push_roots();
    let perfn_code_slot = _perfn_code_roots.pin_roots(&[w_code as pyre_object::PyObjectRef]);
    let w_code = pyre_object::gc_roots::shadow_stack_get(perfn_code_slot) as *const ();
    // The walk runs residual calls concretely, and a minor collection there
    // moves a nursery frame. `cf_addr` is held in an owner root from walk
    // entry and read back at every use: the locals seed, the close-loop args,
    // the adopt and the end-state flushes all follow calls that can collect
    // (`gc_restore_root` after each call that can collect). A host frame the
    // GC does not own stays unrooted (`FrameBox::from_raw`).
    let cf_root = crate::jitcode_dispatch::owner_root_if_gc(cf_addr);
    let cf_addr_now = || cf_root.as_ref().map_or(cf_addr, |root| root.get().0);
    let ctx = live_trace_ctx(meta);
    let session = std::cell::RefCell::new(crate::jitcode_dispatch::WalkSession {
        carrier_raise_seed,
        host_root_save_point: host_root_save_point.min(_perfn_code_roots.base()),
        walk_pin_base: pyre_object::gc_roots::shadow_stack_len(),
        ..Default::default()
    });
    let _session_roots = crate::jitcode_dispatch::WalkSessionRoots::new(&session);
    let Some(pjc) = crate::state::pyjitcode_for_code(w_code) else {
        eprintln!("[walk-perfn] no per-CodeObject PyJitCode for code={w_code:?}");
        return None;
    };
    session.borrow_mut().recording_jitcode_index = pjc.jitcode.index() as i32;
    // The green stays in Python-bytecode coordinates for merge-point matching;
    // the codewrite-time trace-entry sidecar carries its JitCode coordinate.
    // `interp_jit.py PyFrame.dispatch` puts a portal `jit_merge_point` at
    // every instruction start and `warmstate.py maybe_compile_and_run` may
    // start tracing at any of those `next_instr` greens, so a plain-portal
    // walk uses the sidecar whenever `merge_entry_for` answers. A bridge
    // starts at its guard resume py_pc, outside that sidecar by construction.
    let is_plain_portal = !ctx.is_bridge_trace;
    let sidecar_entry = pjc.function_entry_for(start_pc);
    let uses_entry_sidecar = is_plain_portal && sidecar_entry.is_some();
    let entry_coord = if sym.bridge_walk_entry_pc().is_some() {
        // Guard resume with a carried jitcode coordinate: the walk enters at
        // the carried offset (override below).
        sym.bridge_walk_entry_pc()
    } else if uses_entry_sidecar {
        // Truncation-carry of an unlowered py_pc through `first_op_offset`
        // is rejected by `sidecar_offset_encodes_start_pc`. A genuine
        // `merge_entry_by_green` hit (including the shared
        // `PyFrame.dispatch` loop head) is accepted; `static_entry_merge_point`
        // then advances past the `get_is_being_profiled` diamond to the JMP
        // (`warmspot.py split_before_jit_merge_point`).
        sidecar_entry
            .filter(|&off| sidecar_offset_encodes_start_pc(&pjc, off, start_pc))
            .and_then(|sidecar| {
                static_entry_merge_point(pjc.jitcode.code.as_slice(), pjc.loop_scan(), sidecar)
                    .map(|merge| merge.pc)
            })
    } else {
        // Every non-entry resume carries its own JitCode coordinate. Without
        // one the site-specific decline below rejects the walk.
        None
    };
    let Some(entry_coord) = entry_coord else {
        // This already-built body does not encode
        // `start_pc` as a resume coordinate, so the same body walked from
        // the same entry recurs identically on every retrace.  Decline the
        // key so retraces interpret without JIT instead of re-walking and
        // re-aborting each iteration; mirrors the `built_as_portal=false`
        // structural decline below.
        if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            eprintln!(
                "[walk-perfn] no jitcode entry for start_pc={start_pc} (n_py_instrs={}); declining walk",
                pjc.metadata.n_py_instrs as usize
            );
        }
        fbw_decline(crate::driver::make_green_key(
            pyre_object::gc_roots::shadow_stack_get(perfn_code_slot) as *const (),
            start_pc,
            is_being_profiled,
        ));
        return None;
    };
    // A kept-stack branch-guard bridge resumes at the guard's OWN mid-opcode
    // jitcode offset (`setup_bridge_sym` resolved it into
    // `sym.bridge_walk_entry_pc`, the same coordinate the blackhole
    // `setposition`s to) — NOT the opcode-entry resume marker for `start_pc`.
    // Resuming at the entry marker re-executes the whole opcode from the top,
    // reading abstract-register colors that were live at entry but dead
    // (recolored / already consumed) at the guard, which the guard's resume
    // data never preserved. See the field doc on `PyreSym::bridge_walk_entry_pc`.
    let entry = match sym.bridge_walk_entry_pc() {
        Some(bridge_pc) => bridge_pc,
        // `warmspot.py split_graph_and_record_jitdriver` cuts the portal graph
        // with `support.split_before_jit_merge_point`, so a trace from the start
        // begins at `jit_merge_point` with the greens already constants. The
        // entry sidecar names the instruction's first op, the
        // `get_is_being_profiled` diamond `interp_jit.py PyFrame.dispatch`
        // evaluates before its `while`; the walk starts past it.
        None => {
            let merge = pjc
                .loop_scan()
                .merge_point_at_or_after(entry_coord)
                .unwrap_or(entry_coord);
            // `merge_point_at_or_after` is a body-wide scan, so a floor with
            // no merge would retarget to a later Python instruction. Apply
            // the cut only when that candidate is this floor's merge.
            if crate::jitcode_dispatch::jit_merge_point_pc_in_containing_floor(
                pjc.as_ref(),
                entry_coord,
            ) == Some(merge)
            {
                merge
            } else {
                entry_coord
            }
        }
    };
    // The full-body walk drives a PORTAL trace, so the body must carry the
    // portal entry INPUT SHAPE (`FrameInputs::Portal`: `[frame, ec]` red inputs
    // + the frame-vable locals prologue). Every drained per-code jitcode is
    // Portal-shaped (`built_as_portal` records the
    // input shape, independent of true-portal-ness), so this decline narrows to
    // the only remaining shapeless case: a skeleton jitcode with no portal
    // input shape (pyjitcode.rs `skeleton`).
    if !pjc.metadata.built_as_portal {
        if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            eprintln!(
                "[fbw-abort] start_pc={start_pc} jitcode has no portal input shape \
                 (built_as_portal=false); declining walk"
            );
        }
        fbw_decline(crate::driver::make_green_key(
            pyre_object::gc_roots::shadow_stack_get(perfn_code_slot) as *const (),
            start_pc,
            is_being_profiled,
        ));
        return None;
    }

    let is_bridge_trace = ctx.is_bridge_trace;

    // setup_call argbox: seed r0 = the standard virtualizable identity box
    // (`virtualizable_boxes[-1]`, the `InputArgRef(SYM_FRAME_IDX)` that
    // `init_symbolic` seeded) — the SAME OpRef the retired per-opcode arm
    // entry seeded as r0 (= `sym.frame`, and
    // `sym.frame == OpRef::input_arg_typed(SYM_FRAME_IDX, Ref)`).  A fresh
    // `const_ref(cf_addr)` would be a DIFFERENT OpRef than the identity box,
    // so `concrete_of_opref`'s standard-vable resolution (trace_ctx.rs,
    // keyed on `== standard_virtualizable_box()`) would miss and every vable
    // read would fall through to the nonstandard GETFIELD_GC leg.  Falls back
    // to `const_ref` only when no virtualizable is bound.
    //
    // NOTE: seeding r0 is NECESSARY but not sufficient for
    // the mid-loop resume entry (pc=107, after the loop-header
    // `jit_merge_point` @ pc=94).  The loop body reads its vable from a
    // post-merge LOOP-INPUT register (the merge-point reds), NOT from r0; that
    // register is left `OpRef::NONE` because the probe enters past the merge
    // point and never binds the reds.  `concrete_of_opref(NONE)` returns the
    // `GcRef(usize::MAX)` sentinel → `begin_nonstandard_virtualizable` takes the
    // nonstandard leg → `getarrayitem_vable` returns `Value::Void` even though
    // the virtualizable SHADOW entry is correct.  Closing that needs the live
    // loop-input registers seeded at walk entry, not just r0.
    let frame_box = ctx
        .standard_virtualizable_box()
        .unwrap_or_else(|| ctx.const_ref(cf_addr_now() as i64));
    // Seed the loop's live INPUT registers so the header merge and the
    // post-merge body resolve their loop-invariant reads. A non-bridge
    // entry starts at the dispatch-loop `-live-` immediately before
    // `jit_merge_point` (`interp_jit.py PyFrame.dispatch`). Decode the
    // merge point's green-int (`gi` = [next_instr, is_being_profiled]),
    // green-ref (`gr` = [pycode]) and red (`rr` = [frame, ec], portal
    // jitdriver convention) register lists and seed each named color from
    // the greenkey / live frame. `gi[0]` (`next_instr`) and `gi[1]`
    // (`is_being_profiled`) are the Int greens the loop head writes before
    // the merge; they are `const_int` seeds through `argboxes_i`, matching the
    // Ref green (`pycode`) and red (`frame`, `ec`) seeds. `frame` is the
    // standard-vable identity box (so the body's vable reads hit the
    // standard fast path); `ec` must remain the second live red box.  PyPy's
    // `PyPyJitDriver.reds` names `ec`, and `MIFrame.get_list_of_active_boxes`
    // snapshots the register Box itself; replacing that Box with the current
    // concrete address would bake one thread's execution context into every
    // bridge compiled from this loop.  `argboxes_r[i] -> top_regs_r[i]` is
    // the Ref seed channel; `argboxes_i` is the Int seed channel.
    // Bridges keep their own entry coordinate and do not take this seed.
    let ec_box = sym.execution_context();
    let pycode_box = ctx.const_ref(pyre_object::gc_roots::shadow_stack_get(perfn_code_slot) as i64);
    let static_entry_green_regs = if is_bridge_trace {
        None
    } else {
        static_entry_merge_point_green_regs(
            pjc.jitcode.code.as_slice(),
            pjc.loop_scan(),
            sidecar_entry.unwrap_or(entry),
        )
    };
    let portal_frame_reg = pjc.metadata.portal_frame_reg;
    let portal_ec_reg = pjc.metadata.portal_ec_reg;
    let argboxes_r: Vec<majit_ir::OpRef> = {
        let mut v = vec![majit_ir::OpRef::NONE; 1];
        let mut seed = |reg: u8, val: majit_ir::OpRef| {
            let reg = reg as usize;
            if reg >= v.len() {
                v.resize(reg + 1, majit_ir::OpRef::NONE);
            }
            v[reg] = val;
        };
        // Colors holding the red virtualizable identity (frame) + ec — the
        // standard virtualizable. The #124 operand-stack override below must
        // not overwrite these (a kept temp never lives in a red-input color).
        let mut reserved_red_colors: Vec<u8> = Vec::new();
        if !is_bridge_trace {
            // The marker entry starts at the `pmgN` `-live-` immediately
            // before the source marker. Seed the root JitCode's formal red
            // inputs at their per-JitCode metadata colors. The marker's Int
            // greens are seeded through `argboxes_i` from the greenkey; its
            // Ref green is seeded below from this frame's concrete PyJitCode
            // identity.
            let frame_color = if portal_frame_reg != u16::MAX {
                portal_frame_reg as u8
            } else {
                1
            };
            let ec_color = if portal_ec_reg != u16::MAX {
                portal_ec_reg as u8
            } else {
                2
            };
            seed(frame_color, frame_box);
            seed(ec_color, ec_box);

            reserved_red_colors.push(frame_color);
            reserved_red_colors.push(ec_color);
        } else {
            match bridge_resume_merge_point_regs(
                pjc.jitcode.code.as_slice(),
                pjc.loop_scan(),
                entry,
            ) {
                Some(rr) => {
                    if let Some(&r) = rr.first() {
                        seed(r, frame_box);
                        reserved_red_colors.push(r);
                    }
                    if let Some(&r) = rr.get(1) {
                        seed(r, ec_box);
                        reserved_red_colors.push(r);
                    }
                }
                // Straight-line entry, no governing loop header (e.g. a
                // non-looping function like `fib` or a leaf method): seed the
                // portal red args `[frame, ec]` at the AUTHORITATIVE
                // post-regalloc colors the codewriter recorded
                // (`metadata.portal_frame_reg` / `portal_ec_reg`), the same
                // colors the loop-header `jit_merge_point` `rr` list carries.
                // The earlier positional `[pycode=r0, frame=r1, ec=r2]`
                // convention only coincided with regalloc for an nlocals==1
                // function (fib: frame=r1); a 2-local leaf method (`value()`)
                // places frame at r2 / ec at r3, so the positional seed put
                // `ec_box` in the frame color and every `getfield/getarrayitem
                // _vable` of a local took the nonstandard-virtualizable leg
                // (internal promote `GuardValue` + force store-back against a
                // frame that is not the standard virtualizable).
                // pycode (the jitdriver's green ref) is read from the frame's
                // `pycode` field via `getfield_vable`, so it needs no register
                // seed once `frame` resolves to the standard virtualizable; the
                // r0 seed is retained as a defensive best-effort (overwritten by
                // the entry prologue's first dst in practice).
                //
                None => {
                    seed(0, pycode_box);
                    let frame_color = if portal_frame_reg != u16::MAX {
                        portal_frame_reg as u8
                    } else {
                        1
                    };
                    let ec_color = if portal_ec_reg != u16::MAX {
                        portal_ec_reg as u8
                    } else {
                        2
                    };
                    seed(frame_color, frame_box);
                    seed(ec_color, ec_box);
                    reserved_red_colors.push(frame_color);
                    reserved_red_colors.push(ec_color);
                }
            }
        }
        // A loop trace starts at the per-CodeObject sidecar coordinate near
        // the loop header, not at the function entry that originally defined
        // every live MIFrame register.  RPython reaches that header with the
        // same MIFrame and therefore retains all live register contents.  The
        // sidecar walk creates a fresh register bank, so reconstruct each
        // per-PC Ref color from its authoritative slot in the red frame's
        // virtualizable array before dispatching the header.  This is the
        // non-bridge counterpart of `setup_bridge_sym`'s color/slot inversion;
        // without it loop-carried collection operands remain `OpRef::NONE`.
        if !is_bridge_trace {
            let nvs = crate::virtualizable_gen::NUM_VABLE_SCALARS;
            // An entry at the shared `PyFrame.dispatch` loop head seeds the
            // head's own color->slot map (published over the head ranges,
            // `pcdep_trivia_at`); the case colors behind the switch are
            // reached through the head->case link copies
            // (`pyjitpl.py MetaInterp.initialize_state_from_start`). Any
            // other entry seeds the live Ref colors of the green python pc
            // (`first_op_offset`).
            let pcdep_at = if pjc.metadata.dispatch_head_contains(entry) {
                entry
            } else {
                pjc.first_op_offset(start_pc).unwrap_or(entry)
            };
            if let Some(pcdep) =
                crate::state::pcdep_trivia_at(pjc.jitcode.index() as i32, pcdep_at as i32)
            {
                let mut live_slot_seeds = Vec::new();
                seed_loop_entry_ref_slots(
                    &pcdep,
                    nvs,
                    |index| {
                        ctx.virtualizable_box_at(index)
                            .filter(|&opref| !opref.is_none())
                            .or_else(|| {
                                let slot = index.saturating_sub(nvs);
                                sym.registers_r()
                                    .get(slot)
                                    .filter(|&opref| !opref.is_none())
                            })
                    },
                    |color, slot, opref| live_slot_seeds.push((color, slot, opref)),
                );
                for (color, slot, opref) in live_slot_seeds {
                    seed(color, opref);
                    // RPython's MIFrame register is a Box carrying both its
                    // symbolic identity and recording-time value.  The
                    // sidecar reconstruction above restores the first half;
                    // stamp the live PyFrame slot onto the same OpRef so an
                    // inlined callee receives its concrete argument identity.
                    // Without this, a dynamic call such as pickle's
                    // dispatch[key](self) loses `self` at the loop header;
                    // a raising callee then mutates concrete state but cannot
                    // recover the exception class, aborting and replaying the
                    // already-applied mutation.
                    let cf_addr = cf_addr_now();
                    if cf_addr != 0 {
                        let frame =
                            unsafe { &*(cf_addr as *const pyre_interpreter::pyframe::PyFrame) };
                        if let Some(&value) = locals_w!(frame).as_slice().get(slot as usize)
                            && !value.is_null()
                        {
                            ctx.set_opref_concrete(
                                opref,
                                majit_ir::Value::Ref(majit_ir::GcRef(value as usize)),
                            );
                        }
                    }
                }
            }
        }
        // The pcdep inversion above is the complete loop-entry seed.  FOR_ITER
        // also emits an in-loop `getarrayitem_vable_r`, so its iterator is
        // refreshed from the same frame owner on every iteration.
        //
        // #124: a bridge enters mid-body, where the loop-header merge-point
        // colors seeded above (the loop's green pycode / red frame+ec) are
        // reused for live operand-stack temps — the kept conditional-
        // expression / short-circuit / chained-compare value.  Leaving e.g.
        // the pycode green at the kept temp's color feeds a stale code object
        // into its binary op (`unsupported operand type(s) for +: 'code' and
        // 'int'`).  Seed the guard's live abstract-register colors from the
        // resume-data OpRefs setup_bridge_sym resolved.  Locals (read through
        // the vable) and frame/ec (at their own colors) keep the seeding above.
        //
        // A kept operand-stack temp never occupies a red-input color, so skip
        // `reserved_red_colors`: seeding a temp over the frame color overwrites
        // the standard virtualizable identity and forces every later `vable_*`
        // op onto the nonstandard leg, promoting and storing back against the
        // wrong frame.
        if is_bridge_trace {
            if sym.bridge_walk_entry_pc().is_some() {
                // Kept-stack branch guard resumed at the guard's own jitcode
                // offset (`entry` above).  The live registers there are the
                // guard-time abstract-register colors the resume data decoded
                // into `bridge_registers_r` (color-indexed, `consume_boxes`
                // parity, resume.py) — the SAME bank the blackhole's
                // `init_register_files` + resume fill would hold.  Seed each
                // non-NONE color directly; the `nlocals + depth` slot→color
                // shortcut below is wrong here because a kept temp's abstract
                // color is not `nlocals + depth` under free register coloring.
                if let Some(bridge_regs_r) = sym.bridge_registers_r() {
                    for (color, opref) in bridge_regs_r.iter().enumerate() {
                        if opref.is_none() {
                            continue;
                        }
                        let color = color as u8;
                        if reserved_red_colors.contains(&color) {
                            // `bridge_registers_r` is the authoritative guard-time
                            // register coloring.  Free register allocation reuses
                            // the portal EC color for a live operand at PCs where
                            // the trace has no live EC read (the same collision the
                            // guard-failure resume handles at
                            // `collect_outer_active_boxes` via
                            // `semantic_idx.is_none()`
                            // — otherwise `fib(n-1) + fib(n-2)` resumes the left
                            // operand as the EC and SIGSEGVs).  When the bridge
                            // names a genuine operand here (an opref other than the
                            // pre-seeded `ec_box`/`frame_box`), skipping strands the
                            // stale `ConstPtr(ec)` in the color the resumed body
                            // reads as its operand.  Seed the real operand.
                            //
                            // The FRAME color (`reserved_red_colors[0]`) keeps its
                            // skip unconditionally: its `frame_box` is the standard
                            // virtualizable identity and overwriting it forces every
                            // later `vable_*` op onto the nonstandard leg (#124),
                            // promoting the wrong frame.  The EC
                            // color carries no such identity — the EC stays
                            // recoverable from the frame — so reseeding it is safe.
                            // This applies regardless of tagged-int state: a leaf
                            // callee whose LOAD_DEREF result is colored onto the EC
                            // register (`return CELL + 1`) strands `ConstPtr(ec)` in
                            // the add's LHS when the cell payload's class flips and a
                            // guard-failure bridge resumes here — the residual add
                            // then dereferences the stale pointer and SIGSEGVs.
                            let is_frame_color =
                                reserved_red_colors.first().copied() == Some(color);
                            let bridge_names_operand =
                                !is_frame_color && opref != ec_box && opref != frame_box;
                            if bridge_names_operand {
                                seed(color, opref);
                            }
                            continue;
                        }
                        seed(color, opref);
                    }
                }
            } else if let Some(bridge_stack) = sym.bridge_stack_oprefs() {
                // Non-branch-guard resume at the opcode-entry marker: the
                // walk re-executes the opcode from the top.
                // `bridge_stack[i]` is the live value of semantic slot
                // `nlocals + i`. The convert-image bank (`argboxes_r` →
                // `top_regs_r`) is post-regalloc (`pyjitpl.py`
                // `MIFrame.registers_r`, copied by `_copy_data_from_miframe`),
                // so each slot lands at the color `pcdep_color_slots` names
                // at this pc (`seed_ref_slots_at_pcdep_colors` /
                // `reconstructed_ref_slot_color`, the inversion
                // `setup_bridge_sym` uses). A slot with no live color is
                // skipped. Writing `nlocals + i` as a color overwrites
                // `portal_frame_reg` when that dedicated red sits inside the
                // slot prefix (`os._fwalk`: nlocals=18, stack[8] → color 26
                // = frame). Empty `pcdep` is identity coloring (skeleton /
                // fixture); those reds sit at `nlocals + max_stackdepth + 11`.
                let nl = sym.nlocals();
                let pcdep = crate::state::pcdep_trivia_at(pjc.jitcode.index() as i32, entry as i32)
                    .unwrap_or_default();
                crate::state::seed_ref_slots_at_pcdep_colors(
                    &pcdep,
                    bridge_stack
                        .iter()
                        .enumerate()
                        .map(|(i, opref)| (nl + i, opref)),
                    |color, opref| {
                        if let Ok(c) = u8::try_from(color) {
                            seed(c, opref);
                        }
                    },
                );
                // The value just returned by an in-flight callee is the one
                // non-pcdep operand at this opcode-entry coordinate.  RPython
                // has already installed it in the caller MIFrame's result
                // register via `make_result_of_lastop`; mirror that exact
                // color from the resumed bank.  Slot-position seeding above
                // cannot recover it under free register coloring (for
                // Fraction.__rpow__, semantic slot 3 is color r9).
                let pending_result_color =
                    ref_call_result_before(pjc.jitcode.code.as_slice(), entry)
                        .map(|(_, dst)| dst)
                        .or_else(|| {
                            pjc.result_color_trivia_for_jitcode_pc(entry)
                                .map(usize::from)
                                .filter(|&color| color != usize::from(u16::MAX))
                        });
                if let Some((color, opref)) = pending_result_color.and_then(|color| {
                    sym.bridge_registers_r()
                        .and_then(|regs| regs.get(color))
                        .filter(|opref| !opref.is_none())
                        .map(|opref| (color, opref))
                }) {
                    seed(color as u8, opref);
                }
            }
        }
        v
    };

    // Int-bank seed for a kept-stack branch-guard bridge: the guard reads its
    // condition from an Int register (the `b < 9` compare result) that ran
    // BEFORE the guard, so resuming at the guard offset requires it from the
    // resume data. `setup_bridge_sym` decoded the Int bank color-indexed into
    // `sym.registers_i` (concrete already stamped there); pass it positionally
    // so `dispatch_via_miframe` writes `top_regs_i[color] = value`. Empty for a
    // non-branch-guard resume (`bridge_walk_entry_pc == None`), where the walk
    // enters at the opcode boundary with no live mid-opcode Int temps.
    let mut argboxes_i: Vec<majit_ir::OpRef> = if sym.bridge_walk_entry_pc().is_some() {
        // Clamp to the jitcode's Int register count: `sym.registers_i` may carry
        // trailing scratch/constant colors beyond `num_regs_i`, and
        // `dispatch_via_miframe` rejects an argbox list longer than the callee
        // bank (`InlineCallIntArityMismatch`). Only the leading `num_regs_i`
        // colors are real Int registers the walk reads.
        let num_regs_i = pjc.jitcode.num_regs_i() as usize;
        let mut v = sym.registers_i().to_vec();
        v.truncate(num_regs_i);
        v
    } else if !is_bridge_trace {
        let num_regs_i = pjc.jitcode.num_regs_i() as usize;
        let mut v = vec![majit_ir::OpRef::NONE; num_regs_i];
        if let Some(gi) = static_entry_green_regs.as_ref() {
            let mut seed_i = |reg: u8, val: majit_ir::OpRef| {
                let reg = reg as usize;
                if reg < v.len() {
                    v[reg] = val;
                }
            };
            if let Some(&next_instr_color) = gi.first() {
                seed_i(next_instr_color, ctx.const_int(start_pc as i64));
            }
            if let Some(&profiled_color) = gi.get(1) {
                seed_i(profiled_color, ctx.const_int(is_being_profiled as i64));
            }
        }
        v
    } else {
        Vec::new()
    };
    // A mid-case / bridge entry never executes the dispatch-head
    // `jit_merge_point` (`interp_jit.py PyFrame.dispatch`), so the Int
    // greens `gi` = `[next_instr, is_being_profiled]` stay `OpRef::NONE`
    // unless filled. Seed only colors that resume data left empty; the
    // colors come from the governing merge's `gi` list, not from a
    // hardcoded register index.
    let gi_colors = static_entry_green_regs.clone().or_else(|| {
        let scan = pjc.loop_scan();
        scan.merge_point_at_or_before(entry)
            .or_else(|| scan.merge_point_at_or_after(entry))
            .and_then(|mp| merge_point_int_green_regs(pjc.jitcode.code.as_slice(), mp))
    });
    if let Some(gi) = gi_colors.as_ref() {
        let num_regs_i = pjc.jitcode.num_regs_i() as usize;
        for (&color, value) in gi
            .iter()
            .zip([start_pc as i64, i64::from(is_being_profiled)])
        {
            let color = color as usize;
            if color >= num_regs_i {
                continue;
            }
            if color >= argboxes_i.len() {
                argboxes_i.resize(color + 1, majit_ir::OpRef::NONE);
            }
            if argboxes_i[color].is_none() {
                argboxes_i[color] = ctx.const_int(value);
            }
        }
    }

    // resume.py `_callback_f` parity: seed the Float bank the same
    // way as argboxes_i. Empty for a non-marker resume; `truncate(num_regs_f)`
    // strips the copy_constants tail exactly as the Int build does.
    let argboxes_f: Vec<majit_ir::OpRef> = if sym.bridge_walk_entry_pc().is_some() {
        let num_regs_f = pjc.jitcode.num_regs_f() as usize;
        let mut v = sym.registers_f().to_vec();
        v.truncate(num_regs_f);
        v
    } else {
        Vec::new()
    };

    // resume.py:1049-1056 constructs a frame and consumes its register stream
    // against that frame's JitCode body. Do not interpret a carried offset in
    // another installed body for the same code object: its register colors are
    // a foreign coordinate space. Returning None aborts this attempt rather
    // than green-key disabling the location, because a later bridge may carry
    // a matching body identity.
    if is_bridge_trace
        && sym.bridge_walk_entry_pc().is_some()
        && pjc.jitcode.index() as i32 != sym.bridge_walk_entry_jitcode_index()
    {
        crate::jitcode_dispatch::census_record("Fbw::BridgeEntryForeignJitcode");
        if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            eprintln!(
                "[fbw-bridge-decline] foreign resume-marker jitcode: body_index={} \\
                 bridge_jitcode_index={} entry={}",
                pjc.jitcode.index(),
                sym.bridge_walk_entry_jitcode_index(),
                entry,
            );
        }
        return None;
    }

    // The foreign-JitCode check above is a first-class runtime decline. Below,
    // resume.py `consume_boxes` / `enumerate_vars` fills every live
    // Ref, Int, and Float register from the marker's stream. With the total
    // bridge seed above, an uncovered color is a codewriter/seed defect.
    // `_callback_r` writes `next_ref()` directly (resume.py), so a
    // restored null Ref is covered; only `OpRef::NONE` is absent. `Some` is
    // the resume-marker discriminator: setup_bridge_sym sets it only when the
    // carried frame pc is a decodable `live/` offset.
    if is_bridge_trace && sym.bridge_walk_entry_pc().is_some() {
        let live = crate::state::frame_liveness_reg_indices_cached(
            pjc.jitcode.index() as i32,
            entry as i32,
        );
        let uncovered = live
            .ref_
            .iter()
            .copied()
            .find(|&color| {
                argboxes_r
                    .get(color as usize)
                    .is_none_or(|opref| opref.is_none())
            })
            .map(|color| ("Ref", color))
            .or_else(|| {
                live.int
                    .iter()
                    .copied()
                    .find(|&color| {
                        argboxes_i
                            .get(color as usize)
                            .is_none_or(|opref| opref.is_none())
                    })
                    .map(|color| ("Int", color))
            })
            .or_else(|| {
                live.float
                    .iter()
                    .copied()
                    .find(|&color| {
                        argboxes_f
                            .get(color as usize)
                            .is_none_or(|opref| opref.is_none())
                    })
                    .map(|color| ("Float", color))
            });
        debug_assert!(
            uncovered.is_none(),
            "consume_boxes totality violated: jitcode_index={} entry={} uncovered={uncovered:?}",
            pjc.jitcode.index(),
            entry,
        );
        if let Some((bank, color)) = uncovered {
            // read_int_reg/read_float_reg (jitcode_dispatch/mod.rs)
            // only bounds-check. An uncovered color would record OpRef::NONE
            // into an operation and can become a SIGSEGV or miscompile; retain
            // this cold decline as the release airbag.
            let census_key = match bank {
                "Ref" => "Fbw::BridgeEntryLiveRegUnseeded::Ref",
                "Int" => "Fbw::BridgeEntryLiveRegUnseeded::Int",
                "Float" => "Fbw::BridgeEntryLiveRegUnseeded::Float",
                _ => unreachable!("unknown bridge register bank"),
            };
            crate::jitcode_dispatch::census_record(census_key);
            if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                eprintln!(
                    "[fbw-bridge-decline] uncovered resume-marker live register: \
                     jitcode_index={} entry={} bank={bank} color={color}",
                    pjc.jitcode.index(),
                    entry,
                );
            }
            return None;
        }
    }

    let Some((code_len, mut walk_result)) = dispatch_perfn_frame(
        ctx,
        sym,
        start_pc,
        &session,
        &pjc,
        entry,
        &argboxes_r,
        &argboxes_i,
        &argboxes_f,
        authoritative,
    ) else {
        return None;
    };

    // Full-body-walk loop close: the walker's `jit_merge_point` handler
    // produces RPython-style reds (`jump_args = [frame, ec]`, len 2 for the
    // portal jitdriver), but pyre's runtime closes loops against the
    // EXPLICIT scalar inputarg vector
    // `[frame, ec, next_instr, code, valuestackdepth, debugdata, namespace,
    //  locals..., stack...]` (len >= NUM_SCALAR_INPUTARGS).
    // `validate_close_with_jump_args` (state.rs) rejects the reds shape, so
    // rebuild the explicit vector via `close_loop_args_at`, matching
    // `reached_loop_header` (trace_opcode.rs close path). The
    // loop-carried local/stack OpRefs come from the virtualizable shadow in
    // the TraceCtx (`virtualizable_box_at`, maintained by the authoritative
    // walk's vable ops), NOT from the walk's private register file, so the
    // shadow is live here even though `sym.registers_r` is not.
    //
    // Authoritative only: `close_loop_args_at` records SameAs ops and flushes
    // the virtualizable shadow to the concrete frame heap, which the
    // read-only probe (trace discarded) must not do.
    if authoritative {
        let close_loop_restart_pc = match &walk_result {
            Ok((
                crate::jitcode_dispatch::DispatchOutcome::CloseLoop {
                    loop_header_pc,
                    loop_header_marker_jit_pc,
                    ..
                },
                _end_pc,
            )) => Some(loop_header_marker_jit_pc.map_or(*loop_header_pc, |marker| {
                // Sandwich first: op2 of the dispatch-top merge belongs to
                // this header even when `containing_py_pc` names header+1.
                if portal_dispatch_merge_sandwich_contains(&pjc, *loop_header_pc, marker) {
                    *loop_header_pc
                } else {
                    let marker_py =
                        crate::py_coord::containing_py_pc_for_jitcode_pc(&pjc.metadata, marker)
                            as usize;
                    if marker_py != *loop_header_pc {
                        marker_py
                    } else if pjc.merge_entry_for(*loop_header_pc).is_some() {
                        // Marker inside a loop-header super-instruction.
                        *loop_header_pc + 1
                    } else {
                        // Body merge: not a static loop header, so +1 would
                        // skip the opcode the merge belongs to and flush a
                        // NULL operand into the next instruction.
                        *loop_header_pc
                    }
                }
            })),
            _ => None,
        };
        if let Ok((
            crate::jitcode_dispatch::DispatchOutcome::CloseLoop {
                jump_args,
                loop_header_pc,
                loop_header_marker_jit_pc,
                merge_point_registers_r,
                ..
            },
            _end_pc,
        )) = &mut walk_result
        {
            let loop_header_pc = *loop_header_pc;
            let restart_pc = close_loop_restart_pc.expect("close loop has a restart pc");
            // The handback only runs on the leg where the end-flush below
            // declined, and a decline keeps the legacy replay, whose contract
            // is that the frame still holds pre-walk state (the same statement
            // the escape-flush undo leg makes).  Moving `last_instr` alone
            // breaks it: the frame then carries the loop header's pc over the
            // entry's locals.  Only the marker legs need the handback — a
            // loop-header marker inside a super-instruction leaves the frame
            // advanced past the header, so its resume pc differs from the
            // header and the frame is already not at pre-walk state.
            let handback_pc = (restart_pc != loop_header_pc).then_some(restart_pc);
            WALK_END_RESTART_PC.with(|c| c.set(handback_pc));
            // The closing frame and GuardFutureCondition remain anchored at
            // the loop header.  The tick poll is walked inside JUMP_BACKWARD
            // (`emit_jump_absolute_tick`), not synthesized here.
            //
            // pyjitpl.py `reached_loop_header` builds one `live_arg_boxes`.
            // The walker already produced that list via
            // `append_virtualizable_boxes`; `close_loop_args_at` rebuilds
            // it from the same `virtualizable_data_boxes` (plus GFC /
            // last_instr pin). The two constructions must agree.
            // `reached_loop_header` already recorded GUARD_FUTURE_CONDITION
            // before the compiled-target check. Reuse that guard.
            // pyjitpl.py `synchronize_virtualizable` /
            // `load_fields_from_virtualizable` read the frame through
            // `virtualizable_boxes[-1].getref_base()` after any collecting
            // call. The walk just ran residual calls, so `cf_addr` is a
            // pre-walk copy; `cf_addr_now` is the rooted slot.
            crate::state::refill_vable_header_stack_from_concrete(
                ctx,
                cf_addr_now(),
                loop_header_pc,
            );
            let rebuilt = sym.close_loop_args_at(
                ctx,
                cf_addr_now(),
                loop_header_pc,
                Some(loop_header_pc),
                *loop_header_marker_jit_pc,
                merge_point_registers_r,
                false,
            );
            if ctx.has_virtualizable_boxes() {
                debug_assert_eq!(
                    rebuilt.len(),
                    jump_args.len(),
                    "reached_loop_header builds one live_arg_boxes; walker JUMP and \
                     close_loop_args_at rebuild disagreed"
                );
            }
            *jump_args = rebuilt;
        }
        // pyjitpl.py `reached_loop_header` closes the loop from the tracer's
        // CURRENT boxes; `raise_continue_running_normally` unpacks those live
        // boxes into ContinueRunningNormally.  The interpreter continues from
        // the tracer's frame and never rolls already-executed work back to
        // replay it.  `execute_and_record_varargs` / `do_residual_call`
        // (`pyjitpl.py`) run the residual before recording it. A
        // `ResidualExecOutcome::Declined` call is recorded symbolically
        // (`fbw_mark_unjournaled_effect`) and has not executed, so the
        // unjournaled veto stays; the flush's all-or-nothing slot/depth
        // refusal is the other gate.  A `false` return keeps the legacy replay.
        //
        // After `close_loop_args_at` (whose jump-arg derivation reads the
        // pre-walk frame) is the one safe commit point.  The store-journal
        // epilogue below settles the walk's eager list stores either way
        // (commit keeps them, non-commit rolls them back for the replay).
        if let Ok((outcome, _end_pc)) = &walk_result {
            let header_pc = match outcome {
                crate::jitcode_dispatch::DispatchOutcome::CloseLoop { .. } => close_loop_restart_pc,
                crate::jitcode_dispatch::DispatchOutcome::CompileTracePending {
                    loop_header_pc,
                } => Some(*loop_header_pc),
                // `MIFrame._create_segmented_trace_and_blackhole` compiles the
                // prefix and then blackholes from this arbitrary DMP boundary;
                // it never rewinds to the trace entry.  The single-pass walker
                // has already executed that prefix, so publish the same
                // end-of-prefix frame image before the driver consumes
                // `walk_final_pc` and returns control to the interpreter.
                crate::jitcode_dispatch::DispatchOutcome::SegmentTrace { .. } => ctx.walk_final_pc,
                _ => None,
            };
            if let Some(header_pc) = header_pc {
                crate::state::refill_vable_header_stack_from_concrete(
                    ctx,
                    cf_addr_now(),
                    header_pc,
                );
                if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                    let unjournaled = crate::jitcode_dispatch::fbw_has_unjournaled_effect();
                    let (value_unavailable, symbolic) =
                        crate::jitcode_dispatch::fbw_unjournaled_kinds();
                    eprintln!(
                        "[fbw-end-flush] loop-end header_pc={header_pc} \
                         unjournaled={unjournaled} value_unavailable={value_unavailable} \
                         symbolic={symbolic}"
                    );
                }
                if !crate::jitcode_dispatch::loop_end_may_commit_walk_frame() {
                    if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                        eprintln!(
                            "[fbw-end-flush] declined at header_pc={header_pc} \
                             (unjournaled effect) — legacy replay kept"
                        );
                    }
                } else if crate::state::flush_walk_loop_end_state_to_frame(
                    ctx,
                    cf_addr_now(),
                    header_pc,
                ) {
                    if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                        eprintln!(
                            "[fbw-end-flush] COMMIT header_pc={header_pc} bridge={} \
                             journal_len={} unjournaled={} outcome={outcome:?}",
                            ctx.is_bridge_trace,
                            crate::jitcode_dispatch::fbw_store_journal_len(),
                            crate::jitcode_dispatch::fbw_has_unjournaled_effect(),
                        );
                    }
                    // The loop header IS where this walk ended; the sticky
                    // unjournaled veto above plus this flush's all-or-nothing
                    // slot/depth refusal are the gates.
                    let leg = if matches!(
                        outcome,
                        crate::jitcode_dispatch::DispatchOutcome::SegmentTrace { .. }
                    ) {
                        WalkEndCommitLeg::SegmentTrace
                    } else {
                        WalkEndCommitLeg::LoopHeader
                    };
                    let _ = commit_walk_end(flush_committed, leg, WalkEndResume::Terminal);
                } else if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                    eprintln!(
                        "[fbw-end-flush] declined at header_pc={header_pc} (shadow slot \
                         without concrete / depth) — legacy replay kept"
                    );
                }
            }
        }

        // Inline-callee forward abort, or an `abort_permanent` marker abort
        // (DELETE_FAST and the other emit_abort_permanent opcodes).  The
        // marker's contract is "resume
        // the interpreter AT this unsupported opcode and run it" — codewriter
        // stores `last_instr = py_pc - 1` for the blackhole.  On the
        // full-body walk that recorded write is discarded with the aborted
        // trace, while the walk already executed the region's residual side
        // effects concretely, so the legacy `ContinueRunningNormally` replays
        // them from entry → double-execution (e.g. a `del`-bearing method
        // whose prior STORE_ATTR ran once during the walk, then again on
        // replay).  Flush the abort-point frame (locals + last_instr) so the
        // portal resumes at the unsupported opcode instead of replaying.
        // The marker-only fallback still refuses an unjournaled effect:
        // unlike CloseLoop (`reached_loop_header` publishes the current
        // boxes), this resume re-runs the unsupported opcode rather than
        // adopting a completed loop-header image.  A latched inline-callee
        // forward abort has already distinguished an outside mark from a mark
        // inside its discarded attempt.
        let live_root_addr = sym.live_vable_frame_addr();
        let crossed_inline_subwalk = session.borrow().crossed_inline_subwalk;
        let trace_too_long_adopted = matches!(
            &walk_result,
            Err(crate::jitcode_dispatch::DispatchError::TraceTooLong { .. })
        ) && try_adopt_blackhole(
            flush_committed,
            meta,
            cf_addr_now(),
            live_root_addr,
            WalkEndCommitLeg::TraceTooLong,
            crossed_inline_subwalk,
        );
        // A successful segment cut arrives as `Ok`; a cut whose guard snapshot
        // could not be represented arrives as the dedicated `Err` below so the
        // partial segment is discarded. Both own the same already-preflighted
        // forward image. Without the adopt the epilogue rolls the journals
        // back and the interpreter replays the region the walk already ran.
        let segment_adopted = matches!(
            &walk_result,
            Ok((
                crate::jitcode_dispatch::DispatchOutcome::SegmentTrace { .. },
                _
            )) | Err(
                crate::jitcode_dispatch::DispatchError::SegmentTraceSnapshotUnavailable { .. }
            )
        ) && try_adopt_blackhole(
            flush_committed,
            meta,
            cf_addr_now(),
            live_root_addr,
            WalkEndCommitLeg::SegmentTrace,
            crossed_inline_subwalk,
        );
        if segment_adopted && crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            eprintln!("[fbw-blackhole] adopted ABORT_SEGMENTED_TRACE forward resume");
        }
        // The cut latches AT the `jit_merge_point` op, so the blackhole leaves
        // through `ContinueRunningNormally` without executing a Python opcode
        // and cannot produce a `DoneWithThisFrame` of its own.  That is why
        // this leg is absent from `blackhole_terminal_no_replay` below, where
        // `TraceTooLong` -- which latches mid-body and CAN finish the frame --
        // belongs.  The census names the invariant so a future latch
        // coordinate cannot move without the count answering: measured 0 over
        // 92 adopts.
        if segment_adopted && crate::jitcode_dispatch::fbw_finish_concrete_peek().is_some() {
            crate::jitcode_dispatch::census_record("SegmentTrace::AdoptedWithFinish");
        }
        // A complete abort image can continue the frames that the walk already
        // advanced, avoiding entry replay of their concrete residual effects.
        // Errors with missing live values are excluded by
        // `leaves_complete_image`; a seeded inline also converts modeling-gap
        // classes whose callee `PyFrame` is already materialized
        // (`can_convert_seeded_inline`), but only once the multi-frame latch
        // exists so a root `AbortPermanent` still owns its AbortPc flush.
        // The cases below have narrower recovery and must not be pre-empted
        // here.  A qmut abort converts here at either depth
        // (`opimpl_jit_force_quasi_immutable` raises `SwitchToBlackhole`,
        // continued past the force by `convert_and_run_from_pyjitpl`).
        let mut walk_abort_adopted = !trace_too_long_adopted
            && !segment_adopted
            && matches!(&walk_result, Err(error) if error.can_convert_seeded_inline()
            && !matches!(
                error,
                crate::jitcode_dispatch::DispatchError::TraceTooLong { .. }
                    | crate::jitcode_dispatch::DispatchError::VableEscapedDuringResidualCall { .. }
            )
            && (error.leaves_complete_image()
                || crate::jitcode_dispatch::multi_frame_blackhole_is_latched()))
            && walk_abort_leg_enabled()
            && try_adopt_blackhole(
                flush_committed,
                meta,
                cf_addr_now(),
                live_root_addr,
                WalkEndCommitLeg::WalkAbort,
                crossed_inline_subwalk,
            );
        // The match above skips a carrier-owned error.  An unjournaled
        // FOR_ITER consume is not replay-safe: entry replay calls `__next__`
        // again, while `convert_and_run_from_pyjitpl` continues the framestack.
        // Root qmut still uses its one-frame flush below: adopting it here
        // because a FOR_ITER item is in flight pre-empts that flush, drives
        // the portal blackhole from the qmut marker, and publishes the
        // walker mirror at a Cache-lagged `vstack_cur_pypc`. Same
        // `abort_in_subwalk` exclusion as the convert arm.
        if !walk_abort_adopted
            && walk_abort_leg_enabled()
            && !flush_committed.get()
            && (crate::jitcode_dispatch::fbw_foriter_unjournaled_consume()
                || crate::jitcode_dispatch::fbw_foriter_inflight_active())
            && !matches!(
                &walk_result,
                Err(crate::jitcode_dispatch::DispatchError::ForceQuasiImmutable { .. })
                    if !session.borrow().abort_in_subwalk
            )
        {
            walk_abort_adopted = try_adopt_blackhole(
                flush_committed,
                meta,
                cf_addr_now(),
                live_root_addr,
                WalkEndCommitLeg::WalkAbort,
                crossed_inline_subwalk,
            );
        }
        if walk_abort_adopted && crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            eprintln!("[fbw-blackhole] adopted WALK_ABORT forward resume");
        }
        let vable_escaped = matches!(
            &walk_result,
            Err(crate::jitcode_dispatch::DispatchError::VableEscapedDuringResidualCall { .. })
        );
        let force_blackhole_adopted = vable_escaped
            && try_adopt_blackhole(
                flush_committed,
                meta,
                cf_addr_now(),
                live_root_addr,
                WalkEndCommitLeg::VableEscape,
                crossed_inline_subwalk,
            );
        // What a VableEscape whose adopt did not commit must do once the walk
        // has already applied heap writes: replaying the traced region would
        // execute those writes a second time, so keep the flushed frame
        // (`virtualizable.py write_boxes` has no undo once the vable is
        // forced) and take the no-replay resume instead of legacy replay.
        // `AfterApplied` is always provable, so this commit always lands.
        let keep_flushed_frame_after_applied = || {
            let _ = commit_walk_end(
                flush_committed,
                WalkEndCommitLeg::VableEscape,
                WalkEndResume::AfterApplied,
            );
            crate::jitcode_dispatch::discard_escape_flush_undo();
            crate::jitcode_dispatch::fbw_foriter_inflight_clear();
        };
        if trace_too_long_adopted && crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            eprintln!("[fbw-blackhole] adopted ABORT_TOO_LONG forward resume");
        }
        // No adopt took the escape, and the walk already applied heap writes.
        if vable_escaped
            && !flush_committed.get()
            && crate::jitcode_dispatch::fbw_executed_effect_count() > 0
        {
            keep_flushed_frame_after_applied();
        }
        // The force arm withdrew its commit and DEFERRED the frame restore to
        // here.  Neither continuation that keeps the flushed frame ran, so the
        // walk falls back to replaying the traced region from its entry: put
        // the pre-flush locals / operand stack / resume coordinate back so the
        // replay re-derives them instead of compounding onto the walk's
        // mid-region values.  When a blackhole terminal or a committed escape
        // pc DID take over, the flush stands — `virtualizable.py write_boxes
        // write_boxes` has no undo once the vable is forced, and the resumed
        // interpreter reads its fastlocals straight out of that array.
        // `walk_abort_adopted` is a blackhole terminal in exactly that sense:
        // the chain ran forward from the flushed frame, so restoring the
        // pre-flush image here would roll the vable back underneath it.
        // A loop-end flush that already committed is the same kind of owner:
        // the portal already wrote that resume state onto the live frame,
        // and restoring first would only be undone. The marker
        // flush below has not run yet, so a walk that is still uncommitted
        // restores, and a marker commit that then succeeds replaces the
        // live resume state.
        if crate::jitcode_dispatch::take_escape_flush_undo_pending()
            && !force_blackhole_adopted
            && !walk_abort_adopted
            && !flush_committed.get()
        {
            crate::jitcode_dispatch::restore_escape_flush_undo();
        }
        let midbody_or_abortpc = match &walk_result {
            Err(crate::jitcode_dispatch::DispatchError::AbortPermanentMarkerReached { pc }) => {
                Some((*pc, true))
            }
            Err(crate::jitcode_dispatch::DispatchError::LoopBearingCalleeInlineUnsupported {
                pc,
                ..
            }) => Some((*pc, false)),
            _ => None,
        };
        if !walk_abort_adopted && let Some((abort_jit_pc, is_marker_abort)) = midbody_or_abortpc {
            // A supported abort fired inside a TOP-level inline sub-walk,
            // and this block is under `!walk_abort_adopted`: WalkAbort did
            // not convert the live framestack through
            // `convert_and_run_from_pyjitpl` (`blackhole.py`). A MidBody
            // carrier still rebuilds the callee at its abort pc; a marker
            // abort without a carrier resumes at the abort pc itself.
            let carrier = crate::jitcode_dispatch::fbw_abort_carrier_clone();
            match carrier.as_ref() {
                Some(crate::jitcode_dispatch::InlineAbortCarrier::MidBody(payload))
                    if (is_marker_abort
                        && payload.abort_kind
                            == crate::jitcode_dispatch::MidBodyAbortKind::Marker)
                        || (!is_marker_abort
                            && payload.abort_kind
                                == crate::jitcode_dispatch::MidBodyAbortKind::Structural) =>
                {
                    let rebuilt = match resolve_midbody_flush_words(payload) {
                        Some(words) => {
                            let outcome = match meta.trace_ctx() {
                                Some(ctx) => {
                                    try_commit_midbody_abort(ctx, cf_addr_now(), payload, words)
                                }
                                None => Err(MidBodyDecline::BeforeRun("history already aborted")),
                            };
                            if outcome.is_ok() && crate::jitcode_dispatch::fbw_debug_abort_enabled()
                            {
                                eprintln!(
                                    "[fbw-abort-flush] gh#467 callee-rebuild COMMIT \
                                     abort_jit_pc={abort_jit_pc} callee_py_pc={} \
                                     call_py_pc={} post_call_py_pc={}",
                                    words.callee_py_pc, words.call_py_pc, words.post_call_py_pc,
                                );
                            }
                            outcome
                        }
                        None => {
                            if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                                eprintln!(
                                    "[fbw-abort-flush] gh#467 callee-rebuild declined at \
                                     abort_jit_pc={abort_jit_pc} (unresolved carried jitcode \
                                     identity or null code ptr)",
                                );
                            }
                            // Nothing was rebuilt, so nothing of the callee ran.
                            Err(MidBodyDecline::BeforeRun("unresolved jitcode identity"))
                        }
                    };
                    match rebuilt {
                        Ok(()) => {
                            // This leg resumes INSIDE the rebuilt callee at its
                            // abort pc — ahead of what the callee applied, not
                            // behind it.  Nothing re-runs; committing is what
                            // keeps those effects.
                            let _ = commit_walk_end(
                                flush_committed,
                                WalkEndCommitLeg::CalleeRebuild,
                                WalkEndResume::AfterApplied,
                            );
                        }
                        Err(MidBodyDecline::BeforeRun(_)) => {
                            // WalkAbort did not run. The original walk already
                            // executed the callee up to the abort pc; the
                            // rebuild never reached `execute_frame`. Falling
                            // through leaves entry replay, which re-runs that
                            // prefix. Remaining BeforeRun cases are incomplete
                            // images that could not latch a convert-in-place
                            // chain (`convert_and_run_from_pyjitpl`).
                            crate::jitcode_dispatch::census_record("MidBodyDeclineBeforeRun");
                        }
                        Err(MidBodyDecline::AfterRun(_)) => {
                            // `execute_frame` already ran the remaining callee
                            // body. `convert_and_run_from_pyjitpl`
                            // (`blackhole.py`) continues the live frames;
                            // entry replay would re-run that region. The
                            // flush's remaining post-run failure is
                            // `store_pinned_frame_locals` after a collection
                            // moved the outer frame, which cannot be known
                            // before the run — commit AfterApplied anyway.
                            crate::jitcode_dispatch::census_record("MidBodyDeclineAfterRun");
                            let _ = commit_walk_end(
                                flush_committed,
                                WalkEndCommitLeg::CalleeRebuild,
                                WalkEndResume::AfterApplied,
                            );
                        }
                    }
                }
                None if is_marker_abort => {
                    if crate::jitcode_dispatch::fbw_has_unjournaled_effect()
                        || session.borrow().abort_in_subwalk
                    {
                        if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                            eprintln!(
                                "[fbw-abort-flush] declined at abort_jit_pc={abort_jit_pc} \
                                     (unjournaled effect or inline sub-walk) — legacy replay kept"
                            );
                        }
                    } else if let Some(resume_py_pc) =
                        crate::jitcode_dispatch::fbw_abort_resume_py_pc(sym, abort_jit_pc)
                    {
                        if meta.trace_ctx().is_some_and(|ctx| {
                            crate::state::flush_walk_end_state_to_frame(
                                ctx,
                                cf_addr_now(),
                                resume_py_pc,
                            )
                        }) {
                            if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                                eprintln!(
                                    "[fbw-abort-flush] COMMIT abort_jit_pc={abort_jit_pc} \
                                         resume_py_pc={resume_py_pc}"
                                );
                            }
                            // The abort pc IS where the walk stopped; the
                            // unjournaled/sub-walk check above is the gate.
                            // The resume is that opcode, which is already past
                            // the `FOR_ITER` consume when the marker sits in
                            // the loop body (`LOAD_FAST_CHECK`'s null arm).
                            // Drop the in-flight item so the legacy deliver
                            // cannot push it again or roll the cursor back.
                            crate::jitcode_dispatch::fbw_foriter_inflight_clear();
                            let _ = commit_walk_end(
                                flush_committed,
                                WalkEndCommitLeg::AbortPc,
                                WalkEndResume::Terminal,
                            );
                        } else if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                            eprintln!(
                                "[fbw-abort-flush] declined at resume_py_pc={resume_py_pc} \
                                     (shadow slot without concrete / depth) — legacy replay kept"
                            );
                        }
                    }
                }
                _ if crate::jitcode_dispatch::fbw_debug_abort_enabled() => {
                    eprintln!(
                        "[fbw-abort-flush] gh#467 MidBody declined at \
                             abort_jit_pc={abort_jit_pc} (no carrier) — legacy replay kept"
                    );
                }
                _ => {}
            }
            if carrier.is_some() {
                crate::jitcode_dispatch::fbw_abort_carrier_clear();
            }
        }
    }

    // No-replay portal exit for a loop-free function trace: a `Terminate`
    // walk whose top-level `*_return` captured a concrete result hands that
    // result to the portal directly (`eval.rs` consumes the stash) instead
    // of re-running the freshly compiled trace for the SAME invocation —
    // the walk already executed every residual call concretely, consuming
    // any side-effecting callee (e.g. a tokenizer's `get`), so a re-run
    // would re-read the mutated heap and deopt.  Declined when an
    // unjournaled effect (a symbolically recorded residual only the legacy
    // replay applies) is present: drop the capture so the portal degrades
    // to `ContinueRunningNormally`.  This shares its predicate with the
    // store-journal commit below so the two decisions never disagree.
    //
    // A guard-failure BRIDGE `Terminate` walk takes the same shortcut when
    // the bridge tracer armed it (`fbw_bridge_noreplay_armed`): the caller
    // hands the captured concrete result forward as `DoneWithThisFrame`
    // rather than rewinding the live frame to the guard pc and re-running the
    // region through the `ContinueRunningNormally` re-entry — which would
    // execute every residual a second time and double-apply any
    // callee-internal side effect (#177).  Both bridge callers arm any resume,
    // single- or multi-frame — `Terminate` is always the LIVE frame's return
    // (an inlined callee's return is a `SubReturn` inside the walk), so its
    // concrete result is what that frame hands its caller either way.  The
    // bridge launcher returns the kept stash as a terminal
    // `BridgeResolution` to the general guard path and to the CALL_ASSEMBLER
    // callback alike.
    // A committed journal therefore never strands into a guard-state re-run:
    // the three decisions (this predicate, the journal commit below, and the
    // caller's consume-vs-rewind) stay in agreement.
    //
    // The shortcut itself has no upstream counterpart, and needs none:
    // `pyjitpl.py _handle_guard_failure` resumes by continuing from
    // the framestack `interpret()` already holds and never re-runs a region, so
    // there is no store journal to commit and no concrete to keep.  pyre's
    // walker instead executes and journals residual effects while tracing, so
    // "do not run that region twice" has to be decided here.
    let terminate_no_replay = (!is_bridge_trace
        || crate::jitcode_dispatch::fbw_bridge_noreplay_armed())
        && matches!(
            &walk_result,
            Ok((
                crate::jitcode_dispatch::DispatchOutcome::Terminate { .. },
                _
            ))
        )
        && crate::jitcode_dispatch::fbw_finish_concrete_peek().is_some()
        && !crate::jitcode_dispatch::fbw_has_unjournaled_effect();
    // A terminal blackhole adoption is possible for the two dedicated
    // handoff errors and for the general WalkAbort family.  The latter was
    // added after this no-replay predicate and must be classified through the
    // SAME complete-image allow-list as the adoption leg above; otherwise a
    // `DoneWithThisFrame` result is discarded and interpreter replay resumes
    // one opcode past RETURN_VALUE.
    // A successful segment cut is the one adopting leg that arrives as `Ok`
    // (`create_segmented_trace` returns `DispatchOutcome::SegmentTrace`); the
    // `Err` half of that pair, `SegmentTraceSnapshotUnavailable`, is already in
    // `leaves_complete_image`.  Its blackhole ends on `DoneWithThisFrame*`
    // whenever the cut lands in a frame that then runs to its RETURN_VALUE, and
    // resetting that concrete below drops the frame's result: the caller adopts
    // a resume pc instead and the call evaluates to `None`.
    let blackhole_terminal_no_replay = (matches!(
        &walk_result,
        Err(error) if blackhole_terminal_error(error)
    ) || matches!(
        &walk_result,
        Ok((
            crate::jitcode_dispatch::DispatchOutcome::SegmentTrace { .. },
            _
        ))
    )) && flush_committed.get()
        && crate::jitcode_dispatch::fbw_finish_concrete_peek().is_some();
    if !terminate_no_replay && !blackhole_terminal_no_replay {
        crate::jitcode_dispatch::fbw_finish_concrete_reset();
    }
    // The one journal-keeping path outside the flush legs: it sets no flush
    // flag (the caller consumes the concrete result instead of adopting a
    // resume pc), so tag it here or the census reports it as `leg=0`.
    // `blackhole_terminal_no_replay` needs no tag — it only refines a walk
    // whose VableEscape leg already committed, and retagging would erase it.
    if terminate_no_replay {
        let _ = record_walk_end_leg(WalkEndCommitLeg::TerminateNoReplay, WalkEndResume::Terminal);
    }

    // Store-journal epilogue, on EVERY walk exit (commit, declined
    // commit, walk error): a committed walk keeps its eagerly executed
    // list stores (drop the undo log); any other exit returns control to
    // a replay-from-start path, which re-executes the walked region and
    // must find the pre-walk heap — roll the stores back.  A
    // `terminate_no_replay` exit also keeps the stores: the portal returns
    // the walk's result without replaying, exactly like the loop-flush
    // commit.
    //
    // Convert/publish a latched abort continuation BEFORE this rewind.
    // `pyjitpl.py run_blackhole_interp_to_cancel_tracing` copies the live
    // walker frames against the current heap with no rewind, and the
    // carrier drain in this file already convert-before-rewinds. A
    // published continuation therefore commits the journals the way that
    // carrier path does after conversion; rewind only when nothing was
    // published. CloseLoop / Terminate / a compiled segment already have
    // their own handoff.
    if is_bridge_trace && crate::jitcode_dispatch::fbw_debug_abort_enabled() {
        let outcome_kind = match &walk_result {
            Ok((crate::jitcode_dispatch::DispatchOutcome::Continue, _)) => "Continue",
            Ok((crate::jitcode_dispatch::DispatchOutcome::Terminate { .. }, _)) => "Terminate",
            Ok((crate::jitcode_dispatch::DispatchOutcome::SubReturn { .. }, _)) => "SubReturn",
            Ok((crate::jitcode_dispatch::DispatchOutcome::SubRaise { .. }, _)) => "SubRaise",
            Ok((crate::jitcode_dispatch::DispatchOutcome::SwitchToBlackhole { .. }, _)) => {
                "SwitchToBlackhole"
            }
            Ok((crate::jitcode_dispatch::DispatchOutcome::CloseLoop { .. }, _)) => "CloseLoop",
            Ok((crate::jitcode_dispatch::DispatchOutcome::CompileTracePending { .. }, _)) => {
                "CompileTracePending"
            }
            Ok((_, _)) => "OtherOk",
            Err(_) => "Err",
        };
        eprintln!(
            "[fbw-bridge-epilogue] committed={} store_journal_len={} unjournaled={} outcome={}",
            flush_committed.get(),
            crate::jitcode_dispatch::fbw_store_journal_len(),
            crate::jitcode_dispatch::fbw_has_unjournaled_effect(),
            outcome_kind,
        );
    }
    // `dispatch_via_miframe` does not publish `aborted_framestack`.
    // Relatch on decline keeps the image; publish it here, before the
    // journal rewind, so convert-before-rewind copies the walk's current
    // pc against the heap the walk already mutated.
    //
    // Publish only a complete convert image.  `leaves_complete_image` is
    // the walk that stopped with every live register bound;
    // `can_convert_seeded_inline` is the seeded-inline modeling-gap family
    // the WalkAbort adopt gate already accepts; a multi-frame latch is the
    // whole handoff.  A single-frame latch after a heap-writing residual
    // is the same handoff: `_compile_and_run_once` except `SwitchToBlackhole`
    // always `run_blackhole_interp_to_cancel_tracing`, and entry replay
    // would re-apply that residual.  Only an image whose banks were written
    // for the Python frame is converted (`convert_and_run_from_pyjitpl`
    // copies live `MIFrame` boxes).  A latch that crossed a failed helper
    // sub-walk is not such an image: `try_adopt_single_frame_blackhole`
    // already declines it (callee pc vs caller banks), and this
    // predicate must not republish it when heap-writing is zero.  An
    // incomplete image is discarded (`discard_staged_abort`). Convert
    // (`run_python_portal_abort_blackhole` → `convert_and_run_from_pyjitpl`)
    // needs a published latch; without one the caller takes the
    // deadframe `resume_in_blackhole` (`resume.py` `blackhole_from_resumedata`).
    let aborting_walk = !matches!(
        &walk_result,
        Ok((
            crate::jitcode_dispatch::DispatchOutcome::CloseLoop { .. }
                | crate::jitcode_dispatch::DispatchOutcome::Terminate { .. }
                | crate::jitcode_dispatch::DispatchOutcome::CompileTracePending { .. }
                | crate::jitcode_dispatch::DispatchOutcome::SegmentTrace { .. },
            _
        ))
    );
    let convert_image_complete = match &walk_result {
        Err(error) => {
            error.leaves_complete_image()
                || error.can_convert_seeded_inline()
                || crate::jitcode_dispatch::multi_frame_blackhole_is_latched()
                || (crate::jitcode_dispatch::abort_blackhole_latched()
                    && crate::jitcode_dispatch::fbw_heap_writing_effect_count() > 0)
        }
        _ => crate::jitcode_dispatch::abort_blackhole_latched(),
    };
    let mut published_abort_continuation = false;
    if !flush_committed.get() && aborting_walk {
        if convert_image_complete {
            if let Some(ctx) = meta.trace_ctx() {
                published_abort_continuation =
                    crate::jitcode_dispatch::publish_latched_abort_framestack(ctx);
            }
        } else {
            crate::jitcode_dispatch::discard_staged_abort(&session);
        }
    }
    let committed = flush_committed.get() || terminate_no_replay || published_abort_continuation;
    let (jstore, jappend, jcell) = crate::jitcode_dispatch::fbw_journaled_effect_lens();
    let journaled = jstore + jappend + jcell;
    if committed {
        crate::jitcode_dispatch::fbw_store_journal_commit();
        crate::jitcode_dispatch::fbw_exit_last_instr_commit();
        // The mirrored locals stand with the rest of the walk's end state: a
        // resumed interpreter reads its fastlocals straight out of that array.
        crate::jitcode_dispatch::fbw_locals_mirror_commit();
        // …and the operand-stack depth those locals are indexed against.
        crate::jitcode_dispatch::fbw_frame_vsd_commit();
        // A committed bridge recording keeps its advanced iterator cursor (the
        // compiled bridge / adopted end state owns the iteration count).
        crate::jitcode_dispatch::fbw_bridge_iter_journal_clear();
    } else {
        crate::jitcode_dispatch::fbw_store_journal_rollback();
        // The exit coordinate the walk published goes back too: this replay
        // resumes the frame from its pre-walk state and derives the next
        // instruction from that field, so a kept exit coordinate would restart
        // it past its own return or raise.
        crate::jitcode_dispatch::fbw_exit_last_instr_rollback();
        // …and so do the locals a walk-time `f_locals` fold mirrored into the
        // live array.  After `restore_escape_flush_undo` above, so that where a
        // force flushed the same frame the older pre-fold image is the one that
        // stands.
        crate::jitcode_dispatch::fbw_locals_mirror_rollback();
        // …and the operand-stack depth, which a resumed generator's frame
        // carries as durably as its locals: the walk syncs it at every block
        // head, and a frame the walk did not create keeps whatever it is left
        // at.  Armed only for such a frame (`fbw_arm_durable_frame_undo`), so
        // this is a no-op for every walk that creates the frames it writes.
        crate::jitcode_dispatch::fbw_frame_vsd_rollback();
        // A bridge/retrace recording that does not commit restores the
        // iterator cursor it eagerly advanced, so the interpreter resume
        // re-consumes the in-flight item exactly once (no drop).  A root walk
        // keeps its entries instead: its abort still has the in-flight
        // delivery ahead of it, and restoring here would put the cursor back
        // for an item the delivery then also pushes.
        if is_bridge_trace {
            crate::jitcode_dispatch::fbw_bridge_iter_journal_rollback();
        }
    }
    if authoritative {
        let end = if fbw_census_enabled() || fbw_diag::ring_still_open() {
            match &walk_result {
                Ok((outcome, _)) => debug_variant_name(outcome),
                Err(error) => debug_variant_name(error),
            }
        } else {
            String::new()
        };
        let (unj_val, unj_sym) = crate::jitcode_dispatch::fbw_unjournaled_kinds();
        let (exec_v, exec_mf, exec_pl) = crate::jitcode_dispatch::fbw_executed_residual_counts();
        // `effects` is the gh#467 executed-effect odometer, and it counts two
        // unlike things: residual calls that were not provably side-effect free
        // AND either wrote the live heap or entered a Python frame, plus every
        // push onto the three journals.  The journal pushes are undone by the
        // `fbw_store_journal_rollback` above without the odometer moving, so
        // only the remainder is what a `committed=false` walk leaves behind for
        // its caller's replay to apply a second time.
        //
        // The subtraction cannot under-report: the odometer is zeroed only by
        // `fbw_store_journal_reset`, which clears all three journals in the
        // same breath, so `journaled <= effects` holds for every walk.
        let effects = crate::jitcode_dispatch::fbw_executed_effect_count();
        debug_assert!(journaled <= effects);
        let unrecoverable = effects.saturating_sub(journaled);
        // The same record, into a static the wasm host reads back through the
        // `pyre_fbw_diag` export.  The guest cannot see `PYRE_FBW_CENSUS`, so
        // without this the wasm target has no walk-level observability at all.
        let leg = WALK_END_COMMIT_LEG.with(|c| c.get());
        fbw_diag::record(
            &end,
            committed,
            is_bridge_trace,
            effects,
            journaled,
            unrecoverable,
            exec_mf,
            leg,
        );
        if fbw_census_enabled() {
            // Every compilation cliff ends the walk under one error name, so
            // `end` alone cannot say which bytecode the location was lost to.
            // Name the opcode for the permanent decline, the one outcome that
            // takes the location out of tracing for good
            // (`TraceAction::AbortPermanent` -> DONT_TRACE_HERE).
            let cliff = match &walk_result {
                Err(crate::jitcode_dispatch::DispatchError::AbortPermanentMarkerReached { pc }) => {
                    let code = (!pjc.code_ptr.is_null()).then(|| unsafe { &*pjc.code_ptr });
                    let (py_pc, name) =
                        crate::py_coord::py_op_name_for_jitcode_pc(&pjc.metadata, code, *pc);
                    // Cut the operand rendering off the variant the same way
                    // `end` is cut above, so a corpus run tallies the line with
                    // `sort | uniq -c` instead of splitting one opcode across
                    // every distinct argument shape.
                    let mut name = name.unwrap_or_else(|| "?".to_string());
                    if let Some(at) = name.find(|c: char| matches!(c, '(' | '{' | ' ')) {
                        name.truncate(at);
                    }
                    Some(format!(" py_pc={py_pc} py_op={name}"))
                }
                _ => None,
            };
            eprintln!(
                "[fbw-census] end={end} committed={committed} leg={leg} bridge={} \
                 unj_val={unj_val} unj_sym={unj_sym} exec_v={exec_v} exec_mf={exec_mf} \
                 exec_pl={exec_pl} effects={effects} jstore={jstore} jappend={jappend} \
                 jcell={jcell} unrecoverable={unrecoverable}{}",
                is_bridge_trace,
                cliff.as_deref().unwrap_or(""),
            );
        }
    }

    // The epilogue above can allocate.  `walk_session_roots` forwards a
    // `ConstPtr` finish operand on the session; copy that address onto the
    // outcome the caller records as the FINISH arg. `portal_finish_too_long`
    // is `WalkSession::trace_too_long` after
    // `blackhole_if_trace_too_long_before_portal_finish`; the session drops
    // when this function returns, so the Terminate arm in
    // `full_body_walk_trace` reads the bit off the outcome.
    if let Ok((
        crate::jitcode_dispatch::DispatchOutcome::Terminate {
            finish_arg,
            finish_arg_type,
            portal_finish_too_long,
        },
        _,
    )) = &mut walk_result
    {
        let (payload, too_long) = {
            let mut session = session.borrow_mut();
            (session.finish_payload.take(), session.trace_too_long)
        };
        if let Some((arg, ty)) = payload {
            *finish_arg = arg;
            *finish_arg_type = ty;
        }
        *portal_finish_too_long = too_long;
    }

    Some((entry, code_len, walk_result))
}

/// Read-only walker-as-tracer diagnostic probe, non-authoritative.
///
/// Runs the per-CodeObject full-body walk via [`run_perfn_walk`] in
/// non-authoritative mode, logs how far the symbolic walk got (terminator
/// outcome vs first `DispatchError` stop), then rolls the recorder back so
/// the diagnostic leaves no partial trace.
fn probe_walk_perfn_jitcode<Sym: WalkSym>(
    meta: &mut MetaInterp<PyreMeta>,
    sym: &mut Sym,
    w_code: *const (),
    start_pc: usize,
    cf_addr: usize,
) {
    // Capture the trace position BEFORE the walk so `cut_trace` rolls back
    // every op the diagnostic recorded (the walk discards its trace).
    let pre_pos = live_trace_ctx(meta).get_trace_position();
    let is_being_profiled = crate::driver::frame_is_being_profiled(cf_addr);
    let flush_committed = std::cell::Cell::new(false);
    let Some((entry, code_len, walk_result)) = run_perfn_walk(
        meta,
        &flush_committed,
        sym,
        w_code,
        start_pc,
        cf_addr,
        is_being_profiled,
        false,
        None,
        usize::MAX,
    ) else {
        return;
    };
    match &walk_result {
        Ok((outcome, end_pc)) => eprintln!(
            "[walk-perfn] entry={entry} code_len={code_len} OK end_pc={end_pc} outcome={outcome:?}"
        ),
        Err(e) => {
            eprintln!("[walk-perfn] entry={entry} code_len={code_len} STOP err={e:?}");
        }
    }

    // Roll the recorder back so the aborted trace leaves no partial ops.
    if let Some(ctx) = meta.trace_ctx() {
        ctx.cut_trace(pre_pos);
        // The cut dropped ops the heap cache may name; `HeapCache.reset`.
        ctx.heap_cache_mut().reset();
    }
    // The probe discards its trace; clear the walk-local bool-box-truth map and
    // stashed Finish payload so they cannot leak into the next walk (the
    // production tracer clears these at entry, but the probe never runs through
    // that path).
    crate::jitcode_dispatch::fbw_finish_payload_reset();
    crate::jitcode_dispatch::fbw_store_journal_reset();
}

/// Process-startup debug state, read once.
fn fbw_loopbody_scan_loop_only_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PYRE_FBW_LOOPBODY_SCAN_LOOP_ONLY").is_some())
}

fn fbw_loopbody_scan_full_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PYRE_FBW_LOOPBODY_SCAN_FULL").is_some())
}

/// True when a loop body in `w_code` contains an `abort_permanent` marker.
///
/// An `abort_permanent` inside a loop body (e.g. the `SWAP` an `a < b < c`
/// chained comparison lowers to, or any other unported in-loop opcode)
/// corrupts the authoritative full-body walk: the unsupported op breaks the
/// loop-input register seeding, so the walk mis-evaluates the loop guard,
/// exits the loop on the first pass, and concretely executes the post-loop
/// tail — double-running its side effects and leaving the frame positioned
/// past the loop.  The walk's reactive `abort_permanent` decline
/// never fires because the corrupted guard exits before reaching the
/// marker.  The scan is anchored at the merge point governing the loop being
/// traced, so a marker in a preceding sibling loop cannot decline a clean
/// following loop.  When the loop is not inside a `try`, the scan is scoped to
/// ops after that merge point and before the loop's final back-edge, so neither
/// a prologue-only marker (e.g. `COPY_FREE_VARS` ahead of a clean hot loop) nor
/// a post-loop marker over-declines the loop.  A loop covered by an exception
/// handler additionally keeps every marker from that handler's entry onward,
/// because compiled-loop delivery of an uncaught raise to the handler is not
/// yet supported.
///
/// That bound has no upper limit, and the missing limit is deliberate rather
/// than an oversight.  Narrowing it to the PCs reachable from the loop's own
/// handler is unsound: a walk that leaves the loop concretely executes the
/// post-loop tail, and a raise there is delivered by
/// the TAIL's handler, which the loop's
/// own reachability set does not contain.  The walk then records that handler
/// inline and keeps going, so a marker in it is reached after non-journaled
/// effects have already run — the case the paragraph above describes.  A sound
/// narrowing would have to seed every handler the walk can reach, which for
/// these shapes is the whole tail again.
///
/// The owning opcode comes from `abort_permanent_py_pc_by_jit_pc`, the exact
/// marker inverse, NOT from `py_floor_by_jit_pc`: a marker can sit in a block
/// the codewriter appends after the whole body, and the floor table keys each
/// Python PC to its FIRST jitcode offset, so it attributes that late block to
/// whichever opcode last opened a segment.
///
/// The answer is memoized per `start_pc` on the payload because it depends
/// only on the body.
fn loop_body_abort_permanent_pc(w_code: *const (), start_pc: usize) -> Option<usize> {
    let Some(pjc) = crate::state::pyjitcode_for_code(w_code) else {
        return None;
    };
    let n = {
        let raw_code = unsafe {
            pyre_interpreter::w_code_get_ptr(w_code as pyre_object::PyObjectRef)
                as *const CodeObject
        };
        if raw_code.is_null() {
            0
        } else {
            unsafe { &*raw_code }.instructions.len()
        }
    };
    let memo = pjc
        .loop_body_abort_permanent
        .get_or_init(|| (0..n).map(|_| std::cell::OnceCell::new()).collect());
    match memo.get(start_pc) {
        Some(slot) => {
            *slot.get_or_init(|| scan_loop_body_abort_permanent_pc(w_code, &pjc, start_pc))
        }
        None => scan_loop_body_abort_permanent_pc(w_code, &pjc, start_pc),
    }
}

fn scan_loop_body_abort_permanent_pc(
    w_code: *const (),
    pjc: &crate::pyjitcode::PyJitCodePayload,
    start_pc: usize,
) -> Option<usize> {
    let code = pjc.jitcode.code.as_slice();
    let scan = pjc.loop_scan();
    // Instruction-start merges are not necessarily loop headers.
    let start_pc_is_header = start_pc == 0
        || pjc
            .metadata
            .loop_header_by_green
            .binary_search_by_key(&(start_pc as u32), |&(py_pc, _)| py_pc)
            .is_ok();
    let Some(merge_point) = (if start_pc_is_header {
        pjc.merge_entry_for(start_pc)
            .and_then(|entry| scan.merge_point_at_or_after(entry))
            .or_else(|| pjc.first_loop_header_merge_point())
    } else {
        pjc.first_loop_header_merge_point()
    }) else {
        return None;
    };
    // A back edge jumps to the loop's header block, which opens at the
    // trace-entry marker. The header itself branches before the merge point
    // (`PyFrame.get_is_being_profiled`'s debugdata null test), and the arm
    // flattened after the whole body jumps back to the join between that
    // marker and the merge point; that goto closes no loop. The function
    // entry's marker can precede the same merge point, so the header is the
    // latest marker owning it. True-portal `merge_entry_by_green` is dense
    // (`PyFrame.dispatch`); only `find_loop_header_pcs` greens
    // (`PyFrame.jump_absolute`) plus this `start_pc` entry may compete.
    let start_entry = pjc.merge_entry_for(start_pc);
    let header = pjc
        .metadata
        .loop_header_by_green
        .iter()
        .map(|&(_, entry)| entry as usize)
        .chain(start_entry)
        .filter(|&entry| scan.merge_point_at_or_after(entry) == Some(merge_point))
        .max()
        .unwrap_or(merge_point);

    // `loop_headers` / `label_gotos` are code-order from `LoopScanIndex::build`.
    // A qualifying `loop_header` in `(merge_point, pc]` with no goto in
    // `(lh, pc)` is equivalent to the *last* such header having no goto
    // between it and `pc`: a later goto that blocks that last header also
    // sits after every earlier one. `partition_point` answers both probes
    // instead of the O(|gotos| × |headers|) rescan.
    let header_after_merge = scan.loop_headers.partition_point(|&lh| lh <= merge_point);
    let back_edges: Vec<(usize, usize)> = scan
        .label_gotos
        .iter()
        .filter(|&&(pc, target)| {
            if pc <= merge_point || target > header {
                return false;
            }
            // `jump_absolute` emits `loop_header` then the
            // dispatch-continue `goto`. A later opcode's continue
            // also targets the shared head (`interp_jit.py
            // PyFrame.dispatch`) but is not a back-edge: the
            // JUMP_BACKWARD goto sits between that `loop_header`
            // and the later goto.
            let hi = scan.loop_headers.partition_point(|&lh| lh <= pc);
            if header_after_merge >= hi {
                return false;
            }
            let lh = scan.loop_headers[hi - 1];
            let g_hi = scan.label_gotos.partition_point(|&(g, _)| g < pc);
            g_hi == 0 || scan.label_gotos[g_hi - 1].0 <= lh
        })
        .map(|&(pc, target)| (target, pc))
        .collect();
    let abort_permanent_pcs = scan
        .abort_permanents
        .iter()
        .copied()
        .filter(|&pc| pc > merge_point);

    // A backward goto closes the loop headed at `merge_point` only when it
    // jumps to that header.  One that jumps further back closes an ENCLOSING
    // loop, and letting it set the end here stretches this loop's body across
    // the enclosing one: a nested loop would then pick up abort_permanent
    // markers that belong to the enclosing body and decline a walk that never
    // goes near them.  Take the nearest
    // header first, then its last back edge, so a `continue` earlier in the
    // body cannot truncate the region either.  With no candidate at all the
    // region stays open to the end of the code, the conservative direction.

    let back_edge_end = back_edges
        .iter()
        .map(|&(target, _)| target)
        .max()
        .and_then(|nearest| {
            back_edges
                .iter()
                .filter(|&&(target, _)| target == nearest)
                .map(|&(_, pc)| pc)
                .max()
        });

    // `start_pc` is a code-unit index; the exception table lookup takes byte offsets (×2).
    let loop_handler = pyre_interpreter::pycode::unpack_exceptiontable_lookup(unsafe {
        pyre_interpreter::pycode::w_code_lookup_exceptiontable(
            w_code as pyre_object::PyObjectRef,
            (start_pc as u32) * 2,
        )
    });

    // The loop body always scans.  What a covering exception-table entry adds
    // is its HANDLER, not the whole tail: an uncaught raise inside a compiled
    // loop has to be delivered into that handler and the backend cannot do it,
    // so a marker there still declines the loop — but straight-line code after
    // the loop is not reachable from the loop at all, and scanning it declines
    // loops over markers they can never run.
    //
    // A generator is where the difference shows.  Its body is a single entry
    // whose target is the PEP 479 epilogue, so a whole-tail scan sweeps up
    // markers sitting between the back edge and that target and declines a
    // loop over ops it never runs.
    //
    // `PYRE_FBW_LOOPBODY_SCAN_LOOP_ONLY` drops the handler region too and
    // `PYRE_FBW_LOOPBODY_SCAN_FULL` restores the whole-tail scan, so both ends
    // of the carve-out stay measurable without a rebuild.
    let loop_end = back_edge_end.unwrap_or(code.len());
    let handler_py_pc = if fbw_loopbody_scan_loop_only_enabled() {
        None
    } else if fbw_loopbody_scan_full_enabled() {
        Some(0)
    } else {
        // `lookup_exceptiontable` reports byte offsets; a marker's owner is
        // reported as an instruction index.
        loop_handler.map(|(target, _, _)| target as usize / 2)
    };
    abort_permanent_pcs
        .filter(|pc| {
            let owner = abort_permanent_owner(w_code, &pjc, *pc);
            if *pc < loop_end {
                return true;
            }
            let Some(handler_py_pc) = handler_py_pc else {
                return false;
            };
            // A marker whose owner cannot be named keeps declining, the
            // conservative direction `abort_permanent_owner` documents.
            owner.is_none_or(|(py_pc, _)| py_pc >= handler_py_pc)
        })
        .next()
}

/// The Python PC and decoded opcode that emitted the `abort_permanent` at
/// `marker_jit_pc`, via the exact `abort_permanent_py_pc_by_jit_pc` inverse.
///
/// `None` whenever the owning opcode cannot be named — a jitcode whose metadata
/// carries no marker inverse (skeleton / fixture), or a `marker_jit_pc` that is
/// not a marker at all.  Every caller treats that as "keep declining", the
/// conservative direction.
fn abort_permanent_owner(
    w_code: *const (),
    pjc: &crate::pyjitcode::PyJitCodePayload,
    marker_jit_pc: usize,
) -> Option<(usize, pyre_interpreter::Instruction)> {
    let table = &pjc.metadata.abort_permanent_py_pc_by_jit_pc;
    let idx = table
        .binary_search_by_key(&(marker_jit_pc as u32), |&(off, _)| off)
        .ok()?;
    let py_pc = table[idx].1 as usize;
    let raw_code = unsafe { pyre_interpreter::w_code_get_ptr(w_code as pyre_object::PyObjectRef) };
    if raw_code.is_null() {
        return None;
    }
    let (instr, _) = pyre_interpreter::decode_instruction_at(unsafe { &*raw_code }, py_pc)?;
    Some((py_pc, instr))
}

/// `"py_pc=47 YieldValue"` for the `PYRE_FBW_DEBUG_ABORT` line, or
/// `"owner=?"` when the inverse cannot name it.
///
/// A bare jitcode offset does not say which opcode declined the frame, and the
/// floor/block-head tables answer a different question (they key a *resume*
/// coordinate, and a marker in a block emitted after the body floors to
/// whichever PC last opened a segment).  Naming it here is what turns a
/// `loops_aborted` row into an opcode to port.
fn describe_abort_permanent_owner(w_code: *const (), marker_jit_pc: usize) -> String {
    let Some(pjc) = crate::state::pyjitcode_for_code(w_code) else {
        return "owner=?".to_string();
    };
    match abort_permanent_owner(w_code, &pjc, marker_jit_pc) {
        Some((py_pc, instr)) => format!("py_pc={py_pc} {instr:?}"),
        None => "owner=?".to_string(),
    }
}

struct CalleeAbortPermanentHit {
    callee_name: String,
    marker_jit_pc: usize,
}

/// The answer is memoized per `start_pc` on the payload because it depends
/// only on the code object.
fn collect_loop_body_referenced_roots(
    code: &CodeObject,
    start_pc: usize,
) -> Option<(Vec<usize>, std::collections::HashSet<usize>)> {
    use pyre_interpreter::Instruction as I;

    let mut back_edge_pc: Option<usize> = None;
    let mut arg_state = pyre_interpreter::OpArgState::default();
    for (pc, unit) in code.instructions.iter().copied().enumerate() {
        let (instr, op_arg) = arg_state.get(unit);
        let delta = match instr {
            I::JumpBackward { delta } | I::JumpBackwardNoInterrupt { delta } => delta,
            _ => continue,
        };
        if pyre_interpreter::jump_target_backward_decoded(code, pc + 1, delta, op_arg) == start_pc {
            back_edge_pc = Some(back_edge_pc.map_or(pc, |old| old.max(pc)));
        }
    }
    let back_edge_pc = back_edge_pc?;

    let mut global_names = Vec::new();
    let mut local_slots = std::collections::HashSet::new();
    let mut has_call = false;
    let mut scan_pc = |pc: usize| {
        let Some((instr, op_arg)) = pyre_interpreter::decode_instruction_at(code, pc) else {
            return;
        };
        match instr {
            I::Call { .. } | I::CallKw { .. } | I::CallFunctionEx { .. } => {
                has_call = true;
            }
            I::LoadName { namei } => {
                let name_idx = namei.get(op_arg).as_u32() as usize;
                if code.names.as_slice().get(name_idx).is_some()
                    && !global_names.contains(&name_idx)
                {
                    global_names.push(name_idx);
                }
            }
            I::LoadGlobal { namei } => {
                let name_idx = (namei.get(op_arg).as_u32() as usize) >> 1;
                if code.names.as_slice().get(name_idx).is_some()
                    && !global_names.contains(&name_idx)
                {
                    global_names.push(name_idx);
                }
            }
            I::LoadFast { var_num }
            | I::LoadFastBorrow { var_num }
            | I::LoadFastCheck { var_num }
            | I::LoadFastAndClear { var_num } => {
                local_slots.insert(var_num.get(op_arg).as_usize());
            }
            I::LoadDeref { i } => {
                local_slots.insert(i.get(op_arg).as_usize());
            }
            I::LoadFastBorrowLoadFastBorrow { var_nums } | I::LoadFastLoadFast { var_nums } => {
                let pair = var_nums.get(op_arg);
                local_slots.insert(u32::from(pair.idx_1()) as usize);
                local_slots.insert(u32::from(pair.idx_2()) as usize);
            }
            I::StoreFastLoadFast { var_nums } => {
                let pair = var_nums.get(op_arg);
                local_slots.insert(u32::from(pair.idx_2()) as usize);
            }
            _ => {}
        }
    };

    for pc in start_pc..=back_edge_pc {
        scan_pc(pc);
    }

    let loop_start_byte = (start_pc as u32) * 2;
    let loop_end_byte = ((back_edge_pc + 1) as u32) * 2;
    for entry in pyre_interpreter::pycode::decode_exceptiontable(&code.exceptiontable) {
        if entry.start < loop_start_byte || entry.end > loop_end_byte {
            continue;
        }
        let handler_start = (entry.target / 2) as usize;
        for pc in handler_start..code.instructions.len() {
            scan_pc(pc);
            let Some((instr, _)) = pyre_interpreter::decode_instruction_at(code, pc) else {
                continue;
            };
            if matches!(
                instr,
                I::Reraise { .. }
                    | I::JumpForward { .. }
                    | I::JumpBackward { .. }
                    | I::JumpBackwardNoInterrupt { .. }
                    | I::ReturnValue
            ) {
                break;
            }
        }
    }

    if !has_call {
        return None;
    }
    Some((global_names, local_slots))
}

/// True when the hot loop body in `w_code` inline-calls — transitively — a
/// user function whose per-fn jitcode body carries an `abort_permanent`
/// marker.
///
/// [`loop_body_abort_permanent_pc`] only scans the top-level per-CodeObject
/// jitcode, so an `abort_permanent` reached through an inlined callee slips
/// past it.  That gap causes a walk-time double-apply: a non-journaled
/// concrete heap store (dict/attr/set item, list `extend`, …) in the loop
/// body executes concretely, then an inline-eligible user CALL later in the
/// same body is inline-attempted; the callee sub-walk hits `abort_permanent`
/// and routes the whole walk to abort; the epilogue rolls back the store
/// journal and REPLAYS FROM LOOP ENTRY, so the non-journaled store — which
/// the journal never captured — re-executes and the loop over-counts (e.g.
/// `300001` instead of `300000`).  Declining the walk up front, before it
/// executes anything, avoids the double-apply: the location re-interprets
/// without JIT (correct, at interpreter speed).
///
/// This is an OVER-DECLINING stopgap, and static: it mirrors the inline path's
/// static eligibility gates, but can still decline on a function referenced by
/// a loop-body `LOAD_GLOBAL`/local-slot load even when the executed path does
/// not actually call it.  Call-site-dependent gates such as the passed-argument
/// count and recursion depth cannot be resolved by this scan, so a callee that
/// would fail one of those gates can also over-decline.  A hot loop that calls
/// an otherwise inline-eligible helper whose body contains an unported op
/// (`match`, `async`, chained-compare `SWAP`, …) — even on a rarely taken path
/// — now runs interpreted in full, not just the aborting call.  The orthodox
/// mechanism has no up-front scan at all: an unsupported op raises
/// `SwitchToBlackhole` mid-trace and
/// `run_blackhole_interp_to_cancel_tracing` (pyjitpl.py) converts the live
/// framestack and continues FORWARD in the blackhole interpreter, so nothing
/// replays and nothing double-applies.  This decline holds until that
/// forward-resume convergence (#126/#215) lets an inlined-callee abort resume
/// the outer walk in place instead of rolling back to loop entry.
///
/// The scan resolves candidate callees CONCRETELY from the live frame (the
/// walk has not run yet, so no store has executed).  Two root seed sources,
/// both scoped to identifiers the loop body or its in-loop handlers read:
/// - module globals named by loop-body `LOAD_GLOBAL` or `LOAD_NAME`;
/// - ROOT-frame fastlocals + closure cells whose slots are read by loop-body
///   local-load opcodes.
///
/// Each plain-function value first passes the inline path's static closure,
/// positional-parameter, jitcode-body, and Ref-register-capacity gates.  Its
/// per-fn jitcode body is then scanned end-to-end for `abort_permanent` (the
/// marker can sit at any pc, ahead of the callee's own merge point).
/// Non-aborting eligible callees are enqueued and their own referenced
/// functions scanned transitively through THEIR globals, guarded by a
/// scan-local visited set.  The root `w_code` is pre-marked visited — its own
/// loop-body marker is already handled by [`loop_body_abort_permanent_pc`].
///
/// Frame-local seeding is ROOT-frame only; a deeper (not-yet-pushed) callee's
/// locals are not available up front.  Callees reached via attribute access,
/// container elements, or another call's return value, and callees local to a
/// deeper frame, stay unresolvable before the walk — those rely on the
/// deferred #126/#215 forward-resume convergence rather than this stopgap.
fn loop_inlines_abort_permanent_callee(
    w_code: *const (),
    start_pc: usize,
    cf_addr: usize,
) -> Option<CalleeAbortPermanentHit> {
    // Gate: only scan when the top-level loop body (ops after the first loop
    // header's `jit_merge_point`) contains a `residual_call*` op.  Every inline-eligible
    // user call lowers to a residual_call, so a call-free loop cannot
    // inline-abort — skipping it avoids resolving globals for the common case.
    // The answer is cached on the body's `LoopScanIndex`.
    let Some(pjc) = crate::state::pyjitcode_for_code(w_code) else {
        return None;
    };
    let has_residual_call = pjc
        .first_loop_header_merge_point()
        .zip(pjc.loop_scan().last_residual_call)
        .is_some_and(|(merge_point, call)| call > merge_point);
    if !has_residual_call || cf_addr == 0 {
        return None;
    }

    // Process one concrete candidate value shared by both seed paths (globals
    // and frame slots): gate it to a plain user function, scan its whole
    // jitcode body for `abort_permanent`, and otherwise enqueue it for
    // transitive resolution through its own globals.  Returns `true` iff the
    // candidate's body carries the marker.
    //
    // SAFETY: `cand` is a live concrete `PyObjectRef` read from the frame or a
    // module dict before the walk mutates anything.
    unsafe fn consider_candidate(
        cand: pyre_object::PyObjectRef,
        function_type_addr: usize,
        visited: &mut std::collections::HashSet<*const ()>,
        queue: &mut std::collections::VecDeque<(*const (), pyre_object::PyObjectRef)>,
    ) -> Option<CalleeAbortPermanentHit> {
        // A tagged immediate int is never a FUNCTION_TYPE callee; skip it
        // before the `ob_type` deref below (which reads an even-aligned heap
        // pointer). Reaches here via the globals-dict scan and via a cell
        // whose contents are a tagged int.
        if pyre_object::tagged_int::CAN_BE_TAGGED && pyre_object::tagged_int::is_tagged_int(cand) {
            return None;
        }
        // Only plain user functions inline (mirrors the inline path's exact
        // FUNCTION_TYPE gate); builtins carry no CodeObject.
        if cand.is_null() || (*cand).ob_type as *const () as usize != function_type_addr {
            return None;
        }
        let callee_w_code = pyre_interpreter::function_get_code(cand);
        if callee_w_code.is_null() {
            return None;
        }
        // A FUNCTION_TYPE object can wrap a BuiltinCode, not a CodeObject:
        // `make_builtin_function*` (gateway.rs) puts such a function into
        // module globals (e.g. `from sys import getsizeof`).  Feeding its
        // BuiltinCode to `sub_jitcode_body_for_code` / `w_code_get_ptr` casts it
        // as a PyCode and derefs garbage, so reject it before the scan — a
        // builtin carries no traceable body and never inlines.
        if pyre_interpreter::is_builtin_code(callee_w_code as pyre_object::PyObjectRef) {
            return None;
        }
        let Some((callee_w_code, nparams, has_closure)) =
            crate::jitcode_dispatch::resolve_inlinable_callee(cand)
        else {
            return None;
        };
        if has_closure || nparams == 0 {
            return None;
        }
        let Some(body) = crate::state::sub_jitcode_body_for_code(callee_w_code) else {
            return None;
        };
        if nparams > body.num_regs_r || !visited.insert(callee_w_code) {
            return None;
        }
        for op in crate::jitcode_runtime::decoded_ops(body.code) {
            if op.opname == "abort_permanent" {
                let raw_code =
                    pyre_interpreter::w_code_get_ptr(callee_w_code as pyre_object::PyObjectRef);
                let callee_name = if raw_code.is_null() {
                    "<unknown>".to_string()
                } else {
                    (*raw_code).obj_name.as_str().to_owned()
                };
                return Some(CalleeAbortPermanentHit {
                    callee_name,
                    marker_jit_pc: op.pc,
                });
            }
        }
        // Transitive: resolve this callee's own referenced functions in its own
        // globals.
        let callee_globals = pyre_interpreter::function_get_globals_obj(cand);
        if !callee_globals.is_null() {
            queue.push_back((callee_w_code, callee_globals));
        }
        None
    }

    // SAFETY: `cf_addr` is the live `PyFrame` pointer the portal passed to the
    // walk; its `w_globals` is the module dict and its locals/cells region is
    // initialised.  All callee resolution reads live concrete objects before
    // the walk mutates anything.
    unsafe {
        let cf = &*(cf_addr as *const pyre_interpreter::pyframe::PyFrame);
        let root_globals = cf.get_w_globals();
        if root_globals.is_null() {
            return None;
        }
        if !pyre_object::is_dict(root_globals) {
            // A dict subclass is a legal exec namespace but does not carry the
            // raw W_DictObject layout.  Stop the pre-emptive scan: `None` here
            // means "could not enumerate", not "proved there is no aborting
            // callee".  The ordinary walk remains responsible for meeting an
            // `abort_permanent` marker.
            return None;
        }
        let raw_code = pyre_interpreter::w_code_get_ptr(w_code as pyre_object::PyObjectRef);
        if raw_code.is_null() {
            return None;
        }
        let n = (&*raw_code).instructions.len();
        let memo = pjc
            .loop_body_referenced_roots
            .get_or_init(|| (0..n).map(|_| std::cell::OnceCell::new()).collect());
        let computed;
        let roots = match memo.get(start_pc) {
            Some(slot) => {
                slot.get_or_init(|| collect_loop_body_referenced_roots(&*raw_code, start_pc))
            }
            None => {
                computed = collect_loop_body_referenced_roots(&*raw_code, start_pc);
                &computed
            }
        };
        let Some((loop_body_global_names, loop_body_local_slots)) = roots.as_ref() else {
            return None;
        };
        let function_type_addr = &pyre_interpreter::FUNCTION_TYPE as *const _ as usize;
        let mut visited: std::collections::HashSet<*const ()> = std::collections::HashSet::new();
        // The root's own loop-body `abort_permanent` is handled upstream.
        visited.insert(w_code);
        // BFS over (code wrapper ptr, globals in which its `co_names` resolve).
        let mut queue: std::collections::VecDeque<(*const (), pyre_object::PyObjectRef)> =
            std::collections::VecDeque::new();

        for &name_idx in loop_body_global_names {
            let name = &(&*raw_code).names.as_slice()[name_idx];
            let Some(cand) =
                pyre_object::dictmultiobject::w_dict_getitem_str(root_globals, name.as_str())
            else {
                continue;
            };
            if let Some(hit) =
                consider_candidate(cand, function_type_addr, &mut visited, &mut queue)
            {
                return Some(hit);
            }
        }

        // Seed from the root frame's fastlocals + closure cells: a helper
        // passed as an argument/local or held in a cell is not in `co_names`, so
        // resolve it directly from the loop-body-referenced slots in the
        // frame's initialised locals/cells region.  Stop at `stack_base()` —
        // operand-stack slots beyond it are uninitialised.
        let slots = locals_w!(cf).as_slice();
        let bound = cf.stack_base().min(slots.len());
        for (slot_idx, &slot) in slots[..bound].iter().enumerate() {
            if !loop_body_local_slots.contains(&slot_idx) {
                continue;
            }
            if slot.is_null() {
                continue;
            }
            // A tagged immediate int is neither a cell nor a FUNCTION_TYPE
            // callee; skip it before `is_cell(slot)` derefs its `ob_type`.
            if pyre_object::tagged_int::CAN_BE_TAGGED
                && pyre_object::tagged_int::is_tagged_int(slot)
            {
                continue;
            }
            // A closure cell holds the function indirectly; unwrap it.
            let value = if pyre_object::is_cell(slot) {
                pyre_object::w_cell_get(slot)
            } else {
                slot
            };
            if let Some(hit) =
                consider_candidate(value, function_type_addr, &mut visited, &mut queue)
            {
                return Some(hit);
            }
        }

        while let Some((code_ptr, globals)) = queue.pop_front() {
            if !pyre_object::is_dict(globals) {
                // Callee globals can likewise be an unreadable dict subclass.
                // Abandon this conservative preflight rather than treating the
                // skipped namespace as proof that no aborting callee exists;
                // the ordinary walk will encounter any marker it reaches.
                return None;
            }
            let raw = pyre_interpreter::w_code_get_ptr(code_ptr as pyre_object::PyObjectRef);
            if raw.is_null() {
                continue;
            }
            for name in (*raw).names.iter() {
                let Some(cand) =
                    pyre_object::dictmultiobject::w_dict_getitem_str(globals, name.as_str())
                else {
                    continue;
                };
                if let Some(hit) =
                    consider_candidate(cand, function_type_addr, &mut visited, &mut queue)
                {
                    return Some(hit);
                }
            }
        }
    }
    None
}

/// True when the loop header is about to resume a generator whose body uses
/// SEND delegation.
///
/// The full-body walker executes iterator advances while recording.  A SEND
/// marker aborts that walk, but the delegated iterator is shared with the live
/// generator frame, so replaying from the loop header would observe the
/// already-advanced delegate and drop values.  The upstream blackhole path
/// continues forward from the live generator frame.  Until that forward
/// resume is available here, decline before the first shared-iterator advance.
fn loop_iterates_send_generator(cf_addr: usize, start_pc: usize) -> bool {
    if cf_addr == 0 {
        return false;
    }
    unsafe {
        let frame = &*(cf_addr as *const pyre_interpreter::pyframe::PyFrame);
        let code = frame.code();
        if !matches!(
            pyre_interpreter::decode_instruction_at(
                code,
                pyre_interpreter::instruction_opcode_pc(code, start_pc),
            ),
            Some((pyre_interpreter::Instruction::ForIter { .. }, _))
        ) || pyre_interpreter::instruction_logical_start(code, start_pc) != start_pc
            || frame.valuestackdepth <= frame.stack_base()
        {
            return false;
        }

        let iterator = frame.peek();
        if !pyre_object::generator::is_generator_or_coroutine(iterator) {
            return false;
        }
        let generator_frame = pyre_object::generator::w_generator_get_frame(iterator)
            as *const pyre_interpreter::pyframe::PyFrame;
        if generator_frame.is_null() {
            return false;
        }
        let generator_code = (*generator_frame).code();
        (0..generator_code.instructions.len()).any(|pc| {
            matches!(
                pyre_interpreter::decode_instruction_at(generator_code, pc),
                Some((pyre_interpreter::Instruction::Send { .. }, _))
            )
        })
    }
}

/// Whether [`full_body_walk_trace`] starts a fresh walk or continues one that
/// has already applied eager stores.
enum WalkJournals {
    /// Fresh walk: drop the journals + unjournaled-effect flag a prior aborted
    /// walk left behind, so this walk's commit cannot apply them.
    Reset,
    /// Continuation of a drain sub-walk that already concrete-executed a
    /// reconstructed callee.  Keep its journals so THIS walk's epilogue settles
    /// them — commit keeps the stores, non-commit rolls them back for the
    /// blackhole replay.  Dropping them would leave every eager store standing
    /// while the blackhole replays the callee from the guard, applying it a
    /// second time.  The unjournaled-effect flag carries over for the same
    /// reason: a sub-walk that only recorded a residual must still block the
    /// root's commit.
    Keep,
}

/// Production full-body tracer.
///
/// Drives the per-CodeObject JitCode body via [`run_perfn_walk`] in
/// authoritative mode AS the production trace — the walk IS the concrete
/// execution, so unlike the probe it keeps the recorded trace.  Maps the
/// walk outcome to a [`TraceAction`] for the caller to compile.
///
/// Conservative mapping: only `CloseLoop` — the validated
/// end-to-end case (the four loop benches close under authoritative) — is
/// mapped to a real `CloseLoopWithArgs`; every other outcome (`Terminate`
/// finish-arg recovery, `SubReturn`/`SubRaise`, `SwitchToBlackhole`, any
/// `DispatchError`) aborts the trace and returns to interpretation.
fn full_body_walk_trace<Sym: WalkSym>(
    meta: &mut MetaInterp<PyreMeta>,
    flush_committed: &std::cell::Cell<bool>,
    sym: &mut Sym,
    w_code: *const (),
    start_pc: usize,
    cf_addr: usize,
    journals: WalkJournals,
    carrier_raise_seed: Option<crate::jitcode_dispatch::CarrierRaiseSeed>,
    host_root_save_point: usize,
) -> TraceAction {
    let is_being_profiled = crate::driver::frame_is_being_profiled(cf_addr);
    // Nursery-born `W_Code` must sit on the extra-area shadow stack
    // before `make_green_key` / `get_uhash` (`hash_whatever(Ref)` →
    // `id_or_identityhash` / `_find_shadow`). Extra-area, not
    // `GreenRefPin`: a walk-duration `majit_gc` pin `pop_to(save)` would
    // truncate later `ExportedState` slots (`unroll.py` `root_all_gcrefs`).
    // CloseLoop takes a short `GreenRefPin` immediately before `get_uhash`.
    let _fbw_code_roots = pyre_object::gc_roots::push_roots();
    let fbw_code_slot = _fbw_code_roots.pin_roots(&[w_code as pyre_object::PyObjectRef]);
    let w_code = pyre_object::gc_roots::shadow_stack_get(fbw_code_slot) as *const ();
    // #125: decline up front when a loop body carries an `abort_permanent`
    // marker.  The authoritative walk would otherwise mis-seed the loop
    // guard, exit early, and concretely double-execute the post-loop tail;
    // declining before the walk reaches the unported op avoids frame
    // corruption and returns to interpretation.
    if let Some(abort_pc) = loop_body_abort_permanent_pc(w_code, start_pc) {
        // Tag the decline so `PYRE_FBW_DEBUG_ABORT` census attributes it to the
        // up-front `abort_permanent` scan, not the trait retry fall-through
        // (`Trait::DeclinedAbort`).  Without this the real declining class is
        // invisible to the census.
        crate::jitcode_dispatch::census_record("FullBodyWalk::LoopBodyAbortPermanent");
        if std::env::var_os("PYRE_FBW_DEBUG_ABORT").is_some() {
            let owner = describe_abort_permanent_owner(w_code, abort_pc);
            eprintln!("[fbw-abort] start_pc={start_pc} abort_permanent_pc={abort_pc} {owner}");
        }
        fbw_decline(crate::driver::make_green_key(
            pyre_object::gc_roots::shadow_stack_get(fbw_code_slot) as *const (),
            start_pc,
            is_being_profiled,
        ));
        return TraceAction::Decline;
    }
    if loop_iterates_send_generator(cf_addr, start_pc) {
        crate::jitcode_dispatch::census_record("FullBodyWalk::SendGeneratorIterator");
        if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            eprintln!(
                "[fbw-abort] start_pc={start_pc} SEND generator iterator; declining before delegation"
            );
        }
        fbw_decline(crate::driver::make_green_key(
            pyre_object::gc_roots::shadow_stack_get(fbw_code_slot) as *const (),
            start_pc,
            is_being_profiled,
        ));
        return TraceAction::Decline;
    }
    // Sibling defense to the above, transitively through inlined callees: a
    // non-journaled concrete store in the loop body followed by an
    // inline-eligible CALL whose callee body carries `abort_permanent` would
    // abort the walk, roll back the store journal, and replay from loop entry
    // — re-executing the non-journaled store.  Decline up front, before the
    // walk runs anything.  (See `loop_inlines_abort_permanent_callee`.)
    if let Some(hit) = loop_inlines_abort_permanent_callee(w_code, start_pc, cf_addr) {
        crate::jitcode_dispatch::census_record("FullBodyWalk::CalleeAbortPermanent");
        if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            eprintln!(
                "[fbw-abort] start_pc={start_pc} callee={} abort_permanent_jit_pc={}; \
                 declining callee-abort walk",
                hit.callee_name, hit.marker_jit_pc
            );
        }
        fbw_decline(crate::driver::make_green_key(
            pyre_object::gc_roots::shadow_stack_get(fbw_code_slot) as *const (),
            start_pc,
            is_being_profiled,
        ));
        return TraceAction::Decline;
    }
    // Register the initial merge point with typed input-arg boxes so the trace head
    // carries the portal's entry signature (`inputarg_types()`).  Without
    // it the compiled loop's entry args don't match what the portal
    // supplies, so the portal cannot enter the compiled loop and re-traces
    // every iteration (the observed spin).
    // Clear the walk-local bool-box-truth map left by a prior aborted walk so
    // it cannot leak into this one.
    // Slice b: clear any Finish payload a prior
    // aborted walk's top-level `*_return` arm may have stashed, so a stale
    // value cannot leak into this walk's `Terminate` handling.
    crate::jitcode_dispatch::fbw_finish_payload_reset();
    crate::jitcode_dispatch::reset_single_frame_blackhole();
    crate::jitcode_dispatch::fbw_executed_nonpure_residual_reset();
    // Clear the prior walk's store journal + unjournaled-effect flag so
    // dropped (aborted) entries cannot be applied by this walk's commit.
    // A continuation keeps them instead: see [`WalkJournals`].
    //
    // The cursor journal is settled by the same two owners as the store
    // journal -- this walk's epilogue, or the delivery site after it -- so it
    // is reset on the same condition.  A fresh walk drops what an aborted one
    // left behind, which would otherwise be restored against an iterator this
    // walk never advanced; a continuation keeps the drain sub-walks' entries
    // for its own epilogue to settle.
    if matches!(journals, WalkJournals::Reset) {
        crate::jitcode_dispatch::fbw_store_journal_reset();
        crate::jitcode_dispatch::fbw_bridge_iter_journal_clear();
        // `fbw_exit_last_instr_rollback` restores only frames a writer noted.
        // `LiveLastInstrGuard` publishes the executing opcode and, once an
        // escape flush names the frame, leaves that value behind, so an abort
        // resumes one opcode past the call and drops the iteration. Snapshot
        // the live portal before any walk-time write: last_instr,
        // valuestackdepth, and the whole locals_cells_stack_w array.
        // Walk-time `setarrayitem_vable` (`write_box_at` on the live frame)
        // replaces stack slots; first-write-wins here keeps the pre-walk image the
        // non-commit epilogue restores. A restored coordinate must never
        // meet later stack contents — `convert_and_run_from_pyjitpl`
        // (blackhole.py) copies the current MIFrame chain and runs from
        // there. A continuation (`WalkJournals::Keep`) leaves the note the
        // drain already holds.
        let portal = sym.live_vable_frame_addr();
        crate::jitcode_dispatch::fbw_note_last_instr_undo(portal);
        crate::jitcode_dispatch::fbw_note_frame_vsd_undo(portal);
        if let Some(len) = crate::state::concrete_frame_array_len(portal) {
            crate::jitcode_dispatch::fbw_note_locals_mirror_undo(portal, len);
        }
    }
    // A bridge resumes mid-loop from a guard failure; its input args are the
    // guard's resumedata, already seeded into the bridge sym by
    // `setup_bridge_sym`.  PyPy's `interpret()` (rebuild_state_after_failure →
    // continue) registers NO merge point at the resume pc: the bridge walks
    // forward until it reaches an existing compiled loop header and closes as
    // a bridge there.  Registering a merge point at `start_pc` would instead
    // treat the resume pc as a fresh loop header (the portal entry signature),
    // which only a MAIN trace should do.  So skip it for bridges.
    if !live_trace_ctx(meta).is_bridge_trace {
        let start_key = crate::driver::make_green_key(
            pyre_object::gc_roots::shadow_stack_get(fbw_code_slot) as *const (),
            start_pc,
            is_being_profiled,
        );
        let ctx = live_trace_ctx(meta);
        let input_args: Vec<majit_metainterp::GreenBox> = ctx.inputarg_greenboxes();
        ctx.add_merge_point_with_key(
            start_key,
            crate::driver::make_green_key_typed(
                pyre_object::gc_roots::shadow_stack_get(fbw_code_slot) as *const (),
                start_pc,
                is_being_profiled,
            ),
            input_args,
            start_pc,
        );
    }
    let w_code = pyre_object::gc_roots::shadow_stack_get(fbw_code_slot) as *const ();
    let walk_result = run_perfn_walk(
        meta,
        flush_committed,
        sym,
        w_code,
        start_pc,
        cf_addr,
        is_being_profiled,
        true,
        carrier_raise_seed,
        host_root_save_point,
    );
    // A guard snapshot emitted during the walk may have hit a resume
    // coordinate the jitcode resume markers cannot encode (#124/#130) and requested
    // an abort (`state::request_trace_abort`).  The walker does not poll the
    // flag mid-walk, so honor it here before mapping the outcome — otherwise a
    // walk that reaches a terminator would compile a trace carrying the bad
    // guard. Discard the trace before mapping the terminal outcome.
    if crate::state::take_trace_abort_requested() {
        crate::jitcode_dispatch::census_record("TraceAbortRequested");
        if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            eprintln!(
                "[fbw-abort] start_pc={start_pc} unencodable cross-frame resume coordinate (#124/#130)"
            );
        }
        return TraceAction::Abort;
    }
    let action = match walk_result {
        Some((_entry, _code_len, Ok((outcome, _end_pc)))) => match outcome {
            crate::jitcode_dispatch::DispatchOutcome::CloseLoop {
                jump_args,
                loop_header_pc,
                ..
            } => {
                // Mirror trace_bytecode's post-interpret CloseLoop green-key
                // handling: a loop header other than start_pc retargets the
                // green key to the true merge point (cut-to-inner-loop);
                // start_pc closes at the trace head.
                //
                // `compile_loop` files the loop under
                // `original_boxes[:num_green_args]`, the greens of the merge
                // point the trace closed at, so both arms carry the typed key:
                // a close that leaves only the bucket hash makes
                // `attach_procedure_to_interp` mint a cell without a
                // `comparekey`, which no `get_jitcell` walk can match.
                // Short `GreenRefPin` immediately before `get_uhash`, as
                // HEAD CloseLoop did, so the hash sees a live nursery
                // wrapper. Dropped at the end of this arm, before the
                // driver compile (`unroll.py` `root_all_gcrefs`).
                let w_code = pyre_object::gc_roots::shadow_stack_get(fbw_code_slot) as *const ();
                let code_pin = majit_metainterp::GreenRefPin::pin_one(w_code as usize);
                let mut typed = crate::driver::make_green_key_typed(
                    code_pin.get() as *const (),
                    loop_header_pc,
                    is_being_profiled,
                );
                let key = typed.get_uhash();
                code_pin.reload(&mut typed);
                let ctx = live_trace_ctx(meta);
                ctx.set_green_key(key, (code_pin.get(), loop_header_pc));
                ctx.header_pc = loop_header_pc;
                if loop_header_pc != start_pc {
                    ctx.cut_inner_green_key = Some(typed.clone());
                }
                ctx.set_close_typed_key(typed);
                TraceAction::CloseLoopWithArgs {
                    jump_args,
                    loop_header_pc: Some(loop_header_pc),
                }
            }
            crate::jitcode_dispatch::DispatchOutcome::Terminate {
                finish_arg,
                finish_arg_type,
                portal_finish_too_long,
            } => {
                // Follows the portal-finish seam's decision:
                // `blackhole_if_trace_too_long_before_portal_finish` set
                // `WalkSession::trace_too_long`, and `run_perfn_walk`
                // copied that bit onto this outcome. Keep TraceCtx live so
                // jitdriver Finish can `publish_single_pass_outcome`
                // (`warmspot.py handle_jitexception` CRN banks). The
                // Finish consumer's `compile_finish_from_active_session`
                // then returns `Err(SwitchToBlackhole)` — the
                // `finishframe_exception` `except SwitchToBlackhole`
                // delivery. `compile_segmented_trace_prefix` is
                // SegmentTrace, not Terminate, and does not mark.
                if portal_finish_too_long {
                    meta.mark_portal_finish_too_long();
                }
                // pyjitpl.py `blackhole_if_trace_too_long` aborts only when
                // `history.length() > trace_limit` or
                // `history.trace_tag_overflow()`. A recursive unroll that
                // Terminates under that bar compiles; further inlining is
                // `_opimpl_recursive_call` / `max_unroll_recursion`.
                //
                // A loop-free portal exit: the top-level `*_return` reached
                // `done_with_this_frame` with no back-edge.  The return arm
                // routed through `fbw_terminate_with_finish`, which re-boxed the
                // result to Type::Ref, recorded the vable store-back +
                // GUARD_NOT_FORCED_2, and returned the finish operand.  Build
                // the portal-exit FINISH from it so the compile pipeline records
                // FINISH from `finish_args` (matching `StepResult::Return` in
                // trace_opcode.rs).  `run_perfn_walk` copies the session's
                // forwarded `ConstPtr` onto this outcome before returning.
                let finish_is_exception = crate::jitcode_dispatch::fbw_finish_is_exception();
                match finish_arg_type {
                    // A top-level `void_return/` carries `Type::Void`: the portal
                    // exits with no value, so build a FINISH with empty args.
                    // The compile pipeline maps an empty `finish_arg_types` to
                    // `done_with_this_frame_descr_void`
                    // (pyjitpl.rs `done_with_this_frame_descr_from_types`).
                    majit_ir::Type::Void => TraceAction::Finish {
                        finish_args: vec![],
                        finish_arg_types: vec![],
                        exit_with_exception: false,
                        exc_value: 0,
                    },
                    // A top-level uncaught raise carries the exception box
                    // (`fbw_terminate_with_raise`): build the portal-exit FINISH
                    // against `exit_frame_with_exception_descr` (mirror of the
                    // trait tracer's `compile_exit_frame_with_exception`,
                    // pyjitpl.py `compile_exit_frame_with_exception`) so the
                    // frame exits carrying the exception to the caller instead
                    // of aborting the bridge.
                    _ if finish_is_exception => TraceAction::Finish {
                        finish_args: vec![finish_arg],
                        finish_arg_types: vec![majit_ir::Type::Ref],
                        exit_with_exception: true,
                        // The full-body walk delivers its own uncaught raise
                        // through `WALK_END_PROPAGATED_EXCEPTION` (:557), so the
                        // `raise` half of `finishframe_exception` is already
                        // covered and no value needs to ride the action.
                        exc_value: 0,
                    },
                    _ => TraceAction::Finish {
                        finish_args: vec![finish_arg],
                        finish_arg_types: vec![finish_arg_type],
                        exit_with_exception: false,
                        exc_value: 0,
                    },
                }
            }
            crate::jitcode_dispatch::DispatchOutcome::CompileTracePending { .. } => {
                // pyjitpl.py raise_if_successful parity: the walker's
                // in-walk `compile_trace` already compiled+installed the
                // trace as a (entry) bridge jumping into an existing loop;
                // hand the dedicated action back so the driver neither
                // compiles nor aborts this session again.
                TraceAction::CompileTrace
            }
            crate::jitcode_dispatch::DispatchOutcome::SegmentTrace {
                is_loop,
                exception_box,
            } => {
                // pyjitpl.py:1639-1668: the walk cut itself at a merge point
                // and recorded the always-failing guard; the compile half is
                // the driver's, in the arm upstream branches to.
                if is_loop {
                    TraceAction::SegmentedLoop
                } else {
                    TraceAction::SegmentedBridge { exception_box }
                }
            }
            other => {
                crate::jitcode_dispatch::census_record("Outcome::Other");
                if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                    eprintln!("[fbw-abort] start_pc={start_pc} outcome={other:?}");
                }
                TraceAction::Abort
            }
        },
        Some((_entry, _code_len, Err(e))) => {
            // Record the key in `FBW_DECLINED_KEYS` only for errors that
            // deterministically re-reach a structural decline of the same
            // entry.  Transient walker capability gaps retain the plain
            // `Abort` without declining so a capability that lands mid-run can
            // still pick the location up.
            use crate::jitcode_dispatch::DispatchError as DE;
            crate::jitcode_dispatch::census_record(e.variant_name());
            if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                let raw_code = unsafe {
                    pyre_interpreter::w_code_get_ptr(pyre_object::gc_roots::shadow_stack_get(
                        fbw_code_slot,
                    ))
                };
                let (name, path) = if raw_code.is_null() {
                    ("<unknown>", "<unknown>")
                } else {
                    unsafe {
                        (
                            (*raw_code).obj_name.as_str(),
                            (*raw_code).source_path.as_str(),
                        )
                    }
                };
                let (py_pc, py_op) = crate::state::pyjitcode_for_code(w_code)
                    .map(|pjc| {
                        crate::py_coord::py_op_name_for_jitcode_pc(
                            &pjc.metadata,
                            (!pjc.code_ptr.is_null()).then(|| unsafe { &*pjc.code_ptr }),
                            e.stop_pc(),
                        )
                    })
                    .unwrap_or((start_pc, None));
                eprintln!(
                    "[fbw-abort] start_pc={start_pc} Err={e:?} \
                     code={name} src={path} py_pc={py_pc} py_op={py_op:?} effects={}",
                    crate::jitcode_dispatch::fbw_executed_effect_count(),
                );
            }
            match e {
                DE::TraceTooLong { .. } => abort_too_long_action(),
                // #57 (Finding #1): a non-journalable in-place container mutation
                // in a FOR_ITER body cannot be rolled back on abort, so this
                // location can never trace soundly — interpret it permanently
                // (the loop runs correctly under the interpreter).
                DE::InplaceContainerMutationUnsupported { .. } => TraceAction::AbortPermanent,
                DE::AbortPermanentMarkerReached { .. } => TraceAction::AbortPermanent,
                DE::GuardSnapshotVableUntyped { .. }
                | DE::UnfoldableListAppendResidualUnsupported { .. }
                | DE::ResidualCallArgUnbound { .. }
                // The callee, not this portal, is what `disable_noninlinable_function`
                // (`warmstate.py`) names. `abort_operator_tail_after_return`
                // marks that callee (`fbw_mark_callee_dont_trace`); retiring
                // the enclosing portal blacklists every later walk of the loop.
                | DE::LoopBearingCalleeInlineUnsupported { .. } => TraceAction::Abort,
                // `opimpl_jit_force_quasi_immutable` raises
                // `SwitchToBlackhole(ABORT_FORCE_QUASIIMMUT)` after the force
                // ran. The next attempt traces a stabilised namespace;
                // retiring the location would be strictly wrong.
                DE::ForceQuasiImmutable { .. } => abort_force_quasi_immut_action(),
                // #68 multiframe: a data-dependent
                // `goto_if_not` whose branch input is not concrete at trace-time
                // recurs identically on every retrace of this entry (the same
                // jitcode walked from the same start_pc reaches the same
                // non-concrete branch operand).  Relaxing the inline predicate
                // lets a portal trace (e.g. a callee independently traced as its
                // own origin) walk PAST its prior `LoopBearing` decline and reach
                // such a branch, which would otherwise re-trace unbounded (each
                // re-walk executes the body's residual calls before failing) —
                // an unbounded slowdown. Decline it so the location interprets
                // instead.
                // The green-key decline retires the portal location. A bridge
                // entry is keyed on the guard descr, which that cell does not
                // gate, so this attempt aborts and `jitcounter.tick` leaves
                // the guard to be traced again.
                // `ForceQuasiImmutableValueNotConcrete` is the same class: an
                // unobserved mutate-field value cannot choose invalidate vs
                // `GUARD_ISNULL`, and retracing the entry meets the same hole.
                DE::GotoIfNotValueNotConcrete { .. }
                | DE::ForceQuasiImmutableValueNotConcrete { .. } => {
                    fbw_decline(crate::driver::make_green_key(
                        pyre_object::gc_roots::shadow_stack_get(fbw_code_slot) as *const (),
                        start_pc,
                        is_being_profiled,
                    ));
                    TraceAction::Abort
                }
                // `find_catch_for_exc_resume` over `(jitcode, position)` is the
                // same answer on every retrace, but the abort is raised before
                // any recording so the guard resumes via the blackhole. That
                // is the handling, not a location to retire.
                DE::ExcEdgeNoInFrameCatch { .. } => TraceAction::Abort,
                _ => TraceAction::Abort,
            }
        }
        None => {
            crate::jitcode_dispatch::census_record("RunPerfnWalkNone");
            if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                eprintln!("[fbw-abort] start_pc={start_pc} run_perfn_walk returned None");
            }
            if fbw_declined(crate::driver::make_green_key(
                pyre_object::gc_roots::shadow_stack_get(fbw_code_slot) as *const (),
                start_pc,
                is_being_profiled,
            )) {
                TraceAction::Decline
            } else {
                TraceAction::Abort
            }
        }
    };
    action
}

/// Walker-as-tracer diagnostic dump.
///
/// Dumps the per-CodeObject JitCode body the walker-as-tracer walks for
/// `miframe.pc == jitcode_pc`.  The per-CodeObject JitCode is built BEFORE
/// this point by `register_portal_jitdriver` → `make_jitcodes`
/// (`pyre/pyre-jit/src/eval.rs`), so it is available here.
///
/// Read-only: logs the body op stream + entry offset, mutates nothing.
fn dump_perfn_jitcode_for_trace(w_code: *const (), start_pc: usize) {
    let Some(pjc) = crate::state::pyjitcode_for_code(w_code) else {
        eprintln!("[perfn-jitcode] no per-CodeObject PyJitCode for code={w_code:?}");
        return;
    };
    let code = pjc.jitcode.code.as_slice();
    let entry = pjc.merge_entry_for(start_pc);
    let walk_cursor = entry.and_then(|e| pjc.loop_scan().merge_point_at_or_after(e));
    eprintln!(
        "[perfn-jitcode] code_len={} n_py_instrs={} start_pc={} entry_jitcode_pc={:?} \
         walk_cursor={:?} \
         num_regs_r={} num_regs_i={} num_regs_f={} portal_frame_reg={} portal_ec_reg={} \
         built_as_portal={}",
        code.len(),
        pjc.metadata.n_py_instrs as usize,
        start_pc,
        entry,
        walk_cursor,
        pjc.jitcode.num_regs_r(),
        pjc.jitcode.num_regs_i(),
        pjc.jitcode.num_regs_f(),
        pjc.metadata.portal_frame_reg,
        pjc.metadata.portal_ec_reg,
        pjc.metadata.built_as_portal,
    );
    let cap = std::env::var("PYRE_DUMP_PERFN_JITCODE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 1)
        .unwrap_or(80);
    let mut count = 0usize;
    let mut last_next = 0usize;
    let mut histogram: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    for op in crate::jitcode_runtime::decoded_ops(code) {
        if count < cap {
            eprintln!(
                "[perfn-jitcode]   pc={:>4} next={:>4} {}/{} bytes={:?}",
                op.pc,
                op.next_pc,
                op.opname,
                op.argcodes,
                &code[op.pc + 1..op.next_pc.min(code.len())]
            );
            if op.opname == "live" && op.next_pc >= op.pc + 3 {
                let offset = majit_jitcode::liveness::decode_offset(code, op.pc + 1);
                let all = crate::assembler::all_liveness_snapshot();
                if majit_jitcode::liveness::liveness_record_is_complete(&all, offset) {
                    let mut live_r = Vec::new();
                    // SAFETY: `liveness_record_is_complete` proved
                    // `all[offset..]` is a full assembler record.
                    unsafe {
                        majit_jitcode::jitcode::enumerate_vars(
                            offset,
                            &all,
                            |_| {},
                            |r| live_r.push(r),
                            |_| {},
                        );
                    }
                    eprintln!("[perfn-jitcode]     live_r={live_r:?}");
                }
            }
        }
        *histogram.entry(op.key.to_string()).or_default() += 1;
        count += 1;
        last_next = op.next_pc;
    }
    let clean = last_next == code.len();
    eprintln!("[perfn-jitcode] TOTAL ops={count} last_next={last_next} clean_eof={clean}");
    for (key, n) in &histogram {
        eprintln!("[perfn-jitcode] HIST {n:>4} {key}");
    }
    if !clean && last_next < code.len() {
        let stop_byte = code[last_next];
        eprintln!(
            "[perfn-jitcode] STOP at pc={last_next}: byte=0x{stop_byte:02x} opname={:?}",
            crate::jitcode_runtime::opname_for_byte(stop_byte),
        );
    }
}

#[cfg(test)]
mod tests {
    use crate::pyjitpl::semantic_fallthrough_pc;
    use pyre_interpreter::bytecode::Instruction;
    use pyre_interpreter::compile_exec;
    use pyre_interpreter::decode_instruction_at;

    #[test]
    fn nested_inline_banks_remain_visible_to_collector() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Diagnostic only: manually nesting anchors does not demonstrate a
        // reachable nested trace. Upstream warmstate.py bound_reached owns a
        // fresh MetaInterp per attempt; a translated collector sees all live
        // attempts. Verify that an inner anchor cannot hide outer frame banks.
        use crate::RestoreConstPtr;
        use crate::jitcode_dispatch::RegisterBank;
        use crate::state::PyreSym;
        use majit_ir::{GcRef, OpRef};

        const BASE: usize = 0x94_0000_0000;
        let _restore = [
            RestoreConstPtr::intern(BASE + 0x1000),
            RestoreConstPtr::intern(BASE + 0x2000),
            RestoreConstPtr::intern(BASE + 0x3000),
            RestoreConstPtr::intern(BASE + 0x4000),
        ];
        let _runtime = crate::trace_ctx_for_test(0);
        let ptr = |word| OpRef::const_ptr(GcRef(word));
        let o_reg = ptr(BASE + 0x1000);
        let i_reg = ptr(BASE + 0x2000);
        let o_bank_op = ptr(BASE + 0x3000);
        let i_bank_op = ptr(BASE + 0x4000);
        let outer = Box::new(PyreSym::new_uninit(OpRef::NONE));
        let inner = Box::new(PyreSym::new_uninit(OpRef::NONE));
        outer.registers_r.replace(vec![o_reg]);
        inner.registers_r.replace(vec![i_reg]);
        let outer_bank = RegisterBank::new([o_bank_op, OpRef::input_arg_ref(0)]);
        let inner_bank = RegisterBank::new([i_bank_op]);
        // Do not expose sentinel addresses to another test's real collector.
        let _stw = majit_gc::gc_sync::quiesce_mutators();
        let outer_anchor = super::TraceRoots::enter(&outer);
        let outer_registration = super::InlineRegisterBankGuard::enter(&outer_bank);
        let inner_anchor = super::TraceRoots::enter(&inner);
        let inner_registration = super::InlineRegisterBankGuard::enter(&inner_bank);
        let collect = || {
            let mut seen = Vec::new();
            let mut visit = |root: &mut GcRef| {
                if (BASE + 0x1000..BASE + 0x5000).contains(&root.0) {
                    seen.push(root.0);
                    root.0 += 0x80;
                }
            };
            // Banks trace their indexes. The table walk covers a bank
            // that a later drop retired. One wave, one write per slot.
            let _wave = majit_ir::const_ptr_table::Wave::enter();
            majit_gc::shadow_stack::walk_my_extra_areas(&mut visit);
            majit_ir::const_ptr_table::walk(&mut visit);
            seen.sort_unstable();
            seen
        };
        assert_eq!(
            collect(),
            [BASE + 0x1000, BASE + 0x2000, BASE + 0x3000, BASE + 0x4000]
        );
        assert_eq!(outer.registers_r.to_vec(), [o_reg]);
        assert_eq!(o_reg.as_const_ptr(), Some(GcRef(BASE + 0x1080)));
        assert_eq!(outer_bank.get(0), Some(o_bank_op));
        assert_eq!(o_bank_op.as_const_ptr(), Some(GcRef(BASE + 0x3080)));
        assert_eq!(outer_bank.get(1), Some(OpRef::input_arg_ref(0)));
        assert_eq!(i_reg.as_const_ptr(), Some(GcRef(BASE + 0x2080)));
        assert_eq!(i_bank_op.as_const_ptr(), Some(GcRef(BASE + 0x4080)));

        drop(inner_registration);
        drop(inner_anchor);
        // Dropping the inner bank retires that area. The indexes remain
        // table roots, so the next minor still forwards every value.
        assert_eq!(
            collect(),
            [BASE + 0x1080, BASE + 0x2080, BASE + 0x3080, BASE + 0x4080]
        );
        assert_eq!(o_reg.as_const_ptr(), Some(GcRef(BASE + 0x1100)));
        assert_eq!(o_bank_op.as_const_ptr(), Some(GcRef(BASE + 0x3100)));
        assert_eq!(i_reg.as_const_ptr(), Some(GcRef(BASE + 0x2100)));
        assert_eq!(i_bank_op.as_const_ptr(), Some(GcRef(BASE + 0x4100)));
        drop(outer_registration);
        drop(outer_anchor);
    }

    #[test]
    fn inline_register_list_guard_forwards_pushed_const_ptrs() {
        let _test_gil = crate::TestGilGuard::acquire();
        use crate::RestoreConstPtr;
        use crate::jitcode_dispatch::RegisterList;
        use crate::state::PyreSym;
        use majit_ir::{GcRef, OpRef};
        const BASE: usize = 0x5556_0000_0000;
        let _restore = [
            RestoreConstPtr::intern(BASE + 0x1000),
            RestoreConstPtr::intern(BASE + 0x2000),
        ];
        let _runtime = crate::trace_ctx_for_test(0);
        let ptr = |word| OpRef::const_ptr(GcRef(word));
        let first = ptr(BASE + 0x1000);
        let pushed = ptr(BASE + 0x2000);
        let owner = Box::new(PyreSym::new_uninit(OpRef::NONE));
        let list = RegisterList::from(vec![first]);
        let _stw = majit_gc::gc_sync::quiesce_mutators();
        let anchor = super::TraceRoots::enter(&owner);
        let registration = super::InlineRegisterListGuard::enter(&list);
        list.push(pushed);
        let mut seen = Vec::new();
        {
            let _wave = majit_ir::const_ptr_table::Wave::enter();
            majit_gc::shadow_stack::walk_my_extra_areas(&mut |root: &mut GcRef| {
                if (BASE + 0x1000..BASE + 0x3000).contains(&root.0) {
                    seen.push(root.0);
                    root.0 += 0x80;
                }
            });
            majit_ir::const_ptr_table::walk(&mut |root: &mut GcRef| {
                if (BASE + 0x1000..BASE + 0x3000).contains(&root.0) {
                    seen.push(root.0);
                    root.0 += 0x80;
                }
            });
        }
        seen.sort_unstable();
        assert_eq!(seen, [BASE + 0x1000, BASE + 0x2000]);
        assert_eq!(list.get(0), Some(first));
        assert_eq!(list.get(1), Some(pushed));
        assert_eq!(first.as_const_ptr(), Some(GcRef(BASE + 0x1080)));
        assert_eq!(pushed.as_const_ptr(), Some(GcRef(BASE + 0x2080)));
        drop(registration);
        drop(anchor);
    }

    #[test]
    fn nested_exception_roots_keep_outer_carriers_and_children() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::OpRef;
        use pyre_object::interp_exceptions::{ExcKind, W_ExceptionExtended, w_exception_new_empty};
        pyre_interpreter::typedef::init_typeobjects();
        let _pins = pyre_object::gc_roots::push_roots();
        let outer_exc =
            pyre_object::gc_roots::pin_root(w_exception_new_empty(ExcKind::UnicodeTranslateError));
        let inner_exc = pyre_object::gc_roots::pin_root(w_exception_new_empty(ExcKind::TypeError));
        let child =
            pyre_object::gc_roots::pin_root(pyre_object::unicodeobject::w_str_new("outer child"));
        let replacement = pyre_object::gc_roots::pin_root(pyre_object::unicodeobject::w_str_new(
            "forwarded child",
        ));
        let _stw = majit_gc::gc_sync::quiesce_mutators();
        // init_typeobjects entered the runtime thread and registered its
        // mutator already; its TLS owner unregisters after these roots drop.
        let outer = crate::state::PyreSym::new_uninit(OpRef::NONE);
        let inner = crate::state::PyreSym::new_uninit(OpRef::NONE);
        outer.last_exc_value.set(outer_exc);
        inner.last_exc_value.set(inner_exc);
        unsafe {
            (*(outer_exc as *mut W_ExceptionExtended)).w_object = child;
        }
        let outer_roots = super::TraceRoots::enter(&outer);
        let inner_roots = super::TraceRoots::enter(&inner);
        let mut seen = Vec::new();
        majit_gc::shadow_stack::walk_my_extra_areas(|root| {
            seen.push(root.0);
            if root.0 == child as usize {
                root.0 = replacement as usize;
            }
        });
        assert!(seen.contains(&(outer_exc as usize)));
        assert!(seen.contains(&(inner_exc as usize)));
        assert!(seen.contains(&(child as usize)));
        assert_eq!(
            unsafe { (*(outer_exc as *const W_ExceptionExtended)).w_object },
            replacement
        );
        drop(inner_roots);
        seen.clear();
        majit_gc::shadow_stack::walk_my_extra_areas(|root| {
            seen.push(root.0);
        });
        assert!(seen.contains(&(outer_exc as usize)));
        assert!(seen.contains(&(replacement as usize)));
        assert!(!seen.contains(&(inner_exc as usize)));
        drop(outer_roots);
    }

    #[test]
    fn create_sym_exception_cells_are_rooted_before_trace_roots() {
        // `pyjitpl.py MetaInterp.last_exc_value` is a GC field from
        // `MetaInterp.__init__`. `create_sym` must arm the native cells
        // before `setup_bridge_sym` / `intern_live_exc` can collect;
        // `TraceRoots` starts later in `trace_bytecode`.
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_object::interp_exceptions::{ExcKind, w_exception_new_empty};
        pyre_interpreter::typedef::init_typeobjects();
        let _pins = pyre_object::gc_roots::push_roots();
        let exc = pyre_object::gc_roots::pin_root(w_exception_new_empty(ExcKind::TypeError));
        let mut sym = crate::state::PyreSym::new_uninit(majit_ir::OpRef::NONE);
        super::arm_pyresym_exception_roots(&mut sym);
        sym.current_exc_value.set(exc);
        let mut seen = Vec::new();
        majit_gc::shadow_stack::walk_my_extra_areas(|root| {
            seen.push(root.0);
        });
        assert!(
            seen.contains(&(exc as usize)),
            "current_exc_value must be extra-area rooted from create_sym; seen={seen:?}"
        );
        let roots = super::TraceRoots::enter(&sym);
        seen.clear();
        majit_gc::shadow_stack::walk_my_extra_areas(|root| {
            seen.push(root.0);
        });
        assert_eq!(
            seen.iter().filter(|&&addr| addr == exc as usize).count(),
            1,
            "armed exception cell must appear once under TraceRoots; seen={seen:?}"
        );
        drop(roots);
    }

    #[test]
    fn complete_image_walk_abort_keeps_blackhole_terminal_result() {
        let _test_gil = crate::TestGilGuard::acquire();
        use crate::jitcode_dispatch::DispatchError;

        assert!(super::blackhole_terminal_error(
            &DispatchError::UnfoldableListAppendResidualUnsupported { pc: 17 }
        ));
        assert!(super::blackhole_terminal_error(
            &DispatchError::VableEscapedDuringResidualCall { pc: 17 }
        ));
        assert!(super::blackhole_terminal_error(
            &DispatchError::TraceTooLong { pc: 17, ops: 1 }
        ));
        assert!(!super::blackhole_terminal_error(
            &DispatchError::RegisterReadUnbound {
                pc: 17,
                reg: 3,
                bank: "r",
            }
        ));
    }

    #[test]
    fn pending_call_result_uses_post_call_stack_top_not_register_color() {
        let _test_gil = crate::TestGilGuard::acquire();
        // The motivating coalesced shape has result color 0, nlocals=1, and
        // post-call operand depth 4.  The result belongs to semantic slot 4;
        // writing color 0 as slot 0 would overwrite the caller's local.
        assert_eq!(super::pending_call_result_semantic_slot(1, 4), Some(4));
        // 0 twin is pre-push; dest is TOS (`make_result_of_lastop`).
        assert_eq!(super::pending_call_result_semantic_slot(1, 0), Some(1));
    }

    fn residual_call_ird_bytes(key: &str, dest: u8) -> Vec<u8> {
        let byte = *crate::jitcode_runtime::insns_opname_to_byte()
            .get(key)
            .unwrap_or_else(|| panic!("{key} must be in the insns table"));
        vec![byte, 0, 0, 0, 0, dest]
    }

    fn inject_root_fixture(code: Vec<u8>) -> (Box<crate::state::JitCode>, crate::state::PyreSym) {
        let runtime_jc = majit_metainterp::jitcode::JitCode::new("inject_root_call_result");
        runtime_jc.set_body(majit_jitcode::jitcode::JitCodeBody {
            code,
            startpoints: Some([0_usize].into_iter().collect()),
            ..Default::default()
        });
        let mut metadata = crate::PyJitCodeMetadata::degenerate();
        metadata.depth_after_residual_marker_by_jit_pc = vec![(0, Some(1))];
        let pyjit = crate::PyJitCode::from_parts(
            std::sync::Arc::new(runtime_jc),
            metadata,
            std::ptr::null(),
            false,
            std::ptr::null(),
        );
        let wrapper = Box::new(crate::state::JitCode {
            index: -1,
            payload: std::sync::Arc::new(pyjit),
        });
        let mut sym = crate::state::PyreSym::new_uninit(majit_ir::OpRef::NONE);
        sym.jitcode = &*wrapper as *const crate::state::JitCode;
        (wrapper, sym)
    }

    #[test]
    fn inject_root_call_result_writes_int_dest_register() {
        let _test_gil = crate::TestGilGuard::acquire();
        let dest = 3_u8;
        let code = residual_call_ird_bytes("residual_call_r_i/iRd>i", dest);
        let root_pc = code.len();
        let (_wrapper, mut sym) = inject_root_fixture(code);
        let result = majit_ir::OpRef::const_int(1);
        assert!(
            super::inject_root_call_result(&mut sym, root_pc, result),
            "int-result residual at root_pc must resolve like make_result_of_lastop"
        );
        assert_eq!(
            sym.registers_i.get(dest as usize).copied(),
            Some(result),
            "Truth-style 'i' dest lands in registers_i[color]"
        );
        assert_eq!(sym.valuestackdepth, 1);
        assert!(
            sym.bridge_stack_oprefs.is_none(),
            "an int dest is a typed register, not an operand-stack slot"
        );
    }

    #[test]
    fn inject_root_call_result_inline_call_writes_only_the_register() {
        let _test_gil = crate::TestGilGuard::acquire();
        let dest = 3_u8;
        let byte = *crate::jitcode_runtime::insns_opname_to_byte()
            .get("inline_call_r_i/dR>i")
            .expect("inline_call_r_i/dR>i must be in the insns table");
        // d(2) + empty R varlist (len byte) + dest.
        let code = vec![byte, 0, 0, 0, dest];
        let root_pc = code.len();
        let (_wrapper, mut sym) = inject_root_fixture(code);
        let valuestackdepth_before = sym.valuestackdepth;
        let stack_before = sym.bridge_stack_oprefs.to_vec();
        let result = majit_ir::OpRef::const_int(1);
        assert!(
            super::inject_root_call_result(&mut sym, root_pc, result),
            "inline-call result at root_pc must resolve like make_result_of_lastop"
        );
        assert_eq!(
            sym.registers_i.get(dest as usize).copied(),
            Some(result),
            "inline_call 'i' dest lands in registers_i[color]"
        );
        assert_eq!(sym.valuestackdepth, valuestackdepth_before);
        assert_eq!(sym.bridge_stack_oprefs.to_vec(), stack_before);
    }

    #[test]
    fn inject_root_call_result_writes_ref_dest_bridge_register() {
        let _test_gil = crate::TestGilGuard::acquire();
        let dest = 0_u8;
        let code = residual_call_ird_bytes("residual_call_r_r/iRd>r", dest);
        let root_pc = code.len();
        let (_wrapper, mut sym) = inject_root_fixture(code);
        sym.bridge_registers_r.replace(vec![majit_ir::OpRef::NONE]);
        let result = majit_ir::OpRef::const_ptr(majit_ir::GcRef(0x20));
        assert!(
            super::inject_root_call_result(&mut sym, root_pc, result),
            "ref-result residual at root_pc must keep today's register write"
        );
        assert_eq!(sym.bridge_registers_r.get(dest as usize), Some(result));
        assert_eq!(
            sym.bridge_stack_oprefs.get(0),
            Some(result),
            "Ref dest still fills the post-call operand-stack semantic slot"
        );
        assert_eq!(sym.valuestackdepth, 1);
    }

    #[test]
    fn walk_end_root_area_forwards_a_quiesced_foreign_mutator() {
        let _test_gil = crate::TestGilGuard::acquire();
        let (area_tx, area_rx) = std::sync::mpsc::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        let (handle_tx, handle_rx) = std::sync::mpsc::channel();
        let blocked = majit_gc::gc_sync::before_external_block();
        let owner = std::thread::spawn(move || {
            let _test_gil = crate::TestGilGuard::acquire();
            // The parked value is the one-word handle. `w_name_context` and
            // `w_obj_context` live on the object and are traced from its GC
            // offsets once the collector follows that handle, not as separate
            // roots of this TLS cell. The previous expected pair
            // `(0x3000 + 0x20, 0x4000 + 0x20)` was those two fields.
            let parked_err = pyre_interpreter::PyError::new(
                pyre_interpreter::PyErrorKind::RuntimeError,
                "parked foreign mutator root",
            );
            let parked_handle = parked_err.as_raw() as usize;
            super::WALK_END_PROPAGATED_EXCEPTION.with(|slot| {
                *slot.borrow_mut() = Some(parked_err);
            });
            super::park_walk_end();
            let err = pyre_interpreter::PyError::new(
                pyre_interpreter::PyErrorKind::RuntimeError,
                "foreign mutator root",
            );
            let handle = err.as_raw() as usize;
            super::WALK_END_PROPAGATED_EXCEPTION.with(|slot| {
                *slot.borrow_mut() = Some(err);
            });
            let blocked = majit_gc::gc_sync::before_external_block();
            area_tx
                .send((
                    super::capture_walk_end_root_area() as usize,
                    handle,
                    parked_handle,
                ))
                .unwrap();
            resume_rx.recv().unwrap();
            drop(blocked);
            super::WALK_END_PROPAGATED_EXCEPTION.with(|slot| {
                let err = slot.borrow_mut().take().unwrap();
                handle_tx.send(err.as_raw() as usize).unwrap();
            });
            super::restore_walk_end();
            super::WALK_END_PROPAGATED_EXCEPTION.with(|slot| {
                let err = slot.borrow_mut().take().unwrap();
                handle_tx.send(err.as_raw() as usize).unwrap();
            });
        });

        let (area, handle, parked_handle) = area_rx.recv().unwrap();
        drop(blocked);
        let area = area as *const ();
        // The owner is blocked after publishing its stable TLS addresses,
        // matching the mutator quiescence required by the STW registry.
        // Do not shift the handle: `walk_gc_refs` then reads `exc_object`
        // through the forwarded pointer, and `+ 0x20` is not a relocation.
        let mut seen = Vec::new();
        unsafe {
            super::walk_walk_end_roots_area(area, &mut |root| {
                seen.push(root.as_usize());
            });
        }
        let _blocked = majit_gc::gc_sync::before_external_block();
        resume_tx.send(()).unwrap();
        assert_eq!(seen, vec![handle, parked_handle]);
        assert_eq!(handle_rx.recv().unwrap(), handle);
        assert_eq!(handle_rx.recv().unwrap(), parked_handle);
        owner.join().unwrap();
    }

    /// The walk-end commit contract: a terminal or after-applied resume keeps
    /// the store journal.
    #[test]
    fn walk_end_commit_accepts_terminal_and_after_applied() {
        let _test_gil = crate::TestGilGuard::acquire();
        use super::{WalkEndResume, walk_end_resume_provable};

        assert!(walk_end_resume_provable(WalkEndResume::Terminal));
        assert!(walk_end_resume_provable(WalkEndResume::AfterApplied));
    }

    /// `run_perfn_walk` convert-before-rewind: a published abort latch keeps
    /// a store-journal effect; no published continuation rolls it back.
    fn aborting_walk_list_after_journal(publish: bool) -> i64 {
        use crate::jitcode_dispatch::{
            DispatchError, LatchedSingleFrameBlackhole, fbw_store_journal_push,
            fbw_store_journal_reset, relatch_single_frame_blackhole, reset_single_frame_blackhole,
        };
        use crate::state::PyreSym;
        use majit_ir::OpRef;
        use pyre_interpreter::{w_code_get_ptr, w_code_new};
        use pyre_object::{w_int_get_value, w_int_new, w_list_getitem, w_list_new, w_list_setitem};

        struct WalkTlsCleanup;
        impl Drop for WalkTlsCleanup {
            fn drop(&mut self) {
                fbw_store_journal_reset();
                reset_single_frame_blackhole();
            }
        }
        let _tls = WalkTlsCleanup;

        pyre_interpreter::module::thread::ensure_runtime_thread();
        pyre_interpreter::typedef::init_typeobjects();
        let _pins = pyre_object::gc_roots::push_roots();

        let code = compile_exec("None").expect("test code should compile");
        let w_code = w_code_new(Box::into_raw(Box::new(code)) as *const ()).unwrap() as *const ();
        let raw_code = unsafe { w_code_get_ptr(w_code as pyre_object::PyObjectRef) };

        let mut builder = majit_metainterp::JitCodeBuilder::default();
        builder.ensure_r_regs(2);
        builder.ensure_i_regs(2);
        // `copy_constants` places pool entries at `num_regs_r + i`.
        let pycode_color = builder.num_regs_r() as u8 + builder.add_const_r(w_code as i64) as u8;
        // `warmspot.py split_graph_and_record_jitdriver`: the portal graph
        // starts at `jit_merge_point`; the walk enters there.
        builder.jit_merge_point(0, &[0, 1], &[pycode_color], &[], &[], &[0, 1], &[]);
        builder.abort_permanent();
        let mut pyjit = crate::PyJitCode::skeleton(raw_code);
        pyjit.jitcode = std::sync::Arc::new(builder.finish());
        pyjit.metadata.built_as_portal = true;
        pyjit.metadata.portal_frame_reg = 0;
        pyjit.metadata.portal_ec_reg = 1;
        pyjit.metadata.merge_entry_by_green = vec![(0, 0)];
        pyjit.metadata.py_floor_by_jit_pc = vec![(0, 0)];
        pyjit.metadata.n_py_instrs = 1;
        pyjit.metadata.is_drained = true;
        let installed = crate::state::install_jitcode_for(w_code, std::sync::Arc::new(pyjit));
        assert!(!installed.is_null());

        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut meta = majit_metainterp::MetaInterp::<crate::state::PyreMeta>::new(0);
        let mut sd = majit_metainterp::JitDriverStaticData::new(vec![], vec![]);
        sd.portal_runner_adr = portal_runner_helper as *const () as i64;
        sd.index = Some(0);
        let _idx = meta.register_jitdriver_sd(sd.clone());
        meta.finish_setup_descrs_for_jitdrivers();
        let key = majit_ir::GreenKey::new(vec![0x1a01]);
        let action = {
            let _zbh_pin = majit_metainterp::GreenRefPin::pin_slices(&key.values, &key.types);
            meta.force_start_tracing(
                key.get_uhash(),
                _zbh_pin.save(),
                0,
                Some((&key.values, &key.types)),
                Some(std::sync::Arc::new(sd)),
                &[],
            )
        };
        assert!(matches!(
            action,
            majit_metainterp::BackEdgeAction::StartedTracing
        ));

        let original = pyre_object::gc_roots::pin_root(w_int_new(10));
        let list = pyre_object::gc_roots::pin_root(w_list_new(vec![original]));
        let displaced = pyre_object::gc_roots::pin_root(unsafe {
            w_list_getitem(list, 0).expect("list[0] before store")
        });
        let key_box = pyre_object::gc_roots::pin_root(w_int_new(0));
        let stored = pyre_object::gc_roots::pin_root(w_int_new(99));
        assert!(unsafe { w_list_setitem(list, 0, stored) });
        fbw_store_journal_reset();
        fbw_store_journal_push(list, key_box, displaced);

        if publish {
            let latch_jc =
                std::sync::Arc::new(majit_metainterp::JitCodeBuilder::default().finish());
            let miframe = majit_metainterp::MIFrame::new(latch_jc, 0);
            relatch_single_frame_blackhole(LatchedSingleFrameBlackhole {
                banks: majit_metainterp::BlackholeAbortBanks::sized_for(&miframe),
                miframe,
                last_exc_value: 0,
                raising_exception: false,
                mirror_stack: None,
                root_brackets: Default::default(),
                origin: "test-abort-publish",
                shadow_stack_base: 0,
                shadow_stack: Vec::new(),
            });
        } else {
            reset_single_frame_blackhole();
        }

        let flush_committed = std::cell::Cell::new(false);
        let mut sym = PyreSym::new_uninit(OpRef::NONE);
        let walk = super::run_perfn_walk(
            &mut meta,
            &flush_committed,
            &mut sym,
            w_code,
            0,
            0,
            false,
            false,
            None,
            usize::MAX,
        );
        assert!(
            walk.is_some(),
            "abort_permanent walk must reach the journal epilogue"
        );
        match walk {
            Some((_, _, Err(DispatchError::AbortPermanentMarkerReached { .. }))) => {}
            other => panic!("unexpected walk result: {other:?}"),
        }
        if let Some(ctx) = meta.trace_ctx() {
            let published_stack = ctx.aborted_framestack.take();
            let published_walk = ctx.aborted_walk.take();
            assert_eq!(published_stack.is_some(), publish);
            assert_eq!(published_walk.is_some(), publish);
        } else {
            assert!(!publish, "published continuation needs a live TraceCtx");
        }

        unsafe { w_int_get_value(w_list_getitem(list, 0).expect("list[0] after walk")) }
    }

    /// The image's words come back at their own indices after the walk rewound
    /// the root stack, over whatever the driving frames pushed since, and the
    /// drive's end leaves those frames' slots as they were.
    #[test]
    fn reopened_root_brackets_restore_indices_and_displaced_slots() {
        use pyre_object::gc_roots::{publish_roots, shadow_stack_get, shadow_stack_len};
        let _test_gil = crate::TestGilGuard::acquire();
        let _outer = pyre_object::gc_roots::push_roots();
        let word = |n: usize| (n * 16) as pyre_object::PyObjectRef;
        let depth = shadow_stack_len();
        let own = publish_roots(&[word(1)]);
        let session = crate::jitcode_dispatch::WalkSession::default();
        let walk = publish_roots(&[word(2), word(3)]);

        // Driven from below the walk's base: the gap reads null.
        let image = session.open_root_brackets();
        super::rewind_root_stack(depth);
        let reopened = super::ReopenedRootBrackets::reopen(image);
        assert_eq!(shadow_stack_len(), walk + 2);
        assert!(shadow_stack_get(own).is_null());
        assert_eq!(shadow_stack_get(walk), word(2));
        assert_eq!(shadow_stack_get(walk + 1), word(3));
        let image = session.open_root_brackets();
        drop(reopened);
        assert_eq!(shadow_stack_len(), depth);

        // Driven with live slots over the image's range.
        publish_roots(&[word(4), word(5), word(6), word(7)]);
        let reopened = super::ReopenedRootBrackets::reopen(image);
        assert_eq!(shadow_stack_len(), walk + 2);
        assert_eq!(shadow_stack_get(own), word(4));
        assert_eq!(shadow_stack_get(walk), word(2));
        // The blackhole closes the brackets it was handed.
        super::rewind_root_stack(walk);
        drop(reopened);
        assert_eq!(shadow_stack_len(), depth + 4);
        for offset in 0..4 {
            assert_eq!(shadow_stack_get(depth + offset), word(4 + offset));
        }
        assert!(super::ReopenedRootBrackets::reopen(Default::default()).is_none());
    }

    #[test]
    fn aborting_walk_publish_keeps_store_journal_effects() {
        let _test_gil = crate::TestGilGuard::acquire();
        assert_eq!(
            aborting_walk_list_after_journal(true),
            99,
            "a published abort continuation keeps the store-journal effect"
        );
        assert_eq!(
            aborting_walk_list_after_journal(false),
            10,
            "without a published continuation the store-journal entry rolls back"
        );
    }

    /// Carrier abort epilogue: a published latch commits the Gc journal
    /// before `cut_trace`, so `fbw_gc_store_journal_cut` has nothing to undo.
    /// Without a latch, the cut observer restores the pre-store word.
    fn carrier_abort_gc_store_after_epilogue(publish: bool) -> i64 {
        use crate::jitcode_dispatch::{
            LatchedSingleFrameBlackhole, fbw_bridge_iter_journal_clear, fbw_finish_payload_reset,
            fbw_gc_store_journal_cut, fbw_gc_store_journal_push, fbw_gc_store_word,
            fbw_store_journal_commit, fbw_store_journal_reset, fbw_store_journal_rollback,
            publish_latched_abort_framestack, relatch_single_frame_blackhole,
            reset_single_frame_blackhole,
        };
        use crate::state::PyreSym;
        use majit_ir::{OpRef, Value};

        struct WalkTlsCleanup;
        impl Drop for WalkTlsCleanup {
            fn drop(&mut self) {
                fbw_store_journal_reset();
                reset_single_frame_blackhole();
            }
        }
        let _tls = WalkTlsCleanup;
        fbw_store_journal_reset();
        reset_single_frame_blackhole();

        let mut ctx = crate::trace_ctx_for_test(0);
        let pre_pos = ctx.get_trace_position();
        let pre_virtualref_boxes = ctx.snapshot_virtualref_boxes();
        let entry_depth = ctx.virtualref_boxes_len();

        let mut word = Box::new(10i64);
        let obj = word.as_mut() as *mut i64 as pyre_object::PyObjectRef;
        unsafe {
            assert!(fbw_gc_store_word(obj, 0, 8, Value::Int(99), false));
        }
        fbw_gc_store_journal_push(obj, 0, 8, Value::Int(10), pre_pos._count + 1);
        ctx.set_cut_observer(fbw_gc_store_journal_cut);

        let mut sym = PyreSym::new_uninit(OpRef::NONE);
        if publish {
            let latch_jc =
                std::sync::Arc::new(majit_metainterp::JitCodeBuilder::default().finish());
            let miframe = majit_metainterp::MIFrame::new(latch_jc, 0);
            relatch_single_frame_blackhole(LatchedSingleFrameBlackhole {
                banks: majit_metainterp::BlackholeAbortBanks::sized_for(&miframe),
                miframe,
                last_exc_value: 0,
                raising_exception: false,
                mirror_stack: None,
                root_brackets: Default::default(),
                origin: "test-carrier-abort-gc-store",
                shadow_stack_base: 0,
                shadow_stack: Vec::new(),
            });
            assert!(
                publish_latched_abort_framestack(&mut ctx),
                "the fixture must publish the latched image"
            );
            fbw_finish_payload_reset();
            fbw_store_journal_commit();
            fbw_bridge_iter_journal_clear();
            super::discard_bridge_carrier_walk(
                &mut ctx,
                &mut sym,
                entry_depth,
                pre_pos,
                &pre_virtualref_boxes,
                false,
            );
            assert!(
                ctx.aborted_framestack.is_some() && ctx.aborted_walk.is_some(),
                "cut_trace must leave the published raw abort image in place"
            );
        } else {
            super::discard_bridge_carrier_walk(
                &mut ctx,
                &mut sym,
                entry_depth,
                pre_pos,
                &pre_virtualref_boxes,
                true,
            );
            fbw_finish_payload_reset();
            fbw_store_journal_rollback();
        }
        *word
    }

    #[test]
    fn published_carrier_abort_keeps_gc_store_journal_effects() {
        let _test_gil = crate::TestGilGuard::acquire();
        assert_eq!(
            carrier_abort_gc_store_after_epilogue(true),
            99,
            "a published carrier abort keeps the journaled GC store"
        );
        assert_eq!(
            carrier_abort_gc_store_after_epilogue(false),
            10,
            "without a published continuation the GC-store journal undoes"
        );
    }

    /// A `crossed_inline_subwalk` decline drops the latched image.
    ///
    /// `convert_and_run_from_pyjitpl` (`blackhole.py`) copies only a live
    /// complete `MIFrame` stack (`_copy_data_from_miframe`). The CALL image
    /// is the caller at the call, not that stack.
    #[test]
    fn crossed_inline_subwalk_decline_drops_the_abort_image() {
        let _test_gil = crate::TestGilGuard::acquire();
        use crate::jitcode_dispatch::{
            LatchedSingleFrameBlackhole, abort_blackhole_latched, relatch_single_frame_blackhole,
            reset_single_frame_blackhole,
        };

        struct LatchCleanup;
        impl Drop for LatchCleanup {
            fn drop(&mut self) {
                reset_single_frame_blackhole();
            }
        }
        let _tls = LatchCleanup;

        reset_single_frame_blackhole();
        let latch_jc = std::sync::Arc::new(majit_metainterp::JitCodeBuilder::default().finish());
        let miframe = majit_metainterp::MIFrame::new(latch_jc, 0);
        relatch_single_frame_blackhole(LatchedSingleFrameBlackhole {
            banks: majit_metainterp::BlackholeAbortBanks::sized_for(&miframe),
            miframe,
            last_exc_value: 0,
            raising_exception: false,
            mirror_stack: None,
            root_brackets: Default::default(),
            origin: "test-crossed-inline-drop",
            shadow_stack_base: 0,
            shadow_stack: Vec::new(),
        });
        assert!(
            abort_blackhole_latched(),
            "the fixture must start with a staged CALL image"
        );

        let flush_committed = std::cell::Cell::new(false);
        let mut meta = majit_metainterp::MetaInterp::<crate::state::PyreMeta>::new(0);
        let adopted = super::try_adopt_single_frame_blackhole(
            &flush_committed,
            &mut meta,
            0,
            0,
            super::WalkEndCommitLeg::WalkAbort,
            true,
        );
        assert!(
            !adopted,
            "crossed_inline_subwalk must decline the CALL image"
        );
        assert!(
            !abort_blackhole_latched(),
            "the declined CALL image must be dropped so convert cannot copy it"
        );
    }

    /// A latched image owns the `ROOT_STACK` suffix above the walker host
    /// save_point. Walker host `RootScope` Drop truncates those slots
    /// (`pop_roots`); adoption pushes them back at the same absolute
    /// indexes so jitcode `shadow_stack_get` matches
    /// (`resume.py` `blackhole_from_resumedata`).
    #[test]
    fn latched_shadow_stack_restore_puts_truncated_slots_back() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::module::thread::ensure_runtime_thread();
        use pyre_object::gc_roots::{
            copy_shadow_stack_slots_from, pin_root, push_roots, shadow_stack_get, shadow_stack_len,
        };
        use pyre_object::w_int_new;

        let base = shadow_stack_len();
        let scope = push_roots();
        let _ = pin_root(w_int_new(221));
        let _ = pin_root(w_int_new(222));
        let _ = pin_root(w_int_new(223));
        let captured_len = shadow_stack_len();
        assert!(captured_len >= base + 3);
        let first_index = captured_len - 3;
        let second_index = captured_len - 2;
        let third_index = captured_len - 1;
        let mut captured = copy_shadow_stack_slots_from(scope.base());
        assert_eq!(captured.len(), captured_len - base);
        drop(scope);
        assert_eq!(shadow_stack_len(), base);

        let _restore = super::restore_latched_pyobject_shadow_stack(&mut captured, base);
        assert_eq!(shadow_stack_len(), captured_len);
        assert_eq!(shadow_stack_get(first_index), captured[0]);
        assert_eq!(shadow_stack_get(second_index), captured[1]);
        assert_eq!(shadow_stack_get(third_index), captured[2]);

        drop(_restore);
        assert_eq!(shadow_stack_len(), base);
    }

    #[test]
    fn static_marker_entry_recovers_green_register_colors() {
        let _test_gil = crate::TestGilGuard::acquire();
        let marker = *crate::jitcode_runtime::insns_opname_to_byte()
            .get("jit_merge_point/cIRFIRF")
            .expect("jit_merge_point must be registered");
        let code = [
            marker, 0, // jdindex
            2, 7, 8, // gi: next_instr, is_being_profiled
            1, 9, // gr: pycode
            0, // gf
            0, // ri
            2, 10, 11, // rr: frame, ec
            0,  // rf
        ];

        let scan = crate::pyjitcode::LoopScanIndex::build(&code);
        assert_eq!(
            super::static_entry_merge_point_green_regs(&code, &scan, 0),
            Some(vec![7, 8])
        );
        assert_eq!(
            super::static_entry_merge_point_green_regs(&code, &scan, code.len()),
            None,
            "a sidecar after the marker must not bind an earlier sibling marker"
        );
    }

    #[test]
    fn static_portal_entry_skips_the_non_live_profiled_read() {
        let _test_gil = crate::TestGilGuard::acquire();
        let insns = crate::jitcode_runtime::insns_opname_to_byte();
        let read = insns["getfield_vable_r/rd>r"];
        let live = insns["live/"];
        let merge = insns["jit_merge_point/cIRFIRF"];
        // The sidecar starts at the debugdata read, as it does for the
        // get_is_being_profiled diamond in a per-code portal. Its result
        // must not be read or guarded before entering the portal graph.
        let code = [
            read, 8, 111, 0, 4, // frame.debugdata -> r4
            live, 0, 0, merge, 0, 2, 0, 1, // green Ints
            1, 19, // green pycode
            0, 0, 2, 8, 9, // red frame, ec
            0, live, 0, 0,
        ];
        let scan = crate::pyjitcode::LoopScanIndex::build(&code);
        let entry = super::static_entry_merge_point(&code, &scan, 0).unwrap();
        assert_eq!(entry.opname, "jit_merge_point");
        assert_eq!(entry.pc, 8);
        assert_eq!(code[entry.next_pc], live);
        assert!(super::static_entry_merge_point(&code, &scan, entry.next_pc).is_none());
    }

    #[test]
    fn bridge_resume_binds_preceding_merge_point_regs() {
        let _test_gil = crate::TestGilGuard::acquire();
        let marker = *crate::jitcode_runtime::insns_opname_to_byte()
            .get("jit_merge_point/cIRFIRF")
            .expect("jit_merge_point must be registered");
        let code = [
            marker, 0, // jdindex
            2, 7, 8, // gi: next_instr, is_being_profiled
            1, 9, // gr: pycode
            0, // gf
            0, // ri
            2, 10, 11, // rr: frame, ec
            0,  // rf
        ];

        let scan = crate::pyjitcode::LoopScanIndex::build(&code);
        let regs = super::bridge_resume_merge_point_regs(&code, &scan, code.len())
            .expect("an entry after the marker binds the preceding marker");
        assert_eq!(regs, vec![10, 11]);
    }

    #[test]
    fn loop_sidecar_seeds_ref_colors_from_live_frame_slots() {
        let _test_gil = crate::TestGilGuard::acquire();
        let slot0 = majit_ir::OpRef::input_arg_typed(3, majit_ir::Type::Ref);
        let slot2 = majit_ir::OpRef::input_arg_typed(4, majit_ir::Type::Ref);
        let none = majit_ir::OpRef::NONE;
        let frame_boxes = [slot0, none, slot2];
        let pcdep = [
            (1, 7, 0),
            (0, 8, 1), // Int bank is not a Ref seed.
            (1, 9, 1), // An absent frame slot stays absent.
            (1, 4, 2),
        ];
        let mut seeded = Vec::new();

        super::seed_loop_entry_ref_slots(
            &pcdep,
            crate::virtualizable_gen::NUM_VABLE_SCALARS,
            |index| {
                index
                    .checked_sub(crate::virtualizable_gen::NUM_VABLE_SCALARS)
                    .and_then(|slot| frame_boxes.get(slot).copied())
            },
            |color, _slot, opref| seeded.push((color, opref)),
        );

        assert_eq!(seeded, vec![(7, slot0), (4, slot2)]);
    }

    #[test]
    fn test_semantic_fallthrough_pc_skips_branch_trivia() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut source = String::from("def f(x, y):\n    if x < y:\n");
        for i in 0..400 {
            source.push_str(&format!("        z{i} = {i}\n"));
        }
        source.push_str("    return 0\n");
        source.push_str("f(1, 2)\n");

        let module = compile_exec(&source).expect("test code should compile");
        let code = module
            .constants
            .iter()
            .find_map(|constant| match constant {
                pyre_interpreter::ConstantData::Code { code } if code.obj_name.as_str() == "f" => {
                    Some((**code).clone())
                }
                _ => None,
            })
            .expect("test source should contain function code");

        let branch_pc = (0..code.instructions.len())
            .find(|&pc| {
                matches!(
                    decode_instruction_at(&code, pc),
                    Some((Instruction::PopJumpIfFalse { .. }, _))
                )
            })
            .expect("test bytecode should contain POP_JUMP_IF_FALSE");

        let fallthrough_pc = semantic_fallthrough_pc(&code, branch_pc);
        let fallthrough_instruction = decode_instruction_at(&code, fallthrough_pc)
            .map(|(instruction, _)| instruction)
            .expect("semantic fallthrough should decode");

        assert!(
            !matches!(
                fallthrough_instruction,
                Instruction::ExtendedArg
                    | Instruction::Resume { .. }
                    | Instruction::Nop
                    | Instruction::Cache
                    | Instruction::NotTaken
            ),
            "semantic fallthrough must skip bytecode trivia"
        );
    }

    fn named_function_code(source: &str, name: &str) -> pyre_interpreter::CodeObject {
        fn find_in(
            code: &pyre_interpreter::CodeObject,
            name: &str,
        ) -> Option<pyre_interpreter::CodeObject> {
            for constant in code.constants.iter() {
                if let pyre_interpreter::ConstantData::Code { code: inner } = constant {
                    if inner.obj_name.as_str() == name {
                        return Some((**inner).clone());
                    }
                    if let Some(found) = find_in(inner, name) {
                        return Some(found);
                    }
                }
            }
            None
        }
        let module = compile_exec(source).expect("test code should compile");
        find_in(&module, name)
            .unwrap_or_else(|| panic!("test source should contain function {name}"))
    }

    #[test]
    fn start_pc_is_loop_header_detects_while_target() {
        let _test_gil = crate::TestGilGuard::acquire();
        let src = "def f(a, b):\n    if a <= 0:\n        total = 0\n        i = 0\n        while i < b:\n            total = total + i\n            i = i + 1\n        return total\n    return f(a - 1, b)\n";
        let code = named_function_code(src, "f");

        // Locate the loop header (the JumpBackward target).
        let mut arg_state = pyre_interpreter::OpArgState::default();
        let mut loop_header: Option<usize> = None;
        for (pc, unit) in code.instructions.iter().copied().enumerate() {
            let (instr, op_arg) = arg_state.get(unit);
            if let pyre_interpreter::Instruction::JumpBackward { delta }
            | pyre_interpreter::Instruction::JumpBackwardNoInterrupt { delta } = instr
            {
                loop_header = Some(pyre_interpreter::jump_target_backward_decoded(
                    &code,
                    pc + 1,
                    delta,
                    op_arg,
                ));
                break;
            }
        }
        let loop_header = loop_header.expect("the while loop must emit a JumpBackward");
        assert!(
            super::start_pc_is_loop_header(&code, loop_header),
            "the JumpBackward target must be recognized as a loop header"
        );
        assert!(
            !super::start_pc_is_loop_header(&code, 0),
            "function entry must not be recognized as the loop header"
        );
    }

    #[test]
    fn forward_exception_delivery_needs_a_handler_the_call_operands_can_fill() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Statement position: nothing below the call, empty-stack handler.
        assert!(super::exception_delivery_stack_is_sourceable(0, 0, 8, 7));
        assert!(!super::exception_delivery_stack_is_sourceable(1, 0, 9, 7));
        // Expression position: one operand below, handler wanting 0 or 1.
        assert!(super::exception_delivery_stack_is_sourceable(1, 1, 9, 7));
        assert!(super::exception_delivery_stack_is_sourceable(0, 1, 9, 7));
        assert!(!super::exception_delivery_stack_is_sourceable(2, 1, 9, 7));
        // The array must hold the restored operands plus the pushed exception.
        assert!(!super::exception_delivery_stack_is_sourceable(0, 0, 7, 7));
        assert!(!super::exception_delivery_stack_is_sourceable(1, 1, 8, 7));
    }

    #[test]
    fn adopt_blackhole_crn_keeps_live_vsd_and_stack_word() {
        let _test_gil = crate::TestGilGuard::acquire();
        // handle_jitexception (warmspot.py) ContinueRunningNormally calls
        // portal_ptr(*args) and leaves the blackhole's valuestackdepth and
        // stack. A liveness-table rewrite plus clear_stack_above would drop
        // a live word whose slot sits above the table depth.
        use pyre_interpreter::compile_exec;
        use pyre_interpreter::pyframe::PyFrame;
        use pyre_object::w_int_new;

        pyre_interpreter::typedef::init_typeobjects();
        let _pins = pyre_object::gc_roots::push_roots();
        let code = compile_exec("for i in x:\n    pass\n").expect("test code should compile");
        let mut live = PyFrame::new(code).expect("frame allocation");
        live.fix_array_ptrs();
        let w_code = live.pycode as usize;
        let array_len = pyre_interpreter::locals_w!(live).len();
        let (resume_py_pc, table_vsd) = (0..array_len.saturating_mul(64).max(1))
            .find_map(|pc| {
                crate::state::depth_based_vsd_for_wcode(w_code, pc)
                    .filter(|&vsd| vsd < array_len)
                    .map(|vsd| (pc, vsd))
            })
            .expect("compiled body must expose a resume pc with a table depth inside the frame");
        let live_vsd = table_vsd + 1;
        assert!(
            live_vsd > table_vsd,
            "fail-before needs live vsd above the liveness-table depth"
        );
        let sentinel = pyre_object::gc_roots::pin_root(w_int_new(0xC0FFEE));
        live.valuestackdepth = live_vsd;
        pyre_interpreter::locals_w_mut!(live)[table_vsd] = sentinel;

        let live_addr = (&mut *live) as *mut PyFrame as usize;
        super::adopt_blackhole_crn(live_addr, resume_py_pc);

        assert_eq!(
            live.valuestackdepth, live_vsd,
            "ContinueRunningNormally keeps the blackhole valuestackdepth"
        );
        assert_eq!(
            pyre_interpreter::locals_w!(live)[table_vsd],
            sentinel,
            "ContinueRunningNormally keeps the live stack word above the table depth"
        );
        assert_eq!(live.last_instr, resume_py_pc as isize - 1);
    }

    #[test]
    fn bridge_walk_at_resume_marker_with_start_vsd_below_twin_is_not_declined() {
        let _test_gil = crate::TestGilGuard::acquire();
        // resume.py rebuild_from_resumedata / pyjitpl.py MetaInterp.handle_guard_failure
        // continue the jitcode from the resume marker with captured START-depth
        // boxes. A valuestackdepth below the marker twin must not decline the walk.
        use majit_ir::OpRef;
        use majit_metainterp::jitcode::JitCodeBuilder;
        use pyre_interpreter::pyframe::PyFrame;

        crate::state::ensure_trace_test_driver();
        pyre_interpreter::typedef::init_typeobjects();
        let _pins = pyre_object::gc_roots::push_roots();

        let raw_code = compile_exec("pass").expect("test code should compile");
        let mut frame = PyFrame::new(raw_code).expect("frame allocation");
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        let code_ref = frame.pycode as *const ();
        let code_ptr = unsafe {
            pyre_interpreter::w_code_get_ptr(frame.pycode as pyre_object::PyObjectRef)
                as *const pyre_interpreter::CodeObject
        };

        const ENTRY: usize = 0;
        const TWIN_DEPTH: u16 = 6;
        const START_OPERAND_DEPTH: usize = 3;

        // Seed live/ so a later decoder can read the placeholder; publish_state
        // clears all_liveness, so intern_liveness runs after it.
        {
            let mut insns = indexmap::IndexMap::new();
            insns.insert(
                "live/".to_string(),
                majit_metainterp::jitcode::insns::BC_LIVE,
            );
            crate::assembler::publish_state(&insns, &[], 0, 0);
        }
        let live_off = crate::state::intern_liveness(&[], &[0], &[])
            .expect("bridge liveness must fit in the shared buffer");
        let mut builder = JitCodeBuilder::new();
        let patch = builder.live_placeholder();
        builder.patch_live_offset(patch, live_off);
        let runtime_jitcode = std::sync::Arc::new(builder.finish());

        let mut metadata = crate::PyJitCodeMetadata::degenerate();
        metadata.n_py_instrs = 1;
        metadata.built_as_portal = true;
        metadata.is_drained = true;
        metadata.depth_pred_by_jit_pc = vec![(ENTRY, TWIN_DEPTH)];
        metadata.resume_marker_marker_by_jit_pc = vec![(ENTRY, Some(ENTRY))];

        let pyjit = std::sync::Arc::new(crate::PyJitCode::from_parts(
            runtime_jitcode,
            metadata,
            code_ptr,
            false,
            code_ref,
        ));
        crate::state::install_jitcode_for(code_ref, pyjit);
        assert!(
            crate::state::pyjitcode_for_code(code_ref).is_some(),
            "fixture must install a non-skeleton PyJitCode keyed by the frame's CodeObject"
        );

        pyre_interpreter::module::thread::ensure_runtime_thread();
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let mut meta = majit_metainterp::MetaInterp::<crate::state::PyreMeta>::new(0);
        let mut sd = majit_metainterp::JitDriverStaticData::new(vec![], vec![]);
        sd.portal_runner_adr = portal_runner_helper as *const () as i64;
        sd.index = Some(0);
        let _idx = meta.register_jitdriver_sd(sd.clone());
        meta.finish_setup_descrs_for_jitdrivers();
        let tracing_key = majit_ir::GreenKey::new(vec![0x1a01]);
        let action = {
            let _zbh_pin =
                majit_metainterp::GreenRefPin::pin_slices(&tracing_key.values, &tracing_key.types);
            meta.force_start_tracing(
                tracing_key.get_uhash(),
                _zbh_pin.save(),
                0,
                Some((&tracing_key.values, &tracing_key.types)),
                Some(std::sync::Arc::new(sd)),
                &[],
            )
        };
        assert!(matches!(
            action,
            majit_metainterp::BackEdgeAction::StartedTracing
        ));
        if let Some(ctx) = meta.trace_ctx() {
            ctx.is_bridge_trace = true;
        } else {
            panic!("force_start_tracing must leave a live TraceCtx");
        }

        let mut sym = crate::state::PyreSym::new_uninit(OpRef::NONE);
        let stack_base = crate::state::concrete_nlocals(frame_ptr).unwrap_or(0);
        sym.nlocals = stack_base;
        sym.valuestackdepth = stack_base + START_OPERAND_DEPTH;
        sym.bridge_walk_entry_pc = Some(ENTRY);
        // Leave bridge_walk_entry_jitcode_index unmatched so dispatch does not
        // run; the assertion is that the marker-twin depth check must not decline.
        let flush_committed = std::cell::Cell::new(false);
        let key = crate::driver::make_green_key(code_ref, ENTRY, false);
        let _ = super::run_perfn_walk(
            &mut meta,
            &flush_committed,
            &mut sym,
            code_ref,
            ENTRY,
            frame_ptr,
            false,
            false,
            None,
            usize::MAX,
        );
        assert!(
            !super::fbw_declined(key),
            "marker-entry bridge with captured START vsd below the twin must walk"
        );
    }
}

// ── Guest-visible walk-outcome tally ─────────────────────────────
//
// `wasm32-unknown-unknown` cannot read the environment, so `PYRE_FBW_CENSUS`
// and `PYRE_FBW_DEBUG_ABORT` — the two channels that make a walk-replay RCA
// tractable on the native backends — are inert inside the guest.  Mirror the
// shape `majit_backend_wasm::BRIDGE_DIAG` and `majit_metainterp::MC_DIAG`
// already use for this: a static tally the host reads through a wasm EXPORT
// (`pyre_fbw_diag`).  An export cannot shift the module's function-index
// space, unlike an import, which would break the JIT's baked indices.
//
// pyre-wasm-runner generates its decoder layout from this module
// (`pyre-wasm-runner/build.rs`).
pub mod fbw_diag {
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Authoritative walks run so far.  Counts every walk, including those
    /// past the end of the ring.
    pub const WALKS: usize = 0;
    /// Walks that rolled their store journal back while the gh#467 odometer
    /// says they executed a residual that wrote the live heap or entered a
    /// Python frame — their caller is about to replay an irreversible region.
    pub const ROLLED_BACK_WITH_EFFECTS: usize = 1;
    /// Reachability of the two walk-end flush legs whose resume pc can precede
    /// an effect the walk already recorded, and of the hazardous subset of
    /// each.  Both readers print them, so a run that starts reaching a leg is
    /// never the run that says nothing.
    ///
    /// The mid-body leg IS reached, and was already reached when the counter
    /// was added: measured over the whole synth corpus on dynasm and
    /// cranelift, five fixtures take it exactly once —
    /// `foriter_exempt_nested_foriter`, `foriter_exempt_shared_generator`,
    /// `inline_subwalk_user_iterator`, `list_append_write_barrier_gc`,
    /// `wasm_ca_trampoline_decline` — with a sixth,
    /// `str_search_index_bounds`, on wasm only.  So `MIDBODY_LATCH` has no
    /// healthy value and `check.py` cannot gate it at zero; what carries the
    /// news is `..._NEW_UNJOURNALED`, the hazardous subset, which is zero on
    /// every fixture of that corpus on all three backends and IS gated there.
    pub const MIDBODY_LATCH: usize = 2;
    pub const MIDBODY_LATCH_NEW_UNJOURNALED: usize = 3;
    pub const ESCAPE_PLAIN_FALLBACK: usize = 4;
    pub const ESCAPE_PLAIN_FALLBACK_UNCLEAN: usize = 5;
    pub const ESCAPE_PORTAL_ONLY: usize = 6;
    pub const ESCAPE_PUBLISHED_CALLEE_ONLY: usize = 7;
    pub const ESCAPE_PORTAL_AND_PUBLISHED_CALLEE: usize = 8;
    pub const ESCAPE_FORCE_BY_PORTAL: usize = 9;
    pub const ESCAPE_FORCE_BY_CALLEE_ONLY: usize = 10;
    pub const STORE_JOURNAL_ROLLBACK_FAILED: usize = 11;
    /// Successful single-frame blackhole adoptions. A fall means the walk
    /// stopped handing the interpreter an image and went back to legacy replay.
    pub const BLACKHOLE_ADOPTED_SINGLE_FRAME: usize = 12;
    /// Successful multi-frame blackhole adoptions. A fall means the walk
    /// stopped handing the interpreter an image and went back to legacy replay.
    pub const BLACKHOLE_ADOPTED_MULTI_FRAME: usize = 13;
    /// Admissions the JIT refused before any trace existed, one slot per
    /// deciding predicate.  Every other counter here describes something the
    /// tracer DID; a refused frame or back edge runs interpreted and leaves
    /// `loops_compiled`, `loops_aborted` and `guard_failures` all at the value
    /// the refusal itself produced, so the population these count is the one
    /// blind spot the tally set otherwise has.
    ///
    /// `GATE_DECLINED_SHAPE` is `unsupported_jit_shape` — a frame the tracer
    /// cannot encode or whose resume shape it cannot express.
    pub const GATE_DECLINED_SHAPE: usize = 14;
    /// How `setup_bridge_sym` recovered the `ec` red, one slot per outcome, so
    /// the two sum to the number of bridge setups.  `PyPyJitDriver.reds` names
    /// `frame` and `ec`; `frame` comes back through the virtualizable rebuild,
    /// but `ec` has no semantic PyFrame slot and is read from its dedicated
    /// post-color register in the failing guard's frame-register section.
    ///
    /// `BRIDGE_EC_FROM_PORTAL_RED` is that read succeeding — the bridge carries
    /// the same Box the parent trace did.  `BRIDGE_EC_MISSING` is the fallback:
    /// a skeleton jitcode has no portal red colors (`u16::MAX`) and a resumed
    /// register can be empty, and either way `sym.execution_context` stays
    /// `NONE`, so the first consumer re-derives it by asking the thread
    /// (`MIFrame::ensure_execution_context`).  That re-derivation is sound but
    /// costs a residual call the live red does not, and nothing else
    /// distinguishes the two.
    pub const BRIDGE_EC_FROM_PORTAL_RED: usize = 15;
    pub const BRIDGE_EC_MISSING: usize = 16;

    /// An in-flight FOR_ITER item the walk consumed concretely and no leg
    /// handed back — the iteration it belongs to is LOST.
    ///
    /// The walker takes the item out of the stash on an abort and the legacy
    /// replay is supposed to push it at the loop header. Two refusals stand in
    /// the way and both end the same way: the R1 never-double guard in
    /// `fbw_foriter_inflight_take` (a body effect committed since the consume,
    /// so re-running the body would double it) and the header-state guard in
    /// `deliver_inflight_foriter_item` (the live frame is not parked at the
    /// header the item's body pc names, so pushing would corrupt the operand
    /// stack). Each refusal is correct in isolation — the alternative is a
    /// double-apply or a wrong stack — and each costs one iteration of the
    /// caller's loop, which is a WRONG ANSWER rather than a slow one.
    ///
    /// Upstream has no counterpart: `_copy_data_from_miframe` always leaves a
    /// resumable image, so there is no state RPython can abort into that has
    /// consumed an item it cannot give back.
    ///
    /// Its healthy value is exactly zero. `class` in a loop body after an
    /// unjournaled heap effect is the witness that made it nonzero
    /// (`class_stmt_after_attr_store_keeps_the_iteration`, 9995 of 10000
    /// iterations before the class-body qmut abort latched its operand stack);
    /// nothing in the corpus reaches either refusal today.
    pub const FORITER_ITEM_DROPPED: usize = 17;

    /// The `[jit-stats]` key for each tally slot, in index order, so a slot
    /// cannot be added without naming it and no reader can print a subset of
    /// them by accident.  Both readers join these against `get(i)`:
    /// `pyre/pyrex` reads them directly; `pyre-wasm-runner` generates the same
    /// keys at build time (it links no pyre crate), so a native and a wasm
    /// `[jit-stats] fbw_diag` line carry the same keys in the same order and
    /// diff field by field.
    ///
    /// Two of the pairs are a subset and its population, and the subset is the
    /// hazardous half: `..._NEW_UNJOURNALED` counts inside `MIDBODY_LATCH`, and
    /// `..._UNCLEAN` inside `ESCAPE_PLAIN_FALLBACK`.  They are named rather
    /// than printed as a `subset/total` fraction because `check.py`'s
    /// `_jit_stats_merged` folds every `[jit-stats]` line into one flat
    /// `key -> value` map and reads each value as an integer.
    ///
    /// Every key is prefixed for that same reason: that map is flat and shared
    /// with every other counter, so a bare name like `portal_only` collides
    /// with whatever else ever picks it.  The prefix names the producer —
    /// `fbw_` for the full-body walk, `gate_` for the admission gates that run
    /// before it, `bridge_` for bridge setup.
    ///
    /// This array is the tally count: `RING_BASE` is `LABELS.len()`, because
    /// the tallies are exactly the slots below the ring.
    pub const LABELS: &[&str] = &[
        "fbw_walks",
        "fbw_rolled_back_with_effects",
        "fbw_midbody_latch",
        "fbw_midbody_latch_new_unjournaled",
        "fbw_escape_plain_fallback",
        "fbw_escape_plain_fallback_unclean",
        "fbw_escape_portal_only",
        "fbw_escape_published_callee_only",
        "fbw_escape_portal_and_published_callee",
        "fbw_force_by_portal",
        "fbw_force_by_callee_only",
        "fbw_store_journal_rollback_failed",
        "fbw_blackhole_adopted_single_frame",
        "fbw_blackhole_adopted_multi_frame",
        "gate_declined_shape",
        "bridge_ec_from_portal_red",
        "bridge_ec_missing",
        "fbw_foriter_item_dropped",
    ];

    /// One ring entry per walk: four slots of outcome name (8 ASCII bytes per
    /// slot, little-endian) followed by one slot of packed counters.  A `u64`
    /// export cannot carry a string, and the outcome set is far too large to
    /// spend a tally slot per variant.
    ///
    /// `pyre-wasm-runner` generates its ring geometry from these constants at
    /// build time (`pyre-wasm-runner/build.rs`).
    pub const RING_BASE: usize = LABELS.len();
    pub const RING_ENTRIES: usize = 24;
    pub const RING_STRIDE: usize = 5;
    pub const NAME_SLOTS: usize = 4;

    /// Bit positions inside a ring entry's counter slot.
    bitflags::bitflags! {
        #[repr(transparent)]
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub struct RingFlags: u64 {
            const VALID = 1 << 0;
            const COMMITTED = 1 << 1;
            const BRIDGE = 1 << 2;
        }
    }
    pub const SHIFT_EFFECTS: u32 = 8;
    pub const SHIFT_JOURNAL: u32 = 24;
    pub const SHIFT_EXEC_MF: u32 = 40;
    /// `WalkEndCommitLeg` discriminant (0 when the walk did not commit).
    pub const SHIFT_LEG: u32 = 56;
    pub const FIELD_MASK: u64 = 0xffff;

    const LEN: usize = RING_BASE + RING_ENTRIES * RING_STRIDE;

    static FBW_DIAG: [AtomicU64; LEN] = {
        const Z: AtomicU64 = AtomicU64::new(0);
        [Z; LEN]
    };

    /// Bump one of the reachability tallies.
    pub(crate) fn bump(i: usize) {
        FBW_DIAG[i].fetch_add(1, Ordering::Relaxed);
    }

    /// Record one refused admission.  The gates that decide these run in
    /// `pyre-jit`, so they reach the tallies through named entry points rather
    /// than a slot index no caller outside this module should be spelling.
    pub fn record_gate_declined_shape() {
        bump(GATE_DECLINED_SHAPE);
    }

    /// Record one consumed FOR_ITER item that no leg handed back.  The
    /// header-state refusal that produces one of these lives in `pyre-jit`, so
    /// it reaches the tally the same way the gate refusals above do.
    pub fn record_foriter_item_dropped() {
        bump(FORITER_ITEM_DROPPED);
    }

    /// Read one slot (out-of-range reads as 0).  Surfaced to the wasm host
    /// through the `pyre_fbw_diag` export in the `pyre-wasm` crate.
    pub fn get(i: usize) -> u64 {
        FBW_DIAG
            .get(i)
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(0)
    }

    /// True while the next `record` still stores an outcome name in the ring.
    pub(crate) fn ring_still_open() -> bool {
        FBW_DIAG[WALKS].load(Ordering::Relaxed) < RING_ENTRIES as u64
    }

    /// Append one walk's census record.  Walks past `RING_ENTRIES` bump the
    /// totals but leave the ring alone, so the first walks — the ones that
    /// shape the trace — are the ones kept.
    pub(crate) fn record(
        name: &str,
        committed: bool,
        bridge: bool,
        effects: usize,
        journaled: usize,
        unrecoverable: usize,
        exec_mf: u32,
        leg: u8,
    ) {
        let index = FBW_DIAG[WALKS].fetch_add(1, Ordering::Relaxed) as usize;
        if !committed && unrecoverable > 0 {
            FBW_DIAG[ROLLED_BACK_WITH_EFFECTS].fetch_add(1, Ordering::Relaxed);
        }
        if index >= RING_ENTRIES {
            return;
        }
        let entry = RING_BASE + index * RING_STRIDE;
        let bytes = name.as_bytes();
        for slot in 0..NAME_SLOTS {
            let mut packed = 0u64;
            for byte in 0..8 {
                if let Some(&b) = bytes.get(slot * 8 + byte) {
                    packed |= (b as u64) << (byte * 8);
                }
            }
            FBW_DIAG[entry + slot].store(packed, Ordering::Relaxed);
        }
        let flags = RingFlags::VALID.bits()
            | if committed {
                RingFlags::COMMITTED.bits()
            } else {
                0
            }
            | ((effects as u64).min(FIELD_MASK) << SHIFT_EFFECTS)
            | if bridge { RingFlags::BRIDGE.bits() } else { 0 }
            | ((journaled as u64).min(FIELD_MASK) << SHIFT_JOURNAL)
            | ((exec_mf as u64).min(FIELD_MASK) << SHIFT_EXEC_MF)
            | ((leg as u64) << SHIFT_LEG);
        FBW_DIAG[entry + NAME_SLOTS].store(flags, Ordering::Relaxed);
    }

    /// Generating the readers' keys from `LABELS` keeps every reader in
    /// step with the array, but cannot prove the array agrees with the slot
    /// CONSTANTS, which is what the bump sites actually index by. Both
    /// staying in step while `LABELS` shifts against
    /// `WALKS`/`MIDBODY_LATCH`/... would rename every tally on both backends
    /// at once. Bind each label to its own constant.
    ///
    /// Two entries deliberately break the mechanical `ESCAPE_*` ->
    /// `fbw_escape_*` reading — `ESCAPE_FORCE_BY_PORTAL` is
    /// `fbw_force_by_portal`, not `fbw_escape_force_by_portal` — which is why
    /// this is written out rather than derived from the constant names.
    #[cfg(test)]
    mod slot_labels {
        use super::*;

        #[test]
        fn each_label_sits_at_its_own_slot_constant() {
            let _test_gil = crate::TestGilGuard::acquire();
            let bindings = [
                (WALKS, "fbw_walks"),
                (ROLLED_BACK_WITH_EFFECTS, "fbw_rolled_back_with_effects"),
                (MIDBODY_LATCH, "fbw_midbody_latch"),
                (
                    MIDBODY_LATCH_NEW_UNJOURNALED,
                    "fbw_midbody_latch_new_unjournaled",
                ),
                (ESCAPE_PLAIN_FALLBACK, "fbw_escape_plain_fallback"),
                (
                    ESCAPE_PLAIN_FALLBACK_UNCLEAN,
                    "fbw_escape_plain_fallback_unclean",
                ),
                (ESCAPE_PORTAL_ONLY, "fbw_escape_portal_only"),
                (
                    ESCAPE_PUBLISHED_CALLEE_ONLY,
                    "fbw_escape_published_callee_only",
                ),
                (
                    ESCAPE_PORTAL_AND_PUBLISHED_CALLEE,
                    "fbw_escape_portal_and_published_callee",
                ),
                (ESCAPE_FORCE_BY_PORTAL, "fbw_force_by_portal"),
                (ESCAPE_FORCE_BY_CALLEE_ONLY, "fbw_force_by_callee_only"),
                (
                    STORE_JOURNAL_ROLLBACK_FAILED,
                    "fbw_store_journal_rollback_failed",
                ),
                (
                    BLACKHOLE_ADOPTED_SINGLE_FRAME,
                    "fbw_blackhole_adopted_single_frame",
                ),
                (
                    BLACKHOLE_ADOPTED_MULTI_FRAME,
                    "fbw_blackhole_adopted_multi_frame",
                ),
                (GATE_DECLINED_SHAPE, "gate_declined_shape"),
                (BRIDGE_EC_FROM_PORTAL_RED, "bridge_ec_from_portal_red"),
                (BRIDGE_EC_MISSING, "bridge_ec_missing"),
                (FORITER_ITEM_DROPPED, "fbw_foriter_item_dropped"),
            ];

            // Exhaustiveness: a slot added to `fbw_diag` grows `LABELS`
            // (rustc enforces that), but nothing would notice that its
            // constant went unbound here. Require the bound slots to be
            // exactly `0..RING_BASE`.
            let mut bound: Vec<usize> = bindings.iter().map(|&(slot, _)| slot).collect();
            bound.sort_unstable();
            assert_eq!(
                bound,
                (0..RING_BASE).collect::<Vec<_>>(),
                "the slot constants bound below are not exactly 0..RING_BASE — a \
                 new fbw_diag slot was added without binding its constant to its \
                 label here",
            );

            for (slot, expected) in bindings {
                assert_eq!(
                    LABELS[slot], expected,
                    "slot {slot} is named {:?} but the constant that indexes it \
                     means {expected:?}. A slot constant was inserted or \
                     renumbered without moving its entry in LABELS, so every \
                     bump from this slot on is reported under another slot's \
                     key — on BOTH backends at once.",
                    LABELS[slot],
                );
            }
        }
    }
}
