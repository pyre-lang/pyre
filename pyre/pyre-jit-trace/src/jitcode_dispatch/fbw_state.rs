//! Force-before-writeback (FBW) walker state: the mutable side channels
//! the tracer consults while deciding whether an opcode can be folded,
//! inlined, or must fall back to a residual call.
//!
//! **Parity:** pyre-specific — the FBW (full-body-walk) live tracer has no
//! `rpython/jit/metainterp/` file counterpart. PyPy's parity-faithful
//! `MIFrame` interpret loop lives in `majit-metainterp/pyjitpl.rs` and is
//! retired as the production path; this is walker-local state with no
//! upstream analogue.
//!
//! Relocated verbatim from `jitcode_dispatch/mod.rs`. Groups the
//! `PYRE_FBW_*` feature gates, the store / append / for-iter journals and
//! their rollback machinery, the executed-effect and residual counters,
//! the finish-payload channel, and the abort-resume carriers. These are
//! thread-local / walker-scoped helpers with no opcode dispatch of their
//! own; the dispatch arms in `mod.rs` call into them.

use super::*;

/// Recursion depth of a callee portal greenkey on the walk's framestack —
/// `_opimpl_recursive_call` counting the portal frames already on
/// `MetaInterp.framestack` before comparing against `max_unroll_recursion`.
///
/// Upstream compares the whole greenkey element-wise
/// (`gk[i].same_constant(greenboxes[i])`) over `(next_instr, is_being_profiled,
/// bytecode)` (`interp_jit.py` `PyPyJitDriver.greens`). This scan matches
/// `w_code` and `is_being_profiled`. `next_instr` is not stored because every
/// entry this scan can see carries `next_instr == 0`:
///
/// * `MIFrame.setup` assigns `greenkey` once and never updates it, so a
///   frame's greenkey stays its ENTRY greens however far its pc has since
///   advanced;
/// * every [`InlineFrame`] is pushed by `InlineFrameGuard::enter` at a callee
///   entry. Fresh forward calls carry that greenkey, while
///   `resume.rebuild_from_resumedata` calls `MetaInterp.newframe(jitcode)`
///   without one, so bridge-reconstructed frames are deliberately skipped.
///
/// The root frame is deliberately absent from this framestack, which is also
/// what upstream's greenkey compare achieves: the root's greenkey holds the
/// merge-point pc, so it fails `same_constant` against a call's `next_instr ==
/// 0` greens and is not counted either.
pub(crate) fn fbw_inline_recursion_count<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    w_code: usize,
    is_being_profiled: bool,
) -> usize {
    inline_recursion_count(&ctx.session.borrow().framestack, w_code, is_being_profiled)
}

fn inline_recursion_count(frames: &[InlineFrame], w_code: usize, is_being_profiled: bool) -> usize {
    frames
        .iter()
        .filter(|frame| {
            frame.recursion_greenkey
                && frame.w_code == w_code
                && frame.is_being_profiled == is_being_profiled
        })
        .count()
}

#[cfg(test)]
mod recursion_depth_policy_tests {
    use super::*;

    fn frame(w_code: usize, recursion_greenkey: bool) -> InlineFrame {
        frame_profiled(w_code, false, recursion_greenkey)
    }

    fn frame_profiled(
        w_code: usize,
        is_being_profiled: bool,
        recursion_greenkey: bool,
    ) -> InlineFrame {
        InlineFrame {
            is_portal: false,
            w_code,
            is_being_profiled,
            recursion_greenkey,
            call_id: 0,
            debug_merge_point_py_pc: None,
            parents: Vec::new(),
            entry_executed_effects: 0,
            entry_heap_writing_effects: 0,
            entry_journal_mark: fbw_effect_journal_mark(),
            helper_resume: HelperResume::Section,
            helper_call_entry: HelperCallEntry::Unavailable,
            helper_entry_array_len: None,
            entry_trace_index: 0,
            live: None,
        }
    }

    #[test]
    fn resumed_frames_without_greenkeys_do_not_count_as_recursive_unrolls() {
        let _test_gil = crate::TestGilGuard::acquire();
        let frames = [frame(42, true), frame(42, false), frame(7, true)];
        assert_eq!(inline_recursion_count(&frames, 42, false), 1);
    }

    #[test]
    fn value_returning_leaf_under_selfrec_unroll_is_perform_call() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Ambient duplicate `w_code` (the rec/step unroll) plus a new
        // callable: `_opimpl_recursive_call` counts the new portal at 0,
        // so `perform_call` admits it. There is no total-framestack cap.
        let frames = [frame(7, true), frame(7, true), frame(9, false)];
        assert_eq!(inline_recursion_count(&frames, 7, false), 2);
        assert_eq!(inline_recursion_count(&frames, 9, false), 0);
    }

    #[test]
    fn distinct_eight_deep_chain_is_not_refused_by_depth() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `_opimpl_recursive_call` counts same-portal greenkeys only.
        // Eight distinct callees each contribute 1, so none hits
        // `max_unroll_recursion` (default 7), and there is no second
        // total-framestack cap that would refuse depth 8.
        let frames: Vec<_> = (1..=8).map(|i| frame(i, true)).collect();
        for i in 1..=8 {
            assert_eq!(inline_recursion_count(&frames, i, false), 1);
        }
    }

    #[test]
    fn profiled_and_unprofiled_same_code_are_distinct_greenkeys() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `PyPyJitDriver.greens` includes `is_being_profiled`;
        // `_opimpl_recursive_call` `same_constant` treats the two keys as
        // different portals, so they do not share an unroll count.
        let frames = [
            frame_profiled(42, false, true),
            frame_profiled(42, true, true),
        ];
        assert_eq!(inline_recursion_count(&frames, 42, false), 1);
        assert_eq!(inline_recursion_count(&frames, 42, true), 1);
    }
}

/// The innermost inline level's strict-fold frame register (`u16::MAX` when
/// inactive / no inline level).
pub(crate) fn fbw_strict_fold_frame_reg<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>) -> u16 {
    ctx.frame_state
        .borrow()
        .callee_shadow
        .as_ref()
        .map_or(u16::MAX, |shadow| shadow.fold_frame_reg)
}

thread_local! {
    /// Discriminates a top-level [`DispatchOutcome::Terminate`] payload:
    /// `true` when it is an uncaught raise (`fbw_terminate_with_raise`),
    /// so [`crate::trace::full_body_walk_trace`] builds a
    /// `TraceAction::Finish { exit_with_exception: true }`
    /// (`compile_exit_frame_with_exception`) rather than a value-return
    /// FINISH.  A dedicated flag rather than the `FBW_FINISH_CONCRETE::Raise`
    /// marker because the latter is null-guarded for GC-rooting and so is
    /// absent when the raised exception has no concrete Ref.  Reset at the
    /// start of every walk.
    static FBW_FINISH_IS_EXCEPTION: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };

    /// The terminal disposition a top-level walk produced, set for a
    /// loop-free portal exit (`DispatchOutcome::Terminate`).  Unlike
    /// the symbolic `OpRef` the compile consumer records into the trace,
    /// this holds the value the walk *concretely* computed.
    ///
    /// A function trace that fully unrolls to `done_with_this_frame`
    /// executed every residual call concretely (consuming side-effecting
    /// callees like a tokenizer's `get`), so re-running the freshly
    /// compiled trace for the SAME invocation (`ContinueRunningNormally`)
    /// would re-read the already-mutated heap and deopt.  The portal
    /// instead returns this captured value directly (no replay); the
    /// compiled trace serves only subsequent invocations.  See the
    /// consume site in `eval.rs` (`maybe_compile_and_run` portal exit).
    ///
    /// `ConcreteValue::Ref` payloads hold a nursery-resident object across
    /// the post-walk compile (which allocates), so the slot is GC-rooted
    /// via [`fbw_finish_concrete_root_walker`].  `None` for ungated /
    /// loop-closing / float (no concrete float shadow bank) walks → the
    /// portal degrades to the legacy `ContinueRunningNormally` replay.
    ///
    /// This root exists because of the *outliving*, not because a walk-time
    /// concrete is otherwise unrooted.  Every value the walk computes is
    /// stamped onto its frontend op (`set_opref_concrete` →
    /// `history.py` `*FrontendOp(pos, value)`), and
    /// `MetaInterp::walk_active_trace_refs` forwards every recorder
    /// `Op`/`InputArg` `value` cell holding a `Value::Ref` — so for the
    /// duration of the walk the recorder IS the root set.  The compile path
    /// then does `self.tracing.take()`, dropping that recorder while this
    /// stash is still live, which is exactly the window no op-graph slot
    /// covers.  A walk-scoped side list of the same values would be a second
    /// source of truth for a window the op graph already owns.
    static FBW_FINISH_CONCRETE: std::cell::Cell<Option<FinishConcrete>> =
        const { std::cell::Cell::new(None) };

    /// `(frame, last_instr_before)` for the concrete half of
    /// [`fbw_publish_exit_last_instr`], so a walk that does not commit can put
    /// the field back.
    ///
    /// The publish fires when the walk reaches the exit; whether that exit is
    /// kept is decided afterwards, in the walk-end epilogue.  A declined walk
    /// returns to a replay that resumes the frame from the pre-walk state, and
    /// `last_instr` is exactly what that resume reads
    /// (`PyFrame::next_instr` = `last_instr + 1`), so an exit coordinate left
    /// behind would restart the frame PAST its own return or raise.  The
    /// recorded `setfield_vable_i` half needs no undo — it only reaches a frame
    /// on a compiled run.
    ///
    /// Only the first publish of a walk is recorded PER FRAME, so the restore
    /// targets the value each frame carried when the walk began rather than an
    /// intermediate one.  More than one frame can be displaced in a walk — the
    /// recording frame's per-opcode publication, and the portal frame's
    /// coordinate when a positive-depth `_getframe` fold lands on it — so this
    /// holds one entry each rather than one entry overall.  Cleared with the
    /// store journal at the start of every walk.
    static FBW_EXIT_LAST_INSTR_UNDO: std::cell::RefCell<Vec<(usize, isize)>> =
        const { std::cell::RefCell::new(Vec::new()) };

    /// The `locals_cells_stack_w` image a walk-time `f_locals` fold displaced,
    /// per frame it mirrored into.
    ///
    /// The fold answers `frame.f_locals` by writing the virtualizable shadow
    /// into the live array so the `FrameLocalsProxy` it hands out reads current
    /// values (`virtualizable.py write_boxes`, which `pyframe.py fast2locals`
    /// reaches through `force`).  That write lands whether or not the walk
    /// commits, and a walk that does not commit replays the frame from its
    /// pre-walk instruction — the replay would then re-derive these locals on
    /// top of walk-time values instead of the ones the frame entered with.
    ///
    /// Kept separate from the residual force's `ESCAPE_FLUSH_UNDO` even though
    /// both snapshot the same array: that capture is consumed by the tail
    /// restore in `try_execute_residual_call_via_executor_inner`, which runs after
    /// EVERY non-forcing residual, so a mirror recorded there would be reverted
    /// by the next call in the same walk.  This one is consumed only by the
    /// walk-end legs, beside [`fbw_exit_last_instr_rollback`].
    ///
    /// First write per frame wins, for the same reason as the coordinate undo
    /// above.  Rolled back AFTER `restore_escape_flush_undo`, so where both are
    /// armed for one frame the older (pre-fold) image is the one that stands.
    static FBW_LOCALS_MIRROR_UNDO: std::cell::RefCell<Vec<FbwLocalsMirrorUndo>> =
        const { std::cell::RefCell::new(Vec::new()) };

    /// `(frame, valuestackdepth_before)` for the walk-time stores that sync a
    /// live frame's operand-stack depth.
    ///
    /// The sibling of [`FBW_EXIT_LAST_INSTR_UNDO`], and armed for the same
    /// reason: `store_live_frame_static_int` writes field 2 straight into the
    /// concrete frame, so a walk that does not commit leaves the depth the walk
    /// modelled rather than the depth the frame entered with.  It stayed
    /// unjournalled while every frame that field was written on was one the
    /// walk had CREATED — a fresh callee frame a decline simply discards.  A
    /// resumed generator's frame is not fresh: it is the durable frame the
    /// generator will next be resumed from, so its depth has to come back with
    /// `last_instr` and the locals image.
    ///
    /// First write per frame wins, as with both siblings.
    static FBW_FRAME_VSD_UNDO: std::cell::RefCell<Vec<(usize, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };

    /// Armed by the bridge tracer (`call_jit::trace_and_compile_from_bridge`)
    /// before a guard-failure walk.  When
    /// set, the `run_perfn_walk` epilogue lets a bridge `Terminate` walk keep
    /// the no-replay shortcut — commit the store journal and keep the
    /// finish-concrete stash — so the caller hands the captured result forward
    /// as `DoneWithThisFrame` instead of rewinding to the guard pc and
    /// re-interpreting the region (which would double every eagerly executed
    /// residual side effect, #177).  Only the bridge tracer sets it, and only
    /// for that attempt; the general guard path consumes the
    /// kept stash as a terminal `BridgeResolution`, and the CALL_ASSEMBLER
    /// callback hands it to its back-to-back blackhole hook, so a committed
    /// journal never strands into a guard-state re-run.  Cleared after
    /// every bridge walk.
    static FBW_BRIDGE_NOREPLAY_ARMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

    /// Set when this walk concretely executed a residual call that is not
    /// provably side-effect-free. Such a residual may have committed a heap
    /// effect outside the FBW journals; later exit handling must not replay it.
    static FBW_EXECUTED_NONPURE_RESIDUAL: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Arm/disarm the bridge `Terminate` no-replay shortcut for the next walk
/// (see [`FBW_BRIDGE_NOREPLAY_ARMED`]).  The bridge tracer sets it before
/// the walk and clears it after.
pub fn fbw_bridge_noreplay_arm(armed: bool) {
    FBW_BRIDGE_NOREPLAY_ARMED.with(|c| c.set(armed));
}

/// Whether the bridge `Terminate` no-replay shortcut is armed for the
/// current walk (read by the `run_perfn_walk` epilogue predicate).
pub(crate) fn fbw_bridge_noreplay_armed() -> bool {
    FBW_BRIDGE_NOREPLAY_ARMED.with(|c| c.get())
}

/// Record that the current walk concretely executed a residual which could
/// have committed non-journaled heap state.
pub(crate) fn fbw_mark_executed_nonpure_residual() {
    FBW_EXECUTED_NONPURE_RESIDUAL.with(|c| c.set(true));
}

/// Clear the executed-residual latch at a walk boundary.
pub(crate) fn fbw_executed_nonpure_residual_reset() {
    FBW_EXECUTED_NONPURE_RESIDUAL.with(|c| c.set(false));
}

/// Whether `PYRE_FBW_DEBUG_ABORT` is set.  When on, `full_body_walk_trace`
/// prints the structured reason (the `DispatchError` variant or the
/// non-loop-closing `DispatchOutcome`) for every walk that maps to
/// `TraceAction::Abort` / `AbortPermanent`.  The metainterp's own
/// "abort trace at key={} (permanent={})" log (`pyjitpl.rs`) only
/// reports the key and permanence; the walker-side reason is otherwise
/// swallowed.  Default OFF → no output, zero production effect.
pub fn fbw_debug_abort_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PYRE_FBW_DEBUG_ABORT").is_some())
}

/// Clear any stashed Finish payload before a walk begins.  Also clears the
/// concrete-return cell so a stale value from a prior aborted walk cannot leak
/// into this one.
pub(crate) fn fbw_finish_payload_reset() {
    FBW_FINISH_IS_EXCEPTION.with(|c| c.set(false));
    FBW_FINISH_CONCRETE.with(|c| c.set(None));
}

/// Stash the concrete return value of a top-level value-returning
/// `*_return` arm (see [`FBW_FINISH_CONCRETE`]).
pub(crate) fn fbw_finish_concrete_set(value: ConcreteValue) {
    FBW_FINISH_CONCRETE.with(|c| c.set(Some(FinishConcrete::Return(value))));
}

/// Stash the concrete exception object of a top-level uncaught raise.
pub(crate) fn fbw_finish_raise_set(value: ConcreteValue) {
    FBW_FINISH_CONCRETE.with(|c| c.set(Some(FinishConcrete::Raise(value))));
}

/// Peek at the stashed terminal disposition without consuming it (the
/// `run_perfn_walk` epilogue uses this to decide whether to commit the
/// store journal and keep the no-replay shortcut; the CALL_ASSEMBLER
/// bridge callback uses it to leave a kept stash in its rooted cell for
/// the back-to-back blackhole hook).
pub fn fbw_finish_concrete_peek() -> Option<FinishConcrete> {
    FBW_FINISH_CONCRETE.with(|c| c.get())
}

/// Clear the stashed terminal disposition.  The `run_perfn_walk`
/// epilogue calls this when the no-replay shortcut is declined (not a
/// `Terminate` walk, or an unjournaled effect only the replay applies) so
/// the portal degrades to `ContinueRunningNormally`; the CALL_ASSEMBLER
/// blackhole hook calls it so a kept stash that cannot be consumed does
/// not leak into a later portal take.
pub fn fbw_finish_concrete_reset() {
    FBW_FINISH_CONCRETE.with(|c| c.set(None));
}

/// Consume the stashed terminal disposition at the portal exit.
pub fn fbw_finish_concrete_take() -> Option<FinishConcrete> {
    FBW_FINISH_CONCRETE.with(|c| c.take())
}

/// `framework.py root_walker.walk_roots` parity for the concrete terminal
/// value: a `Ref` payload holds a nursery-resident object across the
/// post-walk compile (which allocates and may trigger a minor collection
/// that moves nursery objects), so the slot is forwarded as a root.
/// Registered once via `register_extra_root_walker` at JIT init, mirroring
/// [`fbw_store_journal_root_walker`].
pub fn fbw_finish_concrete_root_walker(visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    let data = capture_fbw_finish_concrete_root_area();
    unsafe { fbw_finish_concrete_root_walker_area(data, visitor) };
}

pub fn capture_fbw_finish_concrete_root_area() -> *const () {
    FBW_FINISH_CONCRETE.with(|value| value as *const _ as *const ())
}

/// Record that `op` is a walker-built inline exception (construction fold).
pub(crate) fn fbw_built_exc_insert(op: OpRef) {
    FBW_BUILT_EXC.with(|s| {
        s.borrow_mut().insert(op);
    });
}

/// Consume (remove) `op` from the walker-built-exception set.  Returns
/// `true` if it was present — i.e. the raised value was built inline by
/// [`try_walker_trace_exception_new`].  Removed (not just read) so a
/// second raise of the same object (whose `w_context` is now stamped)
/// takes the residual path. This set tracks symbolic freshness only; the
/// exception's concrete value remains attached to its recorder box.
pub(crate) fn fbw_built_exc_take(op: OpRef) -> bool {
    FBW_BUILT_EXC.with(|s| s.borrow_mut().remove(&op))
}

/// Record that a raise lowering already emitted the `__context__` chaining for
/// `op`, so the in-trace catch compensation leaves it alone.
pub(crate) fn fbw_context_chained_insert(op: OpRef) {
    FBW_CONTEXT_CHAINED.with(|s| {
        s.borrow_mut().insert(op);
    });
}

/// Whether a raise lowering already chained `op`'s `__context__`.
///
/// Read, never consumed: the handler that catches the exception is downstream
/// of the raise in the same trace, and a second stamp there would both
/// duplicate the store and hand the exception to a call — forcing the
/// allocation the optimizer had folded away.
pub(crate) fn fbw_context_chained_contains(op: OpRef) -> bool {
    FBW_CONTEXT_CHAINED.with(|s| s.borrow().contains(&op))
}

/// Whether any already-chained box satisfies `pred`.
///
/// `from_exc_object` wraps a folded instance in a new PyError carrier, and
/// the catch-side compensation then unwraps that carrier to a fresh
/// GetfieldGcR box. Exact OpRef match misses both, so the compensation
/// must also look at boxes that name the same concrete instance.
pub(crate) fn fbw_context_chained_any(mut pred: impl FnMut(OpRef) -> bool) -> bool {
    FBW_CONTEXT_CHAINED.with(|s| s.borrow().iter().copied().any(&mut pred))
}

/// Clear the store journal and residual-call census before a walk begins.
pub fn fbw_store_journal_reset() {
    FBW_STORE_JOURNAL.with(|j| j.borrow_mut().clear());
    FBW_LIST_EFFECT_JOURNAL.with(|j| j.borrow_mut().clear());
    FBW_APPEND_PROMOTE_JOURNAL.with(|j| j.borrow_mut().clear());
    FBW_CELL_STORE_JOURNAL.with(|j| j.borrow_mut().clear());
    FBW_NAMESPACE_STORE_JOURNAL.with(|j| j.borrow_mut().clear());
    FBW_NAMESPACE_STORE_ROLLED_BACK.with(|c| c.set(false));
    FBW_SYS_EXC_JOURNAL.with(|j| j.borrow_mut().clear());
    FBW_TRACEBACK_STORE_JOURNAL.with(|j| j.borrow_mut().clear());
    FBW_UNJOURNALED_VALUE_UNAVAILABLE.with(|c| c.set(0));
    FBW_UNJOURNALED_SYMBOLIC.with(|c| c.set(0));
    FBW_EXECUTED_RESIDUAL_VOID.with(|c| c.set(0));
    FBW_EXECUTED_RESIDUAL_MAYFORCE.with(|c| c.set(0));
    FBW_EXECUTED_RESIDUAL_PLAIN.with(|c| c.set(0));
    // gh#467: reset the executed-effect odometer and any stale
    // forward-flush carrier a prior aborted walk latched.
    FBW_EXECUTED_EFFECT_COUNT.with(|c| c.set(0));
    FBW_HEAP_WRITING_EFFECT_COUNT.with(|c| c.set(0));
    FBW_STRUCTURAL_ABORT_OPCODE_EFFECTS.with(|c| c.set(None));
    FBW_ABORT_CALL_RESUME.with(|c| *c.borrow_mut() = None);
    // #57 Option C: drop any in-flight FOR_ITER items a prior aborted walk
    // left undelivered (its live frame already consumed the delivery), so a
    // stale item cannot be re-delivered by this walk's abort.  This also
    // clears the per-entry body-effect signal so a prior walk's committed
    // mutation cannot block this walk's delivery.
    FBW_FORITER_INFLIGHT.with(|c| c.borrow_mut().clear());
    // ...and with them the census key a take parked for a deliver site that
    // never reported, so the next walk's outcome cannot land on that row.
    FORITER_INFLIGHT_PENDING.with(|slot| slot.set(None));
    // Drop any inline-built-exception OpRef keys a
    // prior aborted walk recorded, so they cannot match a same-numbered
    // OpRef minted by this walk's recorder.
    FBW_BUILT_EXC.with(|s| s.borrow_mut().clear());
    FBW_CONTEXT_CHAINED.with(|s| s.borrow_mut().clear());
    FBW_EXIT_LAST_INSTR_UNDO.with(|c| c.borrow_mut().clear());
    FBW_LOCALS_MIRROR_UNDO.with(|c| c.borrow_mut().clear());
    FBW_FRAME_VSD_UNDO.with(|c| c.borrow_mut().clear());
}

/// Walk-local TLS stacked while a nested `compile_and_run_once` runs.
/// Owner is the outer MetaInterp attempt; parked on `PARKED_WALK_TLS_STACK`
/// (a GC root area) and restored after the inner attempt finishes.
pub struct ParkedWalkTls {
    store_journal: Vec<[pyre_object::PyObjectRef; 3]>,
    list_effect_journal: Vec<super::FbwListEffect>,
    append_promote_journal: Vec<pyre_object::PyObjectRef>,
    cell_store_journal: Vec<super::FbwCellStore>,
    namespace_store_journal: Vec<super::FbwNamespaceStore>,
    namespace_store_rolled_back: bool,
    sys_exc_journal: Vec<pyre_object::PyObjectRef>,
    traceback_store_journal: Vec<(pyre_object::PyObjectRef, pyre_object::PyObjectRef)>,
    foriter_inflight: Vec<super::InflightForiter>,
    bridge_iter_journal: Vec<super::BridgeIterJournalEntry>,
    executed_nonpure_residual: bool,
    unjournaled_value_unavailable: usize,
    unjournaled_symbolic: usize,
    executed_residual_void: u32,
    executed_residual_mayforce: u32,
    executed_residual_plain: u32,
    executed_effect_count: usize,
    heap_writing_effect_count: usize,
    structural_abort_opcode_effects: Option<(usize, usize)>,
    abort_call_resume: Option<super::InlineAbortCarrier>,
    built_exc: std::collections::HashSet<OpRef>,
    context_chained: std::collections::HashSet<OpRef>,
    exit_last_instr_undo: Vec<(usize, isize)>,
    locals_mirror_undo: Vec<FbwLocalsMirrorUndo>,
    frame_vsd_undo: Vec<(usize, usize)>,
    finish_is_exception: bool,
    finish_concrete: Option<FinishConcrete>,
    // `warmstate.py bound_reached` gives a nested run a fresh MetaInterp;
    // it cannot disarm the outer `interpret()`'s terminal handoff. Keep this
    // with the finish concrete it governs, rather than letting the nested
    // bridge's final disarm force replay of the outer walk's residuals.
    bridge_noreplay_armed: bool,
    foriter_inflight_pending: Option<(usize, usize)>,
    // Nested `compile_and_run_once` (`warmstate.py bound_reached` builds a
    // fresh MetaInterp). The inner `discard_escape_flush_undo` /
    // `reset_unflushed_escaped_callee` start that attempt clean; these
    // hold the outer capture until `restore_walk_tls`.
    escape_flush_undo: Option<super::EscapeFlushUndo>,
    escape_flush_undo_pending: bool,
    unflushed_escaped_callee: usize,
    inline_frame: super::residual_call::ParkedInlineFrameTls,
    /// Raw pointer to the outer `SubWalkExchange`. Not a GC edge; the
    /// visitor in `walk_parked_walk_tls_stack` must not follow it.
    subwalk_driver: *mut (),
}

thread_local! {
    /// Outer-walk journals stacked while a nested `compile_and_run_once` runs.
    /// `park_walk_tls` moves refs out of the registered FBW_* root areas, so
    /// this stack is the collector-visible owner until `restore_walk_tls`.
    /// The extra area captures this cell's address at registration so a
    /// collecting thread walks the owner's parked entries, not its own TLS.
    static PARKED_WALK_TLS_STACK: std::cell::RefCell<Vec<ParkedWalkTls>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Address of this mutator's parked-journal stack, captured into the extra
/// area at registration so a collecting thread walks the owner.
pub(crate) fn parked_walk_tls_stack_cell_ptr() -> *const std::cell::RefCell<Vec<ParkedWalkTls>> {
    PARKED_WALK_TLS_STACK.with(|s| s as *const _)
}

/// Take the current walk's journals and escape-flush undo so a nested
/// trace starts clean. `fbw_store_journal_reset` / `discard_escape_flush_undo`
/// would otherwise clear the outer attempt (`warmstate.py bound_reached`
/// builds a fresh MetaInterp).
pub fn park_walk_tls() {
    let parked = ParkedWalkTls {
        store_journal: super::FBW_STORE_JOURNAL.with(|j| std::mem::take(&mut *j.borrow_mut())),
        list_effect_journal: super::FBW_LIST_EFFECT_JOURNAL
            .with(|j| std::mem::take(&mut *j.borrow_mut())),
        append_promote_journal: super::FBW_APPEND_PROMOTE_JOURNAL
            .with(|j| std::mem::take(&mut *j.borrow_mut())),
        cell_store_journal: super::FBW_CELL_STORE_JOURNAL
            .with(|j| std::mem::take(&mut *j.borrow_mut())),
        namespace_store_journal: super::FBW_NAMESPACE_STORE_JOURNAL
            .with(|j| std::mem::take(&mut *j.borrow_mut())),
        namespace_store_rolled_back: super::FBW_NAMESPACE_STORE_ROLLED_BACK
            .with(|c| c.replace(false)),
        sys_exc_journal: super::FBW_SYS_EXC_JOURNAL.with(|j| std::mem::take(&mut *j.borrow_mut())),
        traceback_store_journal: super::FBW_TRACEBACK_STORE_JOURNAL
            .with(|j| std::mem::take(&mut *j.borrow_mut())),
        foriter_inflight: super::FBW_FORITER_INFLIGHT
            .with(|j| std::mem::take(&mut *j.borrow_mut())),
        bridge_iter_journal: super::FBW_BRIDGE_ITER_JOURNAL
            .with(|j| std::mem::take(&mut *j.borrow_mut())),
        executed_nonpure_residual: FBW_EXECUTED_NONPURE_RESIDUAL.with(|c| c.replace(false)),
        unjournaled_value_unavailable: super::FBW_UNJOURNALED_VALUE_UNAVAILABLE
            .with(|c| c.replace(0)),
        unjournaled_symbolic: super::FBW_UNJOURNALED_SYMBOLIC.with(|c| c.replace(0)),
        executed_residual_void: super::FBW_EXECUTED_RESIDUAL_VOID.with(|c| c.replace(0)),
        executed_residual_mayforce: super::FBW_EXECUTED_RESIDUAL_MAYFORCE.with(|c| c.replace(0)),
        executed_residual_plain: super::FBW_EXECUTED_RESIDUAL_PLAIN.with(|c| c.replace(0)),
        executed_effect_count: super::FBW_EXECUTED_EFFECT_COUNT.with(|c| c.replace(0)),
        heap_writing_effect_count: super::FBW_HEAP_WRITING_EFFECT_COUNT.with(|c| c.replace(0)),
        structural_abort_opcode_effects: super::FBW_STRUCTURAL_ABORT_OPCODE_EFFECTS
            .with(|c| c.take()),
        abort_call_resume: super::FBW_ABORT_CALL_RESUME.with(|c| c.borrow_mut().take()),
        built_exc: FBW_BUILT_EXC.with(|s| std::mem::take(&mut *s.borrow_mut())),
        context_chained: FBW_CONTEXT_CHAINED.with(|s| std::mem::take(&mut *s.borrow_mut())),
        exit_last_instr_undo: FBW_EXIT_LAST_INSTR_UNDO
            .with(|c| std::mem::take(&mut *c.borrow_mut())),
        locals_mirror_undo: FBW_LOCALS_MIRROR_UNDO.with(|c| std::mem::take(&mut *c.borrow_mut())),
        frame_vsd_undo: FBW_FRAME_VSD_UNDO.with(|c| std::mem::take(&mut *c.borrow_mut())),
        finish_is_exception: FBW_FINISH_IS_EXCEPTION.with(|c| c.replace(false)),
        finish_concrete: FBW_FINISH_CONCRETE.with(|c| c.take()),
        bridge_noreplay_armed: FBW_BRIDGE_NOREPLAY_ARMED.with(|c| c.replace(false)),
        foriter_inflight_pending: FORITER_INFLIGHT_PENDING.with(|c| c.take()),
        escape_flush_undo: super::ESCAPE_FLUSH_UNDO.with(|c| c.borrow_mut().take()),
        escape_flush_undo_pending: super::ESCAPE_FLUSH_UNDO_PENDING.with(|c| c.replace(false)),
        unflushed_escaped_callee: super::UNFLUSHED_ESCAPED_CALLEE.with(|c| c.replace(0)),
        inline_frame: super::residual_call::take_inline_frame_tls(),
        // Nested attempt gets its own sub-walk driver, as `bound_reached`
        // gives it its own MetaInterp and framestack; the outer `SubWalkDriver`
        // stays on the outer Rust stack.
        subwalk_driver: super::take_subwalk_driver(),
    };
    PARKED_WALK_TLS_STACK.with(|s| s.borrow_mut().push(parked));
}

/// Put the outer attempt's journals and escape-flush undo back after the nested run.
pub fn restore_walk_tls() {
    let Some(parked) = PARKED_WALK_TLS_STACK.with(|s| s.borrow_mut().pop()) else {
        return;
    };
    super::FBW_STORE_JOURNAL.with(|j| *j.borrow_mut() = parked.store_journal);
    super::FBW_LIST_EFFECT_JOURNAL.with(|j| *j.borrow_mut() = parked.list_effect_journal);
    super::FBW_APPEND_PROMOTE_JOURNAL.with(|j| *j.borrow_mut() = parked.append_promote_journal);
    super::FBW_CELL_STORE_JOURNAL.with(|j| *j.borrow_mut() = parked.cell_store_journal);
    super::FBW_NAMESPACE_STORE_JOURNAL.with(|j| *j.borrow_mut() = parked.namespace_store_journal);
    super::FBW_NAMESPACE_STORE_ROLLED_BACK.with(|c| c.set(parked.namespace_store_rolled_back));
    super::FBW_SYS_EXC_JOURNAL.with(|j| *j.borrow_mut() = parked.sys_exc_journal);
    super::FBW_TRACEBACK_STORE_JOURNAL.with(|j| *j.borrow_mut() = parked.traceback_store_journal);
    super::FBW_FORITER_INFLIGHT.with(|j| *j.borrow_mut() = parked.foriter_inflight);
    super::FBW_BRIDGE_ITER_JOURNAL.with(|j| *j.borrow_mut() = parked.bridge_iter_journal);
    FBW_EXECUTED_NONPURE_RESIDUAL.with(|c| c.set(parked.executed_nonpure_residual));
    super::FBW_UNJOURNALED_VALUE_UNAVAILABLE.with(|c| c.set(parked.unjournaled_value_unavailable));
    super::FBW_UNJOURNALED_SYMBOLIC.with(|c| c.set(parked.unjournaled_symbolic));
    super::FBW_EXECUTED_RESIDUAL_VOID.with(|c| c.set(parked.executed_residual_void));
    super::FBW_EXECUTED_RESIDUAL_MAYFORCE.with(|c| c.set(parked.executed_residual_mayforce));
    super::FBW_EXECUTED_RESIDUAL_PLAIN.with(|c| c.set(parked.executed_residual_plain));
    super::FBW_EXECUTED_EFFECT_COUNT.with(|c| c.set(parked.executed_effect_count));
    super::FBW_HEAP_WRITING_EFFECT_COUNT.with(|c| c.set(parked.heap_writing_effect_count));
    super::FBW_STRUCTURAL_ABORT_OPCODE_EFFECTS
        .with(|c| c.set(parked.structural_abort_opcode_effects));
    super::FBW_ABORT_CALL_RESUME.with(|c| *c.borrow_mut() = parked.abort_call_resume);
    FBW_BUILT_EXC.with(|s| *s.borrow_mut() = parked.built_exc);
    FBW_CONTEXT_CHAINED.with(|s| *s.borrow_mut() = parked.context_chained);
    FBW_EXIT_LAST_INSTR_UNDO.with(|c| *c.borrow_mut() = parked.exit_last_instr_undo);
    FBW_LOCALS_MIRROR_UNDO.with(|c| *c.borrow_mut() = parked.locals_mirror_undo);
    FBW_FRAME_VSD_UNDO.with(|c| *c.borrow_mut() = parked.frame_vsd_undo);
    FBW_FINISH_IS_EXCEPTION.with(|c| c.set(parked.finish_is_exception));
    FBW_FINISH_CONCRETE.with(|c| c.set(parked.finish_concrete));
    FBW_BRIDGE_NOREPLAY_ARMED.with(|c| c.set(parked.bridge_noreplay_armed));
    FORITER_INFLIGHT_PENDING.with(|c| c.set(parked.foriter_inflight_pending));
    super::ESCAPE_FLUSH_UNDO.with(|c| *c.borrow_mut() = parked.escape_flush_undo);
    super::ESCAPE_FLUSH_UNDO_PENDING.with(|c| c.set(parked.escape_flush_undo_pending));
    super::UNFLUSHED_ESCAPED_CALLEE.with(|c| c.set(parked.unflushed_escaped_callee));
    super::residual_call::restore_inline_frame_tls(parked.inline_frame);
    super::set_subwalk_driver(parked.subwalk_driver);
}

pub(crate) fn visit_inflight_foriter(
    entry: &mut super::InflightForiter,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    visit_pyobject_ref(&mut entry.item, visitor);
}

pub(crate) fn visit_pyobject_ref(
    slot: &mut pyre_object::PyObjectRef,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    if slot.is_null() {
        return;
    }
    visitor(unsafe { &mut *(slot as *mut pyre_object::PyObjectRef).cast() });
}

pub(crate) fn visit_managed_addr(slot: &mut usize, visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    super::residual_call::visit_raw_gc_addr(slot, visitor);
}

fn walk_parked_abort_resume(
    carrier: &mut super::InlineAbortCarrier,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    let super::InlineAbortCarrier::MidBody(payload) = carrier;
    visit_pyobject_ref(&mut payload.w_code, visitor);
    visit_pyobject_ref(&mut payload.w_globals, visitor);
    visit_pyobject_ref(&mut payload.return_value, visitor);
    visit_pyobject_ref(&mut payload.constructor_instance, visitor);
    for slot in payload.live_locals.iter_mut().flatten() {
        if let ConcreteValue::Ref(value) = slot {
            visit_pyobject_ref(value, visitor);
        }
    }
    for slot in &mut payload.live_stack {
        if let ConcreteValue::Ref(value) = slot {
            visit_pyobject_ref(value, visitor);
        }
    }
}

/// Forward refs in parked outer-walk journals while a nested trace runs.
///
/// `parked_stack` is the owner's cell captured into the extra area at
/// registration. Resolving TLS on the collecting thread would miss a
/// quiesced mutator's parked journals (`rthread.py` `_trace_tlref`).
pub(crate) fn walk_parked_walk_tls_stack(
    parked_stack: *const std::cell::RefCell<Vec<ParkedWalkTls>>,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    // SAFETY: the owner is either synchronously collecting or STW-quiesced;
    // the pointer is the one published in `FbwStoreJournalRootArea`.
    let parked_cell = unsafe { &*parked_stack };
    let stack = unsafe { &mut *parked_cell.as_ptr() };
    for parked in stack.iter_mut() {
        for triple in &mut parked.store_journal {
            for slot in triple {
                visit_pyobject_ref(slot, visitor);
            }
        }
        for effect in &mut parked.list_effect_journal {
            match effect {
                super::FbwListEffect::Append { list, .. } => {
                    visit_pyobject_ref(list, visitor);
                }
                super::FbwListEffect::PopEnd { list, w_item, .. } => {
                    visit_pyobject_ref(list, visitor);
                    visit_pyobject_ref(w_item, visitor);
                }
            }
        }
        for list in &mut parked.append_promote_journal {
            visit_pyobject_ref(list, visitor);
        }
        for entry in &mut parked.cell_store_journal {
            match entry {
                super::FbwCellStore::Int { cell, .. } => visit_pyobject_ref(cell, visitor),
                super::FbwCellStore::Obj { cell, before } => {
                    visit_pyobject_ref(cell, visitor);
                    visit_pyobject_ref(before, visitor);
                }
                super::FbwCellStore::Gc {
                    obj,
                    before,
                    managed,
                    ..
                } => {
                    if *managed {
                        visit_pyobject_ref(obj, visitor);
                    }
                    if let Value::Ref(before) = before
                        && before.0 != 0
                    {
                        visitor(before);
                    }
                }
            }
        }
        for entry in &mut parked.namespace_store_journal {
            visit_pyobject_ref(&mut entry.namespace, visitor);
            visit_pyobject_ref(&mut entry.name, visitor);
            visit_pyobject_ref(&mut entry.displaced, visitor);
            // Active walker at `mod.rs` `walk_fbw_store_journal_area`
            // forwards `written` so a STORE_SUBSCR rollback still
            // compares by identity after a nested-trace collection
            // (`history.py` RefFrontendOp).
            if let Some(written) = entry.written.as_mut() {
                visit_pyobject_ref(written, visitor);
            }
        }
        for displaced in &mut parked.sys_exc_journal {
            visit_pyobject_ref(displaced, visitor);
        }
        for (exception, node) in &mut parked.traceback_store_journal {
            visit_pyobject_ref(exception, visitor);
            visit_pyobject_ref(node, visitor);
        }
        for entry in &mut parked.foriter_inflight {
            visit_inflight_foriter(entry, visitor);
        }
        for entry in &mut parked.bridge_iter_journal {
            match entry {
                super::BridgeIterJournalEntry::Range { iter, .. } => {
                    visit_pyobject_ref(iter, visitor);
                }
                super::BridgeIterJournalEntry::Cursor { iter, pre_seq, .. } => {
                    visit_pyobject_ref(iter, visitor);
                    visit_pyobject_ref(pre_seq, visitor);
                }
            }
        }
        if let Some(carrier) = parked.abort_call_resume.as_mut() {
            walk_parked_abort_resume(carrier, visitor);
        }
        // Frame identities in these undo lists are GC edges
        // (`executioncontext.py topframeref`). A nested-trace collection
        // that leaves the raw word unmoved makes rollback write the
        // abandoned copy.
        for (frame, _) in &mut parked.exit_last_instr_undo {
            visit_managed_addr(frame, visitor);
        }
        for entry in &mut parked.locals_mirror_undo {
            visit_managed_addr(&mut entry.frame, visitor);
            for slot in &mut entry.slots {
                visit_pyobject_ref(slot, visitor);
            }
        }
        for (frame, _) in &mut parked.frame_vsd_undo {
            visit_managed_addr(frame, visitor);
        }
        if let Some(finish) = parked.finish_concrete.as_mut() {
            let value = match finish {
                FinishConcrete::Return(value) | FinishConcrete::Raise(value) => value,
            };
            if let ConcreteValue::Ref(ptr) = value {
                visit_pyobject_ref(ptr, visitor);
            }
        }
        if let Some(undo) = parked.escape_flush_undo.as_mut() {
            for slot in &mut undo.slots {
                visit_pyobject_ref(slot, visitor);
            }
            for slot in &mut undo.flush_image {
                visit_pyobject_ref(slot, visitor);
            }
        }
        visit_managed_addr(&mut parked.unflushed_escaped_callee, visitor);
        parked.inline_frame.walk_roots(visitor);
        // `subwalk_driver` is a raw non-GC pointer to the outer
        // `SubWalkExchange`; do not visit it.
    }
}

#[cfg(test)]
mod parked_walk_tls_root_tests {
    use super::*;

    #[test]
    fn fbw_store_journal_root_area_forwards_a_quiesced_foreign_mutator() {
        let _test_gil = crate::TestGilGuard::acquire();
        let (area_tx, area_rx) = std::sync::mpsc::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        let blocked = majit_gc::gc_sync::before_external_block();
        let owner = std::thread::spawn(move || {
            let _test_gil = crate::TestGilGuard::acquire();
            let parked = 0xBEEF_usize as pyre_object::PyObjectRef;
            let live = 0xF00D_usize as pyre_object::PyObjectRef;
            fbw_store_journal_root(parked, std::ptr::null_mut(), std::ptr::null_mut());
            park_walk_tls();
            fbw_store_journal_root(live, std::ptr::null_mut(), std::ptr::null_mut());
            let blocked = majit_gc::gc_sync::before_external_block();
            area_tx
                .send((
                    capture_fbw_store_journal_root_area() as usize,
                    live as usize,
                    parked as usize,
                ))
                .unwrap();
            resume_rx.recv().unwrap();
            drop(blocked);
            restore_walk_tls();
            fbw_store_journal_reset();
        });

        let (area, live, parked) = area_rx.recv().unwrap();
        drop(blocked);
        let mut seen = Vec::new();
        unsafe {
            super::super::fbw_store_journal_root_walker_area(area as *const (), &mut |root| {
                if root.as_usize() != 0 {
                    seen.push(root.as_usize());
                }
            });
        }
        let _blocked = majit_gc::gc_sync::before_external_block();
        resume_tx.send(()).unwrap();
        assert_eq!(seen, vec![live, parked]);
        owner.join().unwrap();
    }

    #[test]
    fn park_walk_tls_hides_the_outer_inline_frame() {
        let _test_gil = crate::TestGilGuard::acquire();
        struct RestoreOnDrop;
        impl Drop for RestoreOnDrop {
            fn drop(&mut self) {
                restore_walk_tls();
                super::super::residual_call::PUBLISHED_INLINE_FRAME
                    .with(|c| c.set(std::ptr::null_mut()));
                super::super::residual_call::PUBLISHED_LAST_INSTR.with(|c| c.set(None));
            }
        }
        let _restore = RestoreOnDrop;

        let dummy = 0x0000_E5F1_usize as *mut pyre_interpreter::PyFrame;
        super::super::residual_call::PUBLISHED_INLINE_FRAME.with(|c| c.set(dummy));
        super::super::residual_call::PUBLISHED_LAST_INSTR.with(|c| {
            c.set(Some(super::super::residual_call::PublishedLastInstr {
                frame: 1,
                saved: 2,
            }));
        });

        park_walk_tls();
        assert!(
            super::super::residual_call::PUBLISHED_INLINE_FRAME.with(|c| c.get().is_null()),
            "parked outer published inline frame must not be visible"
        );
        assert!(
            super::super::residual_call::PUBLISHED_LAST_INSTR.with(|c| c.get().is_none()),
            "parked outer published last_instr must not be visible"
        );

        restore_walk_tls();
        assert_eq!(
            super::super::residual_call::PUBLISHED_INLINE_FRAME.with(|c| c.get()),
            dummy
        );
        assert_eq!(
            super::super::residual_call::PUBLISHED_LAST_INSTR.with(|c| c.get()),
            Some(super::super::residual_call::PublishedLastInstr { frame: 1, saved: 2 })
        );
        super::super::residual_call::PUBLISHED_INLINE_FRAME.with(|c| c.set(std::ptr::null_mut()));
        super::super::residual_call::PUBLISHED_LAST_INSTR.with(|c| c.set(None));
    }

    #[test]
    fn nested_bridge_disarm_preserves_the_outer_terminal_handoff() {
        let _test_gil = crate::TestGilGuard::acquire();
        struct RestoreOnDrop;
        impl Drop for RestoreOnDrop {
            fn drop(&mut self) {
                restore_walk_tls();
                restore_walk_tls();
                fbw_bridge_noreplay_arm(false);
            }
        }
        let _restore = RestoreOnDrop;
        fbw_bridge_noreplay_arm(true);
        park_walk_tls();
        assert!(!fbw_bridge_noreplay_armed());

        // A nested bridge can itself reach a hot guard and start another
        // attempt before returning DoneWithThisFrame to its caller.
        fbw_bridge_noreplay_arm(true);
        park_walk_tls();
        assert!(!fbw_bridge_noreplay_armed());
        fbw_bridge_noreplay_arm(false);
        restore_walk_tls();
        assert!(fbw_bridge_noreplay_armed());

        // trace_and_compile_from_bridge disarms its own terminal handoff.
        // The completed outer walk must still return its concrete result,
        // rather than replaying the already-consumed stream from the guard.
        fbw_bridge_noreplay_arm(false);
        restore_walk_tls();
        assert!(fbw_bridge_noreplay_armed());
    }

    #[test]
    fn park_walk_tls_restores_the_outer_heap_writing_effect_count() {
        let _test_gil = crate::TestGilGuard::acquire();
        struct RestoreOnDrop;
        impl Drop for RestoreOnDrop {
            fn drop(&mut self) {
                restore_walk_tls();
                super::super::FBW_HEAP_WRITING_EFFECT_COUNT.with(|c| c.set(0));
            }
        }
        let _restore = RestoreOnDrop;
        super::super::FBW_HEAP_WRITING_EFFECT_COUNT.with(|c| c.set(7));
        park_walk_tls();
        assert_eq!(
            fbw_heap_writing_effect_count(),
            0,
            "nested walk starts with a fresh heap-writing count"
        );
        super::super::FBW_HEAP_WRITING_EFFECT_COUNT.with(|c| c.set(3));
        restore_walk_tls();
        assert_eq!(
            fbw_heap_writing_effect_count(),
            7,
            "outer heap-writing count must survive the nested walk"
        );
        super::super::FBW_HEAP_WRITING_EFFECT_COUNT.with(|c| c.set(0));
    }

    #[test]
    fn walk_parked_walk_tls_stack_forwards_namespace_written() {
        let _test_gil = crate::TestGilGuard::acquire();
        struct RestoreOnDrop;
        impl Drop for RestoreOnDrop {
            fn drop(&mut self) {
                restore_walk_tls();
                super::super::FBW_NAMESPACE_STORE_JOURNAL.with(|j| j.borrow_mut().clear());
            }
        }
        let _restore = RestoreOnDrop;
        let written = 0x30 as pyre_object::PyObjectRef;
        fbw_namespace_store_journal_push(
            0x10 as pyre_object::PyObjectRef,
            0x20 as pyre_object::PyObjectRef,
            std::ptr::null_mut(),
            false,
            Some(written),
        );
        park_walk_tls();
        let mut seen = Vec::new();
        walk_parked_walk_tls_stack(parked_walk_tls_stack_cell_ptr(), &mut |slot| {
            seen.push(slot.0);
        });
        assert!(
            seen.contains(&(written as usize)),
            "parked namespace `written` must be forwarded like the active walker"
        );
        restore_walk_tls();
        super::super::FBW_NAMESPACE_STORE_JOURNAL.with(|j| j.borrow_mut().clear());
    }

    #[test]
    fn walk_parked_walk_tls_stack_forwards_inline_frame_addrs() {
        let _test_gil = crate::TestGilGuard::acquire();
        struct RestoreOnDrop;
        impl Drop for RestoreOnDrop {
            fn drop(&mut self) {
                restore_walk_tls();
                super::super::residual_call::PUBLISHED_INLINE_FRAME
                    .with(|c| c.set(std::ptr::null_mut()));
                super::super::residual_call::PUBLISHED_LAST_INSTR.with(|c| c.set(None));
                super::super::residual_call::PUBLISHED_INLINE_SHADOW
                    .with(|c| *c.borrow_mut() = None);
                super::super::UNFLUSHED_ESCAPED_CALLEE.with(|c| c.set(0));
                FBW_LOCALS_MIRROR_UNDO.with(|c| c.borrow_mut().clear());
                FBW_EXIT_LAST_INSTR_UNDO.with(|c| c.borrow_mut().clear());
                FBW_FRAME_VSD_UNDO.with(|c| c.borrow_mut().clear());
            }
        }
        let _restore = RestoreOnDrop;

        let old_frame = 0x0000_E610;
        let new_frame = 0x0000_E710;
        let published = old_frame as *mut pyre_interpreter::PyFrame;
        super::super::residual_call::PUBLISHED_INLINE_FRAME.with(|c| c.set(published));
        super::super::residual_call::PUBLISHED_LAST_INSTR.with(|c| {
            c.set(Some(super::super::residual_call::PublishedLastInstr {
                frame: old_frame,
                saved: 2,
            }));
        });
        super::super::residual_call::PUBLISHED_INLINE_SHADOW.with(|c| {
            *c.borrow_mut() = Some(super::super::residual_call::PublishedInlineShadow::Written(
                old_frame,
            ));
        });
        super::super::UNFLUSHED_ESCAPED_CALLEE.with(|c| c.set(old_frame));
        FBW_LOCALS_MIRROR_UNDO.with(|c| {
            c.borrow_mut().push(FbwLocalsMirrorUndo {
                frame: old_frame,
                slots: vec![],
            });
        });
        FBW_EXIT_LAST_INSTR_UNDO.with(|c| c.borrow_mut().push((old_frame, 3)));
        FBW_FRAME_VSD_UNDO.with(|c| c.borrow_mut().push((old_frame, 4)));

        let mut forward = |slot: &mut majit_ir::GcRef| {
            if slot.0 == old_frame {
                slot.0 = new_frame;
            }
        };

        unsafe {
            super::super::fbw_store_journal_root_walker_area(
                capture_fbw_store_journal_root_area(),
                &mut forward,
            );
        }
        assert_eq!(
            super::super::residual_call::PUBLISHED_INLINE_FRAME.with(|c| c.get()),
            new_frame as *mut pyre_interpreter::PyFrame,
            "live published inline frame must be forwarded"
        );
        assert_eq!(
            super::super::residual_call::PUBLISHED_LAST_INSTR
                .with(|c| c.get())
                .map(|published| published.frame),
            Some(new_frame),
            "live published last_instr frame must be forwarded"
        );
        assert_eq!(
            super::super::residual_call::PUBLISHED_INLINE_SHADOW.with(|c| {
                match c.borrow().as_ref() {
                    Some(super::super::residual_call::PublishedInlineShadow::Written(addr)) => {
                        *addr
                    }
                    _ => 0,
                }
            }),
            new_frame,
            "live published inline shadow Written address must be forwarded"
        );
        assert_eq!(
            super::super::UNFLUSHED_ESCAPED_CALLEE.with(|c| c.get()),
            new_frame,
            "live unflushed escaped callee must be forwarded"
        );
        assert_eq!(
            FBW_LOCALS_MIRROR_UNDO.with(|c| c.borrow()[0].frame),
            new_frame,
            "live locals-mirror undo frame must be forwarded"
        );
        assert_eq!(
            FBW_EXIT_LAST_INSTR_UNDO.with(|c| c.borrow()[0].0),
            new_frame,
            "live last_instr undo frame must be forwarded"
        );
        assert_eq!(
            FBW_FRAME_VSD_UNDO.with(|c| c.borrow()[0].0),
            new_frame,
            "live valuestackdepth undo frame must be forwarded"
        );

        super::super::residual_call::PUBLISHED_INLINE_FRAME.with(|c| c.set(published));
        super::super::residual_call::PUBLISHED_LAST_INSTR.with(|c| {
            c.set(Some(super::super::residual_call::PublishedLastInstr {
                frame: old_frame,
                saved: 2,
            }));
        });
        super::super::residual_call::PUBLISHED_INLINE_SHADOW.with(|c| {
            *c.borrow_mut() = Some(super::super::residual_call::PublishedInlineShadow::Written(
                old_frame,
            ));
        });
        super::super::UNFLUSHED_ESCAPED_CALLEE.with(|c| c.set(old_frame));
        FBW_LOCALS_MIRROR_UNDO.with(|c| c.borrow_mut()[0].frame = old_frame);
        FBW_EXIT_LAST_INSTR_UNDO.with(|c| c.borrow_mut()[0].0 = old_frame);
        FBW_FRAME_VSD_UNDO.with(|c| c.borrow_mut()[0].0 = old_frame);

        park_walk_tls();
        walk_parked_walk_tls_stack(parked_walk_tls_stack_cell_ptr(), &mut forward);
        restore_walk_tls();

        assert_eq!(
            super::super::residual_call::PUBLISHED_INLINE_FRAME.with(|c| c.get()),
            new_frame as *mut pyre_interpreter::PyFrame,
            "parked published inline frame must be forwarded"
        );
        assert_eq!(
            super::super::residual_call::PUBLISHED_LAST_INSTR
                .with(|c| c.get())
                .map(|published| published.frame),
            Some(new_frame),
            "parked published last_instr frame must be forwarded"
        );
        assert_eq!(
            super::super::residual_call::PUBLISHED_INLINE_SHADOW.with(|c| {
                match c.borrow().as_ref() {
                    Some(super::super::residual_call::PublishedInlineShadow::Written(addr)) => {
                        *addr
                    }
                    _ => 0,
                }
            }),
            new_frame,
            "parked published inline shadow Written address must be forwarded"
        );
        assert_eq!(
            super::super::UNFLUSHED_ESCAPED_CALLEE.with(|c| c.get()),
            new_frame,
            "parked unflushed escaped callee must be forwarded"
        );
        assert_eq!(
            FBW_LOCALS_MIRROR_UNDO.with(|c| c.borrow()[0].frame),
            new_frame,
            "parked locals-mirror undo frame must be forwarded"
        );
        assert_eq!(
            FBW_EXIT_LAST_INSTR_UNDO.with(|c| c.borrow()[0].0),
            new_frame,
            "parked last_instr undo frame must be forwarded"
        );
        assert_eq!(
            FBW_FRAME_VSD_UNDO.with(|c| c.borrow()[0].0),
            new_frame,
            "parked valuestackdepth undo frame must be forwarded"
        );

        super::super::residual_call::PUBLISHED_INLINE_FRAME.with(|c| c.set(std::ptr::null_mut()));
        super::super::residual_call::PUBLISHED_LAST_INSTR.with(|c| c.set(None));
        super::super::residual_call::PUBLISHED_INLINE_SHADOW.with(|c| *c.borrow_mut() = None);
        super::super::UNFLUSHED_ESCAPED_CALLEE.with(|c| c.set(0));
        FBW_LOCALS_MIRROR_UNDO.with(|c| c.borrow_mut().clear());
        FBW_EXIT_LAST_INSTR_UNDO.with(|c| c.borrow_mut().clear());
        FBW_FRAME_VSD_UNDO.with(|c| c.borrow_mut().clear());
    }
}

/// The address a journalled frame lives at NOW.
///
/// A journal entry names its frame by raw address, and a JIT-created frame can
/// be nursery-resident: a minor collection between the eager write and the
/// walk-end restore drags it out and leaves a forwarding stub at the recorded
/// address, so restoring through that address would write the abandoned copy
/// and leave the live frame at its walk-time state.  `PyFrame::live_mut`
/// carries the same reload for the interpreter's own field writes.
///
/// Applied at both ends: at record time so entries key on one identity, and at
/// restore time so an entry recorded before the move still lands.  One
/// application suffices — the drag-out promotes the frame out of the nursery,
/// and nothing outside it moves (`gc_current_object_address`).
fn live_frame_addr(frame: usize) -> usize {
    pyre_object::gc_hook::try_gc_current_object_address(frame as pyre_object::gc_hook::GCREF)
        as usize
}

/// Record the `last_instr` an eager walk-time write is about to displace, so
/// [`fbw_exit_last_instr_rollback`] can put it back when the walk does not
/// commit.  First write per frame wins: that is the coordinate the frame
/// carried when the walk began.
pub(crate) fn fbw_note_last_instr_undo(frame: usize) {
    if frame == 0 {
        return;
    }
    let frame = live_frame_addr(frame);
    FBW_EXIT_LAST_INSTR_UNDO.with(|c| {
        let mut undo = c.borrow_mut();
        if undo.iter().any(|(f, _)| *f == frame) {
            return;
        }
        // SAFETY: the caller holds a live `PyFrame` at this address, and
        // `frame_layout` pins `last_instr` to this offset with a compile-time
        // assertion against the interpreter's own constant.
        let before =
            unsafe { *((frame + crate::frame_layout::PYFRAME_LAST_INSTR_OFFSET) as *const isize) };
        undo.push((frame, before));
    });
}

/// Put `last_instr` back for a walk that did not commit its end state, so the
/// replay resumes where the frame stood before the walk.  Runs beside
/// [`fbw_store_journal_rollback`] on every non-committed exit; the commit side
/// just drops the undo ([`fbw_exit_last_instr_commit`]).
pub(crate) fn fbw_exit_last_instr_rollback() {
    let undo = FBW_EXIT_LAST_INSTR_UNDO.with(|c| std::mem::take(&mut *c.borrow_mut()));
    // Newest first, so a frame displaced twice — which the per-frame guard
    // above already prevents — could never end on the later value.
    for (frame, before) in undo.into_iter().rev() {
        let frame = live_frame_addr(frame);
        // SAFETY: every frame a publish wrote is live for the whole walk, and
        // `frame_layout` pins `last_instr` to this offset with a compile-time
        // assertion against the interpreter's constant.
        unsafe {
            *((frame + crate::frame_layout::PYFRAME_LAST_INSTR_OFFSET) as *mut isize) = before;
        }
    }
}

/// Drop the undo: the walk's end state is kept, so the published exit
/// coordinate is the one the frame should carry.
pub(crate) fn fbw_exit_last_instr_commit() {
    FBW_EXIT_LAST_INSTR_UNDO.with(|c| c.borrow_mut().clear());
}

/// One frame's pre-fold `locals_cells_stack_w` image.  See
/// [`FBW_LOCALS_MIRROR_UNDO`].
pub(crate) struct FbwLocalsMirrorUndo {
    pub(crate) frame: usize,
    pub(crate) slots: Vec<pyre_object::PyObjectRef>,
}

/// Record the locals image a walk-time `f_locals` mirror is about to
/// overwrite.  `nlocals` is the region the mirror writes — the operand stack
/// above it is deliberately left out, so the rollback cannot revert a stack
/// slot some other walk-time write owns.  First write per frame wins: that is
/// the image the frame carried when the walk began.
pub(crate) fn fbw_note_locals_mirror_undo(frame: usize, nlocals: usize) {
    if frame == 0 {
        return;
    }
    let frame = live_frame_addr(frame);
    FBW_LOCALS_MIRROR_UNDO.with(|c| {
        let mut undo = c.borrow_mut();
        if undo.iter().any(|entry| entry.frame == frame) {
            return;
        }
        // SAFETY: the caller holds a live `PyFrame` at this address for the
        // rest of the walk — it is the frame whose `f_locals` it just folded.
        let pf = unsafe { &*(frame as *const pyre_interpreter::PyFrame) };
        let live = pyre_interpreter::locals_w!(pf).as_slice();
        let slots = live[..nlocals.min(live.len())].to_vec();
        undo.push(FbwLocalsMirrorUndo { frame, slots });
    });
}

/// Non-commit epilogue: put each mirrored frame's pre-fold locals back, so the
/// replay re-derives them from the frame's entry state instead of compounding
/// onto the walk's.  Newest first, matching the store journal.
pub(crate) fn fbw_locals_mirror_rollback() {
    // Pop one entry at a time so remaining frames stay in the extra-area
    // root list (`gctransform/shadowstack.py` `push_roots`). `take()` of
    // the whole vec unroots them; a restore write-barrier can collect and
    // leave a later entry's nursery frame as a forwarding stub or poison.
    loop {
        let Some(entry) = FBW_LOCALS_MIRROR_UNDO.with(|c| c.borrow_mut().pop()) else {
            break;
        };
        let _roots = pyre_object::gc_roots::push_roots();
        let frame = if entry.frame == 0 {
            0
        } else {
            live_frame_addr(
                pyre_object::gc_roots::pin_root(entry.frame as pyre_object::PyObjectRef) as usize,
            )
        };
        for &slot in &entry.slots {
            if !slot.is_null() {
                let _ = pyre_object::gc_roots::pin_root(slot);
            }
        }
        if frame == 0 {
            continue;
        }
        // SAFETY: as in the capture — the frame is live for the whole walk
        // while extra-area + the pin above grey it. A torn-down frame
        // (Drop of a non-GC snapshot) nulls `locals_cells_stack_w`; skip
        // rather than `locals_w_mut!` through NULL.
        unsafe {
            let pf = &mut *(frame as *mut pyre_interpreter::PyFrame);
            let arr_ptr = pf.locals_cells_stack_w;
            if arr_ptr.is_null() {
                continue;
            }
            let dst = pyre_interpreter::locals_w_mut!(pf);
            // The array cannot be reallocated mid-walk, but clamp anyway: a
            // short write is recoverable, a write past the end is not.
            let n = entry.slots.len().min(dst.as_slice().len());
            for (i, &value) in entry.slots.iter().take(n).enumerate() {
                dst.set_ref(i, value);
            }
            // A restored value can be nursery-young while the frame and its
            // array are old-gen, and nothing re-traces it unless an owner is in
            // the remembered set.  The forward write arms this per store
            // because boxing allocates between them; the restore writes values
            // that are already boxed, so nothing can collect mid-loop and one
            // arming after it covers every slot.
            crate::state::frame_array_write_barrier(frame as *mut u8, arr_ptr);
        }
    }
}

/// Drop the undo: the walk's end state is kept, so the mirrored locals are the
/// ones the frame should carry (the resumed interpreter reads its fastlocals
/// straight out of that array).
pub(crate) fn fbw_locals_mirror_commit() {
    FBW_LOCALS_MIRROR_UNDO.with(|c| c.borrow_mut().clear());
}

/// Record the `valuestackdepth` a walk-time sync is about to displace, so
/// [`fbw_frame_vsd_rollback`] can put it back when the walk does not commit.
/// First write per frame wins: that is the depth the frame carried when the
/// walk began.
pub(crate) fn fbw_note_frame_vsd_undo(frame: usize) {
    if frame == 0 {
        return;
    }
    let frame = live_frame_addr(frame);
    FBW_FRAME_VSD_UNDO.with(|c| {
        let mut undo = c.borrow_mut();
        if undo.iter().any(|(f, _)| *f == frame) {
            return;
        }
        let Some(before) = crate::state::concrete_stack_depth(frame) else {
            return;
        };
        undo.push((frame, before));
    });
}

/// Put `valuestackdepth` back for a walk that did not commit, so the replay
/// resumes on the operand stack the frame carried before the walk.  Runs beside
/// [`fbw_exit_last_instr_rollback`]; the commit side just drops the undo.
pub(crate) fn fbw_frame_vsd_rollback() {
    let undo = FBW_FRAME_VSD_UNDO.with(|c| std::mem::take(&mut *c.borrow_mut()));
    // Newest first, matching both siblings.
    for (frame, before) in undo.into_iter().rev() {
        crate::state::set_concrete_stack_depth(live_frame_addr(frame), before);
    }
}

/// Drop the undo: the walk's end state is kept, so the synced depth is the one
/// the frame should carry.
pub(crate) fn fbw_frame_vsd_commit() {
    FBW_FRAME_VSD_UNDO.with(|c| c.borrow_mut().clear());
}

/// Arm all three frame undos, called by each walk-time store into a frame the
/// walk did not create, before that store lands.
///
/// The three are otherwise armed separately, each by the site that makes its
/// own kind of write, because every frame those sites reach was built by the
/// walk writing it: a decline discards the frame, so only the one field the
/// caller reads back needs an undo. The portal's live frame and a resumed
/// generator survive the walk, so a declined walk owes either one back whole
/// — locals, operand stack, depth and coordinate alike.
///
/// Arming at the store rather than at walk entry keeps the same snapshot: each
/// note is first-write-per-frame wins, so whichever store gets there first
/// records the state the frame carried before the walk touched it.
///
/// The locals note takes the whole `locals_cells_stack_w` array rather than the
/// `nlocals` prefix its other caller passes.  That caller excludes the operand
/// stack deliberately, so a rollback cannot revert a stack slot another
/// walk-time write owns. Here the walk also mirrors operand-stack writes, so
/// preserving only the locals would leave popped iterator slots cleared when
/// the interpreter resumes its pre-walk coordinate.
pub(crate) fn fbw_arm_durable_frame_undo(frame: usize) {
    if frame == 0 {
        return;
    }
    fbw_note_last_instr_undo(frame);
    fbw_note_frame_vsd_undo(frame);
    let whole_array = crate::state::concrete_frame_array_len(frame).unwrap_or(0);
    fbw_note_locals_mirror_undo(frame, whole_array);
}

/// Put one resumed generator frame back without taking the parent walk's
/// undo notes.  The three `*_rollback` helpers `take()` the whole TLS list,
/// which would also revert the caller's `last_instr` / locals while the
/// `FOR_ITER` walk is still running.
pub(crate) fn fbw_durable_frame_rollback_one(frame: usize) {
    if frame == 0 {
        return;
    }
    let frame = live_frame_addr(frame);
    FBW_EXIT_LAST_INSTR_UNDO.with(|c| {
        let mut undo = c.borrow_mut();
        if let Some(i) = undo.iter().position(|(f, _)| *f == frame) {
            let (_, before) = undo.remove(i);
            unsafe {
                *((frame + crate::frame_layout::PYFRAME_LAST_INSTR_OFFSET) as *mut isize) = before;
            }
        }
    });
    FBW_FRAME_VSD_UNDO.with(|c| {
        let mut undo = c.borrow_mut();
        if let Some(i) = undo.iter().position(|(f, _)| *f == frame) {
            let (_, before) = undo.remove(i);
            crate::state::set_concrete_stack_depth(frame, before);
        }
    });
    FBW_LOCALS_MIRROR_UNDO.with(|c| {
        let mut undo = c.borrow_mut();
        if let Some(i) = undo.iter().position(|entry| entry.frame == frame) {
            let entry = undo.remove(i);
            unsafe {
                let pf = &mut *(frame as *mut pyre_interpreter::PyFrame);
                let arr_ptr = pf.locals_cells_stack_w;
                if arr_ptr.is_null() {
                    return;
                }
                let dst = pyre_interpreter::locals_w_mut!(pf);
                let n = entry.slots.len().min(dst.as_slice().len());
                for (j, &value) in entry.slots.iter().take(n).enumerate() {
                    dst.set_ref(j, value);
                }
                crate::state::frame_array_write_barrier(frame as *mut u8, arr_ptr);
            }
        }
    });
}

/// GC: a pre-fold image can be the ONLY reference to a value the mirror
/// displaced, so the root area forwards them (see
/// [`capture_fbw_store_journal_root_area`]).
pub(crate) fn locals_mirror_undo_cell_ptr() -> *const std::cell::RefCell<Vec<FbwLocalsMirrorUndo>> {
    FBW_LOCALS_MIRROR_UNDO.with(|c| c as *const _)
}

pub(crate) fn exit_last_instr_undo_cell_ptr() -> *const std::cell::RefCell<Vec<(usize, isize)>> {
    FBW_EXIT_LAST_INSTR_UNDO.with(|c| c as *const _)
}

pub(crate) fn frame_vsd_undo_cell_ptr() -> *const std::cell::RefCell<Vec<(usize, usize)>> {
    FBW_FRAME_VSD_UNDO.with(|c| c as *const _)
}

/// Forward the frame identity of each live undo list. Slot vectors are
/// walked by [`super::fbw_store_journal_root_walker_area`]; this covers
/// the raw address keys those lists compare on restore.
pub(crate) fn walk_live_frame_keyed_undo_cells(
    exit_last_instr_undo: *const std::cell::RefCell<Vec<(usize, isize)>>,
    frame_vsd_undo: *const std::cell::RefCell<Vec<(usize, usize)>>,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    // SAFETY: the owner is synchronously collecting or STW-quiesced; each
    // pointer is the cell published in `FbwStoreJournalRootArea`.
    let exit = unsafe { &mut *(*exit_last_instr_undo).as_ptr() };
    for (frame, _) in exit.iter_mut() {
        visit_managed_addr(frame, visitor);
    }
    let vsd = unsafe { &mut *(*frame_vsd_undo).as_ptr() };
    for (frame, _) in vsd.iter_mut() {
        visit_managed_addr(frame, visitor);
    }
}

/// Record the element a walked eager list store displaces, for rollback
/// when the walk does not commit its end state.
pub(crate) fn fbw_store_journal_push(
    list: pyre_object::PyObjectRef,
    key: pyre_object::PyObjectRef,
    displaced: pyre_object::PyObjectRef,
) {
    fbw_store_journal_root(list, key, displaced);
    // gh#467: a journaled store still mutated the heap this iteration; the
    // forward-flush gate counts it so a callee sub-walk that appends/setitems
    // cannot be committed-then-re-executed (a double).
    fbw_bump_executed_effect("store_journal");
}

/// Root `[list, key, displaced]` so a collecting setitem sub-walk forwards
/// the original element.  Does not bump the effect odometer; the caller
/// bumps on a successful store or pops on decline.
pub(crate) fn fbw_store_journal_root(
    list: pyre_object::PyObjectRef,
    key: pyre_object::PyObjectRef,
    displaced: pyre_object::PyObjectRef,
) {
    FBW_STORE_JOURNAL.with(|j| j.borrow_mut().push([list, key, displaced]));
}

pub(crate) fn fbw_store_journal_pop() {
    FBW_STORE_JOURNAL.with(|j| {
        let _ = j.borrow_mut().pop();
    });
}

/// Record the live length a walked eager list append grew past, for the
/// length rewind when the walk does not commit its end state.  `list` must
/// be an Integer-strategy list whose backing array had spare capacity (the
/// append's gate), so the rewind is allocation-free.
// Consumed by the #171 `list.append` orthodox descent
// (`try_walker_orthodox_list_append`).
pub(crate) fn fbw_list_journal_push_append(list: pyre_object::PyObjectRef, length_before: usize) {
    FBW_LIST_EFFECT_JOURNAL.with(|j| {
        j.borrow_mut().push(FbwListEffect::Append {
            list,
            length_before,
        })
    });
    // gh#467: see `fbw_store_journal_push`.
    fbw_bump_executed_effect("list_append");
}

#[cfg(test)]
pub(crate) fn fbw_list_journal_len() -> usize {
    FBW_LIST_EFFECT_JOURNAL.with(|j| j.borrow().len())
}

/// The receiver a residual `jit_list_append` / in-place extend journals.
///
/// `captured` is the copy taken before `execute_residual_call`. That call
/// (and the `last_instr` publish ahead of it) can minor-collect, so the
/// copy is from-space. `root` is the owner root taken at capture
/// (`gctransform/shadowstack.py` `push_roots` / `pop_roots`); a collection
/// forwards the slot. An immortal / non-GC receiver has no root and does
/// not move.
pub(crate) fn fbw_list_journal_live_receiver(
    captured: pyre_object::PyObjectRef,
    root: &Option<majit_gc::shadow_stack::OwnerRootGuard>,
) -> pyre_object::PyObjectRef {
    root.as_ref()
        .map(|pin| pin.get().0 as pyre_object::PyObjectRef)
        .unwrap_or(captured)
}

/// Journal an append undo using [`fbw_list_journal_live_receiver`].
pub(crate) fn fbw_list_journal_push_append_from_root(
    captured: pyre_object::PyObjectRef,
    length_before: usize,
    root: &Option<majit_gc::shadow_stack::OwnerRootGuard>,
) {
    fbw_list_journal_push_append(
        fbw_list_journal_live_receiver(captured, root),
        length_before,
    );
}

/// Record an eagerly executed Integer-strategy end-pop and its boxed displaced
/// item so a non-commit walk can restore both the length and element even if
/// the list changes strategy before rollback.
pub(crate) fn fbw_list_journal_push_pop_end(
    list: pyre_object::PyObjectRef,
    length_before: usize,
    w_item: pyre_object::PyObjectRef,
) {
    FBW_LIST_EFFECT_JOURNAL.with(|j| {
        j.borrow_mut().push(FbwListEffect::PopEnd {
            list,
            length_before,
            w_item,
        })
    });
    fbw_bump_executed_effect("list_pop_end");
}

/// Record an Empty-list first append whose eager execution promoted the list
/// to a typed strategy, for strategy restore when the walk does not commit.
pub(crate) fn fbw_append_promote_journal_push(list: pyre_object::PyObjectRef) {
    FBW_APPEND_PROMOTE_JOURNAL.with(|j| j.borrow_mut().push(list));
}

pub(crate) fn fbw_append_promote_journal_len() -> usize {
    FBW_APPEND_PROMOTE_JOURNAL.with(|j| j.borrow().len())
}

/// The list recorded at `index`. The journal is a GC root, so this is the
/// forwarded pointer after `w_list_switch_to_strategy_for` moves the wrapper.
pub(crate) fn fbw_append_promote_journal_at(index: usize) -> Option<pyre_object::PyObjectRef> {
    FBW_APPEND_PROMOTE_JOURNAL.with(|j| j.borrow().get(index).copied())
}

/// Undo the newest Empty-to-typed promotion this attempt pushed.
///
/// `orthodox_list_append_commit` pushes that entry only after the strategy
/// switch. A guard snapshot can fail earlier, and the list can move during
/// the switch, so the rollback pops the journal's own pointer instead of
/// asserting it still equals the pre-commit reference.
pub(crate) fn fbw_append_promote_journal_rollback_newest() {
    let Some(list) = FBW_APPEND_PROMOTE_JOURNAL.with(|j| j.borrow_mut().pop()) else {
        return;
    };
    unsafe { pyre_object::listobject::w_list_clear(list) };
}

/// Shrink a list a declined append sub-walk already grew, when that growth
/// never reached `fbw_list_journal_push_append`.
///
/// The success path of `orthodox_list_append_commit` re-reads the length so
/// it does not store twice. A resume decline returns before that re-read, and
/// the residual fall-through appends again. Absolute `set_len` matches one
/// arm of `fbw_store_journal_rollback`.
pub(crate) fn fbw_rewind_unjournaled_list_append(
    list: pyre_object::PyObjectRef,
    length_before: usize,
) {
    unsafe {
        let current = pyre_object::w_list_len(list);
        if current <= length_before {
            return;
        }
        let list_ref = &mut *(list as *mut pyre_object::listobject::W_ListObject);
        match list_ref.strategy {
            pyre_object::listobject::ListStrategy::Object => {
                for index in length_before..current {
                    pyre_object::listobject::ll_list_obj_setitem_fast(
                        list_ref,
                        index,
                        pyre_object::pyobject::PY_NULL,
                    );
                }
                pyre_object::listobject::ll_list_obj_set_len(list_ref, length_before);
            }
            pyre_object::listobject::ListStrategy::Integer => {
                pyre_object::listobject::ll_list_int_set_len(list_ref, length_before);
            }
            pyre_object::listobject::ListStrategy::IntOrFloat => {
                pyre_object::listobject::w_list_int_or_float_set_len(list, length_before);
            }
            pyre_object::listobject::ListStrategy::Float => {
                pyre_object::listobject::ll_list_float_set_len(list_ref, length_before);
            }
            pyre_object::listobject::ListStrategy::Ascii => {
                // The ItemsBlock is scanned over capacity, same as Object
                // storage. Null each vacated `STR` slot before shrinking.
                for index in length_before..current {
                    pyre_object::listobject::ll_list_ascii_setitem_fast(
                        list_ref,
                        index,
                        std::ptr::null(),
                    );
                }
                pyre_object::listobject::ll_list_ascii_set_len(list_ref, length_before);
            }
            pyre_object::listobject::ListStrategy::Empty
            | pyre_object::listobject::ListStrategy::Size
            | pyre_object::listobject::ListStrategy::SimpleRange
            | pyre_object::listobject::ListStrategy::Range
            | pyre_object::listobject::ListStrategy::Bytes => {
                crate::trace::fbw_diag::bump(crate::trace::fbw_diag::STORE_JOURNAL_ROLLBACK_FAILED);
                return;
            }
        }
    }
}

/// Record the `intvalue` a walked eager `IntMutableCell` store displaces,
/// for the in-place restore when the walk does not commit its end state.
// Consumed by the StoreName/StoreGlobal cell fold
// (`try_walker_orthodox_write_cell`).
pub(crate) fn fbw_cell_store_journal_push(cell: pyre_object::PyObjectRef, intvalue_before: i64) {
    if fbw_debug_abort_enabled() {
        eprintln!(
            "[fbw-cell-journal] push cell=0x{:x} before={intvalue_before}",
            cell as usize
        );
    }
    FBW_CELL_STORE_JOURNAL.with(|j| {
        j.borrow_mut().push(FbwCellStore::Int {
            cell,
            before: intvalue_before,
        })
    });
    // gh#467: see `fbw_store_journal_push`.
    fbw_bump_executed_effect("cell_store_journal");
}

/// Record the `w_value` a walked eager `ObjectMutableCell` store displaces.
pub(crate) fn fbw_obj_cell_store_journal_push(
    cell: pyre_object::PyObjectRef,
    w_value_before: pyre_object::PyObjectRef,
) {
    if fbw_debug_abort_enabled() {
        eprintln!(
            "[fbw-cell-journal] push-obj cell=0x{:x} before=0x{:x}",
            cell as usize, w_value_before as usize
        );
    }
    FBW_CELL_STORE_JOURNAL.with(|j| {
        j.borrow_mut().push(FbwCellStore::Obj {
            cell,
            before: w_value_before,
        })
    });
    fbw_bump_executed_effect("cell_store_journal");
}

/// Record the word a walked `setfield_gc` / `setarrayitem_gc` is about to
/// overwrite in an object the walk did not allocate
/// ([`FbwCellStore::Gc`]).
pub(crate) fn fbw_gc_store_journal_push(
    obj: pyre_object::PyObjectRef,
    offset: usize,
    size: usize,
    before: Value,
    op_count: u32,
) {
    let managed = pyre_object::gc_hook::try_gc_owns_object(obj as pyre_object::gc_hook::GCREF);
    if fbw_debug_abort_enabled() {
        eprintln!(
            "[fbw-gc-store-journal] push obj=0x{:x} offset={offset} size={size} before={before:?} managed={managed}",
            obj as usize
        );
    }
    FBW_CELL_STORE_JOURNAL.with(|j| {
        j.borrow_mut().push(FbwCellStore::Gc {
            obj,
            offset,
            size,
            before,
            managed,
            op_count,
        })
    });
    fbw_bump_executed_effect("gc_store_journal");
}

/// [`majit_metainterp::trace_ctx::TraceCtx::cut_observer`] for the walker:
/// undo every journaled [`FbwCellStore::Gc`] store whose op the cut to `pos`
/// discarded, newest first.
///
/// A descent that declines is cut back and its call handed to a residual,
/// which executes the callee's body from the top.  The stores the descent had
/// already executed are in that body, so leaving them in place makes the
/// residual read its own output (`length = length + 1` twice).  The odometer
/// comes back with them: what is undone here was not applied.
pub(crate) fn fbw_gc_store_journal_cut(pos: &majit_metainterp::recorder::TracePosition) {
    let mut undone = 0usize;
    FBW_CELL_STORE_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        let mut i = entries.len();
        while i > 0 {
            i -= 1;
            if fbw_gc_store_journal_cut_matches(&entries[i], pos) {
                undo_cell_store_entry(entries.remove(i));
                undone += 1;
            }
        }
    });
    fbw_unbump_executed_effects(undone);
}

fn fbw_gc_store_journal_cut_matches(
    entry: &FbwCellStore,
    pos: &majit_metainterp::recorder::TracePosition,
) -> bool {
    matches!(*entry, FbwCellStore::Gc { op_count, .. } if op_count > pos._count)
}

/// Mirrors the undo `cut_trace_with_snapshots` performs through [`fbw_gc_store_journal_cut`].
pub(crate) fn fbw_journaled_effects_since(
    pos: &majit_metainterp::recorder::TracePosition,
) -> usize {
    FBW_CELL_STORE_JOURNAL.with(|j| {
        j.borrow()
            .iter()
            .filter(|entry| fbw_gc_store_journal_cut_matches(entry, pos))
            .count()
    })
}

/// Whether residualizing the CALL that entered this helper would re-apply
/// an effect the cut does not undo.
///
/// `SubWalkRewind::nothing_unrewindable_applied` subtracts
/// [`fbw_journaled_effects_since`] so journaled stores (`gc_store_journal`,
/// and the other journals the cut / walk-end roll back) stay residualize
/// (`pyjitpl.py do_residual_call`). Heap-writing residuals are a separate
/// odometer (`InlineFrame::entry_heap_writing_effects`); CALL-entry replay
/// cannot undo them, so convert (`run_blackhole_interp_to_cancel_tracing`
/// / `convert_and_run_from_pyjitpl`).
pub(crate) fn fbw_unrewindable_since(
    effects_at_entry: usize,
    pre_fold_pos: majit_metainterp::recorder::TracePosition,
    heap_writing_at_entry: usize,
) -> bool {
    fbw_executed_effect_count().saturating_sub(fbw_journaled_effects_since(&pre_fold_pos))
        != effects_at_entry
        || fbw_heap_writing_effect_count() != heap_writing_at_entry
}

/// Keep, without an undo entry, the journaled stores into `obj` pushed since
/// `mark`.
///
/// A FOR_ITER consume is the one walked effect a non-committing walk does not
/// put back: the consumed item is delivered to the frame instead
/// ([`FBW_FORITER_INFLIGHT`]), which is only right while the iterator stays
/// advanced.  The cursor stores the descended `next` body executed are that
/// advance, so they leave the journal — and the odometer, which the delivery
/// gate reads as "the body applied something" — the way the residual
/// `for_iter_next` never entered them.
pub(crate) fn fbw_gc_store_journal_keep_since(
    mark: FbwEffectJournalMark,
    obj: pyre_object::PyObjectRef,
) {
    let mut kept = 0usize;
    FBW_CELL_STORE_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        let mut i = entries.len();
        while i > mark.cells {
            i -= 1;
            if matches!(entries[i], FbwCellStore::Gc { obj: stored, .. } if stored == obj) {
                entries.remove(i);
                kept += 1;
            }
        }
    });
    fbw_unbump_executed_effects(kept);
}

/// Write `value` into the `size`-byte word at `obj + offset`, the store
/// `bh_setfield_gc_*` / `bh_setarrayitem_gc_*` perform.  `false` for a width
/// the value's bank has no store for.
///
/// # Safety
/// `obj + offset` names a live `size`-byte field or array item of `obj`.
pub(crate) unsafe fn fbw_gc_store_word(
    obj: pyre_object::PyObjectRef,
    offset: usize,
    size: usize,
    value: Value,
    managed: bool,
) -> bool {
    let addr = unsafe { (obj as *mut u8).add(offset) };
    match value {
        Value::Int(v) if matches!(size, 1 | 2 | 4 | 8) => unsafe { raw_store_int(addr, size, v) },
        Value::Float(v) if size == 8 => unsafe { addr.cast::<f64>().write_unaligned(v) },
        Value::Ref(r) if size == std::mem::size_of::<usize>() => {
            // `transform_generic_set` (framework.py): the barrier comes
            // before the bare store.
            if managed {
                pyre_object::gc_hook::try_gc_write_barrier(obj as pyre_object::gc_hook::GCREF);
            }
            unsafe { addr.cast::<usize>().write_unaligned(r.0) };
        }
        _ => return false,
    }
    true
}

/// Record the namespace binding a `*_NAME` / `*_GLOBAL` residual is about to
/// overwrite, so a walk that hands its region back to the replay can put it
/// back ([`FBW_NAMESPACE_STORE_JOURNAL`]).  `displaced` is null when the name is
/// unbound at store time — a fresh binding, which the rollback removes.
///
/// The residual itself bumps the executed-effect odometer, so unlike
/// [`fbw_cell_store_journal_push`] — which stands in for the residual its fold
/// elided — this push must not bump it a second time.
pub(crate) fn fbw_namespace_store_journal_push(
    namespace: pyre_object::PyObjectRef,
    name: pyre_object::PyObjectRef,
    displaced: pyre_object::PyObjectRef,
    loop_var: bool,
    written: Option<pyre_object::PyObjectRef>,
) {
    if fbw_debug_abort_enabled() {
        eprintln!(
            "[fbw-namespace-journal] push ns=0x{:x} name=0x{:x} displaced=0x{:x} \
             loop_var={loop_var}",
            namespace as usize, name as usize, displaced as usize,
        );
    }
    FBW_NAMESPACE_STORE_JOURNAL.with(|j| {
        j.borrow_mut().push(FbwNamespaceStore {
            namespace,
            name,
            displaced,
            loop_var,
            written,
        })
    });
}

/// Whether this walk's rollback undid a namespace binding that an in-flight
/// FOR_ITER delivery would not re-apply for itself.
pub(crate) fn fbw_namespace_store_rolled_back() -> bool {
    FBW_NAMESPACE_STORE_ROLLED_BACK.with(|c| c.get())
}

/// Raise the flag [`fbw_namespace_store_rolled_back`] reads.  Its own name
/// because the delivery refusal is the whole point of the rollback recording
/// anything, and a test can drive the refusal without a live namespace dict.
fn fbw_namespace_store_mark_rolled_back() {
    FBW_NAMESPACE_STORE_ROLLED_BACK.with(|c| c.set(true));
}

/// Current value of an exact-str dict entry, or `None` when reading it would
/// run a stored key's Python `__eq__`. A null pointer inside `Some` is a miss.
fn store_subscr_current_if_callback_free(
    namespace: pyre_object::PyObjectRef,
    key: pyre_object::PyObjectRef,
) -> Option<pyre_object::PyObjectRef> {
    unsafe {
        if pyre_object::is_module_dict(namespace) {
            if pyre_object::w_module_dict_is_object_strategy(namespace) {
                return None;
            }
            let key_text = pyre_object::unicodeobject::w_str_get_value_opt(key)?;
            return Some(
                pyre_object::w_module_dict_getitem_str(
                    namespace,
                    pyre_object::unicodeobject::prebuilt_str_storage(key_text),
                )
                .unwrap_or(std::ptr::null_mut()),
            );
        }
        if pyre_object::w_dict_is_empty_strategy(namespace) {
            return Some(std::ptr::null_mut());
        }
        pyre_object::w_dict_lookup_str_keyed(namespace, key, std::ptr::null_mut())
    }
}

/// Non-commit epilogue for the namespace bindings the walked region wrote:
/// restore each displaced value — or unbind the name that had none — in reverse
/// push order, so the replay re-derives the region's bindings from the pre-walk
/// namespace instead of reading the walk's own.
fn fbw_namespace_store_journal_rollback() {
    FBW_NAMESPACE_STORE_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        while let Some(entry) = entries.pop() {
            // A `STORE_SUBSCR` entry is shared. Restore it only while it is
            // still the object this walk wrote; a later store from another
            // thread stays in place.
            if let Some(written) = entry.written {
                match store_subscr_current_if_callback_free(entry.namespace, entry.name) {
                    Some(current) if current == written => {}
                    _ => continue,
                }
            }
            if !entry.loop_var {
                fbw_namespace_store_mark_rolled_back();
            }
            // SAFETY: the push gated `name` on the residual's own str name
            // operand and `namespace` on a live dict the frame still holds.
            unsafe {
                let name = pyre_object::unicodeobject::w_str_get_wtf8(entry.name);
                if entry.displaced.is_null() {
                    pyre_object::dictmultiobject::w_dict_delitem_wtf8_no_proxy(
                        entry.namespace,
                        name,
                    );
                } else {
                    pyre_object::dictmultiobject::w_dict_setitem_wtf8_no_proxy(
                        entry.namespace,
                        name,
                        entry.displaced,
                    );
                }
            }
        }
    });
}

/// Record the `sys_exc_value` a walked eager `set_current_exception`
/// displaces, for the in-place restore when the walk does not commit its
/// end state.  Pushed by [`try_walker_lower_exc_info_residual`] before it
/// applies the concrete store.
pub(crate) fn fbw_sys_exc_journal_push(displaced: pyre_object::PyObjectRef) {
    FBW_SYS_EXC_JOURNAL.with(|j| j.borrow_mut().push(displaced));
}

/// Read an exception's concrete traceback head before a bridge-entry recording
/// helper runs.  `None` means the concrete is not an exception and therefore
/// cannot receive a host-side attach.
pub(crate) fn fbw_traceback_journal_head(
    exception: pyre_object::PyObjectRef,
) -> Option<pyre_object::PyObjectRef> {
    if exception.is_null()
        || !(unsafe { pyre_object::is_exception(exception) }
            || pyre_interpreter::error::is_pyerror_object(exception))
    {
        return None;
    }
    Some(pyre_interpreter::error::exc_cell_application_traceback(
        exception,
    ))
}

/// Journal the node a bridge-entry recording helper concretely prepended.
/// An unchanged head means the helper declined the host attach.
pub(crate) fn fbw_traceback_journal_push_if_attached(
    exception: pyre_object::PyObjectRef,
    previous_head: Option<pyre_object::PyObjectRef>,
) {
    let Some(previous_head) = previous_head else {
        return;
    };
    let node = pyre_interpreter::error::exc_cell_application_traceback(exception);
    if node == previous_head {
        return;
    }
    debug_assert!(!node.is_null());
    debug_assert!(unsafe { pyre_interpreter::pytraceback::is_pytraceback(node) });
    debug_assert_eq!(
        unsafe { pyre_interpreter::pytraceback::w_pytraceback_get_w_next(node) },
        previous_head
    );
    // A carrier sub-walk that keeps its journals across the root continuation
    // attaches once per entered handler, so the log grows rather than asserting
    // a single attach; the rollback unwinds the entries in reverse push order.
    FBW_TRACEBACK_STORE_JOURNAL.with(|j| j.borrow_mut().push((exception, node)));
}

/// Commit-path epilogue: the walk's eager stores and appends stand; drop
/// the undo logs.
pub fn fbw_store_journal_commit() {
    FBW_STORE_JOURNAL.with(|j| j.borrow_mut().clear());
    FBW_LIST_EFFECT_JOURNAL.with(|j| j.borrow_mut().clear());
    FBW_APPEND_PROMOTE_JOURNAL.with(|j| j.borrow_mut().clear());
    FBW_CELL_STORE_JOURNAL.with(|j| j.borrow_mut().clear());
    // A committed walk's end state IS the region's result, so the namespace
    // bindings it wrote are the ones the frame goes on with.
    FBW_NAMESPACE_STORE_JOURNAL.with(|j| j.borrow_mut().clear());
    // A committed walk keeps its eager `sys_exc_value` store (the compiled
    // trace or the adopted end state carries the same exception state), so
    // drop the undo log without re-applying it.
    FBW_SYS_EXC_JOURNAL.with(|j| j.borrow_mut().clear());
    // The compiled trace owns the recorded attach and the authoritative walk
    // already applied this iteration's concrete node, so keep it in place.
    FBW_TRACEBACK_STORE_JOURNAL.with(|j| j.borrow_mut().clear());
    // #57 Option C: a committed walk's end-flush adopts the advanced
    // iterator + the body that consumed it (counted once), so the in-flight
    // items must NOT also be delivered — drop the stash (and with it the
    // per-entry body-effect signals).
    FBW_FORITER_INFLIGHT.with(|c| c.borrow_mut().clear());
}

/// Record a bridge/retrace recording walk's range-iterator cursor before its
/// eager advance, so the abort path can restore it ([`FBW_BRIDGE_ITER_JOURNAL`]).
/// Called from the range FOR_ITER specialization ONLY while `is_bridge_trace`.
pub(crate) fn fbw_bridge_iter_journal_push(
    iter: pyre_object::PyObjectRef,
    pre_current: i64,
    pre_remaining: i64,
) {
    FBW_BRIDGE_ITER_JOURNAL.with(|j| {
        j.borrow_mut().push(BridgeIterJournalEntry::Range {
            iter,
            pre_current,
            pre_remaining,
        })
    });
}

/// Record list-iterator state before a bridge walk mutates it.
pub(crate) fn fbw_bridge_list_iter_journal_push(
    iter: pyre_object::PyObjectRef,
    pre_seq: pyre_object::PyObjectRef,
    pre_index: isize,
) {
    fbw_bridge_cursor_journal_push(BridgeIterKind::List, iter, pre_seq, pre_index);
}

fn fbw_bridge_cursor_journal_push(
    kind: BridgeIterKind,
    iter: pyre_object::PyObjectRef,
    pre_seq: pyre_object::PyObjectRef,
    pre_index: isize,
) {
    FBW_BRIDGE_ITER_JOURNAL.with(|j| {
        j.borrow_mut().push(BridgeIterJournalEntry::Cursor {
            kind,
            iter,
            pre_seq,
            pre_index,
        })
    });
}

/// Whether [`fbw_bridge_iter_journal_capture`] can record `iter`.
///
/// List, list-reverse, and tuple iterators move only a cursor.  A generator,
/// `map`, dict/set iterator, itertools iterator, or user `__next__` does not:
/// nothing is recorded, and entry replay would call `__next__` again.
/// `try_walker_specialize_for_iter_next` folds a machine-word `range` before
/// this residual and journals that fold's own advance.
pub(crate) fn fbw_bridge_iter_journalable(iter: pyre_object::PyObjectRef) -> bool {
    if iter.is_null() {
        return false;
    }
    unsafe {
        pyre_object::is_list_iter(iter)
            || pyre_object::is_list_reverse_iter(iter)
            || pyre_object::is_tuple_iter(iter)
    }
}

/// Snapshot `iter`'s cursor.  Returns whether a cursor entry was pushed.
pub(crate) fn fbw_bridge_iter_journal_capture(iter: pyre_object::PyObjectRef) -> bool {
    if !fbw_bridge_iter_journalable(iter) {
        return false;
    }
    unsafe {
        let kind = if pyre_object::is_list_iter(iter) {
            BridgeIterKind::List
        } else if pyre_object::is_list_reverse_iter(iter) {
            BridgeIterKind::ListReverse
        } else {
            BridgeIterKind::Tuple
        };
        let (pre_seq, pre_index) = match kind {
            BridgeIterKind::List => (
                pyre_object::w_list_iter_seq(iter),
                pyre_object::w_list_iter_index(iter),
            ),
            BridgeIterKind::ListReverse => (
                pyre_object::w_list_reverse_iter_seq(iter),
                pyre_object::w_list_reverse_iter_index(iter),
            ),
            BridgeIterKind::Tuple => (
                pyre_object::w_tuple_iter_seq(iter),
                pyre_object::w_tuple_iter_index(iter),
            ),
        };
        fbw_bridge_cursor_journal_push(kind, iter, pre_seq, pre_index);
    }
    true
}

/// Non-commit epilogue for a bridge/retrace recording walk: restore each
/// iterator to the state it held before the walk mutated it, in reverse push
/// order.  The interpreter resume then re-consumes the item the aborted
/// recording had taken, so the iteration is executed exactly once.
pub(crate) fn fbw_bridge_iter_journal_rollback() {
    FBW_BRIDGE_ITER_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        while let Some(entry) = entries.pop() {
            match entry {
                BridgeIterJournalEntry::Range {
                    iter,
                    pre_current,
                    pre_remaining,
                } => unsafe {
                    pyre_object::functional::w_range_iter_set_cursor(
                        iter,
                        pre_current,
                        pre_remaining,
                    );
                },
                BridgeIterJournalEntry::Cursor {
                    kind,
                    iter,
                    pre_seq,
                    pre_index,
                } => unsafe {
                    let (set_seq, set_index): (
                        unsafe fn(pyre_object::PyObjectRef, pyre_object::PyObjectRef),
                        unsafe fn(pyre_object::PyObjectRef, isize),
                    ) = match kind {
                        BridgeIterKind::List => (
                            pyre_object::w_list_iter_set_seq,
                            pyre_object::w_list_iter_set_index,
                        ),
                        BridgeIterKind::ListReverse => (
                            pyre_object::w_list_reverse_iter_set_seq,
                            pyre_object::w_list_reverse_iter_set_index,
                        ),
                        BridgeIterKind::Tuple => (
                            pyre_object::w_tuple_iter_set_seq,
                            pyre_object::w_tuple_iter_set_index,
                        ),
                    };
                    set_seq(iter, pre_seq);
                    set_index(iter, pre_index);
                },
            }
        }
    });
}

/// Commit epilogue: a committed bridge recording keeps its advanced cursor
/// (the compiled bridge adopts it as the authoritative continuation), so drop
/// the undo log without restoring.
pub(crate) fn fbw_bridge_iter_journal_clear() {
    FBW_BRIDGE_ITER_JOURNAL.with(|j| j.borrow_mut().clear());
}

/// Pre-call cursor a list/range/zip `next` helper consume restores and
/// journals after dest-write (`fbw_foriter_finish_helper_consume`).
pub(crate) enum ForiterPendingCursor {
    List {
        index_before: isize,
        seq_before: pyre_object::PyObjectRef,
        seq_pin: Option<majit_gc::shadow_stack::OwnerRootGuard>,
    },
    Range {
        shape: RangeStepOneShape,
        current: i64,
        remaining: i64,
    },
    Zip,
}

/// Caller-opcode sample for an orthodox FOR_ITER helper whose consume has
/// not yet run. The specialization holds it as a local, or parks it on the
/// caller `SubWalkFrame` (`pyjitpl.py` `MetaInterp.perform_call` /
/// `MIFrame.make_result_of_lastop`) until dest-write.
pub(crate) struct ForiterPendingHelperConsume {
    pub(crate) caller_pc: usize,
    pub(crate) iter_op: OpRef,
    pub(crate) iter: pyre_object::PyObjectRef,
    pub(crate) iter_pin: Option<majit_gc::shadow_stack::OwnerRootGuard>,
    pub(crate) cursor: ForiterPendingCursor,
    pub(crate) journal_mark: FbwEffectJournalMark,
    pub(crate) body: InflightForiterBody,
    pub(crate) pre_fold_pos: majit_metainterp::recorder::TracePosition,
}

impl ForiterPendingHelperConsume {
    fn iter_now(&self) -> pyre_object::PyObjectRef {
        pinned_obj(&self.iter_pin, self.iter)
    }
}

/// Dest a list-append CALL still owes after the helper `finishframe`.
/// Opcode form is void; method form writes `None`; proxy writes the list.
pub(crate) enum ListAppendCallDest {
    Void,
    None {
        caller_pc: usize,
        dst: usize,
    },
    List {
        caller_pc: usize,
        dst: usize,
        list_op: OpRef,
    },
}

/// Caller-opcode bookkeeping after a dest-write helper `finishframe`.
///
/// The helper body's `setarrayitem_gc` / `setfield_gc` already applied the
/// store (`listobject.py W_ListObject.append` / `setitem` / `pop`,
/// `celldict.py write_cell`). This holds only the pyre journal and dest
/// write the caller still owes (`pyjitpl.py MIFrame.make_result_of_lastop`).
pub(crate) enum PendingHelperConsume {
    /// `fbw_list_journal_push_append`. The body's stores already grew the
    /// list; `w_list_append` runs only when the length is still `len_before`.
    ListAppend {
        list: pyre_object::PyObjectRef,
        list_pin: Option<majit_gc::shadow_stack::OwnerRootGuard>,
        value: pyre_object::PyObjectRef,
        value_pin: Option<majit_gc::shadow_stack::OwnerRootGuard>,
        len_before: usize,
        promote_journal_before: usize,
        dest: ListAppendCallDest,
    },
    /// STORE_SUBSCR list: journal root was pushed before the walk; decline
    /// pops it. The body's `setarrayitem_gc` already bumped the odometer.
    ListSetitem,
    /// `fbw_list_journal_push_pop_end`. Dest is the helper result.
    ListPop {
        list: pyre_object::PyObjectRef,
        list_pin: Option<majit_gc::shadow_stack::OwnerRootGuard>,
        len_before: usize,
        w_item: pyre_object::PyObjectRef,
        item_pin: Option<majit_gc::shadow_stack::OwnerRootGuard>,
        walk_start: majit_metainterp::recorder::TracePosition,
        caller_pc: usize,
    },
    /// Cell journal + in-place `write_cell` when the helper did not store.
    CellWrite {
        stored: pyre_object::PyObjectRef,
        stored_pin: Option<majit_gc::shadow_stack::OwnerRootGuard>,
        new_value: pyre_object::PyObjectRef,
        new_value_pin: Option<majit_gc::shadow_stack::OwnerRootGuard>,
        before_int: Option<i64>,
        before_obj: Option<pyre_object::PyObjectRef>,
        before_obj_pin: Option<majit_gc::shadow_stack::OwnerRootGuard>,
    },
}

impl PendingHelperConsume {
    fn list_now(
        pin: &Option<majit_gc::shadow_stack::OwnerRootGuard>,
        copied: pyre_object::PyObjectRef,
    ) -> pyre_object::PyObjectRef {
        pinned_obj(pin, copied)
    }

    /// Promote-journal / unjournaled-append rewind after a dest-write decline.
    /// `cut_trace` of the CALL is the driver's.
    pub(crate) fn needs_heap_reset(&self) -> bool {
        matches!(
            self,
            PendingHelperConsume::ListAppend { .. } | PendingHelperConsume::ListPop { .. }
        )
    }
}

/// Undo parked bookkeeping when a dest-write child declines to residual.
/// The driver then cuts to the opcode start (`suspend_trace_position`).
pub(crate) fn fbw_helper_consume_apply_unsupported_cut(consume: PendingHelperConsume) {
    match consume {
        PendingHelperConsume::ListAppend {
            list,
            list_pin,
            value: _,
            value_pin: _,
            len_before,
            promote_journal_before,
            dest: _,
        } => {
            let list = PendingHelperConsume::list_now(&list_pin, list);
            let promoted = fbw_append_promote_journal_len() > promote_journal_before;
            while fbw_append_promote_journal_len() > promote_journal_before {
                fbw_append_promote_journal_rollback_newest();
            }
            if !promoted && unsafe { pyre_object::w_list_len(list) } > len_before {
                fbw_rewind_unjournaled_list_append(list, len_before);
            }
        }
        PendingHelperConsume::ListSetitem => {
            fbw_store_journal_pop();
        }
        PendingHelperConsume::ListPop { .. } | PendingHelperConsume::CellWrite { .. } => {}
    }
}

/// Retire parked bookkeeping when the helper raised
/// (`pyjitpl.py MetaInterp.finishframe_exception`): no dest write and no
/// re-applied store. A store the body already executed before raising is
/// journaled so an aborted walk still rewinds it.
pub(crate) fn fbw_helper_consume_retire_after_raise(consume: PendingHelperConsume) {
    match consume {
        PendingHelperConsume::ListAppend {
            list,
            list_pin,
            len_before,
            ..
        } => {
            let list = PendingHelperConsume::list_now(&list_pin, list);
            if unsafe { pyre_object::w_list_len(list) } > len_before {
                fbw_list_journal_push_append(list, len_before);
            }
        }
        // The pre-walk journal root already covers a store that ran. It
        // stays journaled, so it counts on the executed-effect odometer.
        PendingHelperConsume::ListSetitem => {
            fbw_bump_executed_effect("store_journal");
        }
        PendingHelperConsume::ListPop {
            list,
            list_pin,
            len_before,
            w_item,
            item_pin,
            ..
        } => {
            let list = PendingHelperConsume::list_now(&list_pin, list);
            let w_item = PendingHelperConsume::list_now(&item_pin, w_item);
            if unsafe { pyre_object::w_list_len(list) } < len_before {
                fbw_list_journal_push_pop_end(list, len_before, w_item);
            }
        }
        PendingHelperConsume::CellWrite {
            stored,
            stored_pin,
            before_int,
            before_obj,
            before_obj_pin,
            ..
        } => {
            let stored = PendingHelperConsume::list_now(&stored_pin, stored);
            if let Some(before) = before_int {
                fbw_cell_store_journal_push(stored, before);
            } else if let Some(before) = before_obj {
                let before = PendingHelperConsume::list_now(&before_obj_pin, before);
                fbw_obj_cell_store_journal_push(stored, before);
            }
        }
    }
}

/// Run parked bookkeeping once the dest-write `finishframe` has written dest.
///
/// `Ok(false)`: `write_cell` replaced the cell, so the recorded in-place
/// store does not describe the namespace any more.
pub(crate) fn apply_pending_helper_consume<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    consume: PendingHelperConsume,
) -> Result<bool, DispatchError> {
    match consume {
        PendingHelperConsume::ListAppend {
            list,
            list_pin,
            value,
            value_pin,
            len_before,
            promote_journal_before: _,
            dest,
        } => {
            let list = PendingHelperConsume::list_now(&list_pin, list);
            let value = PendingHelperConsume::list_now(&value_pin, value);
            fbw_list_journal_push_append(list, len_before);
            if unsafe { pyre_object::w_list_len(list) } == len_before {
                unsafe { pyre_object::w_list_append(list, value) };
            }
            match dest {
                ListAppendCallDest::Void => {}
                ListAppendCallDest::None { caller_pc, dst } => {
                    let none_ref = ctx.trace_ctx.const_ref(pyre_object::w_none() as i64);
                    write_residual_call_result_to_dst(ctx, caller_pc, dst, 'r', none_ref)?;
                }
                ListAppendCallDest::List {
                    caller_pc,
                    dst,
                    list_op,
                } => {
                    write_residual_call_result_to_dst(ctx, caller_pc, dst, 'r', list_op)?;
                }
            }
            Ok(true)
        }
        PendingHelperConsume::ListSetitem => {
            // `fbw_store_journal_root` pushed without bumping; the kept
            // root is one journal entry on the executed-effect odometer.
            fbw_bump_executed_effect("store_journal");
            Ok(true)
        }
        PendingHelperConsume::ListPop {
            list,
            list_pin,
            len_before,
            w_item,
            item_pin,
            walk_start,
            caller_pc,
        } => {
            let list = PendingHelperConsume::list_now(&list_pin, list);
            let w_item = PendingHelperConsume::list_now(&item_pin, w_item);
            if unsafe { pyre_object::w_list_len(list) } == len_before
                && subwalk_guard_follows_store(ctx.trace_ctx, walk_start)
            {
                return Err(DispatchError::OrthodoxSubWalkTraceUnsupported {
                    pc: caller_pc,
                    symbolic: 0,
                });
            }
            fbw_list_journal_push_pop_end(list, len_before, w_item);
            if unsafe { pyre_object::w_list_len(list) } == len_before {
                unsafe { pyre_object::w_list_pop_end(list) };
            }
            Ok(true)
        }
        PendingHelperConsume::CellWrite {
            stored,
            stored_pin,
            new_value,
            new_value_pin,
            before_int,
            before_obj,
            before_obj_pin,
        } => {
            let stored = PendingHelperConsume::list_now(&stored_pin, stored);
            let new_value = PendingHelperConsume::list_now(&new_value_pin, new_value);
            let before_obj =
                before_obj.map(|obj| PendingHelperConsume::list_now(&before_obj_pin, obj));
            if let Some(before) = before_int {
                fbw_cell_store_journal_push(stored, before);
            } else if let Some(before) = before_obj {
                fbw_obj_cell_store_journal_push(stored, before);
            }
            let already_stored = unsafe {
                if let Some(before) = before_int {
                    pyre_object::celldict::is_int_mutable_cell(stored)
                        && (*(stored as *const pyre_object::celldict::IntMutableCell)).intvalue
                            != before
                } else if let Some(before) = before_obj {
                    pyre_object::celldict::is_object_mutable_cell(stored)
                        && (*(stored as *const pyre_object::celldict::ObjectMutableCell)).w_value
                            != before
                } else {
                    false
                }
            };
            if already_stored {
                return Ok(true);
            }
            let replaced = unsafe { pyre_object::celldict::write_cell(Some(stored), new_value) };
            Ok(replaced.is_none())
        }
    }
}

/// Restore a range cursor and cut to the specialization's pre-fold position.
pub(crate) fn fbw_foriter_apply_pending_unsupported_cut(
    trace_ctx: &mut TraceCtx,
    pending: ForiterPendingHelperConsume,
) {
    if let ForiterPendingCursor::Range {
        current, remaining, ..
    } = pending.cursor
    {
        let iter = pending.iter_now();
        if !iter.is_null() {
            unsafe {
                pyre_object::functional::w_range_iter_set_cursor(iter, current, remaining);
            }
        }
    }
    if matches!(pending.cursor, ForiterPendingCursor::List { .. }) && fbw_debug_abort_enabled() {
        eprintln!(
            "[decline-why] LIST-ITER-DESCR-NEXT pc={}",
            pending.caller_pc
        );
    }
    trace_ctx.cut_trace_with_snapshots(pending.pre_fold_pos);
}

pub(crate) fn fbw_foriter_cut_pending_consume<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    mut pending: Option<ForiterPendingHelperConsume>,
    error: DispatchError,
) -> Result<Option<OpRef>, DispatchError> {
    if abort_blackhole_latched() {
        return Err(error);
    }
    if let Some(pending) = pending.as_mut()
        && let Some(now) = walker_concrete_ref_object(ctx, pending.iter_op)
    {
        pending.iter = now;
    }
    if let Some(pending) = pending {
        fbw_foriter_apply_pending_unsupported_cut(ctx.trace_ctx, pending);
    }
    Ok(None)
}

/// Caller-opcode FOR_ITER consume after a list/range/zip helper `next`.
/// `helper_ran_in_child` is the child-frame `finishframe` path: the helper
/// already executed its stores, so first-pass `replay` / `shape.replay`
/// stay off.
pub(crate) fn fbw_foriter_finish_helper_consume<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    pending: ForiterPendingHelperConsume,
    item_op: OpRef,
    helper_ran_in_child: bool,
) -> Result<bool, DispatchError> {
    match pending.cursor {
        ForiterPendingCursor::List {
            index_before,
            seq_before,
            ref seq_pin,
        } => finish_list_helper_consume(
            ctx,
            item_op,
            helper_ran_in_child,
            pending.iter_op,
            pending.iter_now(),
            pinned_obj(seq_pin, seq_before),
            index_before,
            pending.journal_mark,
            pending.body,
        ),
        ForiterPendingCursor::Range {
            shape,
            current,
            remaining,
        } => finish_range_helper_consume(
            ctx,
            item_op,
            helper_ran_in_child,
            pending.iter_op,
            pending.iter_now(),
            shape,
            current,
            remaining,
            pending.journal_mark,
            pending.body,
        ),
        ForiterPendingCursor::Zip => {
            if let Some(item) =
                walker_concrete_ref_object(ctx, item_op).filter(|item| !item.is_null())
            {
                fbw_foriter_inflight_capture(
                    InflightForiterOwner::current(ctx.session),
                    item,
                    pending.body,
                    true,
                );
            }
            Ok(true)
        }
    }
}

fn finish_list_helper_consume<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    item_op: OpRef,
    helper_ran_in_child: bool,
    iter_op: OpRef,
    iter_obj: pyre_object::PyObjectRef,
    seq_before: pyre_object::PyObjectRef,
    index_before: isize,
    journal_mark: FbwEffectJournalMark,
    body: InflightForiterBody,
) -> Result<bool, DispatchError> {
    let iter_now = walker_concrete_ref_object(ctx, iter_op).unwrap_or(iter_obj);
    fbw_gc_store_journal_keep_since(journal_mark, iter_now);
    let index_after = unsafe { pyre_object::w_list_iter_index(iter_now) };
    let seq_after = unsafe { pyre_object::w_list_iter_seq(iter_now) };
    let cursor_unchanged = seq_after == seq_before && index_after == index_before;
    let item = walker_concrete_ref_object(ctx, item_op).filter(|item| !item.is_null());
    let exhausted = item.is_none()
        && matches!(
            ctx.trace_ctx.concrete_of_opref(item_op),
            Some(majit_ir::Value::Ref(r)) if r.as_usize() == 0
        );
    let replay =
        !helper_ran_in_child && cursor_unchanged && !seq_before.is_null() && index_before >= 0;
    let cursor_moved = !cursor_unchanged || (replay && (item.is_some() || exhausted));
    let journaled = cursor_moved && ctx.trace_ctx.is_bridge_trace;
    if journaled {
        fbw_bridge_list_iter_journal_push(iter_now, seq_before, index_before);
    }
    if cursor_moved && !journaled {
        fbw_bump_executed_effect("list-iter-root-consume");
    }
    if let Some(item) = item {
        if replay {
            unsafe { pyre_object::w_list_iter_set_index(iter_now, index_before + 1) };
        }
        fbw_foriter_inflight_capture(
            InflightForiterOwner::current(ctx.session),
            item,
            body,
            journaled,
        );
    } else if exhausted && replay {
        unsafe { pyre_object::w_list_iter_set_seq(iter_now, pyre_object::PY_NULL) };
    }
    Ok(true)
}

fn finish_range_helper_consume<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    item_op: OpRef,
    helper_ran_in_child: bool,
    iter_op: OpRef,
    iter_obj: pyre_object::PyObjectRef,
    shape: RangeStepOneShape,
    concrete_current: i64,
    concrete_remaining: i64,
    journal_mark: FbwEffectJournalMark,
    body: InflightForiterBody,
) -> Result<bool, DispatchError> {
    let Some(iter_obj) = range_iter_now(ctx, iter_op, iter_obj) else {
        return Ok(false);
    };
    let concrete_continues = concrete_remaining != 0;
    fbw_gc_store_journal_keep_since(journal_mark, iter_obj);
    if concrete_continues && !helper_ran_in_child {
        let (after, _, _) = unsafe { pyre_object::functional::w_range_iter_fields(iter_obj) };
        if after == concrete_current {
            let concrete_item = unsafe { shape.replay(iter_obj) };
            if concrete_item.is_null() {
                return Ok(false);
            }
            ctx.trace_ctx
                .set_opref_concrete(item_op, Value::Ref(majit_ir::GcRef(concrete_item as usize)));
        }
    }
    let Some(concrete_item_ptr) = walker_concrete_ref_object(ctx, item_op) else {
        return Ok(true);
    };
    if !concrete_continues {
        return Ok(true);
    }
    let iter_obj = walker_concrete_ref_object(ctx, iter_op).unwrap_or(iter_obj);
    fbw_bridge_iter_journal_push(iter_obj, concrete_current, concrete_remaining);
    fbw_foriter_inflight_capture(
        InflightForiterOwner::current(ctx.session),
        concrete_item_ptr,
        body,
        true,
    );
    Ok(true)
}

fn range_iter_now<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    iter_op: OpRef,
    iter_obj: pyre_object::PyObjectRef,
) -> Option<pyre_object::PyObjectRef> {
    if iter_op.is_constant() {
        Some(iter_obj)
    } else {
        match ctx.trace_ctx.concrete_of_opref(iter_op) {
            Some(Value::Ref(r)) => Some(r.as_usize() as pyre_object::PyObjectRef),
            _ => None,
        }
    }
}

/// Record the in-flight FOR_ITER continuation (#57 Option C): the consumed
/// item the `for_iter_next` residual produced and its FOR_ITER body coordinate.
/// Called from the residual
/// executor's success arm when the helper is [`RuntimeHelperKind::ForIterNext`]
/// and it produced a non-null item (a null item is the exhaustion arm — no
/// body runs, nothing to deliver).  The stack mirrors loop nesting: a consume
/// of a DIFFERENT (deeper) FOR_ITER pushes a new entry on top of the loops
/// that enclose it, while a re-consume of a FOR_ITER ALREADY on the stack is
/// that exact JitCode/opcode advancing to its next iteration — every entry
/// above it belongs to nested loops that have run to completion inside the
/// prior body, so they are popped, and the loop's own entry is replaced (a
/// fresh body-effect window).  The outer loop's in-flight item is thus no
/// longer destroyed by an inner consume, and a completed inner loop leaves no
/// stale entry.
///
/// "Already on the stack" means the same `owner` as well as the same `body`:
/// another activation of the loop's code is another `MIFrame`
/// (`MetaInterp.newframe`) with its own item.
pub(crate) fn fbw_foriter_inflight_capture(
    owner: InflightForiterOwner,
    item: pyre_object::PyObjectRef,
    body: InflightForiterBody,
    consume_journaled: bool,
) {
    FBW_FORITER_INFLIGHT.with(|c| {
        let mut stack = c.borrow_mut();
        // The "body effect since consume" window restarts at each consume:
        // only effects committed after THIS consume can double on a re-run of
        // THIS iteration's body (Finding #1).  A fresh entry starts clear.
        // `consume_journaled` is the cursor snapshot from
        // [`fbw_bridge_iter_journal_capture`] (or a range/zip fold's own push).
        // An unjournaled consume is not replay-safe: `convert_and_run_from_pyjitpl`
        // has to continue the frame, because entry replay calls `__next__` again.
        let entry = InflightForiter {
            item,
            owner,
            body,
            body_effect_since_consume: false,
            body_completed: false,
            consume_journaled,
        };
        let Some(_body_pc) = inflight_foriter_body_pc(body) else {
            // An unresolvable native coordinate cannot identify an existing
            // loop. Keep this item as a distinct entry; later consumers also
            // refuse it conservatively instead of guessing a Python pc.
            stack.push(entry);
            return;
        };
        match stack
            .iter()
            .position(|e| e.owner == owner && e.body == body)
        {
            Some(at) => {
                stack.truncate(at + 1);
                stack[at] = entry;
            }
            None => stack.push(entry),
        }
    });
}

/// Whether an in-flight FOR_ITER item is currently captured (a consume ran
/// this iteration and no commit/abort has cleared it yet).  Sampled by the
/// residual executor to decide whether a non-elidable concrete mutation
/// counts as a body effect committed after the consume (Finding #1).
pub(crate) fn fbw_foriter_inflight_active() -> bool {
    FBW_FORITER_INFLIGHT.with(|c| !c.borrow().is_empty())
}

/// An in-flight consume whose cursor [`fbw_bridge_iter_journal_capture`] did
/// not record.  Entry replay would call `__next__` again;
/// `convert_and_run_from_pyjitpl` continues the frame instead.
pub(crate) fn fbw_foriter_unjournaled_consume() -> bool {
    FBW_FORITER_INFLIGHT.with(|c| c.borrow().iter().any(|entry| !entry.consume_journaled))
}

/// Mark the in-flight entry for `body` body-completed: a NEW
/// `for_iter_next` attempt is being dispatched for the same FOR_ITER, so the
/// prior consumed item's body has run to completion (the walk is back at the
/// header).  Called from the residual dispatch BEFORE the call executes so an
/// attempt that aborts mid-way (a kept-stack guard on the exhaustion arm)
/// still leaves the completion recorded; a successful attempt replaces the
/// entry with a fresh one anyway ([`fbw_foriter_inflight_capture`]).
pub(crate) fn fbw_foriter_inflight_mark_attempt(
    owner: InflightForiterOwner,
    body: InflightForiterBody,
) {
    FBW_FORITER_INFLIGHT.with(|c| {
        let Some(_body_pc) = inflight_foriter_body_pc(body) else {
            return;
        };
        if let Some(entry) = c
            .borrow_mut()
            .iter_mut()
            .find(|e| e.owner == owner && e.body == body)
        {
            entry.body_completed = true;
        }
    });
}

/// Flag that a non-elidable concrete residual committed an irreversible heap
/// mutation after the in-flight FOR_ITER consume (Finding #1, R1).  A mutation
/// committed while several FOR_ITER items are in flight is "after" every one
/// of them — re-running ANY of their bodies on delivery re-applies it — so
/// mark every active entry.
pub(crate) fn fbw_mark_foriter_body_effect_since_consume() {
    FBW_FORITER_INFLIGHT.with(|c| {
        for entry in c.borrow_mut().iter_mut() {
            entry.body_effect_since_consume = true;
        }
    });
}

/// Drop every in-flight FOR_ITER entry. Blackhole adoption
/// (`convert_and_run_from_pyjitpl` / `_copy_data_from_miframe`) holds the
/// item in a register, so the legacy deliver must not re-apply it.
pub fn fbw_foriter_inflight_clear() {
    FBW_FORITER_INFLIGHT.with(|c| c.borrow_mut().clear());
}

/// Drop the items `owner` consumed. `MetaInterp.popframe` (`pyjitpl.py`)
/// discards the finished `MIFrame` with its value stack, so once an inlined
/// callee has returned or raised, or its loop has gone to `CALL_ASSEMBLER`,
/// none of its FOR_ITER items is left to deliver. Other frames' entries stay.
pub(crate) fn fbw_foriter_inflight_popframe(owner: InflightForiterOwner) {
    FBW_FORITER_INFLIGHT.with(|c| c.borrow_mut().retain(|e| e.owner != owner));
}

/// Whether a body effect committed since the most-recent in-flight FOR_ITER
/// consume (Finding #1, R1) — the top entry, the one [`fbw_foriter_inflight_take`]
/// delivers.
pub(crate) fn fbw_foriter_body_effect_since_consume() -> bool {
    FBW_FORITER_INFLIGHT
        .with(|c| c.borrow().last().map(|e| e.body_effect_since_consume))
        .unwrap_or(false)
}

/// Resolved `body_pc` of the most-recent (top) in-flight FOR_ITER entry — the
/// FOR_ITER continue-arm fallthrough, i.e. the pc of the loop-variable store
/// that binds the just-consumed item.  `None` when no item is in flight or its
/// coordinate is an unresolvable native pc.
pub(crate) fn fbw_foriter_inflight_top_body_pc() -> Option<usize> {
    FBW_FORITER_INFLIGHT.with(|c| {
        c.borrow()
            .last()
            .and_then(|e| inflight_foriter_body_pc(e.body))
    })
}

/// Whether ANY R1 committed-body-effect signal is currently present: the
/// body-effect-since-consume flag or either journal non-empty. These are the
/// exact signals
/// [`fbw_foriter_inflight_take`] consults to REFUSE delivery, and `take`
/// leaves them untouched.  Exposed for the deliver-path loud-failure
/// debug-assert (#57 Finding #3): a successful take (delivery) while any
/// signal stands would be a silent double, so the deliver site asserts this
/// is `false` in debug builds. An unjournaled effect is deliberately NOT a
/// member: it is recorded-but-unexecuted work that only this legacy replay
/// will apply, so it requires delivery rather than making delivery unsafe.
pub fn fbw_foriter_any_body_effect_signal() -> bool {
    fbw_foriter_body_effect_since_consume()
        || fbw_store_journal_len() != 0
        || FBW_LIST_EFFECT_JOURNAL.with(|j| j.borrow().len()) != 0
        || FBW_CELL_STORE_JOURNAL.with(|j| j.borrow().len()) != 0
}

/// Take the in-flight FOR_ITER continuation for delivery on a trace abort
/// (#57 Option C).  Returns `(consumed_item, body_pc)` and clears the stash
/// so it is delivered at most once.
///
/// R1 (double-apply guard): delivery resumes the live frame at the FOR_ITER
/// body, so any body op that ALREADY ran concretely during the aborted walk
/// would be re-applied.  C may DELIVER only when it can PROVE no body effect
/// committed for the in-flight iteration — then re-running the body cannot
/// double. Two signal classes cover every committed body effect:
///
/// * `fbw_foriter_body_effect_since_consume()` — a non-elidable concrete
///   residual mutated the heap OUTSIDE the journals after the consume (a dict
///   `store_subscr_fn`, an unmodeled container method).  Irreversible: the
///   mutation already stands on the live heap, so a body re-run would double
///   it (Finding #1).
/// * either journal non-empty (`FBW_STORE_JOURNAL` list setitem /
///   `FBW_LIST_EFFECT_JOURNAL` list append/pop). On the production abort path
///   `fbw_store_journal_rollback` empties these BEFORE this take, so this is
///   normally false here; the check is a belt-and-suspenders refusal in case
///   a future caller takes before the rollback.
/// Any signal set → refuse delivery (drop the stash → the legacy bypass keeps
/// the prior drop-on-abort behaviour for that shape, never a double).
/// `fbw_has_unjournaled_effect()` is the converse for abort-path delivery: a
/// declined residual is recorded symbolically. CloseLoop treats that flag
/// as a flush veto (`pyjitpl.py` `execute_and_record_varargs` /
/// [`loop_end_may_commit_walk_frame`]); this take still must not suppress
/// delivery of the consumed item or a remaining abort-path replay starts
/// at the next iteration and drops this one.
/// `for_mutate` aborts BEFORE the append's effect, so both signal classes are
/// clear at the abort point — the clean continuation case.
/// Which stash entry a take removes, given the indices of the portal frame's
/// entries that matched the parked frame and the topmost portal-owned entry.
/// `None` when the portal frame owns no entry.
///
/// Only the portal frame's own entries ([`InflightForiterOwner::is_portal`])
/// are candidates: `foriter_body_matches_frame` decides on the frame's CODE and
/// body pc, so an inlined activation of the same code answers it identically,
/// and only the owner tells the two items apart.  A second candidate is still
/// possible when one loop was captured under both a Python-pc and a JitCode
/// coordinate; it falls back to the portal frame's top entry, whose header
/// check then refuses and drops.  The fallback never reaches an inlined
/// activation's entry: a recursive callee's item names the same header, so the
/// header check would pass it and push another activation's VALUE onto the
/// portal frame.  Wrong-frame delivery is a wrong value and the drop is only a
/// loss, so never trading one for the other is what makes reaching past the
/// top safe at all.
fn inflight_take_index(
    top_portal: Option<usize>,
    mut matching: impl Iterator<Item = usize>,
) -> Option<usize> {
    match (matching.next(), matching.next()) {
        (Some(only), None) => Some(only),
        _ => top_portal,
    }
}

/// The census key for one stash entry.  The live frame the legacy delivery
/// site passes is the portal frame, but an inline sub-walk's consumed item
/// belongs to its own JitCode, so an entry that names one is keyed by THAT
/// code; a legacy Python-pc entry, and an unresolvable identity (a negative
/// index), fall back to the live frame's.  The resolution borrows the
/// metainterp state, so callers must ask only while the census is collecting.
fn inflight_census_key(
    fallback_code_ptr: usize,
    body: InflightForiterBody,
) -> Option<(usize, usize)> {
    let body_pc = inflight_foriter_body_pc(body)?;
    let code_ptr = match body {
        InflightForiterBody::Jit { jitcode_index, .. } => {
            crate::state::raw_code_for_jitcode_index(jitcode_index)
                .map_or(fallback_code_ptr, |code| code as usize)
        }
        _ => fallback_code_ptr,
    };
    Some((code_ptr, body_pc))
}

thread_local! {
    /// The census key of the entry [`fbw_foriter_inflight_take`] last handed
    /// out.  The take is the only place that can resolve that key, but only
    /// the deliver site knows whether the push happened, so the key waits here
    /// for whichever of [`fbw_foriter_report_delivered`] /
    /// [`fbw_foriter_report_refused_header`] reports.  It holds no object
    /// reference, so it is not a GC root area the way the stash itself is.
    static FORITER_INFLIGHT_PENDING: std::cell::Cell<Option<(usize, usize)>> =
        const { std::cell::Cell::new(None) };
    /// `consume_journaled` of the entry [`fbw_foriter_inflight_take`] last
    /// handed out.  [`fbw_foriter_report_refused_header`] reads it: a journaled
    /// cursor that [`fbw_bridge_iter_journal_rollback`] restored is re-read,
    /// not lost.
    static FORITER_INFLIGHT_PENDING_JOURNALED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

fn census_report_pending(outcome: super::ForiterInflightOutcome) {
    if !super::foriter_inflight_census_enabled() {
        return;
    }
    if let Some((code_ptr, body_pc)) = FORITER_INFLIGHT_PENDING.with(|slot| slot.take()) {
        super::census_record_foriter_inflight(code_ptr, body_pc, outcome);
    }
}

/// Report that the item the take handed out was pushed and the frame
/// repositioned to its body pc — the one outcome that costs no iteration.
pub fn fbw_foriter_report_delivered() {
    // The delivered item owns the advanced cursor.  Drop the pre-advance
    // snapshot so a later refuse cannot roll this consume back.
    fbw_bridge_iter_journal_clear();
    FORITER_INFLIGHT_PENDING_JOURNALED.with(|slot| slot.set(false));
    census_report_pending(super::ForiterInflightOutcome::Delivered);
}

/// Report that the take's item was dropped after all, because the live frame
/// was not parked at the header its body pc names.  That is one lost iteration,
/// so it bumps the gated tally as well as the census column.
pub fn fbw_foriter_report_refused_header() {
    // The frame is parked at the pc the walk entered from, which is before
    // everything the walk executed, so the resume re-reaches this FOR_ITER.
    // Restoring the cursor makes it re-consume the item the walk took; without
    // it the resume reads the NEXT one and the iteration is lost.  The R1
    // refusal below restores the cursor on the same reasoning, but only on its
    // no-committed-effect half: re-consuming re-runs the body, which would
    // double an effect that already stands on the live heap.
    //
    // A journaled cursor that this rollback (or the bridge epilogue's earlier
    // one) put back is re-read by the resume, not lost.  An unjournaled consume
    // has nothing to restore, so its item is dropped.
    let journaled = FORITER_INFLIGHT_PENDING_JOURNALED.with(|slot| slot.replace(false));
    fbw_bridge_iter_journal_rollback();
    if !journaled {
        crate::trace::fbw_diag::record_foriter_item_dropped();
    }
    census_report_pending(super::ForiterInflightOutcome::RefusedHeader);
}

pub fn fbw_foriter_inflight_take(
    fallback_code_ptr: usize,
    frame: usize,
    resume_py_pc: usize,
) -> Option<(pyre_object::PyObjectRef, usize)> {
    // Take the entry that belongs to the header the live frame is PARKED at,
    // then drop the rest: one take still delivers at most one item and leaves
    // nothing for a subsequent deliver call.
    //
    // Selecting the most-recent entry instead loses an iteration whenever two
    // FOR_ITERs of one frame are in flight at once, which needs no nesting of
    // frames: an outer `list` loop captures through the residual leg
    // (`residual_call.rs`, `ForIterNext`) while a `range` body inside it
    // captures through the specialised leg (`specialize.rs`, `w_range_iter_next`).
    // `deliver_inflight_foriter_item` can only push at the header the frame is
    // parked on, so a most-recent entry naming the INNER body pc fails its
    // header check and is refused — and the `clear` below has already destroyed
    // the outer entry, which that same frame COULD have taken. Neither item is
    // delivered and the outer iteration is lost. Matching the frame first
    // delivers the deliverable one; the entries that no frame can accept keep
    // the single-slot drop.
    //
    let census_on = super::foriter_inflight_census_enabled();
    // The body coordinate of the FOR_ITER the frame is parked at, past any
    // `EXTENDED_ARG` prefix ([`foriter_body_pc_at`]).  A resume pc that does
    // not decode to a FOR_ITER keeps the plain `resume_py_pc + 1`.
    let parked_body_pc = foriter_body_pc_at(frame, resume_py_pc).unwrap_or(resume_py_pc + 1);
    let (stash, dropped) = FBW_FORITER_INFLIGHT.with(|c| {
        let mut stack = c.borrow_mut();
        let at = inflight_take_index(
            stack.iter().rposition(|entry| entry.owner.is_portal()),
            stack
                .iter()
                .enumerate()
                .filter(|(_, entry)| {
                    entry.owner.is_portal()
                        && foriter_body_matches_frame(entry.body, frame, parked_body_pc)
                })
                .map(|(at, _)| at),
        );
        let picked = at.map(|at| stack.remove(at));
        // Everything still standing is about to be destroyed by the clear, and
        // each one is an iteration whose consumed item nothing will hand back.
        // Name them before they go: a census that reports only what the take
        // RETURNED cannot see this column at all.
        let dropped = if census_on {
            stack.iter().map(|entry| entry.body).collect()
        } else {
            Vec::new()
        };
        stack.clear();
        (picked, dropped)
    });
    for body in dropped {
        if let Some((code_ptr, dropped_pc)) = inflight_census_key(fallback_code_ptr, body) {
            super::census_record_foriter_inflight(
                code_ptr,
                dropped_pc,
                super::ForiterInflightOutcome::DroppedUnmatched,
            );
        }
    }
    let stash = stash?;
    let body_effect = stash.body_effect_since_consume;
    let Some(body_pc) = inflight_foriter_body_pc(stash.body) else {
        // The entry is already out of the stash and its coordinate cannot be
        // resolved to a Python body pc, so nothing downstream can push it: the
        // iteration it belongs to is lost the same way the two refusals below
        // lose one.
        crate::trace::fbw_diag::record_foriter_item_dropped();
        return None;
    };
    let key = if census_on {
        inflight_census_key(fallback_code_ptr, stash.body)
    } else {
        None
    };
    let store_len = fbw_store_journal_len();
    let append_len = FBW_LIST_EFFECT_JOURNAL.with(|j| j.borrow().len());
    let cell_store_len = FBW_CELL_STORE_JOURNAL.with(|j| j.borrow().len());
    let unjournaled = fbw_has_unjournaled_effect();
    // A rolled-back namespace binding the delivery cannot re-apply: the
    // reposition runs the FOR_ITER body, not the region ahead of it, so a
    // binding written before the consume would stay undone.
    let namespace_rolled_back = fbw_namespace_store_rolled_back();
    let committed_effect = body_effect || store_len != 0 || append_len != 0 || cell_store_len != 0;
    if committed_effect || namespace_rolled_back {
        // Delivery still refuses: a standing body effect must not also be
        // pushed onto the header stack (that would yield the item twice).
        // The live frame is parked at the FOR_ITER header
        // (`fbw_exit_last_instr_rollback`), so a journaled cursor has to
        // go back with it — `fbw_foriter_report_refused_header` already
        // restores unconditionally. Leaving the cursor advanced here is
        // what drops a `range()` item after BuiltinRange retired
        // (`attr_instance_shadows_class` / `dict_hash_protocol`: one
        // `GotoIfNotValueNotConcrete` abort, `fbw_foriter_item_dropped`).
        // `pyjitpl.py` abort continues `interpret()` from the current
        // opcode; FBW rewinds, and the cursor restore is that rewind's
        // compensation. The interpreter's FOR_ITER then re-yields the
        // restored item once. An unjournaled consume has nothing to put
        // back, so that item stays dropped.
        fbw_bridge_iter_journal_rollback();
        if !stash.consume_journaled {
            crate::trace::fbw_diag::record_foriter_item_dropped();
        }
        if let Some((code_ptr, body_pc)) = key {
            super::census_record_foriter_inflight(
                code_ptr,
                body_pc,
                super::ForiterInflightOutcome::RefusedEffect,
            );
        }
        if fbw_debug_abort_enabled() {
            eprintln!(
                "[fbw-foriter] deliver REFUSED (body effect committed since consume) body_pc={} \
                 body_effect={body_effect} store_journal_len={store_len} \
                 append_journal_len={append_len} unjournaled={unjournaled} \
                 namespace_rolled_back={namespace_rolled_back} \
                 consume_journaled={} — cursor restored, item not delivered",
                body_pc, stash.consume_journaled
            );
        }
        return None;
    }
    // NOT recorded as delivered here: the deliver site still refuses on its
    // header check, and counting the take as a delivery is what let a refusal
    // read as a success. Park the key for whichever of the two reports runs.
    FORITER_INFLIGHT_PENDING.with(|slot| slot.set(key));
    FORITER_INFLIGHT_PENDING_JOURNALED.with(|slot| slot.set(stash.consume_journaled));
    if fbw_debug_abort_enabled() {
        eprintln!(
            "[fbw-foriter] deliver item=0x{:x} body_pc={} store_journal_len={store_len} \
             unjournaled={unjournaled}",
            stash.item as usize, body_pc,
        );
    }
    Some((stash.item, body_pc))
}

#[cfg(test)]
mod foriter_delivery_tests {
    use super::*;

    /// The root portal frame of one walk session.
    const OWNER: InflightForiterOwner = InflightForiterOwner {
        session: 1,
        call_id: 0,
    };

    /// The census columns, for a test that just drove one outcome.  Reading
    /// them is why `foriter_inflight_census_enabled` is unconditionally true
    /// under `cfg(test)`: no corpus fixture reaches a refusal, so these are
    /// the only place the refusal columns are ever non-zero.
    fn row(body_pc: usize) -> super::super::ForiterInflightCensusCounts {
        super::super::census_foriter_inflight_row(0, body_pc)
    }

    fn reset() {
        fbw_store_journal_reset();
        super::super::census_foriter_inflight_reset();
    }

    /// The gated `fbw_foriter_item_dropped` tally.  It is one process-wide
    /// atomic while the census columns are thread-local, so a test asserts the
    /// DIRECTION of its own bump rather than an absolute value — another test
    /// on another thread may bump it in between.  What is being proven here is
    /// the wiring: the census column and the tally move on the same line.
    fn dropped_tally() -> u64 {
        crate::trace::fbw_diag::get(crate::trace::fbw_diag::FORITER_ITEM_DROPPED)
    }

    /// A live frame over code with an outer and an inner `for`, and the
    /// coordinates the take matches against: the pc the frame parks at for
    /// the outer loop, and each loop's body pc (`semantic_fallthrough_pc` of its FOR_ITER unit).
    struct LoopFrame {
        frame: pyre_interpreter::pyframe::FrameBox,
        outer_header: usize,
        outer_body: usize,
        inner_body: usize,
        not_a_header: usize,
    }

    impl LoopFrame {
        fn addr(&self) -> usize {
            &*self.frame as *const pyre_interpreter::pyframe::PyFrame as usize
        }
    }

    fn function_code(src: &str) -> pyre_interpreter::CodeObject {
        use pyre_interpreter::bytecode::ConstantData;
        use pyre_interpreter::{Mode, compile_source};
        let module = compile_source(src, Mode::Exec).expect("compile should succeed");
        module
            .constants
            .iter()
            .find_map(|c| match c {
                ConstantData::Code { code } => Some((**code).clone()),
                _ => None,
            })
            .expect("source should contain a function body")
    }

    fn foriter_units(code: &pyre_interpreter::CodeObject) -> Vec<usize> {
        (0..code.instructions.len())
            .filter(|&u| {
                matches!(
                    pyre_interpreter::decode_instruction_at(code, u),
                    Some((pyre_interpreter::Instruction::ForIter { .. }, _))
                )
            })
            .collect()
    }

    fn loop_frame() -> LoopFrame {
        pyre_interpreter::test_hooks::install_hash_hook();
        let code =
            function_code("def f(xs):\n    for x in xs:\n        for y in x:\n            pass\n");
        let units = foriter_units(&code);
        assert_eq!(units.len(), 2);
        let outer = units[0];
        let inner = units[1];
        assert!(!matches!(
            pyre_interpreter::decode_instruction_at(&code, outer - 1),
            Some((pyre_interpreter::Instruction::ExtendedArg, _))
        ));
        let outer_header = outer;
        let outer_body = crate::pyjitpl::semantic_fallthrough_pc(&code, outer);
        let inner_body = crate::pyjitpl::semantic_fallthrough_pc(&code, inner);
        let not_a_header = 0;
        let frame = pyre_interpreter::pyframe::PyFrame::new(code).expect("frame allocation");
        let lf = LoopFrame {
            frame,
            outer_header,
            outer_body,
            inner_body,
            not_a_header,
        };
        assert_eq!(super::super::foriter_unit_at(lf.addr(), not_a_header), None);
        assert_eq!(
            super::super::foriter_unit_at(lf.addr(), outer_header),
            Some(outer)
        );
        lf
    }

    /// `for y in xs: yield y` — FOR_ITER, STORE_FAST, LOAD_FAST_BORROW, YIELD, RESUME.
    struct YieldLoopFrame {
        frame: pyre_interpreter::pyframe::FrameBox,
        header: usize,
        store: usize,
        load: usize,
        yield_cache: Option<usize>,
        resume: usize,
    }

    fn yield_loop_frame() -> YieldLoopFrame {
        let code = function_code("def f(xs):\n    for y in xs:\n        yield y\n");
        let units = foriter_units(&code);
        assert_eq!(units.len(), 1);
        let header = units[0];
        let store = crate::pyjitpl::semantic_fallthrough_pc(&code, header);
        let load = crate::pyjitpl::semantic_fallthrough_pc(&code, store);
        assert!(matches!(
            pyre_interpreter::decode_instruction_at(&code, store).map(|pair| pair.0),
            Some(pyre_interpreter::Instruction::StoreFast { .. })
        ));
        assert!(matches!(
            pyre_interpreter::decode_instruction_at(&code, load).map(|pair| pair.0),
            Some(
                pyre_interpreter::Instruction::LoadFast { .. }
                    | pyre_interpreter::Instruction::LoadFastBorrow { .. }
            )
        ));
        let resume = (load + 1..code.instructions.len())
            .find(|&pc| {
                matches!(
                    pyre_interpreter::decode_instruction_at(&code, pc).map(|pair| pair.0),
                    Some(pyre_interpreter::Instruction::Resume { .. })
                )
            })
            .expect("yield y is followed by RESUME");
        let yield_cache = resume.checked_sub(1).filter(|&pc| {
            matches!(
                pyre_interpreter::decode_instruction_at(&code, pc).map(|pair| pair.0),
                Some(pyre_interpreter::Instruction::Cache)
            )
        });
        YieldLoopFrame {
            frame: pyre_interpreter::pyframe::PyFrame::new(code).expect("frame allocation"),
            header,
            store,
            load,
            yield_cache,
            resume,
        }
    }

    /// A take that hands an item out has NOT delivered it: the deliver site
    /// still refuses on its header check.  Counting the take as the delivery
    /// is what made a refusal read as a success.
    #[test]
    fn the_take_alone_records_no_outcome() {
        let _test_gil = crate::TestGilGuard::acquire();
        reset();
        let lf = loop_frame();
        let item = 1usize as pyre_object::PyObjectRef;
        fbw_foriter_inflight_capture(OWNER, item, InflightForiterBody::Py(lf.outer_body), false);

        assert_eq!(
            fbw_foriter_inflight_take(0, lf.addr(), lf.outer_header),
            Some((item, lf.outer_body))
        );

        let r = row(lf.outer_body);
        assert_eq!(
            (
                r.delivered,
                r.refused_effect,
                r.refused_header,
                r.dropped_unmatched
            ),
            (0, 0, 0, 0),
            "the take is not an outcome"
        );
        reset();
    }

    #[test]
    fn a_push_at_the_header_is_the_only_delivery() {
        let _test_gil = crate::TestGilGuard::acquire();
        reset();
        let lf = loop_frame();
        let item = 1usize as pyre_object::PyObjectRef;
        fbw_foriter_inflight_capture(OWNER, item, InflightForiterBody::Py(lf.outer_body), false);
        assert_eq!(
            fbw_foriter_inflight_take(0, lf.addr(), lf.outer_header),
            Some((item, lf.outer_body))
        );

        fbw_foriter_report_delivered();

        assert_eq!(row(lf.outer_body).delivered, 1);
        assert_eq!(row(lf.outer_body).refused_header, 0);
        reset();
    }

    /// The conflation this census was fixed for: the deliver site refuses when
    /// the live frame is parked somewhere else, and that refusal used to be
    /// indistinguishable from a delivery.
    #[test]
    fn a_header_refusal_is_not_a_delivery() {
        let _test_gil = crate::TestGilGuard::acquire();
        reset();
        let lf = loop_frame();
        let item = 1usize as pyre_object::PyObjectRef;
        fbw_foriter_inflight_capture(OWNER, item, InflightForiterBody::Py(lf.outer_body), false);
        assert_eq!(
            fbw_foriter_inflight_take(0, lf.addr(), lf.outer_header),
            Some((item, lf.outer_body))
        );

        let before = dropped_tally();
        fbw_foriter_report_refused_header();

        assert_eq!(row(lf.outer_body).refused_header, 1);
        assert_eq!(
            row(lf.outer_body).delivered,
            0,
            "a refusal must not read as a success"
        );
        assert!(
            dropped_tally() > before,
            "a header refusal loses the iteration and must reach the gated tally"
        );
        reset();
    }

    /// R1 gets its own column, because it is the only refusal that is about an
    /// effect: the other two are about where the frame is parked.
    #[test]
    fn an_r1_refusal_is_its_own_column() {
        let _test_gil = crate::TestGilGuard::acquire();
        reset();
        let lf = loop_frame();
        let item = 1usize as pyre_object::PyObjectRef;
        fbw_foriter_inflight_capture(OWNER, item, InflightForiterBody::Py(lf.outer_body), false);
        fbw_mark_foriter_body_effect_since_consume();

        let before = dropped_tally();
        assert_eq!(
            fbw_foriter_inflight_take(0, lf.addr(), lf.outer_header),
            None
        );

        let r = row(lf.outer_body);
        assert_eq!((r.refused_effect, r.refused_header, r.delivered), (1, 0, 0));
        assert!(
            dropped_tally() > before,
            "the R1 refusal loses the iteration and must reach the gated tally"
        );
        reset();
    }

    /// The take clears every entry it did not pick, and each one is an
    /// iteration whose consumed item nothing will hand back.  A census that
    /// reports only what the take RETURNED cannot see them at all, so they are
    /// named before the clear.
    #[test]
    fn the_entries_the_clear_destroys_are_named() {
        let _test_gil = crate::TestGilGuard::acquire();
        reset();
        let lf = loop_frame();
        let outer = 1usize as pyre_object::PyObjectRef;
        let inner = 2usize as pyre_object::PyObjectRef;
        fbw_foriter_inflight_capture(OWNER, outer, InflightForiterBody::Py(lf.outer_body), false);
        fbw_foriter_inflight_capture(OWNER, inner, InflightForiterBody::Py(lf.inner_body), false);

        // Parked at the OUTER header, so the inner entry is the one destroyed.
        assert_eq!(
            fbw_foriter_inflight_take(0, lf.addr(), lf.outer_header),
            Some((outer, lf.outer_body))
        );

        assert_eq!(
            row(lf.inner_body).dropped_unmatched,
            1,
            "the inner entry is gone"
        );
        assert_eq!(
            row(lf.outer_body).dropped_unmatched,
            0,
            "the taken entry is not dropped"
        );
        reset();
    }

    #[test]
    fn recorded_but_unexecuted_residual_keeps_consumed_item_for_replay() {
        let _test_gil = crate::TestGilGuard::acquire();
        fbw_store_journal_reset();
        let lf = loop_frame();
        let item = 1usize as pyre_object::PyObjectRef;
        fbw_foriter_inflight_capture(OWNER, item, InflightForiterBody::Py(lf.outer_body), false);
        fbw_mark_unjournaled_effect(ResidualDecline::Symbolic);

        assert!(!fbw_foriter_any_body_effect_signal());
        assert_eq!(
            fbw_foriter_inflight_take(0, lf.addr(), lf.outer_header),
            Some((item, lf.outer_body))
        );

        fbw_store_journal_reset();
    }

    /// A `PureUnfolded` decline is the one cause that must leave the walk
    /// unmarked: the call it stands for applies no effect, so there is no
    /// pending write a replay could be the only carrier of.  Marking it would
    /// shut every no-replay walk-end road and leave replay — which re-applies
    /// the already-executed effects — as the only exit.  Guard both flag
    /// components, not just the aggregate, so a future rewrite of the `match`
    /// cannot set one of them and still read false through some other path.
    #[test]
    fn a_pure_unfolded_decline_leaves_the_walk_unmarked() {
        let _test_gil = crate::TestGilGuard::acquire();
        fbw_store_journal_reset();
        assert!(!fbw_has_unjournaled_effect());

        fbw_mark_unjournaled_effect(ResidualDecline::PureUnfolded);

        assert_eq!(fbw_unjournaled_kinds(), (false, false));
        assert!(!fbw_has_unjournaled_effect());

        fbw_store_journal_reset();
    }

    #[test]
    fn a_declined_residual_after_a_mark_moves_the_mark_count() {
        fbw_store_journal_reset();
        fbw_mark_unjournaled_effect(ResidualDecline::Symbolic);
        let mark = fbw_effect_journal_mark();
        assert_eq!(fbw_declined_residual_count(), mark.declined);
        fbw_mark_unjournaled_effect(ResidualDecline::ValueUnavailable);
        assert!(fbw_declined_residual_count() > mark.declined);
        fbw_store_journal_reset();
    }

    /// `reached_loop_header` may publish the end frame only when every
    /// recorded residual actually ran (`pyjitpl.py`
    /// `execute_and_record_varargs` / `do_residual_call`). A `Symbolic`
    /// or `ValueUnavailable` decline is still on the tape; committing
    /// would skip it.
    #[test]
    fn loop_end_may_commit_walk_frame_refuses_an_unjournaled_residual() {
        fbw_store_journal_reset();
        assert!(loop_end_may_commit_walk_frame());

        fbw_mark_unjournaled_effect(ResidualDecline::Symbolic);
        assert!(fbw_has_unjournaled_effect());
        assert!(!loop_end_may_commit_walk_frame());

        fbw_store_journal_reset();
        assert!(loop_end_may_commit_walk_frame());

        fbw_mark_unjournaled_effect(ResidualDecline::ValueUnavailable);
        assert!(!loop_end_may_commit_walk_frame());

        fbw_store_journal_reset();
        fbw_mark_unjournaled_effect(ResidualDecline::PureUnfolded);
        assert!(
            loop_end_may_commit_walk_frame(),
            "PureUnfolded applies no effect, so the veto stays clear"
        );

        fbw_store_journal_reset();
    }

    /// Two FOR_ITERs of one frame can be in flight at once (an outer `list`
    /// loop through the residual leg, a `range` body inside it through the
    /// specialised leg). The deliver site can only push at the header the
    /// frame is parked on, so the take must select on that coordinate: taking
    /// the most-recent entry returns a body pc this frame will refuse AND
    /// discards the entry it could have delivered, losing the outer iteration.
    #[test]
    fn take_selects_the_entry_the_parked_frame_can_accept_not_the_most_recent() {
        let _test_gil = crate::TestGilGuard::acquire();
        fbw_store_journal_reset();
        let lf = loop_frame();
        let outer = 1usize as pyre_object::PyObjectRef;
        let inner = 2usize as pyre_object::PyObjectRef;
        fbw_foriter_inflight_capture(OWNER, outer, InflightForiterBody::Py(lf.outer_body), false);
        fbw_foriter_inflight_capture(OWNER, inner, InflightForiterBody::Py(lf.inner_body), false);

        // Parked at the OUTER header, whose fallthrough body pc is the outer loop's body pc.
        assert_eq!(
            fbw_foriter_inflight_take(0, lf.addr(), lf.outer_header),
            Some((outer, lf.outer_body))
        );

        fbw_store_journal_reset();
    }

    /// A CloseLoop handback can park on the first CACHE of a header FOR_ITER
    /// with the GET_ITER index-or-NULL slot still on TOS. Rewind to the
    /// FOR_ITER so dispatch does not no-op CACHE onto STORE_NAME.
    #[test]
    fn rewind_from_foriter_cache_with_getiter_null_tos() {
        let mut lf = loop_frame();
        let header = lf.outer_header;
        let cache_pc = header + 1;
        assert!(
            super::super::py_unit_is_cache(lf.addr(), cache_pc),
            "FOR_ITER is followed by a CACHE unit"
        );
        lf.frame.push_on_self(1usize as pyre_object::PyObjectRef);
        lf.frame.push_on_self(pyre_object::PY_NULL);
        lf.frame.set_last_instr_from_next_instr(cache_pc);
        assert_eq!(lf.frame.next_instr(), cache_pc);
        assert!(super::super::rewind_foriter_cache_park(&mut lf.frame));
        assert_eq!(lf.frame.next_instr(), header);
        lf.frame.push_on_self(1usize as pyre_object::PyObjectRef);
        lf.frame.set_last_instr_from_next_instr(cache_pc);
        assert!(
            !super::super::rewind_foriter_cache_park(&mut lf.frame),
            "a real TOS is the continue-arm item; leave the CACHE park"
        );
        assert_eq!(lf.frame.next_instr(), cache_pc);
    }

    /// `valuestackdepth` starts at `stack_base`. An unbound last local is
    /// NULL, but it is not GET_ITER's index-or-NULL. Leave the CACHE park.
    #[test]
    fn rewind_skips_empty_operand_stack_even_when_last_local_is_null() {
        let mut lf = loop_frame();
        let header = lf.outer_header;
        let cache_pc = header + 1;
        let base = lf.frame.stack_base();
        assert_eq!(lf.frame.valuestackdepth, base);
        if base > 0 {
            lf.frame.set_locals_w(base - 1, pyre_object::PY_NULL);
        }
        lf.frame.set_last_instr_from_next_instr(cache_pc);
        assert_eq!(lf.frame.next_instr(), cache_pc);
        assert!(
            !super::super::rewind_foriter_cache_park(&mut lf.frame),
            "empty operand stack is not a GET_ITER NULL park"
        );
        assert_eq!(lf.frame.next_instr(), cache_pc);
        assert_eq!(lf.frame.valuestackdepth, base);
        lf.frame.push_on_self(pyre_object::PY_NULL);
        lf.frame.set_last_instr_from_next_instr(cache_pc);
        assert_eq!(lf.frame.valuestackdepth, base + 1);
        assert!(
            !super::super::rewind_foriter_cache_park(&mut lf.frame),
            "a single leftover null is not GET_ITER's iterator + index-or-NULL"
        );
        assert_eq!(lf.frame.next_instr(), cache_pc);
        assert_eq!(lf.frame.valuestackdepth, base + 1);
    }

    /// A GuardNonnull-fail CRN of a generator `FOR_ITER` parks on
    /// `STORE_FAST` (no `CACHE` pad) with the GET_ITER index-or-NULL
    /// still on TOS. Rewind to the `FOR_ITER` so dispatch does not store
    /// that NULL.
    #[test]
    fn rewind_from_foriter_store_with_getiter_null_tos() {
        let mut lf = loop_frame();
        let header = lf.outer_header;
        let body = lf.outer_body;
        let base = lf.frame.stack_base();
        lf.frame.push_on_self(1usize as pyre_object::PyObjectRef);
        lf.frame.push_on_self(pyre_object::PY_NULL);
        lf.frame.set_last_instr_from_next_instr(body);
        assert_eq!(lf.frame.next_instr(), body);
        assert!(super::super::rewind_foriter_cache_park(&mut lf.frame));
        assert_eq!(lf.frame.next_instr(), header);
        assert_eq!(lf.frame.valuestackdepth, base + 2);
        lf.frame.push_on_self(1usize as pyre_object::PyObjectRef);
        lf.frame.set_last_instr_from_next_instr(body);
        assert!(
            !super::super::rewind_foriter_cache_park(&mut lf.frame),
            "a real TOS is the continue-arm item; leave the store park"
        );
        assert_eq!(lf.frame.next_instr(), body);
    }

    /// Opcode `FOR_ITER` already pushed the null dest before GuardNonnull
    /// failed. Pop that extra slot so the rewound `FOR_ITER` still peeks
    /// the iterator under GET_ITER's index-or-NULL.
    #[test]
    fn rewind_from_foriter_store_pops_the_null_dest() {
        let mut lf = loop_frame();
        let header = lf.outer_header;
        let body = lf.outer_body;
        let base = lf.frame.stack_base();
        lf.frame.push_on_self(1usize as pyre_object::PyObjectRef);
        lf.frame.push_on_self(pyre_object::PY_NULL);
        lf.frame.push_on_self(pyre_object::PY_NULL);
        lf.frame.set_last_instr_from_next_instr(body);
        assert_eq!(lf.frame.valuestackdepth, base + 3);
        assert!(super::super::rewind_foriter_cache_park(&mut lf.frame));
        assert_eq!(lf.frame.next_instr(), header);
        assert_eq!(lf.frame.valuestackdepth, base + 2);
        assert!(lf.frame.peek().is_null());
    }

    /// GuardNonnull of the dest is recorded after the store/load
    /// DebugMergePoints. CRN parks on `LOAD_FAST_BORROW` with GET_ITER's
    /// index-or-NULL still on TOS. Rewind to the `FOR_ITER` so dispatch
    /// does not load an unbound loop name.
    #[test]
    fn rewind_from_foriter_load_after_store_with_getiter_null_tos() {
        let mut lf = yield_loop_frame();
        let header = lf.header;
        let store = lf.store;
        let load = lf.load;
        let base = lf.frame.stack_base();
        lf.frame.push_on_self(1usize as pyre_object::PyObjectRef);
        lf.frame.push_on_self(pyre_object::PY_NULL);
        lf.frame.set_last_instr_from_next_instr(load);
        assert_eq!(lf.frame.next_instr(), load);
        assert!(super::super::rewind_foriter_cache_park(&mut lf.frame));
        assert_eq!(lf.frame.next_instr(), header);
        assert_eq!(lf.frame.valuestackdepth, base + 2);
        lf.frame.push_on_self(1usize as pyre_object::PyObjectRef);
        lf.frame.set_last_instr_from_next_instr(load);
        assert!(
            !super::super::rewind_foriter_cache_park(&mut lf.frame),
            "a real TOS is the continue-arm item; leave the load park"
        );
        assert_eq!(lf.frame.next_instr(), load);
        lf.frame.popvalue_maybe_none();
        lf.frame.push_on_self(pyre_object::PY_NULL);
        lf.frame.set_last_instr_from_next_instr(store);
        assert!(super::super::rewind_foriter_cache_park(&mut lf.frame));
        assert_eq!(lf.frame.next_instr(), header);
    }

    /// Guard-fail CRN after `YIELD_VALUE` parks on `RESUME` with GET_ITER's
    /// index-or-NULL on TOS. `resume_execute_frame` pushes the sent `w_None`
    /// so `POP_TOP` consumes it; rewinding to `FOR_ITER` would re-run the
    /// iterator.
    #[test]
    fn resume_after_yield_with_getiter_null_tos_pushes_send_none() {
        let mut lf = yield_loop_frame();
        let resume = lf.resume;
        let base = lf.frame.stack_base();
        lf.frame.push_on_self(1usize as pyre_object::PyObjectRef);
        lf.frame.push_on_self(pyre_object::PY_NULL);
        lf.frame.set_last_instr_from_next_instr(resume);
        assert_eq!(lf.frame.next_instr(), resume);
        assert!(
            !super::super::rewind_foriter_cache_park(&mut lf.frame),
            "RESUME with GET_ITER NULL is not a FOR_ITER cache park"
        );
        assert_eq!(lf.frame.next_instr(), resume);
        assert!(super::super::push_resume_send_none_if_parked(&mut lf.frame));
        assert_eq!(lf.frame.next_instr(), resume);
        assert_eq!(lf.frame.valuestackdepth, base + 3);
        assert!(!lf.frame.peek().is_null());
        lf.frame.set_last_instr_from_next_instr(resume);
        assert!(
            !super::super::push_resume_send_none_if_parked(&mut lf.frame),
            "a real TOS is the sent resume value; leave the RESUME park"
        );
        assert_eq!(lf.frame.next_instr(), resume);
    }

    /// `YIELD_VALUE` has a one-unit CACHE pad. Compiled-loop CRN parks on
    /// that CACHE with GET_ITER's index-or-NULL still TOS. Push the sent
    /// `w_None` there; do not rewind to `FOR_ITER`.
    #[test]
    fn yield_cache_pad_with_getiter_null_tos_pushes_send_none() {
        let mut lf = yield_loop_frame();
        let Some(cache_pc) = lf.yield_cache else {
            return;
        };
        let base = lf.frame.stack_base();
        lf.frame.push_on_self(1usize as pyre_object::PyObjectRef);
        lf.frame.push_on_self(pyre_object::PY_NULL);
        lf.frame.set_last_instr_from_next_instr(cache_pc);
        assert_eq!(lf.frame.next_instr(), cache_pc);
        assert!(
            !super::super::rewind_foriter_cache_park(&mut lf.frame),
            "YIELD_VALUE CACHE with GET_ITER NULL is not a FOR_ITER cache park"
        );
        assert_eq!(lf.frame.next_instr(), cache_pc);
        assert!(super::super::push_resume_send_none_if_parked(&mut lf.frame));
        assert_eq!(lf.frame.next_instr(), cache_pc);
        assert_eq!(lf.frame.valuestackdepth, base + 3);
        assert!(!lf.frame.peek().is_null());
        lf.frame.set_last_instr_from_next_instr(cache_pc);
        assert!(
            !super::super::push_resume_send_none_if_parked(&mut lf.frame),
            "a real TOS is the sent resume value; leave the CACHE park"
        );
        assert_eq!(lf.frame.next_instr(), cache_pc);
    }

    /// Two activations of one loop body are two `MIFrame`s
    /// (`MetaInterp.newframe`): the callee's consume does not replace the
    /// caller's entry, and `MetaInterp.popframe` takes only the callee's item
    /// with it.
    #[test]
    fn a_frame_owns_its_items_and_pops_only_them() {
        let _test_gil = crate::TestGilGuard::acquire();
        fbw_store_journal_reset();
        let lf = loop_frame();
        let callee = InflightForiterOwner {
            call_id: 1,
            ..OWNER
        };
        let caller_item = 1usize as pyre_object::PyObjectRef;
        let callee_item = 2usize as pyre_object::PyObjectRef;
        fbw_foriter_inflight_capture(
            OWNER,
            caller_item,
            InflightForiterBody::Py(lf.outer_body),
            false,
        );
        fbw_foriter_inflight_capture(
            callee,
            callee_item,
            InflightForiterBody::Py(lf.outer_body),
            false,
        );
        assert_eq!(FBW_FORITER_INFLIGHT.with(|c| c.borrow().len()), 2);

        fbw_foriter_inflight_popframe(callee);
        assert_eq!(FBW_FORITER_INFLIGHT.with(|c| c.borrow().len()), 1);

        // An abort inside the callee: its item is on top and names the same
        // code and body pc, but the live frame is the portal's.
        fbw_foriter_inflight_capture(
            callee,
            callee_item,
            InflightForiterBody::Py(lf.outer_body),
            false,
        );
        assert_eq!(
            fbw_foriter_inflight_take(0, lf.addr(), lf.outer_header),
            Some((caller_item, lf.outer_body))
        );

        // With only the callee's item in flight there is nothing the portal
        // frame owns: the take delivers nothing and still empties the stash.
        fbw_foriter_inflight_capture(
            callee,
            callee_item,
            InflightForiterBody::Py(lf.outer_body),
            false,
        );
        assert_eq!(
            fbw_foriter_inflight_take(0, lf.addr(), lf.outer_header),
            None
        );
        assert_eq!(FBW_FORITER_INFLIGHT.with(|c| c.borrow().len()), 0);
        fbw_store_journal_reset();
    }

    /// With no entry the parked frame can accept, the single-slot most-recent
    /// behaviour stands: the deliver site refuses on its header check exactly
    /// as before, so this change never widens what gets pushed.
    #[test]
    fn take_falls_back_to_the_most_recent_entry_when_none_matches_the_frame() {
        let _test_gil = crate::TestGilGuard::acquire();
        fbw_store_journal_reset();
        let lf = loop_frame();
        let older = 1usize as pyre_object::PyObjectRef;
        let newer = 2usize as pyre_object::PyObjectRef;
        fbw_foriter_inflight_capture(OWNER, older, InflightForiterBody::Py(lf.outer_body), false);
        fbw_foriter_inflight_capture(OWNER, newer, InflightForiterBody::Py(lf.inner_body), false);

        assert_eq!(
            fbw_foriter_inflight_take(0, lf.addr(), lf.not_a_header),
            Some((newer, lf.inner_body))
        );

        fbw_store_journal_reset();
    }

    /// The rule the take selects by. Driven directly because the ambiguous case
    /// cannot be built through `fbw_foriter_inflight_capture`: it replaces an
    /// entry carrying the same `body`, so two candidates need two distinct
    /// JitCode identities over one `CodeObject` — reachable in a recursive
    /// inline, not constructible here.
    #[test]
    fn an_ambiguous_frame_match_keeps_the_legacy_top_entry() {
        let _test_gil = crate::TestGilGuard::acquire();
        assert_eq!(
            inflight_take_index(Some(2), [1usize].into_iter()),
            Some(1),
            "one candidate is the frame's entry"
        );
        // Both candidates sit BELOW the top on purpose: picking the last match
        // (index 1) is what a select-by-recency rule does, so only the
        // ambiguity refusal answers 2 here.
        assert_eq!(
            inflight_take_index(Some(2), [0usize, 1].into_iter()),
            Some(2),
            "two candidates cannot be told apart, so the portal's top stands"
        );
        assert_eq!(
            inflight_take_index(Some(1), std::iter::empty()),
            Some(1),
            "no candidate keeps the portal's top"
        );
        assert_eq!(
            inflight_take_index(None, std::iter::empty()),
            None,
            "a stash the portal frame owns nothing in has nothing to take"
        );
    }

    /// The second refusal reason, beside an executed body effect: a rollback
    /// that put a namespace binding back.  Delivery repositions the frame to
    /// the body pc, so every statement between the walk entry and that pc is
    /// skipped and never rewrites the binding the rollback just restored —
    /// only a replay from the walk entry does.  The loop variable's own store
    /// is exempt at push time, so it never raises this flag.
    #[test]
    fn a_rolled_back_namespace_binding_refuses_consumed_item_delivery() {
        let _test_gil = crate::TestGilGuard::acquire();
        fbw_store_journal_reset();
        let lf = loop_frame();
        let item = 1usize as pyre_object::PyObjectRef;
        fbw_foriter_inflight_capture(OWNER, item, InflightForiterBody::Py(lf.outer_body), false);
        fbw_namespace_store_mark_rolled_back();

        assert!(fbw_namespace_store_rolled_back());
        assert_eq!(
            fbw_foriter_inflight_take(0, lf.addr(), lf.outer_header),
            None
        );

        fbw_store_journal_reset();
        assert!(
            !fbw_namespace_store_rolled_back(),
            "the reset clears the flag, so it cannot refuse the NEXT walk"
        );
    }

    #[test]
    fn executed_body_effect_still_refuses_consumed_item_delivery() {
        let _test_gil = crate::TestGilGuard::acquire();
        fbw_store_journal_reset();
        let lf = loop_frame();
        let item = 1usize as pyre_object::PyObjectRef;
        fbw_foriter_inflight_capture(OWNER, item, InflightForiterBody::Py(lf.outer_body), false);
        fbw_mark_foriter_body_effect_since_consume();

        assert!(fbw_foriter_any_body_effect_signal());
        assert_eq!(
            fbw_foriter_inflight_take(0, lf.addr(), lf.outer_header),
            None
        );

        fbw_store_journal_reset();
    }

    #[test]
    fn effect_journal_rollback_since_keeps_an_earlier_append() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_object::listobject::{w_list_can_append_without_realloc, w_list_len};
        use pyre_object::{w_int_new, w_list_append};

        fbw_store_journal_reset();
        let list =
            pyre_object::listobject::w_list_new(vec![w_int_new(1), w_int_new(2), w_int_new(3)]);
        unsafe { w_list_append(list, w_int_new(4)) };
        let len0 = unsafe { w_list_len(list) };
        assert!(unsafe { w_list_can_append_without_realloc(list) });

        fbw_list_journal_push_append(list, len0);
        unsafe { w_list_append(list, w_int_new(5)) };
        let mark = fbw_effect_journal_mark();
        let len1 = unsafe { w_list_len(list) };
        fbw_list_journal_push_append(list, len1);
        unsafe { w_list_append(list, w_int_new(6)) };
        assert_eq!(unsafe { w_list_len(list) }, len0 + 2);
        assert_eq!(fbw_executed_effect_count(), 2);

        fbw_effect_journal_rollback_since(mark);
        assert_eq!(unsafe { w_list_len(list) }, len0 + 1);
        assert_eq!(fbw_executed_effect_count(), 1);
        assert_eq!(
            fbw_journaled_effect_lens().1,
            1,
            "the append journaled before the mark stays"
        );

        fbw_store_journal_rollback();
        assert_eq!(unsafe { w_list_len(list) }, len0);
    }

    /// A frame parks at an instruction's first code unit, which for a FOR_ITER
    /// whose oparg needs EXTENDED_ARG is the prefix.  The take has to find the
    /// FOR_ITER past that prefix, or the item is never matched to the frame.
    #[test]
    fn an_extended_arg_prefixed_header_matches_its_body() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut src = String::from("def f(xs):\n    for x in xs:\n");
        for i in 0..120 {
            src.push_str(&format!("        x = x + {i}\n"));
        }
        let code = function_code(&src);
        let unit = foriter_units(&code)[0];
        assert!(matches!(
            pyre_interpreter::decode_instruction_at(&code, unit - 1),
            Some((pyre_interpreter::Instruction::ExtendedArg, _))
        ));
        let mut start = unit;
        while start > 0
            && matches!(
                pyre_interpreter::decode_instruction_at(&code, start - 1),
                Some((pyre_interpreter::Instruction::ExtendedArg, _))
            )
        {
            start -= 1;
        }
        let body = crate::pyjitpl::semantic_fallthrough_pc(&code, unit);
        let frame = pyre_interpreter::pyframe::PyFrame::new(code).expect("frame allocation");
        let addr = &*frame as *const pyre_interpreter::pyframe::PyFrame as usize;
        assert_eq!(super::super::foriter_unit_at(addr, start), Some(unit));
        reset();
        let item = 1usize as pyre_object::PyObjectRef;
        let other = 2usize as pyre_object::PyObjectRef;
        fbw_foriter_inflight_capture(OWNER, item, InflightForiterBody::Py(body), false);
        fbw_foriter_inflight_capture(OWNER, other, InflightForiterBody::Py(9999), false);
        assert_eq!(
            fbw_foriter_inflight_take(0, addr, start),
            Some((item, body))
        );
        reset();
    }
}

/// Lengths of the journals [`fbw_binop_rewind_refuse_commit`] leaves in
/// place, sampled before a descent that may later decline to a residual.
#[derive(Clone, Copy)]
pub(crate) struct FbwEffectJournalMark {
    pub(crate) stores: usize,
    list_effects: usize,
    promotes: usize,
    cells: usize,
    pub(crate) executed: usize,
    pub(crate) declined: usize,
}

pub(crate) fn fbw_effect_journal_mark() -> FbwEffectJournalMark {
    FbwEffectJournalMark {
        stores: fbw_store_journal_len(),
        list_effects: FBW_LIST_EFFECT_JOURNAL.with(|j| j.borrow().len()),
        promotes: fbw_append_promote_journal_len(),
        cells: FBW_CELL_STORE_JOURNAL.with(|j| j.borrow().len()),
        executed: fbw_executed_effect_count(),
        declined: fbw_declined_residual_count(),
    }
}

fn fbw_unbump_executed_effects(n: usize) {
    if n == 0 {
        return;
    }
    FBW_EXECUTED_EFFECT_COUNT.with(|c| {
        let count = c.get().saturating_sub(n);
        c.set(count);
        if fbw_debug_abort_enabled() {
            eprintln!("[fbw-effect-unbump] n={n} count={count}");
        }
    });
}

fn undo_store_journal_entry(
    list: pyre_object::PyObjectRef,
    key: pyre_object::PyObjectRef,
    displaced: pyre_object::PyObjectRef,
) {
    let restored = unsafe {
        let index = pyre_object::w_int_get_value(key);
        pyre_object::w_list_setitem(list, index, displaced)
    };
    if !restored {
        // Only reachable when another eagerly executed residual
        // shrank the list after the store — a shape the replay
        // already cannot undo (the residual re-runs).  Surface it
        // under the debug gate instead of corrupting silently.
        crate::trace::fbw_diag::bump(crate::trace::fbw_diag::STORE_JOURNAL_ROLLBACK_FAILED);
        if fbw_debug_abort_enabled() {
            eprintln!("[fbw-store-journal] rollback failed (index out of bounds)");
        }
    }
}

fn undo_list_effect_entry(entry: FbwListEffect) {
    unsafe {
        let (list, length_before) = match entry {
            FbwListEffect::Append {
                list,
                length_before,
            } => (list, length_before),
            FbwListEffect::PopEnd {
                list,
                length_before,
                w_item,
            } => {
                // Undoing a pop is a re-append (`rlist.py ll_append`):
                // `_ll_resize_ge(length_before)` then `ll_setitem_fast` at
                // `length_before - 1`. `ll_pop_default` ends in `_ll_resize_le`,
                // which can drop the backing below `length_before`.
                let roots = pyre_object::gc_roots::push_roots();
                let base = roots.base();
                let _ = roots.pin_root(list);
                let _ = roots.pin_root(w_item);
                let strategy =
                    (*(roots.get(base) as *const pyre_object::listobject::W_ListObject)).strategy;
                match strategy {
                    pyre_object::listobject::ListStrategy::Integer
                    | pyre_object::listobject::ListStrategy::IntOrFloat => {
                        // `w_list_append` grows IntOrFloat through
                        // `ll_list_int_resize_ge` (`rlist.py _ll_resize_ge`).
                        pyre_object::listobject::ll_list_int_resize_ge(
                            roots.get(base),
                            length_before,
                        );
                    }
                    pyre_object::listobject::ListStrategy::Object => {
                        pyre_object::listobject::ll_list_obj_resize_ge(
                            roots.get(base),
                            length_before,
                        );
                    }
                    pyre_object::listobject::ListStrategy::Float
                    | pyre_object::listobject::ListStrategy::Empty
                    | pyre_object::listobject::ListStrategy::Size
                    | pyre_object::listobject::ListStrategy::SimpleRange
                    | pyre_object::listobject::ListStrategy::Range
                    | pyre_object::listobject::ListStrategy::Bytes
                    | pyre_object::listobject::ListStrategy::Ascii => {
                        crate::trace::fbw_diag::bump(
                            crate::trace::fbw_diag::STORE_JOURNAL_ROLLBACK_FAILED,
                        );
                        if fbw_debug_abort_enabled() {
                            eprintln!(
                                "[fbw-list-effect-journal] PopEnd rollback failed (invalid strategy)"
                            );
                        }
                        return;
                    }
                }
                let list = roots.get(base);
                let w_item = roots.get(base + 1);
                match strategy {
                    pyre_object::listobject::ListStrategy::Integer => {
                        let list_ref = &mut *(list as *mut pyre_object::listobject::W_ListObject);
                        pyre_object::listobject::ll_list_int_setitem_fast(
                            list_ref,
                            length_before - 1,
                            pyre_object::w_int_get_value(w_item),
                        );
                    }
                    pyre_object::listobject::ListStrategy::Object => {
                        // A later ordinary append of a non-int can switch
                        // the popped Integer list to Object storage, seeded
                        // only from the post-pop prefix. Restore into that
                        // live block rather than the discarded int block.
                        let list_ref = &mut *(list as *mut pyre_object::listobject::W_ListObject);
                        pyre_object::listobject::ll_list_obj_setitem_fast(
                            list_ref,
                            length_before - 1,
                            w_item,
                        );
                    }
                    pyre_object::listobject::ListStrategy::IntOrFloat => {
                        if !pyre_object::listobject::w_list_int_or_float_setitem(
                            list,
                            length_before - 1,
                            w_item,
                        ) {
                            crate::trace::fbw_diag::bump(
                                crate::trace::fbw_diag::STORE_JOURNAL_ROLLBACK_FAILED,
                            );
                        }
                    }
                    _ => {}
                }
                return;
            }
        };
        let list_ref = &mut *(list as *mut pyre_object::listobject::W_ListObject);
        match list_ref.strategy {
            pyre_object::listobject::ListStrategy::Object => {
                // The appended element is a GC ptr and the items block is
                // scanned over [0..capacity], so null the vacated slot
                // before shrinking (ll_pop_default: ll_setitem_fast(index,
                // ll_null_item) then _ll_resize_le) — otherwise the slot at
                // `length_before` holds a stale ref past the logical length.
                pyre_object::listobject::ll_list_obj_setitem_fast(
                    list_ref,
                    length_before,
                    pyre_object::pyobject::PY_NULL,
                );
                pyre_object::listobject::ll_list_obj_set_len(list_ref, length_before);
            }
            pyre_object::listobject::ListStrategy::Integer => {
                pyre_object::listobject::ll_list_int_set_len(list_ref, length_before);
            }
            pyre_object::listobject::ListStrategy::IntOrFloat => {
                pyre_object::listobject::w_list_int_or_float_set_len(list, length_before);
            }
            // Float items are non-ptr f64 scalars (no stale GC ref to
            // clear, unlike the Object slot), so rewinding the length
            // field suffices.
            pyre_object::listobject::ListStrategy::Float => {
                pyre_object::listobject::ll_list_float_set_len(list_ref, length_before);
            }
            pyre_object::listobject::ListStrategy::Ascii => {
                // Erased `STR` slots are GC pointers in an ItemsBlock scanned
                // over capacity. Null the vacated slot, then shrink the live
                // length (`ll_pop_default`: `ll_setitem_fast` of the null item,
                // then the length store).
                pyre_object::listobject::ll_list_ascii_setitem_fast(
                    list_ref,
                    length_before,
                    std::ptr::null(),
                );
                pyre_object::listobject::ll_list_ascii_set_len(list_ref, length_before);
            }
            // Empty never enters the append journal (no spare-capacity
            // fold path records it); nothing to rewind.
            pyre_object::listobject::ListStrategy::Empty => {}
            pyre_object::listobject::ListStrategy::Size => {}
            // BaseRangeListStrategy append materialises before the
            // append, so compact range storage is never journalled.
            pyre_object::listobject::ListStrategy::SimpleRange => {}
            pyre_object::listobject::ListStrategy::Range => {}
            // Bytes append does not enter this journal until the
            // walker has a BytesBlock store emitter.
            pyre_object::listobject::ListStrategy::Bytes => {}
        }
    }
}

fn undo_cell_store_entry(entry: FbwCellStore) {
    unsafe {
        match entry {
            FbwCellStore::Int { cell, before } => {
                if fbw_debug_abort_enabled() {
                    eprintln!(
                        "[fbw-cell-journal] rollback cell=0x{:x} {} -> {before}",
                        cell as usize,
                        (*(cell as *const pyre_object::celldict::IntMutableCell)).intvalue
                    );
                }
                (*(cell as *mut pyre_object::celldict::IntMutableCell)).intvalue = before;
            }
            FbwCellStore::Obj { cell, before } => {
                if fbw_debug_abort_enabled() {
                    eprintln!(
                        "[fbw-cell-journal] rollback-obj cell=0x{:x} -> 0x{:x}",
                        cell as usize, before as usize
                    );
                }
                // A minor collection can run between the speculative
                // store's barrier and rollback, so restoring a young
                // `before` needs its own barrier.
                pyre_object::gc_hook::try_gc_write_barrier(cell as pyre_object::gc_hook::GCREF);
                (*(cell as *mut pyre_object::celldict::ObjectMutableCell)).w_value = before;
            }
            FbwCellStore::Gc {
                obj,
                offset,
                size,
                before,
                managed,
                ..
            } => {
                if fbw_debug_abort_enabled() {
                    eprintln!(
                        "[fbw-gc-store-journal] rollback obj=0x{:x} offset={offset} -> {before:?}",
                        obj as usize
                    );
                }
                let _ = fbw_gc_store_word(obj, offset, size, before, managed);
            }
        }
    }
}

/// Undo journaled effects pushed after `mark`.
///
/// `fbw_binop_rewind_refuse_commit` does not refuse `store_journal`,
/// `list_append`, `list_pop_end`, or `cell_store_journal`. A later refusal
/// still returns from the `BINARY_OP` / `COMPARE_OP` descent, and that
/// descent's caller falls through to `binary_value_from_tag` (or the
/// compare residual). The outer walk can then `fbw_store_journal_commit`,
/// which drops the undo log and keeps the eager write, so the residual
/// applies it a second time. Rewinding only the suffix leaves an effect
/// the enclosing frame journaled before this descent.
pub(crate) fn fbw_effect_journal_rollback_since(mark: FbwEffectJournalMark) {
    let mut bumped = 0usize;
    FBW_STORE_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        while entries.len() > mark.stores {
            let Some([list, key, displaced]) = entries.pop() else {
                break;
            };
            bumped += 1;
            undo_store_journal_entry(list, key, displaced);
        }
    });
    FBW_LIST_EFFECT_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        while entries.len() > mark.list_effects {
            let Some(entry) = entries.pop() else {
                break;
            };
            bumped += 1;
            undo_list_effect_entry(entry);
        }
    });
    // The length rewind above already shrank a promoted list back to 0.
    // `w_list_clear` restores Empty strategy for the promotions this
    // descent pushed. An earlier promotion stays on the log.
    FBW_APPEND_PROMOTE_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        while entries.len() > mark.promotes {
            if let Some(list) = entries.pop() {
                unsafe { pyre_object::listobject::w_list_clear(list) };
            }
        }
    });
    FBW_CELL_STORE_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        while entries.len() > mark.cells {
            let Some(entry) = entries.pop() else {
                break;
            };
            bumped += 1;
            undo_cell_store_entry(entry);
        }
    });
    // Each popped store, list effect, and cell push bumped the odometer
    // once. A promotion push does not. The residual that re-executes the
    // dunder bumps for itself.
    fbw_unbump_executed_effects(bumped);
}

/// Non-commit epilogue: restore each displaced element in reverse push
/// order so the legacy replay re-executes against the pre-walk heap.
/// `w_list_setitem` allocates nothing on the restore (the displaced value
/// is already boxed and strategy-matching), so entries cannot move
/// mid-rollback.
///
/// Stores are restored BEFORE appends are rewound: a store's key was
/// in-bounds at store time and stays in-bounds at the walk's final
/// (max) length, so every restore lands while the list is still grown;
/// shrinking first could push a restore index past the length and drop it.
pub fn fbw_store_journal_rollback() {
    fbw_namespace_store_journal_rollback();
    FBW_STORE_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        while let Some([list, key, displaced]) = entries.pop() {
            undo_store_journal_entry(list, key, displaced);
        }
    });
    // Undo eager list effects in reverse push order. Append entries record
    // only spare-capacity growth, so no allocation needs undoing; a later
    // strategy switch preserves their logical length. Dispatch every entry
    // against the strategy that is live at rollback time.
    FBW_LIST_EFFECT_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        while let Some(entry) = entries.pop() {
            undo_list_effect_entry(entry);
        }
    });
    // The length rewind above already shrank the list back to length 0.
    // `w_list_clear` additionally restores the Empty strategy and drops the
    // typed backing block, completing the undo of the Empty-to-typed switch
    // that the length journal alone cannot undo.
    FBW_APPEND_PROMOTE_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        while let Some(list) = entries.pop() {
            unsafe {
                pyre_object::listobject::w_list_clear(list);
            }
        }
    });
    // Restore each eagerly stored `IntMutableCell`'s prior `intvalue` in
    // reverse push order (raw i64 write; allocation-free, cells immovable).
    FBW_CELL_STORE_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        while let Some(entry) = entries.pop() {
            undo_cell_store_entry(entry);
        }
    });
    // Restore `sys_exc_value` to its pre-walk value.  Replaying in reverse
    // push order makes the LAST write the value read at walk entry (the
    // first eager store's displaced prior), so an aborted walk leaves the
    // live per-thread EC exactly as the legacy replay-from-start expects —
    // in particular an exception that propagated OUT of an except-handler
    // (walk aborted before its POP_EXCEPT restore) no longer leaks the
    // caught exception into the next frame's `__context__`.
    FBW_SYS_EXC_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        while let Some(displaced) = entries.pop() {
            pyre_interpreter::eval::set_current_exception(displaced);
        }
    });
    // Splice every journaled bridge-entry node back out of its exception's
    // chain.  The node is not necessarily still the head: concrete execution
    // after the attach can prepend further nodes to the same exception (a
    // handler that re-raises, or another raising callee), and dropping the undo
    // in that case would leave the speculative node behind for the replay to
    // record the catching frame on top of — a duplicated frame in the reported
    // traceback.  Newer heads are preserved; only the journaled link is
    // removed, in reverse push order so the chain collapses to its pre-walk
    // shape.
    FBW_TRACEBACK_STORE_JOURNAL.with(|j| {
        let mut entries = j.borrow_mut();
        while let Some((exception, node)) = entries.pop() {
            let next = unsafe { pyre_interpreter::pytraceback::w_pytraceback_get_w_next(node) };
            let head = pyre_interpreter::error::exc_cell_application_traceback(exception);
            if head == node {
                pyre_interpreter::error::set_exc_cell_application_traceback(exception, next);
                continue;
            }
            let mut prev = head;
            while !prev.is_null() && unsafe { pyre_interpreter::pytraceback::is_pytraceback(prev) }
            {
                let curr = unsafe { pyre_interpreter::pytraceback::w_pytraceback_get_w_next(prev) };
                if curr == node {
                    // The removed node sat between `prev` and `next`, so the
                    // shortened chain cannot reach `prev` again and the
                    // setter's loop check always passes.
                    let _ = unsafe {
                        pyre_interpreter::pytraceback::w_pytraceback_set_w_next(prev, next)
                    };
                    break;
                }
                prev = curr;
            }
        }
    });
}

/// Current journal length (commit-point diagnostics).
pub(crate) fn fbw_store_journal_len() -> usize {
    FBW_STORE_JOURNAL.with(|j| j.borrow().len())
}

/// The three journals whose pushes bump [`fbw_bump_executed_effect`], as
/// `(stores, appends, cell_stores)`.  Read at the walk-end epilogue before the
/// commit/rollback, their sum is the number of executed effects
/// [`fbw_store_journal_rollback`] is about to undo.  The traceback journal is
/// absent because its push bumps nothing.
pub(crate) fn fbw_journaled_effect_lens() -> (usize, usize, usize) {
    (
        fbw_store_journal_len(),
        FBW_LIST_EFFECT_JOURNAL.with(|j| j.borrow().len()),
        FBW_CELL_STORE_JOURNAL.with(|j| j.borrow().len()),
    )
}

/// How many odometer-bumping journal entries were pushed after `mark`.
pub(crate) fn fbw_journaled_effect_delta_since(mark: FbwEffectJournalMark) -> usize {
    let now = fbw_effect_journal_mark();
    now.stores.saturating_sub(mark.stores)
        + now.list_effects.saturating_sub(mark.list_effects)
        + now.cells.saturating_sub(mark.cells)
}

/// Mark the walk as carrying a recorded-but-unexecuted side effect only
/// the legacy replay applies.
///
/// The mark decides which walk-end roads stay open, and a walk that also
/// executed an unrecoverable effect has none left, so the useful question at
/// a stuck walk is which residual took this branch.  Six call sites forward a
/// cause here and the flag itself keeps no provenance; `PYRE_UNJOURNALED_SITE`
/// names the caller for the callee-inline declines.
fn unjournaled_site_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PYRE_UNJOURNALED_SITE").is_some())
}

#[track_caller]
pub(crate) fn fbw_mark_unjournaled_effect(cause: ResidualDecline) {
    if unjournaled_site_enabled() {
        let loc = std::panic::Location::caller();
        // Only a `Symbolic` decline records a site, so read the cell only for
        // that cause: on any other one it still holds whichever earlier
        // symbolic decline happened to run last, and reporting that would name
        // an unrelated residual as this mark's origin.
        let declined_at = match cause {
            ResidualDecline::Symbolic => super::residual_call::last_declined_symbolic_site()
                .map_or_else(
                    || "?".to_owned(),
                    |(l, op)| format!("{}:{} opcode={op:?}", l.file(), l.line()),
                ),
            _ => "n/a".to_owned(),
        };
        eprintln!(
            "[unjournaled-site] {}:{} cause={cause:?} executed={} declined_at={declined_at}",
            loc.file(),
            loc.line(),
            fbw_executed_effect_count(),
        );
    }
    match cause {
        ResidualDecline::ValueUnavailable => {
            FBW_UNJOURNALED_VALUE_UNAVAILABLE.with(|c| c.set(c.get() + 1));
        }
        ResidualDecline::Symbolic => {
            FBW_UNJOURNALED_SYMBOLIC.with(|c| c.set(c.get() + 1));
        }
        // Nothing to mark: an elidable call applies no effect, so there is no
        // pending write for a replay to be the only carrier of.  Setting the
        // flag here would be read as "this walk still owes an effect" and shut
        // every no-replay walk-end road, leaving a walk that had already
        // executed unrecoverable effects with replay as its only exit — which
        // re-applies them.
        ResidualDecline::PureUnfolded => {}
    }
}

/// gh#467 executed-effect odometer read (see [`FBW_EXECUTED_EFFECT_COUNT`]).
pub(crate) fn fbw_executed_effect_count() -> usize {
    FBW_EXECUTED_EFFECT_COUNT.with(|c| c.get())
}

/// Heap-writing / frame-entering residual odometer (see
/// [`FBW_HEAP_WRITING_EFFECT_COUNT`]).
pub(crate) fn fbw_heap_writing_effect_count() -> usize {
    FBW_HEAP_WRITING_EFFECT_COUNT.with(|c| c.get())
}

/// Tally a snapshot-safe keep-recording `Continue` that is already
/// over `trace_limit` (`pyjitpl.py` `_interpret` would abort after
/// this step). Frame-transition outcomes do not call this: they are
/// not snapshot-safe after an executed step, so the post-step check
/// is deferred. `_interpret`'s cut for a portal frame exit runs at
/// `blackhole_if_trace_too_long_before_portal_finish` after the
/// unwind/return ops and before the FINISH compile.
pub(crate) fn bump_keep_recording_too_long_once(session: &std::cell::RefCell<WalkSession>) {
    let mut session = session.borrow_mut();
    if !session.keep_recording_too_long_tallied {
        session.keep_recording_too_long_tallied = true;
        majit_metainterp::mc_diag_bump(26);
    }
}

pub(crate) fn fbw_structural_abort_opcode_is_effect_free(pc: usize) -> bool {
    FBW_STRUCTURAL_ABORT_OPCODE_EFFECTS.with(|c| c.get() == Some((pc, 0)))
}

/// gh#467 bump the executed-effect odometer (see [`FBW_EXECUTED_EFFECT_COUNT`]).
///
/// `site` names the bumping journal or fold.  The forward-flush gate reads only
/// the count, so a refusal reports `effects>0` without saying which of the six
/// bumps moved it; the tag is what turns that into an attributable reading.
pub(crate) fn fbw_bump_executed_effect(site: &'static str) {
    FBW_EXECUTED_EFFECT_COUNT.with(|c| {
        let count = c.get() + 1;
        c.set(count);
        if fbw_debug_abort_enabled() {
            eprintln!("[fbw-effect-bump] site={site} count={count}");
        }
    });
}

/// Bump the heap-writing residual odometer (see
/// [`FBW_HEAP_WRITING_EFFECT_COUNT`]).
pub(crate) fn fbw_bump_heap_writing_effect(site: &'static str) {
    FBW_HEAP_WRITING_EFFECT_COUNT.with(|c| {
        let count = c.get() + 1;
        c.set(count);
        if fbw_debug_abort_enabled() {
            eprintln!("[fbw-heap-effect-bump] site={site} count={count}");
        }
    });
}

pub(crate) fn fbw_set_midbody_abort_resume(payload: MidBodyPayload) {
    FBW_ABORT_CALL_RESUME.with(|c| *c.borrow_mut() = Some(InlineAbortCarrier::MidBody(payload)));
}

pub(crate) fn fbw_abort_carrier_clone() -> Option<InlineAbortCarrier> {
    FBW_ABORT_CALL_RESUME.with(|c| c.borrow().clone())
}

pub(crate) fn fbw_abort_carrier_set_return(value: pyre_object::PyObjectRef) {
    FBW_ABORT_CALL_RESUME.with(|c| {
        if let Some(InlineAbortCarrier::MidBody(payload)) = c.borrow_mut().as_mut() {
            payload.return_value = value;
        }
    });
}

pub(crate) fn fbw_abort_carrier_clear() {
    FBW_ABORT_CALL_RESUME.with(|c| *c.borrow_mut() = None);
}

/// A declined residual call (`try_execute_residual_call_via_executor_inner`
/// returned `None`) reached during a multiframe-inlined callee sub-walk
/// (the framestack is non-empty) cannot fall back to the walk-end
/// legacy replay.  The replay re-enters the freshly compiled loop from the
/// recorded entry state while sibling concretely-executed heap mutations of
/// the SAME iteration (the enclosing loop's `i = i + 1`) have already
/// applied, so the first compiled iteration is half-applied — one
/// iteration's contribution silently dropped (#68 depth-2 multiframe:
/// `s = s + outer(i)` lands short by exactly `outer(N+1)` because the
/// nested callee's residual never ran). Decline the enclosing trace to
/// interpretation instead. At top level (no active inline)
/// the unjournaled-effect / legacy-replay path is sound, so only abort when
/// nested.
thread_local! {
    /// The bounded `str(exc)` / `repr(exc)` descriptor inline may retain an
    /// interior residual such as `repr(self.args)`. The caller's original
    /// iteration already supplied the concrete result, while the compiled
    /// trace executes that residual once on later iterations, so the generic
    /// nested-replay decline does not apply to this resolved descriptor path.
    pub(crate) static EXCEPTION_STRING_INLINE_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `disable_noninlinable_function` (`warmstate.py`): name the CALLEE, not the enclosing portal.
pub(crate) fn fbw_mark_callee_dont_trace<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    callee_code_key: usize,
) {
    // Function-entry key for a callee named only by its code object:
    // there is no merge-point operand here, so read the live frame
    // (`PyFrame.get_is_being_profiled`).  Read before `try_driver_pair`
    // so the session borrow inside `live_frame_is_being_profiled` is
    // released across the driver call.
    let is_being_profiled = live_frame_is_being_profiled(ctx);
    // `WarmEnterState.disable_noninlinable_function` sets
    // `JC_DONT_TRACE_HERE` on the callee's cell; `can_inline_callable` reads
    // that bit.  Pass the typed key so the verdict lands on the same
    // comparekey-bearing cell consulted at the next call.
    if let Some((driver, _)) = crate::driver::try_driver_pair() {
        let pin = majit_metainterp::GreenRefPin::pin_one(callee_code_key);
        let mut live = crate::driver::make_green_key_typed(
            pin.live() as usize as *const (),
            0,
            is_being_profiled,
        );
        pin.reload(&mut live);
        driver
            .meta_interp_mut()
            .warm_state_for_driver(crate::state::PyreJitState::PYPYJIT_JD_INDEX)
            .disable_noninlinable_function_for_key(&pin, &mut live);
    }
}

pub(crate) fn fbw_abort_nested_unjournaled_residual<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    pc: usize,
    cause: Option<ResidualDecline>,
) -> Result<(), DispatchError> {
    // `cause` is `None` when the residual is about to EXECUTE and `Some` when
    // it declined and was left recorded.  A `PureUnfolded` decline records an
    // elidable call the fold could not answer: it applies no effect, so it
    // leaves the sub-walk's "commits nothing" promise intact and there is
    // nothing for a resume to double — the same reason
    // `fbw_mark_unjournaled_effect` sets no flag for it.  The other two causes
    // leave a recorded-but-unexecuted write only the legacy replay applies,
    // which is what this decline exists to refuse.
    if matches!(cause, Some(ResidualDecline::PureUnfolded)) {
        return Ok(());
    }
    // Under the current portal-runner ABI the inline frame is a real red
    // frame in the captured chain and aborts resume forward, so the residual
    // is executed and recorded exactly as `do_residual_call` does.  The rewind
    // region has no forward resume of its own: the abort of a `BINARY_OP` /
    // `COMPARE_OP` dunder answering `NotImplemented` rewinds to the operator,
    // so that region refuses every unjournaled commit, this one included.
    fbw_binop_rewind_refuse_commit(ctx, pc, None)
}

/// Refuse the innermost inline callee: deny it for the rest of this thread's
/// tracing and build the decline the walk returns.
///
/// Shared by the declined `locals()` expansion in `specialize.rs` and the
/// inline-call refuse sites in `inline_call.rs`, which answer the same
/// question — this callee must not be inlined HERE — from an op the walk
/// actually reached and from a frame-payload gate.
///
/// Denying is what stops the decline being a property of the framestack, which
/// the next attempt rebuilds identically: without it the abort recurs
/// byte-for-byte until the enclosing location is retired, so the loop never
/// compiles at all.
///
/// The trigger has no upstream counterpart, and the citation this used to
/// carry named a different question.  `disable_noninlinable_function`
/// (`warmstate.py` `WarmEnterState.disable_noninlinable_function`) has exactly
/// one caller, `pyjitpl.py` `MetaInterp.blackhole_if_trace_too_long`, and that
/// one asks a SIZE question — `history.length() > trace_limit`, or
/// `trace_tag_overflow()` — and then denies the greenkey
/// `MetaInterp.find_biggest_function` names, which need not be the callee at
/// hand.  A vable escape denies nothing: `MetaInterp.vable_after_residual_call`
/// raises `SwitchToBlackhole(ABORT_ESCAPE, raising_exception=True)` and
/// `MetaInterp.run_blackhole_interp_to_cancel_tracing` hands that to
/// `blackhole.py` `convert_and_run_from_pyjitpl`, which carries the frame
/// FORWARD.  Reaching the upstream API from this trigger is therefore an
/// extension of it, not a port of it.
///
/// For the caller that refuses at a declined `locals()` expansion, the reason
/// upstream never arrives here is that the escape does not happen:
/// `pyframe.py` `PyFrame.fast2locals` is `@jit.unroll_safe`, so the tracer
/// descends into it rather than leaving a residual, and inside a graph it
/// looks into, `jtransform.py` `Transformer.rewrite_op_jit_force_virtualizable`
/// erases the force outright.  What stands in for that here is
/// `try_walker_specialize_builtin_locals_in_callee_expand`, and this refusal
/// covers exactly the shapes that expansion declines.  Widening it until the
/// refusal is unreachable is the convergence path; the refusal is not the
/// answer.
///
/// `callee_code_key` is `None` when no callee could be named, in which case the
/// decline still unwinds but nothing is remembered.
pub(crate) fn fbw_decline_inline_callee<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    pc: usize,
    callee_code_key: Option<usize>,
) -> DispatchError {
    if let Some(callee_code_key) = callee_code_key {
        fbw_mark_callee_dont_trace(ctx, callee_code_key);
    }
    // A seeded inline already has the callee `PyFrame`, and
    // `run_blackhole_interp_to_cancel_tracing` (`pyjitpl.py`) converts the
    // live framestack in place.  Unseeded stays residual-not-abort — the
    // enclosing CALL was never entered.
    //
    // `blackhole_required` still names whether the aborting MIFrame has
    // already applied an effect, so an unjournaled FOR_ITER consume converts
    // instead of dropping the item.  `convert_and_run_from_pyjitpl` copies
    // every `MIFrame` independently (`blackhole.py`).
    let blackhole_required = {
        let session = ctx.session.borrow();
        session
            .framestack
            .last()
            .is_some_and(|frame| fbw_executed_effect_count() != frame.entry_executed_effects)
            || (fbw_foriter_inflight_active()
                && (fbw_foriter_any_body_effect_signal() || fbw_foriter_unjournaled_consume()))
    };
    DispatchError::callee_inline_abort(pc, blackhole_required)
}

/// The code key of the callee whose body the active sub-walk is recording, for
/// the refusal to name.  This is the innermost live `MIFrame` — the same frame
/// [`fbw_decline_inline_callee`]'s `blackhole_required` is computed from.
pub(crate) fn fbw_innermost_inline_callee_key<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) -> Option<usize> {
    ctx.session.borrow().last_inline().map(|f| f.w_code)
}

/// Whether the walk recorded an effect outside the journal's reach.
pub(crate) fn fbw_has_unjournaled_effect() -> bool {
    let (value_unavailable, symbolic) = fbw_unjournaled_kinds();
    value_unavailable || symbolic
}

/// Whether `reached_loop_header` may publish the walk's end frame.
///
/// `pyjitpl.py` `execute_and_record_varargs` / `do_residual_call` run the
/// residual before recording. A `ResidualExecOutcome::Declined` call is
/// recorded symbolically (`fbw_mark_unjournaled_effect`) and has not
/// executed; committing the loop-end frame would skip it.
pub(crate) fn loop_end_may_commit_walk_frame() -> bool {
    !fbw_has_unjournaled_effect()
}

pub(crate) fn fbw_unjournaled_kinds() -> (bool, bool) {
    let (value_unavailable, symbolic) = fbw_unjournaled_counts();
    (value_unavailable != 0, symbolic != 0)
}

pub(crate) fn fbw_unjournaled_counts() -> (usize, usize) {
    (
        FBW_UNJOURNALED_VALUE_UNAVAILABLE.with(|c| c.get()),
        FBW_UNJOURNALED_SYMBOLIC.with(|c| c.get()),
    )
}

pub(crate) fn fbw_declined_residual_count() -> usize {
    let (value_unavailable, symbolic) = fbw_unjournaled_counts();
    value_unavailable + symbolic
}

/// Put the unjournaled counts back to a snapshot taken before a descent
/// whose recorded-but-unexecuted residuals the cut has just dropped.
pub(crate) fn fbw_restore_unjournaled_counts(counts: (usize, usize)) {
    FBW_UNJOURNALED_VALUE_UNAVAILABLE.with(|c| c.set(counts.0));
    FBW_UNJOURNALED_SYMBOLIC.with(|c| c.set(counts.1));
}

pub(crate) fn fbw_count_executed_residual(is_void: bool, is_may_force: bool) {
    let counter = if is_void {
        &FBW_EXECUTED_RESIDUAL_VOID
    } else if is_may_force {
        &FBW_EXECUTED_RESIDUAL_MAYFORCE
    } else {
        &FBW_EXECUTED_RESIDUAL_PLAIN
    };
    counter.with(|c| c.set(c.get().wrapping_add(1)));
}

pub(crate) fn fbw_executed_residual_counts() -> (u32, u32, u32) {
    (
        FBW_EXECUTED_RESIDUAL_VOID.with(|c| c.get()),
        FBW_EXECUTED_RESIDUAL_MAYFORCE.with(|c| c.get()),
        FBW_EXECUTED_RESIDUAL_PLAIN.with(|c| c.get()),
    )
}

/// `framework.py root_walker.walk_roots` parity for the store and append
/// journals: the entries hold nursery-resident refs across the rest of the
/// walk (residual calls allocate, and a minor collection moves nursery
/// objects), so every ref slot is forwarded as a root.  Registered once via
/// `majit_gc::shadow_stack::register_extra_root_walker` at JIT init.
pub fn fbw_store_journal_root_walker(visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    let data = capture_fbw_store_journal_root_area();
    unsafe { fbw_store_journal_root_walker_area(data, visitor) };
}

pub fn capture_fbw_store_journal_root_area() -> *const () {
    FBW_STORE_JOURNAL_ROOT_AREA.with(|area| area as *const _ as *const ())
}

/// FBW-native port of [`crate::state::ensure_boxed_for_ca`] that operates
/// purely on the [`TraceCtx`] (no borrowed `MIFrame`).  A portal-exit
/// FINISH must carry `Type::Ref` (`pyjitpl.py` REF result_type);
/// if the optimizer left the return value unboxed as Int/Float, re-box it
/// (`wrapint` / `wrapfloat` = `NewWithVtable` + `SetfieldGc`).  `value_type`
/// here is `ctx.get_opref_type(value).unwrap_or(Type::Ref)`, the exact body
/// of `MIFrame::value_type` minus the borrow.
pub(crate) fn fbw_ensure_boxed_for_ca<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    value: OpRef,
) -> Result<OpRef, DispatchError> {
    let ty = if value.is_none() {
        Type::Ref
    } else {
        ctx.trace_ctx.get_opref_type(value).unwrap_or(Type::Ref)
    };
    let _ = op_pc;
    let boxed = match ty {
        Type::Int => {
            assert_int_bank_box(value, "walker_box_int");
            crate::state::wrapint(ctx.trace_ctx, value)
        }
        Type::Float => crate::state::wrapfloat(ctx.trace_ctx, value),
        Type::Ref | Type::Void => value,
    };
    Ok(boxed)
}

/// FBW-native port of `MIFrame::store_token_in_vable` (`pyjitpl.py`).
/// Records `FORCE_TOKEN` + `SETFIELD_GC(vbox, token, vable_token_descr)`
/// via `store_token_in_vable_setfield` and, when that fires, the
/// `GUARD_NOT_FORCED_2` with resumedata captured through the walker's own
/// single-frame snapshot machinery (`walker_capture_snapshot_for_last_guard`)
/// — the same resume coordinate (`entry_py_pc` / `outer_active_boxes`) every
/// other FBW guard uses, since pyre's blackhole can only re-enter the outer
/// Python opcode boundary.  No-op when there is no standard virtualizable.
/// Portal exits record this after `blackhole_if_trace_too_long_before_portal_finish`,
/// as `compile_done_with_this_frame` / `compile_exit_frame_with_exception`
/// record `store_token_in_vable` after `_interpret`'s `blackhole_if_trace_too_long`,
/// and not at all when that check aborts.
pub(crate) fn fbw_store_token_in_vable<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
) -> Result<(), DispatchError> {
    if ctx.trace_ctx.store_token_in_vable_setfield() {
        ctx.trace_ctx.record_guard(OpCode::GuardNotForced2, &[]);
        walker_capture_snapshot_for_last_guard(ctx, op_pc)
    } else {
        Ok(())
    }
}

/// `pyopcode.py handle_operation_error`'s `frame_finished_execution = True`
/// on the portal frame, recorded as `getfield flags; int_or
/// FLAG_FRAME_FINISHED; setfield flags` the way `RETURN_VALUE`'s lowered
/// store and `walker_ec_leave`'s exception sibling record it for an
/// inlined callee.  The trace carries the bit itself, so a compiled
/// `exit_frame_with_exception` run leaves the frame clearable even when no
/// interpreter re-delivery follows (a `CALL_ASSEMBLER` entry).  No-op
/// without a standard virtualizable, like [`fbw_publish_exit_last_instr`].
pub(crate) fn fbw_record_top_level_frame_finished<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
) {
    let Some(vbox) = ctx.trace_ctx.standard_virtualizable_box() else {
        return;
    };
    let flags_descr = crate::descr::pyframe_flags_descr();
    let live_flags = crate::state::opimpl_getfield_gc_i(ctx.trace_ctx, vbox, flags_descr.clone());
    let finished_bit = ctx
        .trace_ctx
        .const_int(i64::from(pyre_interpreter::PyFrame::FLAG_FRAME_FINISHED));
    let new_flags = ctx
        .trace_ctx
        .record_op(OpCode::IntOr, &[live_flags, finished_bit]);
    ctx.trace_ctx
        .record_op_with_descr(OpCode::SetfieldGc, &[vbox, new_flags], flags_descr.clone());
    ctx.trace_ctx
        .heapcache_setfield_cached(vbox, flags_descr.index(), new_flags);
}

/// Shared top-level finish path for the three value-returning arms
/// (`ref_return` / `int_return` / `float_return`).  Re-boxes `result` to
/// `Type::Ref`, publishes the return coordinate into `last_instr`, forces
/// the walker's virtualizable image onto the live portal frame, and stashes
/// the finish payload for `full_body_walk_trace`.  Deliberately
/// does NOT record the `FINISH` op: under the gate the compile consumer
/// (`finish_and_compile` -> `recorder.finish`, mod.rs) records it from
/// `finish_args`, so recording it here too would double it.
/// `store_token_in_vable` is recorded after
/// `blackhole_if_trace_too_long_before_portal_finish`, matching
/// `compile_done_with_this_frame`.
///
/// Returns the FINISH operand (`N_aryOp._args`) and stores the same pair
/// on the walk session so `walk_session_roots` can forward a `ConstPtr`.
pub(crate) fn fbw_terminate_with_finish<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    result: OpRef,
    op_pc: usize,
) -> Result<(OpRef, Type), DispatchError> {
    let finish_value = fbw_ensure_boxed_for_ca(ctx, op_pc, result)?;
    fbw_publish_exit_last_instr(ctx, op_pc);
    fbw_force_virtualizable_to_live_frame(ctx);
    let payload = (finish_value, Type::Ref);
    ctx.session.borrow_mut().finish_payload = Some(payload);
    Ok(payload)
}

/// Void variant of [`fbw_terminate_with_finish`] for the top-level
/// `void_return/` portal exit (`compile_done_with_this_frame`'s VOID
/// branch, pyjitpl.py).  Publishes the return coordinate, forces the
/// walker's virtualizable image onto the live portal frame, then stashes a
/// `Type::Void`-marked payload so
/// [`crate::trace::full_body_walk_trace`] builds a `TraceAction::Finish`
/// with no args (`done_with_this_frame_descr_from_types(&[])` resolves the
/// void descr).  Like the value path it does NOT record the `FINISH` op —
/// the compile consumer records it from the empty `finish_args`.
/// `store_token_in_vable` is recorded after
/// `blackhole_if_trace_too_long_before_portal_finish`.
pub(crate) fn fbw_terminate_void_with_finish<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
) -> Result<(OpRef, Type), DispatchError> {
    fbw_publish_exit_last_instr(ctx, op_pc);
    fbw_force_virtualizable_to_live_frame(ctx);
    let payload = (OpRef::NONE, Type::Void);
    ctx.session.borrow_mut().finish_payload = Some(payload);
    Ok(payload)
}

/// Write the walker's virtualizable image onto the live portal frame
/// before a top-level Finish is delivered.
///
/// `gen_store_back_in_vable` (`pyjitpl.py`) `execute_and_record`s
/// SETFIELD_GC / SETARRAYITEM_GC, so tracing mutates the real
/// virtualizable before `compile_done_with_this_frame`. The walker
/// records those ops (`TraceCtx::gen_store_back_in_vable`, cpu=None)
/// and a standard-portal `setfield_vable_i_imm` updates
/// `virtualizable_boxes` without `store_live_frame_static_int`.
/// `FinishConcrete::Return` then hands `Done` without a blackhole, so
/// `valuestackdepth` and the post-pop slots stay on the boxes.
///
/// `interp_jit.py` `PyFrame.dispatch` `except Yield` does
/// `hint(self, force_virtualizable=True)` then `return w_result`;
/// compiled FINISH and `bhimpl_ref_return` force the same way. Write
/// the boxes onto `WalkSession::recording_frame_ptr` (the live
/// `PyFrame` `dispatch_via_miframe` seeded).
pub(crate) fn fbw_force_virtualizable_to_live_frame<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>) {
    let frame = ctx.session.borrow().recording_frame_ptr;
    if frame == 0 {
        return;
    }
    fbw_arm_durable_frame_undo(frame);
    // `write_boxes` declines the whole image when any slot is Void /
    // NO_CONCRETE. A portal Finish still owes the live frame every
    // known static Int (`valuestackdepth`, `last_instr`) and every
    // known array item — the same fields `setfield_vable_i_imm` /
    // `setarrayitem_vable` already hold in the boxes.
    let Some(info) = ctx.trace_ctx.virtualizable_info() else {
        return;
    };
    let static_count = info.num_static_extra_boxes;
    for index in 0..static_count {
        if let Some((_, Value::Int(n))) = ctx.trace_ctx.virtualizable_entry_at(index) {
            crate::state::store_live_frame_static_int(frame, index, n);
        }
    }
    let Some(len) = crate::state::concrete_frame_array_len(frame) else {
        return;
    };
    for j in 0..len {
        let Some((_, value)) = ctx.trace_ctx.virtualizable_entry_at(static_count + j) else {
            continue;
        };
        match value {
            Value::Void => {}
            Value::Ref(gc) if gc == majit_ir::GcRef::NO_CONCRETE => {}
            other => crate::state::store_live_frame_array_slot(frame, j, other),
        }
    }
}

/// Publish the exiting instruction's Python coordinate into the standard
/// virtualizable's `last_instr` slot before the top-level frame exits.
///
/// Compiled code never runs the per-opcode interpreter store, so a frame
/// entered through the function-entry portal still carries the `-1`
/// initialization sentinel and a loop-entry frame carries the loop header.
/// `offset2lineno` answers `-1` with the code object's first line — the `def`
/// line — so whatever reads the field afterwards reports a line the frame was
/// not executing.
///
/// Both frame exits publish, because both leave a reader behind.  On the
/// uncaught raise, `handle_exception` (pyre-interpreter) stamps the traceback
/// node from `frame.last_instr` and keys the exception-table lookup on the
/// same field.  On the normal return, a traceback the frame handed out
/// outlives it, and `tb_frame.f_lineno` resolves through `offset2lineno` on
/// this field — the return is the last coordinate the frame ever reached.
///
/// Upstream never faces either shape: the portal is entered only from a
/// backward jump (`can_enter_jit`, `interp_jit.py`), so a loop-free function
/// is never compiled as one, and the frame's `dispatch` loop runs inside the
/// traced portal where every opcode writes `last_instr` (`pyopcode.py`).
/// pyre's function-entry portal reaches the field from the interpreter after
/// the trace has finished, so the coordinate has to be published before it
/// does.
///
/// The store reaches the frame on a compiled run the way
/// `gen_store_back_in_vable`'s does; the shadow mirror keeps the walker's own
/// virtualizable view in step with it.
pub(crate) fn fbw_publish_exit_last_instr<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    opcode_position: usize,
) {
    let (recording_frame_ptr, jitcode_index) = {
        let session = ctx.session.borrow();
        (session.recording_frame_ptr, session.recording_jitcode_index)
    };
    // `dispatch_bytecode` stores the exact opcode before executing it.  A
    // JitCode position can sit in a later emission island owned by that same
    // opcode (notably an exception-edge bridge), where the containing/floor
    // coordinate still names the preceding instruction.  Use the same
    // exact-first resolution as `dispatch_bytecode` / `handle_exception`; otherwise
    // the traceback records the raising opcode while GUARD_NOT_FORCED_2 saves
    // the preceding one and a later force rolls `frame.last_instr` backwards.
    let Some(py_pc) =
        crate::py_coord::exact_py_pc_for_jitcode_pc_public(jitcode_index, opcode_position as i32)
            .or_else(|| {
                crate::py_coord::containing_py_pc_for_jitcode_pc_public(
                    jitcode_index,
                    opcode_position as i32,
                )
            })
    else {
        return;
    };
    let Some(vbox) = ctx.trace_ctx.standard_virtualizable_box() else {
        return;
    };
    let Some(info) = ctx.trace_ctx.virtualizable_info().cloned() else {
        return;
    };
    let Some(field_index) = info.static_field_index_by_name("last_instr") else {
        return;
    };
    let value = ctx.trace_ctx.const_int(i64::from(py_pc));
    // Record under `cpu.fielddescrof(VTYPE, name)`, the listed SizeDescr
    // row `VirtualizableInfo.__init__` stores in `static_field_descrs`. That is
    // the same Arc an ordinary `setfield_gc` on this field carries, so a
    // frame that catches — `last_instr` written twice at one offset, the
    // raise coordinate then this return coordinate — has the later store
    // supersede the earlier one.
    let descr = info.static_field_struct_descr(field_index);
    ctx.trace_ctx.vable_setfield_descr(vbox, value, descr);
    crate::trace_opcode::mirror_vable_static_to_boxes(
        ctx.trace_ctx,
        "last_instr",
        value,
        Value::Int(i64::from(py_pc)),
    );
    // The recorded store has to have a concrete counterpart.  Upstream's
    // tracing IS the interpreter, so its per-opcode `last_instr` write
    // (`pyopcode.py`) lands in the real frame on the very iteration the trace
    // is recorded from; the walker only records ops, so without this the
    // recording iteration is the one iteration that still reports the stale
    // sentinel — a single wrong answer in the middle of a survey.
    // `recording_frame_ptr` is the LIVE frame, not `virtualizable_heap_ptr`'s
    // trace-stepping snapshot: the snapshot's storage is released when tracing
    // ends, so a store there reaches nothing the interpreter goes on to read.
    // Unlike the recorded store, this one lands whether or not the walk goes on
    // to commit, so it is journaled: a declined walk resumes the frame from its
    // pre-walk state and reads this very field to find the next instruction.
    if recording_frame_ptr != 0 {
        // SAFETY: the recording frame is the live `PyFrame` this walk steps,
        // and `frame_layout` pins `last_instr` to this offset with a
        // compile-time assertion against the interpreter's own constant.
        let slot =
            (recording_frame_ptr + crate::frame_layout::PYFRAME_LAST_INSTR_OFFSET) as *mut isize;
        fbw_note_last_instr_undo(recording_frame_ptr);
        unsafe {
            *slot = py_pc as isize;
        }
    }
}

/// Exception variant of [`fbw_terminate_with_finish`] for the top-level
/// uncaught raise (`compile_exit_frame_with_exception`, pyjitpl.py).
/// Stashes the exception box (`exc`, already a `Type::Ref`) as an
/// `is_exception` payload and, when the raised exception has a concrete Ref,
/// the concrete disposition for the GC root walker / no-replay portal.  Like
/// the value path it does NOT record the `FINISH` op — [`crate::trace::
/// full_body_walk_trace`]'s Terminate arm builds
/// `TraceAction::Finish { exit_with_exception: true }` and the compile
/// consumer records it once against `exit_frame_with_exception_descr`.
pub(crate) fn fbw_terminate_with_raise<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    exc: OpRef,
    exc_concrete: ConcreteValue,
) -> (OpRef, Type) {
    let payload = (exc, Type::Ref);
    ctx.session.borrow_mut().finish_payload = Some(payload);
    FBW_FINISH_IS_EXCEPTION.with(|c| c.set(true));
    if let ConcreteValue::Ref(p) = exc_concrete {
        if !p.is_null() {
            fbw_finish_raise_set(exc_concrete);
        }
    }
    payload
}

/// Whether the terminating payload is a top-level uncaught raise
/// (see [`fbw_terminate_with_raise`]).  Read by the Terminate arm;
/// reset at the start of every walk.
pub(crate) fn fbw_finish_is_exception() -> bool {
    FBW_FINISH_IS_EXCEPTION.with(|c| c.get())
}

/// Map an `abort_permanent` marker's jitcode pc back to the Python opcode
/// the interpreter must resume at.  `emit_abort_permanent` anchors the graph
/// marker at that opcode's `py_pc` and stores `last_instr = py_pc - 1`; the
/// full-body walk flushes the frame there instead of replaying the walked
/// region.  Returns None when the sym's jitcode / `code_ptr` is unavailable
/// (no resume coordinate derivable → legacy replay).
///
/// `Instruction::LoadFastCheck`'s null arm is a dead-end block emitted after
/// the rest of the body.  `py_floor_by_jit_pc` keys each Python PC to its
/// first jitcode offset, so that late block floors onto whichever opcode last
/// opened a segment — the back-edge jump — and resuming there skips the
/// check.  `abort_permanent_py_pc_by_jit_pc` is the marker's own inverse
/// (`loop_body_abort_permanent_pc` resolves the same table).  The floor
/// lookup remains for a skeleton jitcode that carries no marker inverse.
pub(crate) fn fbw_abort_resume_py_pc<Sym: WalkSym>(
    sym: &Sym,
    abort_jit_pc: usize,
) -> Option<usize> {
    if sym.jitcode().is_null() {
        return None;
    }
    // SAFETY: read-only access to the sym's immutable jitcode layout, live
    // for the walk that produced `abort_jit_pc`.
    let jc = unsafe { &*sym.jitcode() };
    if jc.payload.code_ptr.is_null() {
        return None;
    }
    let table = &jc.payload.metadata.abort_permanent_py_pc_by_jit_pc;
    if let Ok(idx) = table.binary_search_by_key(&(abort_jit_pc as u32), |&(off, _)| off) {
        return Some(table[idx].1 as usize);
    }
    Some(
        crate::py_coord::containing_py_pc_for_jitcode_pc(&jc.payload.metadata, abort_jit_pc)
            as usize,
    )
}

/// Resolve a jitcode `i` operand to the immutable constant it names.  `None`
/// when it indexes a live int register instead of a constant pool slot.
pub(crate) fn body_int_operand_constant(
    ireg: u8,
    num_regs_i: usize,
    constants_i: &[i64],
) -> Option<i64> {
    (ireg as usize)
        .checked_sub(num_regs_i)
        .and_then(|index| constants_i.get(index))
        .copied()
}

/// Refuse a commit the enclosing `BINARY_OP` / `COMPARE_OP` rewind cannot undo.
///
/// A dunder inlined on that entry's rewind has exactly one exit, the
/// record-time cut, and the cut is legal only while the region has applied
/// nothing: a `NotImplemented` result has to go back to the binary protocol,
/// and every route back re-executes the body.  So the answer has to be given
/// BEFORE the commit, which is what this is; by the time the odometer has
/// moved, the write that had to be prevented has happened.
///
/// The odometer's sites are what this has to cover, and they split in two.
/// The unjournaled pair is refused here — `residual`, through
/// [`fbw_abort_nested_unjournaled_residual`], and `store_attr_direct`, whose
/// specialization performs the write inside the resolver and reaches no other
/// hook.  The journaled four — `store_journal`, `list_append`,
/// `list_pop_end`, `cell_store_journal` — need no refusal: they move the
/// odometer. A descent that then returns to the residual rewinds that suffix
/// with [`fbw_effect_journal_rollback_since`]. A descent that aborts the
/// walk is undone by [`fbw_store_journal_rollback`] instead.
pub(crate) fn fbw_binop_rewind_refuse_commit<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    pc: usize,
    receiver: Option<OpRef>,
) -> Result<(), DispatchError> {
    let session = ctx.session.borrow();
    if session.binop_rewind_depth == 0 {
        return Ok(());
    }
    // A write into an object the region itself allocated is not a write the
    // cut has to undo — see [`WalkSession::binop_rewind_fresh_from`].  The
    // watermark is the region's starting box id (`Trace.next_box_id`):
    // value boxes use that sequence (`OpRef::RefOp` `raw()`), and `_count`
    // would refuse a fresh allocation after any void op.  The heap cache answers the rest, since
    // `new_object` raises `HF_IS_UNESCAPED` on the allocation and `escape_box`
    // lowers it, so an object since handed to something outside the region
    // stops answering here.  A constant or an input arg is neither; matching
    // the `*Op` variants keeps `raw()` off the inline-`Const` variants it
    // panics on.
    if let Some(obj) = receiver
        && let Some(from) = session.binop_rewind_fresh_from
        && matches!(
            obj,
            OpRef::IntOp(_) | OpRef::FloatOp(_) | OpRef::RefOp(_) | OpRef::VoidOp(_)
        )
        && obj.raw() >= from
        && ctx.trace_ctx.heap_cache().is_unescaped(obj)
    {
        return Ok(());
    }
    Err(DispatchError::BinopRewindCommitRefused { pc })
}

/// Raises a [`fbw_binop_rewind_refuse_commit`] region for one descent.
pub(crate) struct BinopRewindInlineGuard<'s> {
    session: &'s std::cell::RefCell<WalkSession>,
    /// Whether this guard is the one that raised the region, as opposed to a
    /// nested entry inside one already standing.
    outermost: bool,
}

impl<'s> BinopRewindInlineGuard<'s> {
    /// `from` is the recorder position the region starts at — see
    /// [`WalkSession::binop_rewind_fresh_from`].  A nested entry keeps the
    /// outermost one's, so an allocation of the enclosing region stays exempt
    /// while the inner descent runs.
    pub(crate) fn enter(session: &'s std::cell::RefCell<WalkSession>, from: u32) -> Self {
        let mut s = session.borrow_mut();
        let outermost = s.binop_rewind_depth == 0;
        if outermost {
            s.binop_rewind_fresh_from = Some(from);
        }
        s.binop_rewind_depth += 1;
        drop(s);
        Self { session, outermost }
    }

    /// The entry that raised the region residualizes the operator; a nested
    /// one must unwind to it so the commit is not applied twice.
    pub(crate) fn is_outermost(&self) -> bool {
        self.outermost
    }
}

impl Drop for BinopRewindInlineGuard<'_> {
    fn drop(&mut self) {
        let mut s = self.session.borrow_mut();
        s.binop_rewind_depth -= 1;
        if s.binop_rewind_depth == 0 {
            s.binop_rewind_fresh_from = None;
        }
    }
}
