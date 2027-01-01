//! `PyJitCode`: pyre's per-CodeObject JitCode wrapper.
//!
//! RPython's `JitCode` (jitcode.py) is a single class that owns
//! both the bytecode (`code` / `constants_*` / `c_num_regs_*`) and
//! the per-graph metadata (`name`, `fnaddr`, `calldescr`,
//! `jitdriver_sd`). pyre still has a split runtime representation:
//!
//!   * `majit_metainterp::jitcode::JitCode` is the current runtime
//!     adapter bytecode container (`code`, `constants_*`, `num_regs_*`,
//!     plus pyre-only `exec.*` pools). It is not the canonical
//!     codewriter `majit_jitcode::jitcode::JitCode`.
//!   * `PyJitCode` (this struct) wraps that JitCode together with
//!     pyre-only translation metadata — the per-Python-PC resume tables
//!     (Python PC → byte offset), the runtime `w_code` wrapper, and
//!     register layout — that RPython does not need because RPython's
//!     bytecode PCs are already JitCode PCs.
//!
//! The struct lives in `pyre-jit-trace` (the lower crate) so that
//! both the codewriter (`pyre-jit::jit::codewriter`) and the
//! trace/blackhole runtime (this crate) can hold the same
//! `Arc<PyJitCode>` instances. RPython's `MetaInterpStaticData.jitcodes`
//! list and `CallControl.jitcodes` dict reference identical
//! `JitCode` Python objects via Python's reference semantics; pyre
//! mirrors the shared-identity part with `Arc<PyJitCode>`. The wrapped
//! runtime `JitCode` allocation is also kept stable when the codewriter
//! fills a shell, because `inline_call_*` descriptors hold the callee
//! `JitCode` object itself in the RPython model.
//!
//! ## Discriminator: two-state mode mapping
//!
//! A produced `PyJitCode` is one of two modes:
//!
//! | mode          | `jitcode.code` | `metadata.is_drained` | predicate                  |
//! |---------------|----------------|-----------------------|----------------------------|
//! | Skeleton      | empty          | false                 | [`PyJitCode::is_skeleton`] |
//! | PerCodeObject | non-empty      | true                  | [`PyJitCode::is_populated`] |
//!
//! `is_drained` tracks the setup-time drain (`codewriter.rs` `finalize_jitcode`
//! populates the per-PC maps); it is the sole mode-classification flag, so the
//! mode is independent of the translation tables.
//!
//! Drained CodeWriter installs fill real instructions into `code` and populate
//! the per-Python-PC tables. Skeletons have neither because they are placeholder slots inserted by
//! `CallControl::get_jitcode` before the assembler drain runs.
//!
//! Convergence path: RPython's single `JitCode` class has neither flag
//! to consult — `assembler.assemble` populates `code` in place and
//! per-PC mapping is implicit in the bytecode stream.

use crate::memo::{ByteMemo, Memo, MemoByte, WordMemo};
use majit_jitcode::codewriter::jitcode::ConstSlotR;
use majit_metainterp::jitcode::JitCode as RuntimeJitCode;
use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};

/// Pyre-only metadata attached to a Python CodeObject's compiled JitCode.
///
/// RPython does not need these fields because its bytecode PCs are already
/// JitCode PCs. Pyre translates CPython bytecode to JitCode lazily, so the
/// translation maps live here instead of polluting either upstream's
/// canonical `JitCode` or pyre's eventual single-store replacement.
pub struct PyJitCodeMetadata {
    /// Inline calls emitted between Python opcodes. Their jitcode-PC stack
    /// maps describe the paused caller directly (`pyjitpl.py capture_resumedata`),
    /// rather than the operands of a Python CALL. The optional slot is the
    /// Python value-stack position receiving the result.
    pub inline_call_continuations: Vec<(usize, Option<u16>)>,
    /// Codewrite-time forward Python-PC twin for resume data.  The exact
    /// block-head and predecessor-op-start tiers mirror
    /// `containing_py_pc_for_jitcode_pc` and already include the forward trivia
    /// normalization.  It is populated from Python keys while codewriting;
    /// snapshot capture must not invert a resolved JitCode PC to obtain it.
    pub forward_py_pc_marker_by_jit_pc: Vec<(usize, u32)>,
    pub forward_py_pc_pred_by_jit_pc: Vec<(usize, u32)>,
    /// Post-residual-call catch resume twin, split into the exact
    /// block-head-marker and predecessor op-start tiers used by
    /// `containing_py_pc_for_jitcode_pc`. Empty for skeleton / fixture metadata.
    pub after_residual_call_resume_marker_by_jit_pc: Vec<(usize, Option<usize>)>,
    pub after_residual_call_resume_pred_by_jit_pc: Vec<(usize, Option<usize>)>,
    /// Number of Python instructions in the source CodeObject. Empty skeleton
    /// and fixture metadata carry zero.
    pub n_py_instrs: u32,
    /// Inverse of the derived marker resolution's block-head case: each distinct
    /// `-live-` marker byte offset that some PC resolves to → the first Python PC
    /// that resolves to it. Portal JitCodes emit live frame/global reads at
    /// control-flow entries, so the dense-map owner is the block entry.
    /// Sorted ascending by jitcode offset for binary search.  Replaces the
    /// former dense-map block-head scan in
    /// `containing_py_pc_for_jitcode_pc` (a coordinate landing exactly on a marker is
    /// a block head — branch/catch target — and belongs to the first opcode
    /// resuming there). Empty for skeleton / fixture metadata.
    pub block_head_py_by_jit_pc: Vec<(usize, u32)>,
    /// JitCode byte-offset → containing Python PC floor boundary table. Each
    /// entry starts a piecewise-constant opcode-emission segment; the first
    /// entry is always `(0, 0)` for a drained install. This is only the
    /// predecessor first-offset-per-PC tier: exact block-head marker
    /// precedence remains in `block_head_py_by_jit_pc`, and
    /// `containing_py_pc_for_jitcode_pc` consults [`Self::py_exact_by_jit_pc`]
    /// before this table so a block drained after the body keeps its own
    /// opcode. Empty for skeleton / fixture metadata.
    pub py_floor_by_jit_pc: Vec<(u32, u32)>,
    /// JitCode byte-offset → owning Python PC, one entry per contiguous
    /// emission run, sorted ascending by offset.
    ///
    /// `py_floor_by_jit_pc` above answers the same question from the
    /// FIRST-offset-per-PC table, so it collapses a PC that emits in two
    /// disjoint regions and its segment extent is not one opcode's byte range.
    /// This table is recorded at emission instead, so consecutive entries
    /// bracket exactly one opcode's bytes even when a block is drained out of
    /// source order, a mid-opcode split reopens the same PC, or a can-raise
    /// trailing marker is re-keyed to the call's fallthrough.
    ///
    /// That makes "did the walk leave the opcode it was in" answerable rather
    /// than inferable: the PC owning `jit_pc` differing from the previous
    /// step's coordinate is the opcode boundary. Empty for skeleton / fixture
    /// metadata, in which case consumers must fall back to the floor tier.
    pub py_exact_by_jit_pc: Vec<(u32, u32)>,
    /// Exact `abort_permanent` jitcode offset → the Python PC whose lowering
    /// emitted it, sorted ascending by offset for binary search.
    ///
    /// The floor table above answers the same question for ordinary ops, but
    /// only because they are emitted in source order.  A marker can sit in a
    /// block the codewriter appends AFTER the whole body, and `py_floor_by_jit_pc`
    /// keys each Python PC to its FIRST offset, so that late block floors to
    /// whichever PC last opened a segment instead of to its own opcode.  Markers
    /// are decided on per frame by `loop_body_abort_permanent_pc`, so they get
    /// the exact inverse.  Empty for skeleton / fixture metadata.
    pub abort_permanent_py_pc_by_jit_pc: Vec<(u32, u32)>,
    /// Trace-entry green py_pc → JitCode byte offset where tracing enters
    /// for that green. True-portal jitcode (`interp_jit.py PyFrame.dispatch`)
    /// keys every instruction-start green and maps them all to the one
    /// dispatch-loop head, generator bodies included. PyPy's JitCell is keyed
    /// by greens including `next_instr`. Non-portal jitcodes keep function
    /// entry plus loop headers. Built at codewrite time; not a general
    /// py_pc → jitcode inverse (an `abort_permanent` truncated body must not
    /// publish a carry-forward marker as an entry). At portal entry
    /// `pyjitpl.py` `opimpl_jit_merge_point` sets the live frame PC to the
    /// `jit_merge_point` origin before handling the opcode; pyre's
    /// whole-function JitCode has one corresponding entry per materialized
    /// trace-entry green. Sorted ascending by green py_pc for binary search;
    /// empty for skeleton / fixture metadata.
    pub merge_entry_by_green: Vec<(u32, u32)>,
    /// Loop-header subset of [`Self::merge_entry_by_green`]: greens whose
    /// py_pc is in `find_loop_header_pcs` (`interp_jit.py`
    /// `PyFrame.jump_absolute` / `can_enter_jit`). True-portal
    /// `merge_entry_by_green` also lists every instruction-start
    /// (`PyFrame.dispatch`) mapped to the one loop head, so consumers that
    /// want a loop header (`first_loop_header_merge_point`,
    /// `loop_body_abort_permanent_pc`) must not scan that dense table for
    /// distinct offsets. Empty for skeleton / fixture metadata.
    pub loop_header_by_green: Vec<(u32, u32)>,
    /// Assembled jitcode pc of the dispatch-loop `switch` on the
    /// `next_instr` green (`interp_jit.py PyFrame.dispatch`,
    /// `flatten.py insert_switch_exits`). `None` for a single-case dispatch
    /// that links the head straight to its only opcode, and for skeleton /
    /// fixture metadata.
    pub dispatch_switch_pc: Option<usize>,
    /// Sorted, disjoint `[start, end)` JitCode byte ranges of the shared
    /// dispatch-loop head (`interp_jit.py PyFrame.dispatch`): the
    /// `get_is_being_profiled` diamond, `jit_merge_point`, the
    /// `valuestackdepth` promote, the `last_instr` store, the
    /// `bytecode_only_trace` arm (`pyopcode.py dispatch_bytecode`) and the
    /// `switch`. These bytes belong to no single opcode: the instruction
    /// they run for is the `next_instr` green the head carries. Empty for
    /// skeleton / fixture metadata.
    pub dispatch_head_by_jit_pc: Vec<(u32, u32)>,
    /// Predecessor-keyed jitcode-pc twin of `pcdep_color_slots`.
    /// Each entry `(off, colors)` maps a JitCode byte offset to the pcdep
    /// color→slot list of the py_pc that `containing_py_pc_for_jitcode_pc(off)` returns
    /// (block-head marker precedence, else the predecessor op-start boundary).
    /// A PREDECESSOR binary search (largest offset ≤ jit_pc)
    /// then reproduces `pcdep_color_slots[containing_py_pc_for_jitcode_pc(jit_pc)]` for
    /// the carried resume coordinates reaching the decode re-inversion at
    /// `bridge_semantic_maps_at_with_jitcode_pc`. Both sides are compile-time
    /// derivations of the same resume-marker / `first_jit` coordinates, so the
    /// equality holds by construction. Sorted ascending by offset; empty for
    /// skeleton / fixture.
    pub pcdep_by_jit_pc: Vec<(usize, Vec<(u8, u16, u16)>)>,
    /// Exact-match color→slot rows at after-pop `-live-` markers (Call,
    /// CallKw, CallFunctionEx, BinaryOp, CompareOp, LoadAttr, StoreAttr,
    /// LoadSpecial). Keyed by the marker's assembled JitCode byte offset.
    /// Each entry is `(offset, base_rows, popped_rows)`: `base_rows` are
    /// locals plus remaining stack, `popped_rows` the `$popped` operand
    /// slots. `get_list_of_active_boxes` (`pyjitpl.py`) reads the `-live-`
    /// that governs the resume pc, so popped rows apply at the after-pop
    /// marker and at ops up to the next `-live-`; from the next `-live-`
    /// on (the trailing marker `flatten.rs insn_needs_trailing_live` emits
    /// after the residual, and everything after it in the opcode) only
    /// base rows apply. Empty for skeleton / fixture.
    pub pcdep_after_pops_by_jit_pc: Vec<(usize, Vec<(u8, u16, u16)>, Vec<(u8, u16, u16)>)>,
    /// Predecessor-keyed jitcode-pc twin of `depth_at_py_pc`,
    /// built alongside `pcdep_by_jit_pc` with the same `containing_py_pc_for_jitcode_pc`
    /// resolution (marker precedence + op-start predecessor). Predecessor-covers
    /// op offsets, so it agrees with the depth read at the decode seam for every
    /// carried coordinate: it equals
    /// `depth_at_py_pc[containing_py_pc_for_jitcode_pc(jit_pc)]` by construction.
    pub depth_pred_by_jit_pc: Vec<(usize, u16)>,
    /// Trivia-aware STATIC-liveness depth twin, split into the
    /// SAME two tiers as `containing_py_pc_for_jitcode_pc` — an EXACT-match marker table
    /// (`depth_trivia_marker_by_jit_pc`, block-head precedence) and a PREDECESSOR
    /// op-start table (`depth_trivia_pred_by_jit_pc`, markers EXCLUDED). Pred keys
    /// follow `py_exact_by_jit_pc` emission runs so a block drained after the
    /// body keeps that opcode's depth. Each records
    /// `liveness_for(code).depth_at_py_pc()[skip_python_trivia_forward(py)]`
    /// for its resolving py — the value the ENCODE branch-resume depth readers
    /// compute AFTER their forward trivia-skip. A single merged predecessor table
    /// would mis-resolve an interior not-taken coordinate onto a marker byte that
    /// sits inside a preceding op's region, so the tiers stay separate. Empty for
    /// skeleton / fixture.
    pub depth_trivia_marker_by_jit_pc: Vec<(usize, Option<u16>)>,
    pub depth_trivia_pred_by_jit_pc: Vec<(usize, Option<u16>)>,
    /// Slice B (#73): floor-only STATIC-liveness depth twin of the
    /// containing-opcode resolution. Keys mirror `py_floor_by_jit_pc` exactly
    /// (same offsets, same order); each value is
    /// `liveness_for(code).depth_at_py_pc().get(py).copied().unwrap_or(0)` for
    /// that segment's py. NO block-head marker precedence and NO trivia skip —
    /// a floor lookup reproduces
    /// `depth_at_py_pc[floor_segment_for_jitcode_pc(jit_pc)]` for every jit_pc.
    /// Empty for skeleton / fixture metadata.
    pub depth_containing_by_jit_pc: Vec<(u32, u16)>,
    /// Reproduces `pcdep_color_slots[skip_python_trivia_forward(
    /// containing_py_pc_for_jitcode_pc(jit_pc))]`, resolved with the same exact-marker
    /// and predecessor-op-start tiers as the trivia-aware depth twin.
    pub pcdep_trivia_marker_by_jit_pc: Vec<(usize, Vec<(u8, u16, u16)>)>,
    /// Predecessor-op-start tier of the trivia-aware `pcdep_color_slots` twin.
    pub pcdep_trivia_pred_by_jit_pc: Vec<(usize, Vec<(u8, u16, u16)>)>,
    /// Compact-slot → Ref color of each `emit_popvalue_ref` GET dest at that
    /// Python pc. Opcode-entry `pcdep_color_slots` names the pre-pop
    /// Variables; after the pops the call's `-live-` keeps those values in
    /// the GET dests, and the call dest may have reused an entry color.
    /// Indexed by py_pc. Empty for skeleton / fixture.
    pub pop_slot_color_by_py_pc: Vec<Vec<(u16, u16)>>,
    /// Const Ref operand-stack slots after Python trivia, resolved with the
    /// same exact-marker and predecessor-op-start tiers as the trivia-aware
    /// depth twin. GCREF words live in [`ConstSlotR`] so
    /// [`crate::state::walk_jitcode_constants_refs`] can forward them
    /// (`JitCode.constants_ptr`).
    pub const_ref_trivia_marker_by_jit_pc: Vec<(usize, Vec<(u16, ConstSlotR)>)>,
    /// Predecessor-op-start tier of the trivia-aware const Ref slot twin.
    pub const_ref_trivia_pred_by_jit_pc: Vec<(usize, Vec<(u16, ConstSlotR)>)>,
    /// Trivia-aware twin of `result_color_at_pc`, split into the
    /// SAME exact-marker / predecessor-op-start tiers as the depth-trivia
    /// twin. Each entry records
    /// `result_color_at_pc[skip_python_trivia_forward(py)]`, including an
    /// out-of-range trailing-trivia overshoot as `None`.
    pub result_color_trivia_marker_by_jit_pc: Vec<(usize, Option<u16>)>,
    pub result_color_trivia_pred_by_jit_pc: Vec<(usize, Option<u16>)>,
    /// Resume-marker twin split into the SAME two tiers as
    /// `containing_py_pc_for_jitcode_pc` — an EXACT-match marker table
    /// (`resume_marker_marker_by_jit_pc`, block-head precedence) and a
    /// PREDECESSOR op-start table (`resume_marker_pred_by_jit_pc`, markers
    /// EXCLUDED). Each records the block-head `-live-` resume-marker JitCode byte
    /// offset for its resolving py. A single merged predecessor table would mis-resolve an interior
    /// coordinate onto a marker byte inside a preceding op's emitted region, so
    /// the tiers stay separate. Empty for skeleton / fixture.
    pub resume_marker_marker_by_jit_pc: Vec<(usize, Option<usize>)>,
    pub resume_marker_pred_by_jit_pc: Vec<(usize, Option<usize>)>,
    /// After-residual fallthrough-marker twin with the
    /// same exact-marker / predecessor-op-start split as the resume-marker
    /// twin. Each value additionally applies the tracer's semantic
    /// fallthrough rule after skipping Python trivia. Empty for skeleton /
    /// fixture.
    pub after_residual_marker_marker_by_jit_pc: Vec<(usize, Option<usize>)>,
    pub after_residual_marker_pred_by_jit_pc: Vec<(usize, Option<usize>)>,
    /// Result color of the call-result operand slot at the after-residual
    /// fallthrough PC, keyed by JitCode byte offset with the same exact-marker
    /// / predecessor-op-start split as `after_residual_marker_*`. Value =
    /// `result_color_at_pc[semantic_fallthrough_pc(skip_python_trivia_forward(py))]`
    /// computed at codewrite time (`None` past the table end). Retires the
    /// runtime py-keyed result-color read in the inline-caller marker-miss
    /// fallback. Empty for skeleton / fixture.
    pub result_color_after_residual_marker_by_jit_pc: Vec<(usize, Option<u16>)>,
    pub result_color_after_residual_pred_by_jit_pc: Vec<(usize, Option<u16>)>,
    /// Slice C (#73): STATIC-liveness operand-stack depth at the after-residual
    /// fallthrough PC, keyed by JitCode byte offset with the same exact-marker /
    /// predecessor-op-start split as `after_residual_marker_*`. Value =
    /// `liveness_for(code).depth_at_py_pc().get(semantic_fallthrough_pc(py)).copied()`
    /// for the RAW resolving py (no trivia skip — the runtime readers invert then
    /// take the fallthrough directly, matching the `result_color_after_residual_*`
    /// construction). `None` where the fallthrough overshoots the table end.
    /// Empty for skeleton / fixture.
    pub depth_after_residual_marker_by_jit_pc: Vec<(usize, Option<u16>)>,
    pub depth_after_residual_pred_by_jit_pc: Vec<(usize, Option<u16>)>,
    /// After-residual-call resume python pc for the inline-CALLER frame, keyed
    /// by a JitCode byte offset with the same exact-marker / predecessor-op-start
    /// split as `depth_after_residual_*`. Value = `semantic_fallthrough_pc(py)`
    /// for the RAW resolving py — the coordinate the runtime otherwise obtains
    /// by inverting `call_jit_pc` then taking the fallthrough. Empty for
    /// skeleton / fixture.
    pub after_residual_fallthrough_py_pc_marker_by_jit_pc: Vec<(usize, u32)>,
    pub after_residual_fallthrough_py_pc_pred_by_jit_pc: Vec<(usize, u32)>,
    /// Whether codewriter register allocation assigned non-identity frame
    /// colors. Skeleton and portal metadata leave this false.
    pub has_color_map: bool,
    /// Post-regalloc Ref-bank color of the portal jitdriver's first red
    /// argument (`frame`).  RPython parity: `pypy/module/pypyjit/
    /// interp_jit.py:67 reds = ['frame', 'ec']` declares the portal
    /// calling convention, and `JitDriverStaticData.red_args_indices`
    /// (`rpython/jit/metainterp/warmspot.py`) records the inputarg
    /// position of each red arg.  This field is the pyre equivalent —
    /// the snapshot serializer at
    /// `pyre-jit-trace::trace_opcode::get_list_of_active_boxes` uses it
    /// to map the live_r color back to the symbolic `sym.frame` OpRef.
    /// `u16::MAX` for skeletons that have not run per-CodeObject regalloc.
    pub portal_frame_reg: u16,
    /// Post-regalloc Ref-bank color of the portal jitdriver's second red
    /// argument (`ec`, `pypy/module/pypyjit/interp_jit.py:67`).
    /// Snapshot serializer maps this color to `sym.execution_context`.
    pub portal_ec_reg: u16,
    /// Whether the body carries the PORTAL entry INPUT SHAPE
    /// (`FrameInputs::Portal`: `[frame, ec]` red inputs + frame-vable locals
    /// prologue) — the invariant for every drained per-code jitcode, so a
    /// later portal walk of any body is admitted.
    /// This records the input shape, NOT true-portal-ness (the
    /// `jit_merge_point` marker stays gated separately on
    /// `jitdriver_sd_from_portal_graph`).  `false` only for shapeless
    /// skeletons (`PyJitCodeMetadata::skeleton`), which `run_perfn_walk`
    /// declines to walk.
    pub built_as_portal: bool,
    /// Absolute start index of the operand stack in PyFrame.locals_cells_stack_w.
    pub stack_base: usize,
    /// Maximum operand-stack depth (`code.max_stackdepth` = CPython
    /// `co_stacksize`) for a compiled jitcode, `0` for non-compiled skeleton
    /// metadata. Carries the operand-stack dimension so the bridge
    /// frame-array sizing (`state.rs::setup_bridge_sym`) reconstructs the
    /// full runtime PyFrame allocation (`PyFrame::__init__` allocates
    /// `nlocals + ncells + max_stackdepth`). Sized to the static peak, not
    /// `max(depth_at_pc)` — JIT-traced PCs may not reach `co_stacksize`.
    pub max_stackdepth: usize,
    /// Predecessor-keyed jitcode-pc const Ref operand-stack slots.
    /// Each entry `(off, slots)` maps a JitCode byte offset to the const
    /// operand-stack slot list of the py_pc that `containing_py_pc_for_jitcode_pc(off)`
    /// returns (block-head marker precedence, else the predecessor op-start
    /// boundary at-or-before `off`). A PREDECESSOR binary search (largest
    /// offset ≤ jit_pc) returns the slots for a carried resume coordinate.
    /// Built in the same `by_off` loop as `pcdep_by_jit_pc`; empty for skeleton
    /// / fixture. Read by `const_ref_slots_from_pc_pred`, mirroring the
    /// `pcdep_by_jit_pc` / `depth_pred_by_jit_pc` twins' production use.
    ///
    /// Each raw is a GCREF captured at codewrite (`LOAD_CONST` /
    /// `LOAD_SMALL_INT`). `walk_jitcode_constants_refs` forwards the
    /// [`ConstSlotR`] the same way it forwards `constants_r`; a plain
    /// `i64` copy is not a MiniMark field and goes stale after a minor.
    pub const_ref_slots_by_jit_pc: Vec<(usize, Vec<(u16, ConstSlotR)>)>,
    /// True once `assembler.assemble`'s setup-time drain has run and stamped
    /// the per-Python-PC maps (`codewriter.rs` `finalize_jitcode`). The
    /// install-mode discriminator [`PyJitCode::is_populated`] reads this flag instead of testing
    /// the now-deleted dense translation table's population state, so the
    /// mode classification no longer depends on it. Set to `true` exactly
    /// where the drain populates the per-Python-PC maps (drained
    /// PerCodeObject installs); `false` for skeletons, which leave those maps empty.
    pub is_drained: bool,
}

/// Body-shape verdicts the walker's inline recipes ask before admitting a
/// callee.  Each is a pure function of this payload's assembled bytecode and
/// its descr pool, so each is decided once here rather than by re-decoding the
/// callee body at every call site the walker considers.
///
/// This is where upstream keeps the answer too: `look_inside_graph`
/// (`jit/codewriter/policy.py`) runs once per graph at codewriter time
/// and the verdict is baked into the jitcode by rewriting `direct_call` to
/// `inline_call_*`, which is why `_opimpl_inline_call1/2/3`
/// (`pyjitpl.py`) have no admissibility test left to run.
///
/// Carried on the payload for the reason `sub_descr_pool` is: a `replace_with`
/// body refill must drop these together with the body they describe.  A side
/// table keyed by the `w_code` address cannot — it outlives the body, and a
/// freed-then-recycled address silently answers for the wrong callee.
#[derive(Clone, Copy)]
pub(crate) struct InlineBodyFacts {
    /// `raise`-bearing body; the widened method-form route declines these.
    pub(crate) contains_raise: bool,
    /// Carries an `abort_permanent` marker.  Distinct from
    /// [`PyJitCodePayload::has_abort`], which the codewriter keeps narrowly
    /// scoped to `abort()` emissions.
    pub(crate) has_abort_permanent: bool,
    /// Straight-line body, the exception-override / property routes' entry test.
    pub(crate) exc_override_straight_line: bool,
    /// Effect-free enough to speculatively sample before emitting IR.
    pub(crate) exc_override_sample_safe: bool,
    /// The same, admitting the instance-attribute read an `__index__` performs.
    pub(crate) index_sample_safe: bool,
    /// Body performs a nested Python call.
    pub(crate) exc_override_has_nested_call: bool,
    /// Body carries a loop header of its own (a `loop_header` / `can_enter_jit`).
    pub(crate) owns_loop_header: bool,
    /// Wrapped code object carries protected-region metadata.
    pub(crate) has_exception_table: bool,
}

/// Remaining-body answers from one resume pc, for one
/// `in_flight_callee_may_raise` flag.
///
/// `level_may_stop_blackhole` / `level_may_raise` read these on
/// every abort. The facts depend only on the jitcode, the start pc, and
/// the in-flight flag (`blackhole.py` `run`, `handle_exception_in_frame`,
/// `_resume_mainloop`). Cached on [`PyJitCodePayload`] per pc.
#[derive(Clone, Copy)]
pub(crate) struct BlackholeResumeFacts {
    /// [`crate::jitcode_runtime::blackhole_resume_reachable_starts`]
    /// returned `None`: a `switch` whose `SwitchDictDescr` did not resolve
    /// (`jitcode_switch_arm_targets`), or an undecodable instruction.
    pub(crate) switch_or_undecodable: bool,
    /// Some reachable op's `bhimpl_*` may raise, or the scan failed.
    pub(crate) may_raise: bool,
    /// Some reachable start is an `abort` or can `reject_unresolved_call`.
    pub(crate) may_stop: bool,
    /// Some reachable `residual_call_*` takes its funcptr from a working
    /// register the body never writes. `level_may_stop_blackhole` then
    /// reads the live word.
    pub(crate) param_fed_residual: bool,
}

impl MemoByte for BlackholeResumeFacts {
    fn encode(self) -> u8 {
        1 | u8::from(self.switch_or_undecodable) << 1
            | u8::from(self.may_raise) << 2
            | u8::from(self.may_stop) << 3
            | u8::from(self.param_fed_residual) << 4
    }

    fn decode(byte: u8) -> Self {
        Self {
            switch_or_undecodable: byte & 1 << 1 != 0,
            may_raise: byte & 1 << 2 != 0,
            may_stop: byte & 1 << 3 != 0,
            param_fed_residual: byte & 1 << 4 != 0,
        }
    }
}

/// Whole-body facts for blackhole execution. Mutually recursive bodies
/// share their component's union (`graphanalyze.py DependencyTracker`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HelperResumeBodySummary {
    pub(crate) blocked: bool,
    pub(crate) may_execute_effect: bool,
}

/// One of the existing descent-entry shapes: no length fact, or a known
/// r0 argument-array length.
type DescentSummaryMemo = Memo<majit_jitcode::codewriter::jitcode::DescentBlockerSummary>;

/// Per-pc slots for [`BlackholeResumeFacts`]. Index 0 is
/// `in_flight_callee_may_raise = false`; index 1 is true.
struct BlackholeResumePcScan {
    slots: [ByteMemo<BlackholeResumeFacts>; 2],
}

/// Cached `Some(entry_array_len)` slots on an asked op. `tag0` is no
/// length fact; `by_entry_len[len]` is `Some(len)` for `len < this`.
///
/// Histogram of `type_name*` / `exception_*` / `gen*` / `loop*` (78
/// fixtures, 25506 asks): None=24454, Some(1)=356, Some(2)=567,
/// Some(3)=129; no 0, no 4..255. `by_entry_len[0..3]` covers every
/// observed Some; a length of 4 or more would recompute. 8-or-more did
/// not occur, so there is no extra Vec / wide tail. Asked ops were 3325
/// against 101575 decoded-op table slots (~3%).
const HELPER_RESUME_ENTRY_LEN_SLOTS: usize = 4;

/// Remaining-body blocker bits for one helper-resume CFG mode.
///
/// Memo of pyre's blackhole-executability scan (`blackhole.py`
/// `_resume_mainloop` / `reject_unresolved_call`). Upstream
/// `capture_resumedata` (`pyjitpl.py` `MetaInterp.capture_resumedata` /
/// `resume.py` `capture_resumedata`) numbers live `MIFrame` boxes and has
/// no such test; this is a pre-existing divergence. The memo lives on the
/// owning payload in the same shape as
/// [`PyJitCodePayload::blackhole_resume_scans`], not in a `(pc, tag)` side
/// table. Mode 0 is CFG (`goto_if*` both arms, exception edges from every
/// raising predecessor); 1 is must-execute; 2 is success-remaining.
#[derive(Default)]
struct HelperResumeModeCells {
    cfg: ByteMemo<bool>,
    must_execute: ByteMemo<bool>,
    success_remaining: ByteMemo<bool>,
}

impl HelperResumeModeCells {
    fn cell(&self, mode: usize) -> &ByteMemo<bool> {
        match mode {
            0 => &self.cfg,
            1 => &self.must_execute,
            _ => &self.success_remaining,
        }
    }
}

/// Per-asked-op helper-resume remaining-body facts. Allocated only when
/// that op's pc is asked ([`PyJitCodePayload::helper_resume_scan_at`]).
/// `tag0` is no entry-array-length fact; `by_entry_len[len]` is a known r0
/// length in `0..HELPER_RESUME_ENTRY_LEN_SLOTS`. `abort` is the
/// remaining-CFG `bhimpl_abort` / `bhimpl_unreachable` overlay
/// (`helper_resume_can_reach_abort`), independent of entry length.
pub(crate) struct HelperResumePcScan {
    tag0: HelperResumeModeCells,
    pub(crate) abort: ByteMemo<bool>,
    by_entry_len: [HelperResumeModeCells; HELPER_RESUME_ENTRY_LEN_SLOTS],
}

impl HelperResumePcScan {
    fn new() -> Self {
        Self {
            tag0: HelperResumeModeCells::default(),
            abort: ByteMemo::new(),
            by_entry_len: Default::default(),
        }
    }

    /// Slot for `(entry_array_len, mode)`. `None` when the length is past
    /// [`HELPER_RESUME_ENTRY_LEN_SLOTS`]: that ask recomputes and is not stored.
    pub(crate) fn blocker_cell(
        &self,
        entry_array_len: Option<usize>,
        mode: usize,
    ) -> Option<&ByteMemo<bool>> {
        match entry_array_len {
            None => Some(self.tag0.cell(mode)),
            Some(len) if len < HELPER_RESUME_ENTRY_LEN_SLOTS => {
                Some(self.by_entry_len[len].cell(mode))
            }
            Some(_) => None,
        }
    }
}

impl BlackholeResumePcScan {
    fn new() -> Self {
        Self {
            slots: [ByteMemo::new(), ByteMemo::new()],
        }
    }
}

/// Uncached remaining-body facts from `pc`. Production callers go through
/// [`PyJitCodePayload::blackhole_resume_facts`].
pub(crate) fn compute_blackhole_resume_facts(
    jitcode: &RuntimeJitCode,
    pc: usize,
    in_flight_callee_may_raise: bool,
) -> BlackholeResumeFacts {
    // Both `handler_abort_marker` and `bhimpl_abort_permanent` stop the
    // blackhole. Only the root can resume at its stamped Python opcode.
    // `compute_blackhole_may_reject_unresolved_call`
    // does not count one in the body it is asked about, because the root level
    // resumes at its own coordinate. These facts are for the levels below it.
    let is_abort = |start: usize| {
        crate::jitcode_runtime::decode_op_at(jitcode.code.as_slice(), start)
            .is_some_and(|op| matches!(op.opname, "abort" | "abort_permanent"))
    };
    match crate::jitcode_runtime::blackhole_resume_reachable_starts(
        jitcode.code.as_slice(),
        pc,
        in_flight_callee_may_raise,
        Some(jitcode),
    ) {
        None => {
            let all = jitcode
                .startpoints
                .as_ref()
                .map(|starts| starts.iter().copied().collect::<Vec<_>>())
                .unwrap_or_default();
            BlackholeResumeFacts {
                switch_or_undecodable: true,
                may_raise: true,
                may_stop: all.iter().copied().any(&is_abort)
                    || jitcode.blackhole_may_reject_unresolved_call(),
                param_fed_residual: !crate::jitcode_dispatch::param_fed_residual_regs(
                    jitcode, &all,
                )
                .is_empty(),
            }
        }
        Some(starts) => {
            let may_raise =
                starts.iter().any(|&start| {
                    match crate::jitcode_runtime::decode_op_at(jitcode.code.as_slice(), start) {
                        None => true,
                        Some(op) => !crate::jitcode_runtime::blackhole_decoded_op_cannot_raise(
                            jitcode.code.as_slice(),
                            &op,
                            Some(jitcode),
                        ),
                    }
                });
            BlackholeResumeFacts {
                switch_or_undecodable: false,
                may_raise,
                may_stop: starts.iter().copied().any(&is_abort)
                    || jitcode.blackhole_may_reject_unresolved_call_at(&starts),
                param_fed_residual: !crate::jitcode_dispatch::param_fed_residual_regs(
                    jitcode, &starts,
                )
                .is_empty(),
            }
        }
    }
}

/// Code positions of the ops the loop-entry pre-scans in `trace.rs` look
/// for, each list in code order.  Every trace attempt on a body asks the same
/// questions of the same bytes, so they are decoded once per body.
///
/// Carried on the payload for the reason [`InlineBodyFacts`] is.
pub(crate) struct LoopScanIndex {
    /// Every `jit_merge_point`.
    pub(crate) merge_points: Vec<usize>,
    /// Every `abort_permanent`.
    pub(crate) abort_permanents: Vec<usize>,
    /// `(pc, target)` of every `goto*` op whose last operand is a label.
    pub(crate) label_gotos: Vec<(usize, usize)>,
    /// Every `loop_header` (`interp_jit.py PyFrame.jump_absolute` /
    /// `can_enter_jit`). A dispatch-loop continue is a `goto` to the
    /// loop head; only a goto with a `loop_header` between the merge
    /// point and the goto is a back-edge.
    pub(crate) loop_headers: Vec<usize>,
    /// Last `residual_call*`, for queries against any loop-header merge.
    pub(crate) last_residual_call: Option<usize>,
    /// Exact `op.next_pc` of each Python-call jitcode op, sorted, with that
    /// op's own pc. `python_call_ending_at` binary-searches this instead of
    /// re-decoding the body on every snapshot capture (`pyjitpl.py`
    /// `get_list_of_active_boxes` `in_a_call`: `MIFrame.pc` is already the
    /// byte after the call).
    pub(crate) python_call_endings: Vec<(usize, usize)>,
    /// First Int green register color of `merge_points[0]`, decoded once on
    /// first scan so `dispatch_head_py_pc` does not re-decode all six register
    /// lists on every guard capture.
    pub(crate) first_merge_point_int_green_reg: Option<u8>,
}

impl LoopScanIndex {
    #[cfg(test)]
    pub(crate) fn build(code: &[u8]) -> Self {
        Self::from_decoded_ops_iter(crate::jitcode_runtime::decoded_ops(code), code)
    }

    fn from_decoded_ops(ops: &[crate::jitcode_runtime::DecodedOp], code: &[u8]) -> Self {
        Self::from_decoded_ops_iter(ops.iter().copied(), code)
    }

    fn from_decoded_ops_iter(
        ops: impl IntoIterator<Item = crate::jitcode_runtime::DecodedOp>,
        code: &[u8],
    ) -> Self {
        let mut index = LoopScanIndex {
            merge_points: Vec::new(),
            abort_permanents: Vec::new(),
            label_gotos: Vec::new(),
            loop_headers: Vec::new(),
            last_residual_call: None,
            python_call_endings: Vec::new(),
            first_merge_point_int_green_reg: None,
        };
        for op in ops {
            if crate::jitcode_runtime::is_python_call_jit_op(op.opname) {
                index.python_call_endings.push((op.next_pc, op.pc));
            }
            if op.opname == "jit_merge_point" {
                index.merge_points.push(op.pc);
            } else if op.opname == "abort_permanent" {
                index.abort_permanents.push(op.pc);
            } else if op.opname == "loop_header" {
                index.loop_headers.push(op.pc);
            } else if op.opname.starts_with("residual_call") {
                index.last_residual_call = Some(op.pc);
            } else if op.opname.starts_with("goto") && op.argcodes.ends_with('L') {
                let target = majit_jitcode::jitcode::read_label_at(
                    code,
                    op.next_pc - majit_jitcode::jitcode::LABEL_OPERAND_SIZE,
                );
                index.label_gotos.push((op.pc, target));
            }
        }
        index
            .python_call_endings
            .sort_unstable_by_key(|&(next, _)| next);
        index.first_merge_point_int_green_reg = index
            .merge_points
            .first()
            .and_then(|&mp| crate::trace::merge_point_int_green_regs(code, mp))
            .and_then(|regs| regs.first().copied());
        index
    }

    /// Call-op pc whose fallthrough is `pc`, if `pc` is immediately after a
    /// Python-call jitcode op.
    pub(crate) fn python_call_ending_at(&self, pc: usize) -> Option<usize> {
        self.python_call_endings
            .binary_search_by_key(&pc, |&(next, _)| next)
            .ok()
            .map(|i| self.python_call_endings[i].1)
    }

    /// The first `jit_merge_point` at or after `pc`.
    pub(crate) fn merge_point_at_or_after(&self, pc: usize) -> Option<usize> {
        let i = self.merge_points.partition_point(|&mp| mp < pc);
        self.merge_points.get(i).copied()
    }

    /// The last `jit_merge_point` at or before `pc`.
    pub(crate) fn merge_point_at_or_before(&self, pc: usize) -> Option<usize> {
        let i = self.merge_points.partition_point(|&mp| mp <= pc);
        i.checked_sub(1).map(|i| self.merge_points[i])
    }
}

/// Compiled JitCode plus pyre-only metadata.
pub struct PyJitCodePayload {
    pub jitcode: std::sync::Arc<RuntimeJitCode>,
    pub metadata: PyJitCodeMetadata,
    /// pyre's graph identity for the cached jitcode slot.
    ///
    /// RPython indexes `CallControl.jitcodes` and `unfinished_graphs`
    /// directly by graph object. pyre still keys the public cache by
    /// `w_code` when available, but the cached object carries the raw
    /// CodeObject pointer so the queue can stay a bare graph list.
    pub code_ptr: *const pyre_interpreter::CodeObject,
    /// Owner `PyCode` (`pycode.py` `PyCode`; `warmspot.py` jitcodes are
    /// reached from the code object).
    pub w_code: ConstSlotR,
    /// True if the jitcode contains an `abort` or `abort_permanent` opcode
    /// (unsupported bytecodes / emission-time bail-outs). Precomputed at
    /// compile time to avoid repeated bytecode scanning.
    pub has_abort: bool,
    /// Lazily-built per-fn walker descr pool
    /// (`state::sub_jitcode_descr_pool_for_code`): adapted `descr_refs`,
    /// raw `RuntimeBhDescr` slice, sub-jitcode lookup. Carried on the
    /// payload — not in a side table keyed by object identity — so a
    /// `replace_with` body refill drops the pool together with the
    /// `exec.descrs` it borrows from. RPython has no equivalent table:
    /// the active MIFrame's JitCode carries its descriptors directly.
    pub(crate) sub_descr_pool: Memo<crate::state::SubDescrPool>,
    /// Lazily-decided [`InlineBodyFacts`], built on the first call site that
    /// asks and dropped with the body by `replace_with`.
    pub(crate) inline_body_facts: Memo<InlineBodyFacts>,
    /// Lazily-built [`LoopScanIndex`] of this body, dropped with it by
    /// `replace_with`.
    pub(crate) loop_scan: Memo<LoopScanIndex>,
    /// Lazily-decoded instruction list of `jitcode.code`, in ascending `pc`
    /// order. Built on first use the same way `decoded_ops_before` used to
    /// rescan from pc 0 (`decode_op_at`, stop on a failed or non-advancing
    /// op, keep the prefix). The bytes are immutable after publication;
    /// `replace_with` drops this together with the body.
    pub(crate) decoded_ops: Memo<Box<[crate::jitcode_runtime::DecodedOp]>>,
    /// [`decoded_ops_on_fresh_frame_kind`] of this body, one slot per
    /// [`FreshFrameDebugdata`]. Dropped with the body by `replace_with`.
    ///
    /// [`decoded_ops_on_fresh_frame_kind`]: crate::jitcode_dispatch::decoded_ops_on_fresh_frame_kind
    /// [`FreshFrameDebugdata`]: crate::jitcode_dispatch::FreshFrameDebugdata
    pub(crate) fresh_frame_ops: [Memo<Option<Box<[crate::jitcode_runtime::DecodedOp]>>>; 2],
    /// Per-op `-live-` / after-pops marker facts, one slot per entry of
    /// [`Self::decoded_ops`]. Filled on first query of that fact at that
    /// op start; a jit pc that is not an op boundary bypasses the table.
    /// Dropped with the body by `replace_with`.
    pub(crate) op_marker_facts: Memo<Box<[OpMarkerFacts]>>,
    pub(crate) descent_summaries: Memo<Box<[DescentSummaryMemo]>>,
    pub(crate) helper_resume_body_summary: Memo<HelperResumeBodySummary>,
    /// Lazily-built per-pc answers of [`Self::blackhole_resume_facts`],
    /// dropped with the body by `replace_with`.
    pub(crate) blackhole_resume_scans: Memo<Box<[BlackholeResumePcScan]>>,
    /// Per-op helper-resume remaining-body blocker bits. The outer table is
    /// one [`Memo`] per [`Self::decoded_ops`] entry (one pointer until that
    /// pc is asked); a [`HelperResumePcScan`] is allocated only for an asked
    /// op. Dropped with the body by `replace_with`.
    pub(crate) helper_resume_scans: Memo<Box<[Memo<Box<HelperResumePcScan>>]>>,
    /// Lazily-built per-`start_pc` answers of `trace.rs
    /// loop_body_abort_permanent_pc`, dropped with the body by `replace_with`.
    pub(crate) loop_body_abort_permanent: Memo<Box<[WordMemo<Option<usize>>]>>,
    /// Lazily-built per-`start_pc` answers of `trace.rs
    /// collect_loop_body_referenced_roots`, dropped with the body by `replace_with`.
    pub(crate) loop_body_referenced_roots:
        Memo<Box<[Memo<Option<(Vec<usize>, std::collections::HashSet<usize>)>>]>>,
    /// `history.py` `ConstPtrJitCode.opencoder_index` for each
    /// `jitcode.constants_r` entry: the `const_ptr_table` index the last
    /// `copy_constants` minted for it, `0` when none. A cached index is used
    /// only while it still resolves to the constant's current address, so
    /// a slot the table freed and reused is never handed out. Built on first
    /// use and dropped with the body by `replace_with`.
    pub(crate) const_r_box_indexes: Memo<Box<[std::sync::atomic::AtomicU32]>>,
    /// Sorted unique `co_names` indexes named by `DELETE_NAME` /
    /// `DELETE_GLOBAL` in this body. Built on first `LOAD_NAME` /
    /// `LOAD_GLOBAL` cell-fold probe and dropped with the body by
    /// `replace_with`. An empty slice means the code never deletes a name.
    pub(crate) deleted_name_indexes: Memo<Box<[u32]>>,
}

/// Decode every instruction of `code` from pc 0. Stops at the first op
/// that fails to decode or does not advance, keeping the ops decoded so far.
fn decode_jitcode_ops(code: &[u8]) -> Box<[crate::jitcode_runtime::DecodedOp]> {
    let mut ops = Vec::new();
    let mut pc = 0usize;
    while pc < code.len() {
        let Some(op) = crate::jitcode_runtime::decode_op_at(code, pc) else {
            break;
        };
        let next_pc = op.next_pc;
        if next_pc <= pc {
            break;
        }
        ops.push(op);
        pc = next_pc;
    }
    ops.into_boxed_slice()
}

/// Per-op answers of the after-pops / leftover marker queries.
///
/// Each field is a pure function of this payload and the op's jit pc
/// (`assembler.py` `Assembler.assemble` → `jitcode._startpoints` /
/// `all_liveness`, read by `jitcode.get_live_vars_info`). The first
/// query at that op pays the scan; later queries read the slot.
/// Cached static facts for a CALL op in a portal JitCode
/// (`compute_inline_caller_frame` / `capture_inline_parent_blackhole`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct InlineCallerCallFacts {
    pub(crate) call_is_void: bool,
    pub(crate) call_next_pc: usize,
    pub(crate) call_py: u32,
    pub(crate) fallthrough_py_pc: u32,
    pub(crate) resume_marker_jit_pc: Option<usize>,
    pub(crate) depth_trivia: Option<usize>,
    pub(crate) call_result_register: crate::jitcode_dispatch::CallResultRegister,
}

pub(crate) struct OpMarkerFacts {
    pub(crate) opcode_owner_py_pc: WordMemo<usize>,
    pub(crate) after_pops_live_marker_in_opcode: WordMemo<Option<usize>>,
    pub(crate) after_pops_of_trailing_live: WordMemo<Option<usize>>,
    pub(crate) dest_owner_py_pc: WordMemo<Option<usize>>,
    pub(crate) leftover_pop_slot_colors: Memo<Box<[(u16, u16)]>>,
    pub(crate) resume_pc_is_after_pops: ByteMemo<bool>,
    pub(crate) resume_pc_hides_pop_dests: ByteMemo<bool>,
    pub(crate) liveness_reg_indices: Memo<std::sync::Arc<crate::state::FrameLivenessRegIndices>>,
    pub(crate) forward_py_pc: Memo<Option<u32>>,
    /// Cached `(resume_marker_jit_pc, result_register, call_result_register)`
    /// for a helper CALL op (`paused_helper_caller_frame_from_banks`).
    pub(crate) helper_parent_call_info: Memo<
        Option<(
            usize,
            Option<(char, usize)>,
            crate::jitcode_dispatch::CallResultRegister,
        )>,
    >,
    /// Cached static call-site facts for `compute_inline_caller_frame`.
    pub(crate) inline_caller_call_facts: Memo<Option<InlineCallerCallFacts>>,
    /// Cached `collapsed_resume_marker_for_helper` per `HelperReturn` variant.
    pub(crate) collapsed_resume_marker: [WordMemo<Option<usize>>; 3],
}

impl OpMarkerFacts {
    fn new() -> Self {
        Self {
            opcode_owner_py_pc: WordMemo::new(),
            after_pops_live_marker_in_opcode: WordMemo::new(),
            after_pops_of_trailing_live: WordMemo::new(),
            dest_owner_py_pc: WordMemo::new(),
            leftover_pop_slot_colors: Memo::new(),
            resume_pc_is_after_pops: ByteMemo::new(),
            resume_pc_hides_pop_dests: ByteMemo::new(),
            liveness_reg_indices: Memo::new(),
            forward_py_pc: Memo::new(),
            helper_parent_call_info: Memo::new(),
            inline_caller_call_facts: Memo::new(),
            collapsed_resume_marker: Default::default(),
        }
    }
}

impl PyJitCodePayload {
    pub(crate) fn descent_summary_memo(
        &self,
        entry_len: Option<usize>,
    ) -> Option<&DescentSummaryMemo> {
        let count = majit_jitcode::codewriter::jitcode::DESCENT_ENTRY_LEN_SLOTS;
        let slot = match entry_len {
            Some(len) if len < count => len + 1,
            Some(_) => return None,
            None => 0,
        };
        Some(
            &self
                .descent_summaries
                .get_or_init(|| (0..=count).map(|_| Memo::new()).collect())[slot],
        )
    }
    /// [`LoopScanIndex`] of this body, decoded on first use.
    pub(crate) fn loop_scan(&self) -> &LoopScanIndex {
        self.loop_scan.get_or_init(|| {
            LoopScanIndex::from_decoded_ops(self.decoded_ops(), self.jitcode.code.as_slice())
        })
    }

    /// Every decoded instruction of this body, in ascending `pc` order.
    pub(crate) fn decoded_ops(&self) -> &[crate::jitcode_runtime::DecodedOp] {
        self.decoded_ops
            .get_or_init(|| decode_jitcode_ops(self.jitcode.code.as_slice()))
    }

    /// Prefix of [`Self::decoded_ops`] whose `pc < end`. An op that starts
    /// before `end` is included even if it extends past it.
    pub(crate) fn decoded_ops_before(&self, end: usize) -> &[crate::jitcode_runtime::DecodedOp] {
        let ops = self.decoded_ops();
        let i = ops.partition_point(|op| op.pc < end);
        &ops[..i]
    }

    /// The instruction that starts at `pc`, if `pc` is an op boundary.
    pub(crate) fn decoded_op_at(&self, pc: usize) -> Option<&crate::jitcode_runtime::DecodedOp> {
        let ops = self.decoded_ops();
        ops.binary_search_by_key(&pc, |op| op.pc)
            .ok()
            .map(|i| &ops[i])
    }

    /// Marker-fact slot for `pc` when `pc` is an op start of this body.
    pub(crate) fn op_marker_facts_at(&self, pc: usize) -> Option<&OpMarkerFacts> {
        let ops = self.decoded_ops();
        let i = ops.binary_search_by_key(&pc, |op| op.pc).ok()?;
        let n = ops.len();
        let table = self
            .op_marker_facts
            .get_or_init(|| (0..n).map(|_| OpMarkerFacts::new()).collect());
        Some(&table[i])
    }

    /// The `jit_merge_point` of the first loop header in code order.
    ///
    /// True-portal `merge_entry_by_green` lists every instruction start
    /// (`interp_jit.py PyFrame.dispatch`) mapped to the one loop head, so
    /// the first non-entry green is not a distinct offset.  The header
    /// table is the `find_loop_header_pcs` subset persisted next to it
    /// (`PyFrame.jump_absolute` / `can_enter_jit`).
    pub fn first_loop_header_merge_point(&self) -> Option<usize> {
        self.metadata
            .loop_header_by_green
            .iter()
            .map(|&(_, off)| off as usize)
            .min()
            .and_then(|entry| self.loop_scan().merge_point_at_or_after(entry))
    }

    /// Remaining-body helper-resume slot for the instruction that starts
    /// at `pc`.
    ///
    /// Memo of pyre's blackhole-executability scan. Upstream
    /// `capture_resumedata` (`pyjitpl.py` `MetaInterp.capture_resumedata` /
    /// `resume.py` `capture_resumedata`) numbers live `MIFrame` boxes and has
    /// no such test. The memo lives on this payload; the outer table is one
    /// pointer per decoded op until that pc is asked, not a `(pc, tag)` side
    /// table. A jit pc that is not an op start has no slot.
    pub(crate) fn helper_resume_scan_at(&self, pc: usize) -> Option<&HelperResumePcScan> {
        let ops = self.decoded_ops();
        let i = ops.binary_search_by_key(&pc, |op| op.pc).ok()?;
        let n = ops.len();
        let table = self
            .helper_resume_scans
            .get_or_init(|| (0..n).map(|_| Memo::new()).collect());
        Some(
            table[i]
                .get_or_init(|| Box::new(HelperResumePcScan::new()))
                .as_ref(),
        )
    }

    /// Remaining-body facts from `pc` under `in_flight_callee_may_raise`.
    ///
    /// Same owner and per-op memo shape as
    /// [`Self::helper_resume_scan_at`]. The
    /// answer is a property of this body after publication, so the first
    /// abort from a pc pays the scan and later aborts read the slot.
    pub(crate) fn blackhole_resume_facts(
        &self,
        pc: usize,
        in_flight_callee_may_raise: bool,
    ) -> BlackholeResumeFacts {
        let jitcode = self.jitcode.as_ref();
        let memo = self.blackhole_resume_scans.get_or_init(|| {
            (0..jitcode.code.len())
                .map(|_| BlackholeResumePcScan::new())
                .collect()
        });
        match memo.get(pc) {
            Some(slot) => slot.slots[usize::from(in_flight_callee_may_raise)].get_or_init(|| {
                compute_blackhole_resume_facts(jitcode, pc, in_flight_callee_may_raise)
            }),
            None => compute_blackhole_resume_facts(jitcode, pc, in_flight_callee_may_raise),
        }
    }

    /// [`Self::const_r_box_indexes`], sized to `constants_r` on first use.
    pub(crate) fn const_r_box_indexes(&self) -> &[std::sync::atomic::AtomicU32] {
        self.const_r_box_indexes.get_or_init(|| {
            (0..self.jitcode.constants_r.len())
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect()
        })
    }

    /// Codewrite-time trace-entry offset for a portal green py_pc
    /// (`next_instr` in `interp_jit.py PyPyJitDriver.greens`).
    pub fn merge_entry_for(&self, py_pc: usize) -> Option<usize> {
        let table = &self.metadata.merge_entry_by_green;
        table
            .binary_search_by_key(&(py_pc as u32), |&(py, _)| py)
            .ok()
            .map(|i| table[i].1 as usize)
    }

    /// Resolve a guard frame from its carried direct JitCode coordinate.
    /// Shared implementation behind [`PyJitCode::resolve_resume_pc_with_jitcode_pc`].
    pub fn resolve_resume_pc_with_jitcode_pc(&self, carried: i32, op_live: u8) -> Option<usize> {
        let used_carried = carried != majit_ir::resumedata::NO_JITCODE_PC
            && carried >= 0
            && self.jitcode.can_decode_live_vars(carried as usize, op_live);
        if used_carried {
            Some(carried as usize)
        } else {
            None
        }
    }
}

/// Shared `PyJitCode` identity whose payload is filled in place.
///
/// Held by `Arc` so the same instance can sit in both
/// `MetaInterpStaticData.jitcodes` (the runtime list) and
/// `CallControl.jitcodes` (the codewriter dict) without duplicating
/// the bytecode buffer or metadata vectors. RPython's
/// `JitCode` references are shared the same way through Python's
/// refcount semantics.
///
/// RPython mutates the `JitCode` shell inserted by `call.py`
/// when `assembler.assemble(..., jitcode, ...)` runs in
/// `codewriter.py:67`. Pyre's assembler still returns a fresh payload,
/// so the outer `PyJitCode` uses interior mutability to preserve the
/// same object identity while filling the payload during the writer
/// drain. The inner runtime `JitCode` allocation is filled in place as
/// well, so any caller-side `RuntimeBhDescr::JitCode(Arc<JitCode>)`
/// created by a future orthodox `inline_call_*` rewrite keeps pointing
/// at the populated callee object after the drain.
///
/// Only the thread that holds the `CodeWriter` fills a payload, and it does so
/// before `state::install_jitcode_for` puts the object into the jitcode table,
/// which is where other threads find it.
pub struct PyJitCode {
    payload: UnsafeCell<PyJitCodePayload>,
}

// SAFETY: a payload is replaced only while it is a skeleton, by the thread that
// holds the `CodeWriter`. Other threads reach the object through the lock of
// the jitcode table, which does not return skeletons. Runtime-visible index
// stamping uses atomics on the inner `RuntimeJitCode`, and the lazily
// computed facts are `crate::memo` cells.
unsafe impl Sync for PyJitCode {}
// SAFETY: `code_ptr` names a code object that is never freed, and no field
// belongs to the thread that built the payload.
unsafe impl Send for PyJitCode {}

impl Deref for PyJitCode {
    type Target = PyJitCodePayload;

    fn deref(&self) -> &Self::Target {
        // SAFETY: shared readers only observe immutable payload references.
        unsafe { &*self.payload.get() }
    }
}

impl DerefMut for PyJitCode {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.payload.get_mut()
    }
}

/// `interp_jit.py reds = ['frame', 'ec']` pre-regalloc slot derivation.
///
/// Returns `(portal_frame_reg, portal_ec_reg)` — the SSARepr Variable
/// indices the per-CodeObject codewriter emits for the portal red args.
/// The slot positions are `(nlocals + max_stackdepth + 11)` and
/// `(nlocals + max_stackdepth + 12)` respectively; slot `+10` was the
/// dedicated `null_ref_reg` PY_NULL holder before it was retired
/// it, and the portal reds kept their numerical positions so
/// layout-sensitive tests stay stable.
///
/// PyPy structural counterpart: `pypy/module/pypyjit/interp_jit.py:67
/// reds = ['frame', 'ec']` is the JitDriver declaration; `warmspot.py`
/// derives per-driver red arg slot indices from this list when wiring
/// up the trace's inputargs.  Pyre's codewriter pipeline lacks the
/// JitDriver greens/reds → register-slot derivation that
/// `warmspot.setup_jit` runs, so the slot positions are encoded here
/// as a shared formula used by `pyre-jit/src/jit/codewriter.rs`
/// `MetainterpCodeWriter::compile`.
///
#[inline]
pub fn portal_red_pre_regalloc_slots(nlocals: usize, max_stackdepth: usize) -> (u16, u16) {
    let portal_frame_reg = (nlocals + max_stackdepth + 11) as u16;
    let portal_ec_reg = (nlocals + max_stackdepth + 12) as u16;
    (portal_frame_reg, portal_ec_reg)
}

/// Derive `pc_map[py_pc]` — the `-live-` resume
/// marker byte offset — on-demand from the two surviving per-Python-PC tables,
/// WITHOUT the retired dense `pc_map` Vec.
///
/// Two tiers reproduce the carry-forward rules that
/// `derive_pc_live_indices_from_sparse` (codewriter) baked into the dense map:
///
/// * A py_pc that emitted its own first op (`first_op != usize::MAX`) resolves
///   to the largest block-head marker at-or-before that first offset — no
///   marker lies strictly between a block head and the first op emitted inside
///   the block, so this equals the dense value.
/// * A py_pc that emitted no op of its own (`usize::MAX`: trivia / folded /
///   unconditional jump) inherits the resume marker the codewriter carried
///   forward to the NEXT real PC in the block (the trivia / next-op
///   forward-carry): scan ascending to the first py that emitted an op and
///   resolve THAT. This reproduces the common trivia-forward-carry; the
///   genuinely non-invertible residual (uncond-jump forward-carry to a
///   backward/forward jump TARGET, can-raise / branch re-keys keyed off the
///   stream position) diverges here and is captured in a build-time
///   carry-forward sidecar instead.
///
/// `None` when the tables are empty or
/// no at-or-after py emitted a real op.
pub fn derive_first_op(first_op_by_py_pc: &[usize], py_pc: usize) -> Option<usize> {
    first_op_by_py_pc
        .get(py_pc..)?
        .iter()
        .copied()
        .find(|&v| v != usize::MAX)
}

/// CACHE / NOP / EXTENDED_ARG / NotTaken share a lowered instruction's
/// body. `RESUME` is an instruction start (`is_python_instruction_start`).
fn py_pc_is_entry_trivia(code_ptr: *const pyre_interpreter::CodeObject, py_pc: usize) -> bool {
    // SAFETY: `function_entry_for` only classifies a live interned
    // CodeObject pointer, the same pointer `PyJitCodePayload::code_ptr`
    // holds for a drained body.
    let code = unsafe { &*code_ptr };
    matches!(
        pyre_interpreter::decode_instruction_at(code, py_pc),
        Some((
            pyre_interpreter::bytecode::Instruction::Cache
                | pyre_interpreter::bytecode::Instruction::Nop
                | pyre_interpreter::bytecode::Instruction::ExtendedArg
                | pyre_interpreter::bytecode::Instruction::NotTaken,
            _,
        ))
    )
}

pub fn derive_resume_marker(
    first_op_by_py_pc: &[usize],
    block_head_py_by_jit_pc: &[(usize, u32)],
    py_pc: usize,
) -> Option<usize> {
    if block_head_py_by_jit_pc.is_empty() {
        return None;
    }
    // Real-op offset for `py_pc`, else the first at-or-after py that emitted an
    // op (trivia / next-op forward-carry).
    let first_val = derive_first_op(first_op_by_py_pc, py_pc)?;
    let search = block_head_py_by_jit_pc.binary_search_by_key(&first_val, |&(off, _)| off);
    let idx = match search {
        Ok(i) => i,
        Err(0) => return None,
        Err(i) => i - 1,
    };
    Some(block_head_py_by_jit_pc[idx].0)
}

/// Return the floor segment containing `jit_pc` in a codewriter-built JitCode
/// PC pivot. An empty table is deliberately distinguishable from the `(0, 0)`
/// fallback segment carried by every drained install.
/// Exact owning Python PC for a JitCode byte offset, from the per-emission
/// run table. `None` when the table is empty (skeleton / fixture metadata) so
/// the caller can fall back to the floor tier rather than read a bogus 0.
pub fn exact_py_pc_for_jitcode_pc(py_exact_by_jit_pc: &[(u32, u32)], jit_pc: usize) -> Option<u32> {
    let end = py_exact_by_jit_pc.partition_point(|&(off, _)| (off as usize) <= jit_pc);
    end.checked_sub(1).map(|idx| py_exact_by_jit_pc[idx].1)
}

pub fn floor_segment_for_jitcode_pc(
    py_floor_by_jit_pc: &[(u32, u32)],
    jit_pc: usize,
) -> Option<(usize, u32)> {
    let end = py_floor_by_jit_pc.partition_point(|&(off, _)| (off as usize) <= jit_pc);
    end.checked_sub(1).map(|idx| {
        (
            py_floor_by_jit_pc[idx].0 as usize,
            py_floor_by_jit_pc[idx].1,
        )
    })
}

fn pcdep_rows_with_popped<'a>(
    base: &'a [(u8, u16, u16)],
    popped: &[(u8, u16, u16)],
    include_popped: bool,
) -> std::borrow::Cow<'a, [(u8, u16, u16)]> {
    if !include_popped || popped.is_empty() {
        return std::borrow::Cow::Borrowed(base);
    }
    let mut rows = base.to_vec();
    rows.extend_from_slice(popped);
    rows.sort_unstable();
    std::borrow::Cow::Owned(rows)
}

impl PyJitCode {
    pub fn new(payload: PyJitCodePayload) -> Self {
        Self {
            payload: UnsafeCell::new(payload),
        }
    }

    pub fn from_parts(
        jitcode: std::sync::Arc<RuntimeJitCode>,
        metadata: PyJitCodeMetadata,
        code_ptr: *const pyre_interpreter::CodeObject,
        has_abort: bool,
        w_code: *const (),
    ) -> Self {
        Self::new(PyJitCodePayload {
            jitcode,
            metadata,
            code_ptr,
            w_code: ConstSlotR::new(w_code as i64),
            has_abort,
            sub_descr_pool: Memo::new(),
            inline_body_facts: Memo::new(),
            loop_scan: Memo::new(),
            decoded_ops: Memo::new(),
            fresh_frame_ops: Default::default(),
            op_marker_facts: Memo::new(),
            descent_summaries: Memo::new(),
            helper_resume_body_summary: Memo::new(),
            blackhole_resume_scans: Memo::new(),
            helper_resume_scans: Memo::new(),
            loop_body_abort_permanent: Memo::new(),
            loop_body_referenced_roots: Memo::new(),
            const_r_box_indexes: Memo::new(),
            deleted_name_indexes: Memo::new(),
        })
    }

    /// Stamp the owner `PyCode` wrapper if this payload does not yet
    /// carry one. First write wins so a later assembler `from_parts`
    /// refill with a null slot cannot wipe a skeleton stamp.
    ///
    /// Returns whether it wrote. The table that owns this payload then
    /// remembers the entry for the next minor collection.
    pub fn stamp_w_code(&self, w_code: *const ()) -> bool {
        if w_code.is_null() || self.w_code.get() != 0 {
            return false;
        }
        self.w_code.set(w_code as i64);
        true
    }

    /// Fill the cached payload without changing the outer `PyJitCode`
    /// allocation or the inner runtime `JitCode` allocation, even if
    /// setup-time call descriptors have already cloned the inner
    /// `Arc<JitCode>` shell. This is pyre's Rust-side stand-in for RPython
    /// `assembler.assemble(..., jitcode, ...)` mutating the existing
    /// `JitCode` object from `CallControl.jitcodes[graph]`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee no runtime thread is currently reading
    /// the payload through any cloned `Arc<PyJitCode>` or cloned inner
    /// `Arc<JitCode>`. RPython relies
    /// on the implicit single-threaded semantics of the translation /
    /// codewriter setup phase — the JitCode shell is filled in place
    /// before any runtime reader observes it. Pyre cannot encode that
    /// invariant in the Rust type system without a heavyweight lock,
    /// so callers must check the precondition manually:
    ///
    /// * Only invoke this from the JIT setup / codewriter publication
    ///   path, before runtime tracing or blackhole resume can dispatch
    ///   on the same code.
    /// * In particular, do NOT call this to roll a populated payload
    ///   back to a skeleton — that breaks the "runtime reader never
    ///   observes a reset shell" invariant. Skeleton resets must
    ///   replace the outer `Arc` instead (see
    ///   `CallControl::reset_jitcode_skeleton`).
    pub unsafe fn replace_with(&self, next: PyJitCode) {
        let PyJitCodePayload {
            jitcode: next_jitcode,
            metadata,
            code_ptr,
            w_code,
            has_abort,
            sub_descr_pool,
            inline_body_facts,
            loop_scan,
            decoded_ops,
            fresh_frame_ops,
            op_marker_facts,
            descent_summaries,
            helper_resume_body_summary,
            blackhole_resume_scans,
            helper_resume_scans,
            loop_body_abort_permanent,
            loop_body_referenced_roots,
            const_r_box_indexes,
            deleted_name_indexes,
        } = next.payload.into_inner();
        let next_jitcode = std::sync::Arc::try_unwrap(next_jitcode)
            .expect("freshly assembled PyJitCode must uniquely own its runtime JitCode");
        unsafe {
            let current = &mut *self.payload.get();
            // RPython's call descriptors keep the callee JitCode object itself.
            // During setup, an inline_call descr may therefore already point at
            // this shell before assembler.assemble() fills it. Rust's Arc cannot
            // express "shared for setup identity, exclusively mutated before
            // runtime publication", so we write through the stable allocation
            // under the setup-phase precondition documented above.
            // Drop any pool built against the body being replaced BEFORE
            // overwriting the inner JitCode: the pool borrows that body's
            // `exec.descrs`, and the new body starts with no pool (built
            // lazily on first walker inline of the refilled callee).
            current.sub_descr_pool = sub_descr_pool;
            // Same reasoning for the body verdicts: they describe the body
            // being replaced, so they go with it rather than outliving it.
            current.inline_body_facts = inline_body_facts;
            current.loop_scan = loop_scan;
            current.decoded_ops = decoded_ops;
            current.fresh_frame_ops = fresh_frame_ops;
            current.op_marker_facts = op_marker_facts;
            current.descent_summaries = descent_summaries;
            current.helper_resume_body_summary = helper_resume_body_summary;
            current.blackhole_resume_scans = blackhole_resume_scans;
            current.helper_resume_scans = helper_resume_scans;
            current.loop_body_abort_permanent = loop_body_abort_permanent;
            current.loop_body_referenced_roots = loop_body_referenced_roots;
            current.const_r_box_indexes = const_r_box_indexes;
            current.deleted_name_indexes = deleted_name_indexes;
            let current_jitcode = std::sync::Arc::as_ptr(&current.jitcode) as *mut RuntimeJitCode;
            *current_jitcode = next_jitcode;
            current.metadata = metadata;
            current.code_ptr = code_ptr;
            // Assembler `from_parts` may still leave the slot null when the
            // refill has no wrapper in hand. Keep the skeleton stamp unless
            // the replacement payload already carries one.
            if w_code.get() != 0 {
                current.w_code = w_code;
            }
            current.has_abort = has_abort;
        }
    }

    /// Check if this jitcode has BC_ABORT opcodes.
    pub fn has_abort_opcode(&self) -> bool {
        self.has_abort
    }

    /// "Has `assembler.assemble` been run on this jitcode yet?" A
    /// freshly-constructed RPython `JitCode(name, fnaddr, calldescr,
    /// ...)` (jitcode.py, call.py:168) leaves `self.code` unset  allow-line-citation
    /// until `setup` (jitcode.py) is invoked by
    /// `assembler.assemble(ssarepr, jitcode, num_regs)`
    /// (codewriter.py:67); pyre's split wrapper uses `metadata.is_drained`
    /// (the drain that populates the per-Python-PC maps) as the same
    /// "still a shell" test.
    ///
    /// PerCodeObject mode in the discriminator table on the module
    /// doc.
    pub fn is_populated(&self) -> bool {
        self.metadata.is_drained
    }

    /// JitCode `-live-` offset a walk of this body enters at to resume at
    /// `py_pc`.
    ///
    /// `resume_execute_frame` starts at `next_instr()`, the first op of that
    /// Python pc. `first_op_offset` is the instruction start `dispatch` would
    /// enter. `derive_resume_marker` answers the block-head `-live-`
    /// at-or-before that first op.
    pub fn resume_marker_offset(&self, py_pc: usize) -> Option<usize> {
        let metadata = &self.metadata;
        if metadata.block_head_py_by_jit_pc.is_empty() {
            return None;
        }
        let first_op_by_py_pc = self.first_op_by_py_pc()?;
        if py_pc >= first_op_by_py_pc.len() {
            return None;
        }
        derive_resume_marker(&first_op_by_py_pc, &metadata.block_head_py_by_jit_pc, py_pc)
    }

    /// First emitted non-`-live-` JitCode offset at-or-after `py_pc`.
    ///
    /// This is the ordinary bytecode entry `pc_first_insn_pos` records
    /// (`flatten.py` `serialize_op`). A handler's generic `last_exc_value`
    /// landing uses offset `-1`, so the first insn of that py_pc is the
    /// bytecode that reads the exception from the frame
    /// (`PUSH_EXC_INFO` `getarrayitem_vable_r`).
    pub fn first_op_offset(&self, py_pc: usize) -> Option<usize> {
        let first_op_by_py_pc = self.first_op_by_py_pc()?;
        if py_pc >= first_op_by_py_pc.len() {
            return None;
        }
        derive_first_op(&first_op_by_py_pc, py_pc)
    }

    fn first_op_by_py_pc(&self) -> Option<Vec<usize>> {
        let metadata = &self.metadata;
        let n_py = metadata.n_py_instrs as usize;
        if metadata.py_exact_by_jit_pc.is_empty() || n_py == 0 {
            return None;
        }
        let mut first_op_by_py_pc = vec![usize::MAX; n_py];
        for &(off, py) in &metadata.py_exact_by_jit_pc {
            if let Some(slot) = first_op_by_py_pc.get_mut(py as usize) {
                *slot = (*slot).min(off as usize);
            }
        }
        Some(first_op_by_py_pc)
    }

    /// Portal FunctionEntry walk start: `merge_entry_by_green`, else the
    /// first emitted op of that py_pc. Trivia-forward (CACHE / NOP /
    /// EXTENDED_ARG / NotTaken, or a skeleton with no code object) when
    /// that pc itself emitted none and shares a lowered body's bytes.
    /// An unlowered instruction start returns `None` rather than the
    /// at-or-after scan: `compile_and_run_once` declines (bump 21).
    ///
    /// `warmstate.py` `maybe_compile_and_run` (`increment_function_threshold`)
    /// starts `pyjitpl.py` `compile_and_run_once` at the live `next_instr`
    /// (`interp_jit.py` `dispatch`). A resumed generator enters at that pc
    /// (`generator.py` `resume_execute_frame` → `pyframe.py` `execute_frame`),
    /// which is neither pc 0 nor a loop header. `execute_frame` runs
    /// `handle_operation_error` before `dispatch`, so a handler pc already
    /// has the exception on the valuestack; the walk must start at that
    /// bytecode's first insn, not the block-head `-live-` that precedes the
    /// generic `last_exc_value` landing (`flatten.py` `generate_last_exc`
    /// only appears on an exception link raised inside the same trace).
    pub fn function_entry_for(&self, py_pc: usize) -> Option<usize> {
        if let Some(entry) = self.merge_entry_for(py_pc) {
            return Some(entry);
        }
        let first_op_by_py_pc = self.first_op_by_py_pc()?;
        if py_pc >= first_op_by_py_pc.len() {
            return None;
        }
        if first_op_by_py_pc[py_pc] != usize::MAX {
            return Some(first_op_by_py_pc[py_pc]);
        }
        // `derive_first_op` scans at-or-after. A handler pc that this
        // body never lowered (`pyopcode.py handle_operation_error`
        // target with no merge entry) must not inherit the next
        // opcode's body. CACHE / NOP / EXTENDED_ARG / NotTaken share
        // that body; `RESUME` is an instruction start. A null
        // `code_ptr` (skeleton / fixture) cannot classify the pc.
        if self.code_ptr.is_null() || py_pc_is_entry_trivia(self.code_ptr, py_pc) {
            derive_first_op(&first_op_by_py_pc, py_pc)
        } else {
            None
        }
    }
    /// Predecessor index into a jitcode-pc twin — the entry
    /// with the largest offset at-or-before `jit_pc`, reproducing
    /// `containing_py_pc_for_jitcode_pc`'s marker-then-first_jit resolution baked into
    /// the twin at build time. `None` when the table is empty (skeleton /
    /// fixture) or `jit_pc` precedes the first entry.
    fn predecessor_index(search: Result<usize, usize>) -> Option<usize> {
        match search {
            Ok(i) => Some(i),
            Err(0) => None,
            Err(i) => Some(i - 1),
        }
    }

    /// Rows of `pcdep_after_pops_by_jit_pc` valid at `jit_pc`.
    ///
    /// An exact marker offset returns base ++ popped (sorted). A
    /// same-opcode fallback (the `py_exact` test below) walks from the
    /// after-pop marker to `jit_pc`: popped rows apply at the after-pop
    /// marker and at ops up to the next `-live-`; from the next `-live-`
    /// on (the trailing marker and everything after it in the opcode)
    /// only base rows apply. Decode failure, or a query that is not an
    /// op start, returns base only. `get_list_of_active_boxes`
    /// (`pyjitpl.py`) reads the liveness of the `-live-` that governs
    /// the resume pc, so the popped rows apply only while the after-pop
    /// marker is the last `-live-` at or before `jit_pc`.
    fn is_inline_call_continuation_pc(&self, jit_pc: usize) -> bool {
        let conts = &self.metadata.inline_call_continuations;
        if conts.is_empty() {
            return false;
        }
        let end = conts.partition_point(|&(pc, _)| pc <= jit_pc);
        let Some(&(call_pc, _)) = end.checked_sub(1).map(|idx| &conts[idx]) else {
            return false;
        };
        if jit_pc == call_pc {
            return true;
        }
        let code = self.jitcode.code.as_slice();
        let Some(call) = crate::jitcode_runtime::decode_op_at(code, call_pc) else {
            return false;
        };
        let marker = call.next_pc;
        let range_end = crate::jitcode_runtime::decode_op_at(code, marker)
            .filter(|op| op.opname == "live")
            .map_or(marker, |live| live.next_pc);
        jit_pc < range_end
    }

    /// The rows are borrowed from the table unless the popped rows have to be
    /// merged in: `get_list_of_active_boxes` (`pyjitpl.py`) reads the liveness
    /// record in place.
    fn after_pops_rows_for_jitcode_pc(
        &self,
        jit_pc: usize,
    ) -> Option<std::borrow::Cow<'_, [(u8, u16, u16)]>> {
        // Synthetic inline-call landings carry their own paused-stack rows over
        // `[call_pc, live.next_pc)` in `pcdep_by_jit_pc` /
        // `pcdep_trivia_marker_by_jit_pc`, independent of the preceding opcode's
        // `py_exact_by_jit_pc`.
        if self.is_inline_call_continuation_pc(jit_pc) {
            return None;
        }
        let after = &self.metadata.pcdep_after_pops_by_jit_pc;
        if after.is_empty() {
            return None;
        }
        match after.binary_search_by_key(&jit_pc, |&(off, _, _)| off) {
            Ok(i) => {
                let (_, base, popped) = &after[i];
                Some(pcdep_rows_with_popped(base, popped, true))
            }
            Err(0) => None,
            Err(i) => {
                let pred_off = after[i - 1].0;
                let query_py =
                    exact_py_pc_for_jitcode_pc(&self.metadata.py_exact_by_jit_pc, jit_pc);
                let pred_py =
                    exact_py_pc_for_jitcode_pc(&self.metadata.py_exact_by_jit_pc, pred_off);
                if query_py.is_some() && query_py == pred_py {
                    let (_, base, popped) = &after[i - 1];
                    if popped.is_empty() {
                        return Some(std::borrow::Cow::Borrowed(base));
                    }
                    let Some(snap) = crate::jitcode_runtime::current_decode_snap() else {
                        return Some(std::borrow::Cow::Borrowed(base));
                    };
                    let include_popped = {
                        let code = self.jitcode.code.as_slice();
                        let mut pc = pred_off;
                        let mut last_live_pc = None;
                        let mut landed = false;
                        while pc <= jit_pc {
                            match crate::jitcode_runtime::decode_op_at_with_snap(snap, code, pc) {
                                Some(op) => {
                                    if op.opname == "live" {
                                        if pc != pred_off {
                                            break;
                                        }
                                        last_live_pc = Some(pc);
                                    }
                                    if pc == jit_pc {
                                        landed = true;
                                        break;
                                    }
                                    if op.next_pc <= pc {
                                        break;
                                    }
                                    pc = op.next_pc;
                                }
                                None => break,
                            }
                        }
                        landed && last_live_pc == Some(pred_off)
                    };
                    Some(pcdep_rows_with_popped(base, popped, include_popped))
                } else {
                    None
                }
            }
        }
    }

    /// The pcdep color→slot list keyed directly by a JitCode byte
    /// offset. An exact or same-opcode hit in
    /// `pcdep_after_pops_by_jit_pc` wins —
    /// `after_pops_rows_for_jitcode_pc` returns the rows valid at that
    /// coordinate (`get_list_of_active_boxes` in `pyjitpl.py` encodes
    /// `registers_r[index]` for every color live at the `-live-` at
    /// the resume pc). Otherwise the `pcdep_by_jit_pc` predecessor twin,
    /// which equals
    /// `pcdep_color_slots[containing_py_pc_for_jitcode_pc(jit_pc)]` by
    /// construction for a carried resume coordinate. `None` when both
    /// tables are empty (skeleton / fixture).
    pub fn pcdep_for_jitcode_pc(
        &self,
        jit_pc: usize,
    ) -> Option<std::borrow::Cow<'_, [(u8, u16, u16)]>> {
        if let Some(rows) = self.after_pops_rows_for_jitcode_pc(jit_pc) {
            return Some(rows);
        }
        let table = &self.metadata.pcdep_by_jit_pc;
        if table.is_empty() {
            return None;
        }
        let search = table.binary_search_by_key(&jit_pc, |&(off, _)| off);
        Self::predecessor_index(search).map(|i| std::borrow::Cow::Borrowed(table[i].1.as_slice()))
    }

    /// Color→slot map for a snapshot *entry* coordinate.
    ///
    /// An exact `pcdep_by_jit_pc` hit is that coordinate's own row, including
    /// an empty one. An absent coordinate — `-live-` marker or interior
    /// offset — falls back to the predecessor row (`pcdep_for_jitcode_pc`),
    /// matching `get_live_vars_info` (`jitcode.py`) walking BACK onto a
    /// `-live-` and the pre-`pcdep_for_snapshot_entry` decode path.
    pub fn pcdep_for_snapshot_entry(
        &self,
        jit_pc: usize,
    ) -> std::borrow::Cow<'_, [(u8, u16, u16)]> {
        let table = &self.metadata.pcdep_by_jit_pc;
        match table.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            Ok(i) => std::borrow::Cow::Borrowed(table[i].1.as_slice()),
            Err(_) => self.pcdep_for_jitcode_pc(jit_pc).unwrap_or_default(),
        }
    }

    /// Value-stack depth keyed by a JitCode byte offset via the
    /// `depth_pred_by_jit_pc` predecessor twin. Equals
    /// `depth_at_py_pc[containing_py_pc_for_jitcode_pc(jit_pc)]` by construction for a
    /// carried resume coordinate; `None` when the twin is empty. Predecessor
    /// index (largest offset ≤ jit_pc).
    pub fn depth_for_jitcode_pc_pred(&self, jit_pc: usize) -> Option<u16> {
        let table = &self.metadata.depth_pred_by_jit_pc;
        if table.is_empty() {
            return None;
        }
        let search = table.binary_search_by_key(&jit_pc, |&(off, _)| off);
        Self::predecessor_index(search).map(|i| table[i].1)
    }

    /// Floor-only containing-opcode STATIC-liveness depth keyed by a JitCode
    /// byte offset via the `depth_containing_by_jit_pc` twin. Same
    /// `partition_point` floor pivot as `floor_segment_for_jitcode_pc` over the
    /// same keys as `py_floor_by_jit_pc`, so it equals
    /// `liveness_for(code).depth_at_py_pc().get(floor_py as usize).copied().unwrap_or(0)`
    /// by construction — no block-head marker precedence, no trivia skip. `None`
    /// when the twin is empty (skeleton / fixture) — see
    /// [`Self::depth_containing_populated`].
    pub fn depth_containing_for_jitcode_pc(&self, jit_pc: usize) -> Option<u16> {
        let table = &self.metadata.depth_containing_by_jit_pc;
        let end = table.partition_point(|&(off, _)| (off as usize) <= jit_pc);
        end.checked_sub(1).map(|idx| table[idx].1)
    }

    /// Whether the floor-only containing-depth twin carries entries. `false` for
    /// skeleton / fixture installs; the #8/#17 consumers fall back to the raw
    /// py_pc-keyed static-liveness read there.
    pub fn depth_containing_populated(&self) -> bool {
        !self.metadata.depth_containing_by_jit_pc.is_empty()
    }

    /// The const operand-stack slots keyed by a JitCode byte offset via
    /// the `const_ref_slots_by_jit_pc` predecessor twin. Returns the slots for
    /// a carried resume coordinate; `None` when the twin is empty (skeleton /
    /// fixture). Consumed on the decode-identity path of
    /// `const_ref_slots_at_pc_at` and by `const_ref_slots_from_pc_pred`.
    pub fn const_ref_slots_for_jitcode_pc(&self, jit_pc: usize) -> Option<Vec<(u16, i64)>> {
        let table = &self.metadata.const_ref_slots_by_jit_pc;
        if table.is_empty() {
            return None;
        }
        let search = table.binary_search_by_key(&jit_pc, |&(off, _)| off);
        Self::predecessor_index(search)
            .map(|i| PyJitCodeMetadata::snapshot_const_ref_slots(&table[i].1))
    }

    /// Exact-match twin of [`Self::const_ref_slots_for_jitcode_pc`].
    /// A predecessor lookup at CALL can name a prior `LOAD_CONST` None
    /// for the `PUSH_NULL` slot; reconstruction refills interned
    /// `ConstPtr(0)` only from this exact list (`raw != 0`).
    pub fn const_ref_slots_exact_for_jitcode_pc(&self, jit_pc: usize) -> Option<Vec<(u16, i64)>> {
        let table = &self.metadata.const_ref_slots_by_jit_pc;
        if table.is_empty() {
            return None;
        }
        table
            .binary_search_by_key(&jit_pc, |&(off, _)| off)
            .ok()
            .map(|i| PyJitCodeMetadata::snapshot_const_ref_slots(&table[i].1))
    }

    /// Trivia-aware STATIC-liveness depth keyed by a JitCode
    /// byte offset, resolved with the SAME two tiers as
    /// `containing_py_pc_for_jitcode_pc`: an EXACT marker match first (block-head
    /// precedence), else a PREDECESSOR scan of the exact-run op-start table
    /// (markers excluded). Equals
    /// `liveness_for(code).depth_at_py_pc()[skip_python_trivia_forward(containing_py_pc_for_jitcode_pc(jit_pc))]`
    /// by construction for ANY jitcode coordinate — including an interior
    /// not-taken offset the branch-resume readers query (which a single merged
    /// predecessor table mis-resolves onto an interior marker), a late-serialized
    /// arm whose floor owner is a later opcode, and a
    /// trailing-trivia overshoot past the last opcode (where the raw
    /// `depth_at_py_pc().get(py)` is `None`; the twin bakes the same `None`, not a
    /// spurious `0`). `None` when the twin is empty (skeleton /
    /// fixture) — distinguish that from an in-table `None` via
    /// [`Self::depth_trivia_populated`].
    pub fn depth_trivia_for_jitcode_pc(&self, jit_pc: usize) -> Option<u16> {
        let marker = &self.metadata.depth_trivia_marker_by_jit_pc;
        let pred = &self.metadata.depth_trivia_pred_by_jit_pc;
        if marker.is_empty() && pred.is_empty() {
            return None;
        }
        if let Ok(i) = marker.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            return marker[i].1;
        }
        let search = pred.binary_search_by_key(&jit_pc, |&(off, _)| off);
        Self::predecessor_index(search).and_then(|i| pred[i].1)
    }

    /// Trivia-aware pcdep color→slot list keyed by a JitCode byte offset.
    /// An exact or same-opcode hit in `pcdep_after_pops_by_jit_pc` wins
    /// (`after_pops_rows_for_jitcode_pc`, matching
    /// `get_list_of_active_boxes` in `pyjitpl.py`); otherwise
    /// exact-marker precedence and an op-start predecessor scan.
    pub fn pcdep_trivia_for_jitcode_pc(
        &self,
        jit_pc: usize,
    ) -> Option<std::borrow::Cow<'_, [(u8, u16, u16)]>> {
        if let Some(rows) = self.after_pops_rows_for_jitcode_pc(jit_pc) {
            return Some(rows);
        }
        let marker = &self.metadata.pcdep_trivia_marker_by_jit_pc;
        let pred = &self.metadata.pcdep_trivia_pred_by_jit_pc;
        if marker.is_empty() && pred.is_empty() {
            return None;
        }
        if let Ok(i) = marker.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            return Some(std::borrow::Cow::Borrowed(marker[i].1.as_slice()));
        }
        let search = pred.binary_search_by_key(&jit_pc, |&(off, _)| off);
        Self::predecessor_index(search).map(|i| std::borrow::Cow::Borrowed(pred[i].1.as_slice()))
    }

    /// Exact-coordinate pcdep for heap overlay (`resume.py consume_boxes`).
    ///
    /// Marker table first, then an exact op-start key in the predecessor
    /// table. A leftover interior byte is not a decode coordinate
    /// (`codewriter.rs` decode/bridge readers query a guard op offset or
    /// exact marker) so predecessor opcode-entry is not returned.
    pub fn pcdep_trivia_exact_for_jitcode_pc(&self, jit_pc: usize) -> Option<&[(u8, u16, u16)]> {
        let marker = &self.metadata.pcdep_trivia_marker_by_jit_pc;
        if let Ok(i) = marker.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            return Some(&marker[i].1);
        }
        let pred = &self.metadata.pcdep_trivia_pred_by_jit_pc;
        if let Ok(i) = pred.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            return Some(&pred[i].1);
        }
        None
    }

    /// GET dest colors `emit_popvalue_ref` recorded for the opcode that
    /// owns `jit_pc`. Each pair is `(compact_slot, ref_color)`: the
    /// opcode-entry valuestack slot and the live color after the pop.
    pub fn pop_slot_colors_for_jitcode_pc(&self, jit_pc: usize) -> &[(u16, u16)] {
        let py_pc = exact_py_pc_for_jitcode_pc(&self.metadata.py_exact_by_jit_pc, jit_pc)
            .map(|pc| pc as usize)
            .unwrap_or_else(|| {
                crate::py_coord::containing_py_pc_for_jitcode_pc(&self.metadata, jit_pc) as usize
            });
        self.metadata
            .pop_slot_color_by_py_pc
            .get(py_pc)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Trivia-aware const Ref slot list keyed by a JitCode byte offset,
    /// resolved with exact-marker precedence and an op-start predecessor scan.
    pub fn const_ref_trivia_for_jitcode_pc(&self, jit_pc: usize) -> Option<Vec<(u16, i64)>> {
        let marker = &self.metadata.const_ref_trivia_marker_by_jit_pc;
        let pred = &self.metadata.const_ref_trivia_pred_by_jit_pc;
        if marker.is_empty() && pred.is_empty() {
            return None;
        }
        if let Ok(i) = marker.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            return Some(PyJitCodeMetadata::snapshot_const_ref_slots(&marker[i].1));
        }
        let search = pred.binary_search_by_key(&jit_pc, |&(off, _)| off);
        Self::predecessor_index(search)
            .map(|i| PyJitCodeMetadata::snapshot_const_ref_slots(&pred[i].1))
    }

    /// Trivia-aware result color keyed by a JitCode byte offset,
    /// resolved with the SAME two tiers as `containing_py_pc_for_jitcode_pc`.
    /// Equals
    /// `result_color_at_pc[skip_python_trivia_forward(containing_py_pc_for_jitcode_pc(jit_pc))]`
    /// by construction, including a trailing-trivia overshoot as `None`.
    /// `None` when the twin is empty (skeleton / fixture) — distinguish that
    /// from an in-table `None` via [`Self::result_color_trivia_populated`].
    pub fn result_color_trivia_for_jitcode_pc(&self, jit_pc: usize) -> Option<u16> {
        let marker = &self.metadata.result_color_trivia_marker_by_jit_pc;
        let pred = &self.metadata.result_color_trivia_pred_by_jit_pc;
        if marker.is_empty() && pred.is_empty() {
            return None;
        }
        if let Ok(i) = marker.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            return marker[i].1;
        }
        let search = pred.binary_search_by_key(&jit_pc, |&(off, _)| off);
        Self::predecessor_index(search).and_then(|i| pred[i].1)
    }

    /// Codewrite-time resume marker keyed by a JitCode byte
    /// offset, resolved with the SAME two tiers as `containing_py_pc_for_jitcode_pc`:
    /// an EXACT marker match first (block-head precedence), else a PREDECESSOR
    /// scan of the op-start table (markers excluded).
    pub fn resume_marker_for_jitcode_pc(&self, jit_pc: usize) -> Option<usize> {
        let marker = &self.metadata.resume_marker_marker_by_jit_pc;
        let pred = &self.metadata.resume_marker_pred_by_jit_pc;
        if marker.is_empty() && pred.is_empty() {
            return None;
        }
        if let Ok(i) = marker.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            return marker[i].1;
        }
        let search = pred.binary_search_by_key(&jit_pc, |&(off, _)| off);
        Self::predecessor_index(search).and_then(|i| pred[i].1)
    }

    /// Forward Python PC paired with a carried resume JitCode PC. This is a
    /// codewriter-built twin of `trivia_normalized_py_pc_for_jitcode_pc`'s result, including its
    /// forward trivia normalization, not an encode-time inverse projection.
    ///
    /// Exact block-head marker matches win first. Otherwise the per-emission-run
    /// owner is trivia-normalized the same way the pred-tier values were baked
    /// (`skip_python_trivia_forward`). A trailing `-live-` the codewriter
    /// re-keyed to a call's fallthrough is already that fallthrough run in
    /// `py_exact_by_jit_pc`, so this agrees with the pred twin on in-order
    /// code. The first-offset floor pred is the last resort when the exact
    /// table is empty (skeleton / fixture).
    pub fn forward_py_pc_for_jitcode_pc(&self, jit_pc: usize) -> Option<u32> {
        if let Some(facts) = self.op_marker_facts_at(jit_pc) {
            return *facts
                .forward_py_pc
                .get_or_init(|| self.compute_forward_py_pc_for_jitcode_pc(jit_pc));
        }
        self.compute_forward_py_pc_for_jitcode_pc(jit_pc)
    }

    fn compute_forward_py_pc_for_jitcode_pc(&self, jit_pc: usize) -> Option<u32> {
        let marker = &self.metadata.forward_py_pc_marker_by_jit_pc;
        let pred = &self.metadata.forward_py_pc_pred_by_jit_pc;
        let exact = &self.metadata.py_exact_by_jit_pc;
        if marker.is_empty() && pred.is_empty() && exact.is_empty() {
            return None;
        }
        if let Ok(i) = marker.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            return Some(marker[i].1);
        }
        if !exact.is_empty() {
            if let Some(py) = exact_py_pc_for_jitcode_pc(exact, jit_pc) {
                return Some(self.trivia_normalized_exact_py_pc(py));
            }
        }
        let search = pred.binary_search_by_key(&jit_pc, |&(off, _)| off);
        if let Some(i) = Self::predecessor_index(search) {
            return Some(pred[i].1);
        }
        // Dispatch-loop head ops use offset -1 (`emit_dispatch_loop_head`
        // LOOP_HEAD_OFFSET), so they open no `pc_run` and the first exact/pred
        // key is the first opcode case. `py_floor_by_jit_pc` already pads
        // `(0, 0)` for those bytes (`containing_py_pc_for_jitcode_pc`).
        // A post-JMP vsd promote guard (`rewrite_op_hint`) snapshots at that
        // `-live-`; without this floor the twin is `None` and capture aborts
        // (`GuardResumeCoordinateUnavailable`) before the switch.
        if let Some((_, py)) =
            floor_segment_for_jitcode_pc(&self.metadata.py_floor_by_jit_pc, jit_pc)
        {
            return Some(self.trivia_normalized_exact_py_pc(py));
        }
        None
    }

    fn trivia_normalized_exact_py_pc(&self, py: u32) -> u32 {
        if self.code_ptr.is_null() {
            return py;
        }
        let code = unsafe { &*self.code_ptr };
        crate::jitcode_dispatch::skip_python_trivia_forward(code, py as usize) as u32
    }

    /// Return the codewriter-carried `(jitcode_pc, py_pc)` resume pair for a
    /// native resume coordinate. The first member remains the primary
    /// liveness/setposition key; the second is solely forward resume data.
    pub fn resume_position_for_jitcode_pc(&self, jit_pc: usize) -> Option<(usize, u32)> {
        self.forward_py_pc_for_jitcode_pc(jit_pc)
            .map(|py_pc| (jit_pc, py_pc))
    }

    /// Codewrite-time after-residual fallthrough marker
    /// keyed by a JitCode byte offset, resolved with the SAME two tiers as
    /// `containing_py_pc_for_jitcode_pc`: an EXACT marker match first (block-head
    /// precedence), else a PREDECESSOR scan of the op-start table (markers
    /// excluded).
    pub fn after_residual_marker_for_jitcode_pc(&self, jit_pc: usize) -> Option<usize> {
        let marker = &self.metadata.after_residual_marker_marker_by_jit_pc;
        let pred = &self.metadata.after_residual_marker_pred_by_jit_pc;
        if marker.is_empty() && pred.is_empty() {
            return None;
        }
        if let Ok(i) = marker.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            return marker[i].1;
        }
        let search = pred.binary_search_by_key(&jit_pc, |&(off, _)| off);
        Self::predecessor_index(search).and_then(|i| pred[i].1)
    }

    /// Result color of the call-result operand slot at the after-residual
    /// fallthrough PC, keyed by a JitCode byte offset with the SAME exact-marker
    /// / predecessor-op-start tiers as `after_residual_marker_for_jitcode_pc`.
    /// Equals the legacy
    /// `result_color_at_pc[semantic_fallthrough_pc(containing_py_pc_for_jitcode_pc(jit_pc))]`
    /// for a call-op coordinate; `u16::MAX` where the return stack is empty;
    /// `None` when the twin is empty (skeleton / fixture) or the fallthrough is
    /// past the table end.
    pub fn result_color_after_residual_for_jitcode_pc(&self, jit_pc: usize) -> Option<u16> {
        let marker = &self.metadata.result_color_after_residual_marker_by_jit_pc;
        let pred = &self.metadata.result_color_after_residual_pred_by_jit_pc;
        if marker.is_empty() && pred.is_empty() {
            return None;
        }
        if let Ok(i) = marker.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            return marker[i].1;
        }
        let search = pred.binary_search_by_key(&jit_pc, |&(off, _)| off);
        Self::predecessor_index(search).and_then(|i| pred[i].1)
    }

    /// Slice C (#73): STATIC-liveness depth at the after-residual fallthrough
    /// PC, keyed by a JitCode byte offset with the SAME exact-marker /
    /// predecessor-op-start tiers as `after_residual_marker_for_jitcode_pc`.
    /// Equals the raw
    /// `liveness_for(code).depth_at_py_pc().get(semantic_fallthrough_pc(containing_py_pc_for_jitcode_pc(jit_pc))).copied()`
    /// by construction for a call-op coordinate, including a fallthrough overshoot
    /// as an in-table `None`. `None` also when the twin is empty (skeleton /
    /// fixture) — distinguish via [`Self::depth_after_residual_populated`].
    pub fn depth_after_residual_for_jitcode_pc(&self, jit_pc: usize) -> Option<u16> {
        let marker = &self.metadata.depth_after_residual_marker_by_jit_pc;
        let pred = &self.metadata.depth_after_residual_pred_by_jit_pc;
        if marker.is_empty() && pred.is_empty() {
            return None;
        }
        if let Ok(i) = marker.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            return marker[i].1;
        }
        let search = pred.binary_search_by_key(&jit_pc, |&(off, _)| off);
        Self::predecessor_index(search).and_then(|i| pred[i].1)
    }

    /// Whether the after-residual depth twin carries entries. `false` for
    /// skeleton / fixture installs; consumers fall back to the raw py-keyed
    /// static-liveness read there.
    pub fn depth_after_residual_populated(&self) -> bool {
        !self
            .metadata
            .depth_after_residual_marker_by_jit_pc
            .is_empty()
            || !self.metadata.depth_after_residual_pred_by_jit_pc.is_empty()
    }

    /// After-residual-call resume python pc for the inline-caller frame,
    /// resolved by JitCode byte offset with the same exact-marker /
    /// predecessor-op-start tiers as `containing_py_pc_for_jitcode_pc`. `None` when the
    /// twin is empty (skeleton / fixture) — distinguish via
    /// [`Self::after_residual_fallthrough_py_pc_populated`].
    pub fn after_residual_fallthrough_py_pc_for_jitcode_pc(&self, jit_pc: usize) -> Option<u32> {
        let marker = &self
            .metadata
            .after_residual_fallthrough_py_pc_marker_by_jit_pc;
        let pred = &self
            .metadata
            .after_residual_fallthrough_py_pc_pred_by_jit_pc;
        if marker.is_empty() && pred.is_empty() {
            return None;
        }
        if let Ok(i) = marker.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            return Some(marker[i].1);
        }
        let search = pred.binary_search_by_key(&jit_pc, |&(off, _)| off);
        Self::predecessor_index(search).map(|i| pred[i].1)
    }

    /// Whether the after-residual fallthrough-py twin carries entries. `false`
    /// for skeleton / fixture installs.
    pub fn after_residual_fallthrough_py_pc_populated(&self) -> bool {
        !self
            .metadata
            .after_residual_fallthrough_py_pc_marker_by_jit_pc
            .is_empty()
            || !self
                .metadata
                .after_residual_fallthrough_py_pc_pred_by_jit_pc
                .is_empty()
    }

    /// Post-`residual_call` catch resume marker keyed by a JitCode byte
    /// offset, resolved with the SAME exact-marker / predecessor-op-start
    /// tiers as `containing_py_pc_for_jitcode_pc`.
    pub fn after_residual_call_resume_for_jitcode_pc(&self, jit_pc: usize) -> Option<usize> {
        let marker = &self.metadata.after_residual_call_resume_marker_by_jit_pc;
        let pred = &self.metadata.after_residual_call_resume_pred_by_jit_pc;
        if marker.is_empty() && pred.is_empty() {
            return None;
        }
        if let Ok(i) = marker.binary_search_by_key(&jit_pc, |&(off, _)| off) {
            return marker[i].1;
        }
        let search = pred.binary_search_by_key(&jit_pc, |&(off, _)| off);
        Self::predecessor_index(search).and_then(|i| pred[i].1)
    }

    /// Whether the trivia depth twin carries entries. `false`
    /// for skeleton / fixture installs where both tiers are
    /// empty. The audit uses this to distinguish an in-table `None` (overshoot,
    /// which must equal the raw reader's `None`) from an empty-twin `None` (where
    /// the raw inversion still resolves a value and the twin does not apply).
    pub fn depth_trivia_populated(&self) -> bool {
        !self.metadata.depth_trivia_marker_by_jit_pc.is_empty()
            || !self.metadata.depth_trivia_pred_by_jit_pc.is_empty()
    }

    /// Whether the trivia-aware result-color twin carries entries. `false`
    /// distinguishes a skeleton / fixture from an in-table `None` caused by a
    /// trailing-trivia overshoot.
    pub fn result_color_trivia_populated(&self) -> bool {
        !self
            .metadata
            .result_color_trivia_marker_by_jit_pc
            .is_empty()
            || !self.metadata.result_color_trivia_pred_by_jit_pc.is_empty()
    }

    /// Resolve a guard frame from its carried direct JitCode coordinate.
    /// A missing or non-decodable coordinate is unrepresentable and returns
    /// `None`; callers must decline the guard/trace before publishing resume
    /// data rather than reconstructing a coordinate from a Python pc.
    ///
    /// The encoder (box collection) and decoder (box count + setposition)
    /// both funnel through this with identical `(carried, op_live)`,
    /// so the chosen offset — and hence the live-box layout — is symmetric
    /// by construction.
    ///
    /// The carried word is preferred only when it is a `-live-`-anchored
    /// coordinate ([`JitCode::can_decode_live_vars`]).
    pub fn resolve_resume_pc_with_jitcode_pc(&self, carried: i32, op_live: u8) -> Option<usize> {
        // Branch guards carry the jump's `-live-` BEFORE as a non-negative
        // offset (`generate_guard(resumepc=orgpc)`).
        (**self).resolve_resume_pc_with_jitcode_pc(carried, op_live)
    }

    /// Resolve a guard's resume offset from its carried direct JitCode
    /// coordinate alone — the direct coordinate is the resume key. The
    /// full-body-walk bridge entry seam only ever reaches a non-sentinel
    /// `carried` (both callers gate on `!= NO_JITCODE_PC`), and a branch
    /// guard's carried word is the jump's `-live-` (`generate_guard(resumepc=orgpc)`),
    /// so no Python pc is consulted. `None` when the carried word does not
    /// name a decodable startpoint, which declines the bridge at the caller.
    pub fn resolve_bridge_walk_entry_pc(&self, carried: i32, op_live: u8) -> Option<usize> {
        let used_carried = carried != majit_ir::resumedata::NO_JITCODE_PC
            && carried >= 0
            && self.jitcode.can_decode_live_vars(carried as usize, op_live);
        if used_carried {
            Some(carried as usize)
        } else {
            None
        }
    }

    /// Skeleton slot inserted by [`Self::skeleton`] — neither `code`
    /// nor the per-Python-PC maps populated yet. See the discriminator
    /// table on the module doc.
    ///
    /// A skeleton is the only produced mode with empty `code`; PerCodeObject
    /// fills `code`, so the empty-`code` test names the placeholder directly.
    /// Callers prefer this name over the negated-pair form.
    pub fn is_skeleton(&self) -> bool {
        self.jitcode.code.is_empty()
    }

    /// Empty `PyJitCode` slot inserted by `CallControl::get_jitcode`
    /// (call.py `jitcode = JitCode(graph.name, fnaddr, calldescr, ...)`).
    ///
    /// In RPython the `JitCode` constructor returns a fresh object whose
    /// `code` / `descrs` / `liveness` arrays are all empty until
    /// `assembler.assemble(...)` populates them later in
    /// `make_jitcodes`'s drain loop (codewriter.py).  The skeleton
    /// gives the dict an entry with a stable identity so re-entrant
    /// `get_jitcode` calls can find an existing key without recompiling
    /// (call.py `if graph in self.jitcodes: return`).
    pub fn skeleton(code_ptr: *const pyre_interpreter::CodeObject) -> Self {
        Self::skeleton_with_w_code(code_ptr, std::ptr::null())
    }

    /// Empty `PyJitCode` slot with the owner `PyCode` already stamped.
    /// `CallControl::get_jitcode` uses this so a Python-code skeleton
    /// carries its wrapper from enqueue, before the drain refill.
    pub fn skeleton_with_w_code(
        code_ptr: *const pyre_interpreter::CodeObject,
        w_code: *const (),
    ) -> Self {
        Self::from_parts(
            std::sync::Arc::new(RuntimeJitCode::default()),
            PyJitCodeMetadata::degenerate(),
            code_ptr,
            false,
            w_code,
        )
    }

    /// Wrap an already-populated runtime `JitCode` core with a degenerate
    /// (identity/empty) `PyJitCodeMetadata`.  For a build-time-extracted
    /// interpreter portal (e.g. jd1's `unpackiterable_portal`) whose
    /// CPython-pc↔jitcode-pc translation tables are degenerate and, on the
    /// jd1 `compile_loop`/resume path, read by no consumer — only
    /// `frame_value_count_at` runs, off the byte stream + `liveness_info`.
    /// Unlike [`skeleton`], the core carries real code so its `-live-`
    /// coordinates decode.
    pub fn from_core_degenerate(
        jitcode: std::sync::Arc<RuntimeJitCode>,
        code_ptr: *const pyre_interpreter::CodeObject,
        has_abort: bool,
    ) -> Self {
        // Codeless helpers bake `abort/>r` / `abort/>i` into `has_abort` once
        // (`assembler.abort()` only sets `abort/`). Python (code-keyed)
        // jitcodes keep the assembler flag: a cold-arm `abort` byte is not
        // a reason to refuse `blackhole_from_resumedata`.
        let has_abort = if code_ptr.is_null() {
            has_abort
                || crate::jitcode_runtime::decoded_ops(jitcode.code.as_slice())
                    .any(|op| op.opname.starts_with("abort"))
        } else {
            has_abort
        };
        Self::from_parts(
            jitcode,
            PyJitCodeMetadata::degenerate(),
            code_ptr,
            has_abort,
            std::ptr::null(),
        )
    }
}

impl PyJitCodeMetadata {
    /// Publish a codewrite-time `(slot, raw GCREF)` table as [`ConstSlotR`]
    /// cells `walk_jitcode_constants_refs` can forward.
    pub fn wrap_const_ref_table(
        table: Vec<(usize, Vec<(u16, i64)>)>,
    ) -> Vec<(usize, Vec<(u16, ConstSlotR)>)> {
        table
            .into_iter()
            .map(|(off, slots)| {
                (
                    off,
                    slots
                        .into_iter()
                        .map(|(slot, raw)| (slot, ConstSlotR::new(raw)))
                        .collect(),
                )
            })
            .collect()
    }

    /// Load the current forwarded addresses from a [`ConstSlotR`] slot list.
    pub fn snapshot_const_ref_slots(slots: &[(u16, ConstSlotR)]) -> Vec<(u16, i64)> {
        slots
            .iter()
            .map(|(slot, cell)| (*slot, cell.get()))
            .collect()
    }

    pub fn inline_call_continuation(&self, jit_pc: usize) -> Option<Option<u16>> {
        self.inline_call_continuations
            .binary_search_by_key(&jit_pc, |&(pc, _)| pc)
            .ok()
            .map(|i| self.inline_call_continuations[i].1)
    }
    /// The identity/empty metadata: all `*_by_jit_pc` translation tables empty,
    /// `portal_frame_reg`/`portal_ec_reg` at the `u16::MAX` sentinel (a real `0`
    /// would alias locals-bank color 0), every scalar zero/false.  Shared by
    /// [`PyJitCode::skeleton`] and [`PyJitCode::from_core_degenerate`].
    pub fn degenerate() -> Self {
        PyJitCodeMetadata {
            forward_py_pc_marker_by_jit_pc: Vec::new(),
            forward_py_pc_pred_by_jit_pc: Vec::new(),
            after_residual_call_resume_marker_by_jit_pc: Vec::new(),
            after_residual_call_resume_pred_by_jit_pc: Vec::new(),
            n_py_instrs: 0,
            block_head_py_by_jit_pc: Vec::new(),
            py_floor_by_jit_pc: Vec::new(),
            py_exact_by_jit_pc: Vec::new(),
            abort_permanent_py_pc_by_jit_pc: Vec::new(),
            merge_entry_by_green: Vec::new(),
            loop_header_by_green: Vec::new(),
            dispatch_switch_pc: None,
            dispatch_head_by_jit_pc: Vec::new(),
            pcdep_by_jit_pc: Vec::new(),
            pcdep_after_pops_by_jit_pc: Vec::new(),
            depth_pred_by_jit_pc: Vec::new(),
            depth_trivia_marker_by_jit_pc: Vec::new(),
            depth_trivia_pred_by_jit_pc: Vec::new(),
            depth_containing_by_jit_pc: Vec::new(),
            pcdep_trivia_marker_by_jit_pc: Vec::new(),
            pcdep_trivia_pred_by_jit_pc: Vec::new(),
            pop_slot_color_by_py_pc: Vec::new(),
            const_ref_trivia_marker_by_jit_pc: Vec::new(),
            const_ref_trivia_pred_by_jit_pc: Vec::new(),
            result_color_trivia_marker_by_jit_pc: Vec::new(),
            result_color_trivia_pred_by_jit_pc: Vec::new(),
            resume_marker_marker_by_jit_pc: Vec::new(),
            resume_marker_pred_by_jit_pc: Vec::new(),
            after_residual_marker_marker_by_jit_pc: Vec::new(),
            after_residual_marker_pred_by_jit_pc: Vec::new(),
            result_color_after_residual_marker_by_jit_pc: Vec::new(),
            result_color_after_residual_pred_by_jit_pc: Vec::new(),
            depth_after_residual_marker_by_jit_pc: Vec::new(),
            depth_after_residual_pred_by_jit_pc: Vec::new(),
            after_residual_fallthrough_py_pc_marker_by_jit_pc: Vec::new(),
            after_residual_fallthrough_py_pc_pred_by_jit_pc: Vec::new(),
            inline_call_continuations: Vec::new(),
            // Encoder/decoder readers in `get_list_of_active_boxes`,
            // `regalloc::external/input_indices`, and
            // `setup_bridge_sym::portal_red_regs_at` sentinel-skip both values
            // together. A real `0` here would alias every locals-bank color 0
            // read and silently substitute `sym.frame` for unrelated
            // locals/stack slots.
            portal_frame_reg: u16::MAX,
            portal_ec_reg: u16::MAX,
            built_as_portal: false,
            stack_base: 0,
            max_stackdepth: 0,
            has_color_map: false,
            const_ref_slots_by_jit_pc: Vec::new(),
            is_drained: false,
        }
    }

    /// True when every instruction-start green shares one dispatch-loop
    /// `jit_merge_point` (`interp_jit.py PyFrame.dispatch`).
    ///
    /// `dispatch_switch_pc` is the assembled `switch` on `next_instr`. A
    /// single-case body has no switch and still maps every green onto the
    /// same head offset in `merge_entry_by_green`.
    pub fn has_shared_dispatch_merge(&self) -> bool {
        if self.dispatch_switch_pc.is_some() {
            return true;
        }
        match self.merge_entry_by_green.split_first() {
            Some((&(_, head), rest)) if !rest.is_empty() => {
                rest.iter().all(|&(_, off)| off == head)
            }
            _ => false,
        }
    }

    /// Whether `jit_pc` lies in the shared dispatch-loop head
    /// ([`Self::dispatch_head_by_jit_pc`]).
    pub fn dispatch_head_contains(&self, jit_pc: usize) -> bool {
        let Ok(jit_pc) = u32::try_from(jit_pc) else {
            return false;
        };
        let i = self
            .dispatch_head_by_jit_pc
            .partition_point(|&(start, _)| start <= jit_pc);
        i > 0 && jit_pc < self.dispatch_head_by_jit_pc[i - 1].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn merge_point_jitcode(n: usize) -> std::sync::Arc<RuntimeJitCode> {
        let mut builder = majit_metainterp::jitcode::JitCodeBuilder::new();
        for _ in 0..n {
            builder.jit_merge_point(0, &[0, 1], &[0], &[], &[], &[1, 2], &[]);
        }
        std::sync::Arc::new(builder.finish())
    }

    #[test]
    fn first_loop_header_merge_point_uses_loop_header_greens() {
        let _test_gil = crate::TestGilGuard::acquire();
        // merge_entry_by_green lists every instruction-start green;
        // loop_header_by_green is the jump_absolute / can_enter_jit subset.
        let jitcode = merge_point_jitcode(3);
        let merge_pcs: Vec<usize> = crate::jitcode_runtime::decoded_ops(jitcode.code.as_slice())
            .filter(|op| op.opname == "jit_merge_point")
            .map(|op| op.pc)
            .collect();
        assert_eq!(merge_pcs.len(), 3);
        let mut metadata = PyJitCodeMetadata::degenerate();
        metadata.merge_entry_by_green = vec![
            (0, merge_pcs[0] as u32),
            (2, merge_pcs[1] as u32),
            (8, merge_pcs[2] as u32),
        ];
        metadata.loop_header_by_green = vec![(8, merge_pcs[2] as u32)];
        let pjc =
            PyJitCode::from_parts(jitcode, metadata, std::ptr::null(), false, std::ptr::null());
        assert_eq!(pjc.first_loop_header_merge_point(), Some(merge_pcs[2]));
        let first_insn = pjc
            .merge_entry_for(2)
            .and_then(|entry| pjc.loop_scan().merge_point_at_or_after(entry));
        assert_eq!(first_insn, Some(merge_pcs[1]));
        assert_ne!(pjc.first_loop_header_merge_point(), first_insn);
        assert!(
            !pjc.metadata.has_shared_dispatch_merge(),
            "distinct merge offsets are not a shared dispatch-loop head"
        );
    }

    #[test]
    fn shared_dispatch_merge_is_one_head_for_every_green() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut metadata = PyJitCodeMetadata::degenerate();
        metadata.merge_entry_by_green = vec![(0, 4), (2, 4), (8, 4)];
        assert!(metadata.has_shared_dispatch_merge());
        metadata.dispatch_switch_pc = Some(12);
        assert!(metadata.has_shared_dispatch_merge());
        metadata.merge_entry_by_green = vec![(0, 4)];
        metadata.dispatch_switch_pc = None;
        assert!(!metadata.has_shared_dispatch_merge());
    }

    #[test]
    fn dispatch_head_ranges_are_half_open() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut metadata = PyJitCodeMetadata::degenerate();
        assert!(!metadata.dispatch_head_contains(0));
        metadata.dispatch_head_by_jit_pc = vec![(27, 116), (2714, 2762)];
        assert!(!metadata.dispatch_head_contains(26));
        assert!(metadata.dispatch_head_contains(27));
        assert!(metadata.dispatch_head_contains(115));
        assert!(!metadata.dispatch_head_contains(116));
        assert!(!metadata.dispatch_head_contains(2713));
        assert!(metadata.dispatch_head_contains(2714));
        assert!(metadata.dispatch_head_contains(2761));
        assert!(!metadata.dispatch_head_contains(2762));
    }

    #[test]
    fn overlay_pcdep_is_exact_marker_or_op_start() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `consume_boxes` / `write_from_resume_data_partial`: leftover
        // interior of `int_sub_jump_if_ovf` must not invert predecessor
        // opcode-entry onto TOS.
        let mut metadata = PyJitCodeMetadata::degenerate();
        metadata.pcdep_trivia_marker_by_jit_pc = vec![(10, vec![(1, 0, 0)])];
        metadata.pcdep_trivia_pred_by_jit_pc = vec![(0, vec![(1, 2, 7)])];
        let pjc = PyJitCode::from_parts(
            merge_point_jitcode(1),
            metadata,
            std::ptr::null(),
            false,
            std::ptr::null(),
        );
        assert_eq!(
            pjc.pcdep_trivia_exact_for_jitcode_pc(10),
            Some(&[(1u8, 0u16, 0u16)][..])
        );
        assert_eq!(
            pjc.pcdep_trivia_exact_for_jitcode_pc(0),
            Some(&[(1u8, 2u16, 7u16)][..])
        );
        assert!(pjc.pcdep_trivia_exact_for_jitcode_pc(4).is_none());
        assert_eq!(
            pjc.pcdep_trivia_for_jitcode_pc(4).as_deref(),
            Some(&[(1u8, 2u16, 7u16)][..])
        );
    }
}
