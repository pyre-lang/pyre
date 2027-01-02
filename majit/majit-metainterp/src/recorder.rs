/// Trace recorder — records IR operations during interpreter execution.
///
/// The recorder is the bridge between the interpreter and the JIT.
/// When tracing is active, every interpreter operation is fed to the
/// recorder, which builds a linear sequence of IR operations (a trace).
///
/// Upstream counterpart: `rpython/jit/metainterp/opencoder.py class Trace`
/// (raw op storage, `record_op`, `cut_point`, `cut_at`, `set_inputargs`).
/// The higher-level `History` wrapper (history.py:714) that creates
/// FrontendOps and provides `record_nospec` / `record_same_as` lives in
/// `history.rs` as `impl TraceCtx`.  Pyre callers reach the recorder via
/// `MetaInterp.history.record*` mirroring
/// `pyjitpl.py+ self.history.record2(...)`.
use crate::compiler_owned::CompilerOwned;
use crate::opencoder::{Box as OcBox, TraceRecordBuffer};
use majit_ir::operand::Operand;
use majit_ir::{
    CompileArena, DescrRef, GcRef, InputArg, InputArgRc, Op, OpCode, OpRc, OpRef, Type, Value,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// Compact stand-in for `history.py FrontendOp` while the live recorder
/// writes `TraceRecordBuffer` bytes. The 240-byte `Op` is materialized
/// once, at `into_parts` / `get_iter`, matching `opencoder.py TraceIterator.next`
/// (`cls()`).
///
/// The slot's index in `Trace.slots` names a specific void op
/// (`record` returns `VoidOp(seq)`). Opcode is the compact all-ops
/// table for `opcode_at` / last-guard walks. `descr` holds a foriter
/// marker stamped after record: a guard's stream descr slot is
/// `rd_resume_position`, so that marker cannot live there.
/// `descr_pos` is the byte offset of that stream slot, so a delayed
/// restamp patches it without walking `_ops`.
#[derive(Clone, Debug)]
struct FrontendSlot {
    opcode: OpCode,
    descr: Option<DescrRef>,
    descr_pos: Option<usize>,
}

/// Dense value-producing FrontendOp table, indexed by box id - prefix
/// (`history.py` `IntFrontendOp` / `RefFrontendOp` / `FloatFrontendOp`).
/// Append-only: [`Trace::cut`] never truncates this vec. Concrete `_res*`
/// lives here. The class of the FrontendOp is `ty`.
#[derive(Clone, Debug)]
struct ValueSlot {
    ty: Type,
    concrete: Cell<Option<Value>>,
    /// `history.py` `FrontendOp.getopnum` — the FrontendOp carries its opnum.
    opcode: OpCode,
    /// `history.py` `RefFrontendOp._heapc_flags` / `_heapc_deps` and
    /// `FrontendOp.position_and_flags & FO_REPLACED_WITH_CONST`.
    heapc: majit_trace::heapcache::HeapcRecord,
    /// The slot is on [`Trace::young_ref_slots`].
    young_listed: Cell<bool>,
    /// The stamped word is a collector object (`gc_owns_object` at stamp).
    /// A raw / interior / stack pointer (`&[T]` slice data) is a Ref in
    /// the kind bank but is not a GCREF; `settle_concrete_ref` must not
    /// treat `classify == None` as "the object died".
    gc_referent: Cell<bool>,
    /// `history.py` `FrontendOp.position_and_flags` — the TAGBOX `_index`
    /// written into the byte stream. Rewound by a cut; a later live box
    /// can reuse this number while this record keeps its box id.
    position: u32,
    /// The operand that names this box (`history.py` `History._make_op`
    /// returns the one `FrontendOp`). Minted on the first
    /// `box_for_operand`; every later call hands out the same `Rc`.
    /// Its stamp follows `concrete`.
    frontend: std::cell::OnceCell<Operand>,
}

impl ValueSlot {
    /// The one operand for this box, stamped with its concrete value.
    fn frontend_operand(&self, box_id: u32, arena: &CompileArena) -> Operand {
        self.frontend
            .get_or_init(|| {
                let operand = Operand::bound_from_opref_in(OpRef::op_typed(box_id, self.ty), arena);
                if let (Some(op), Some(v)) = (operand.bound_op(), self.concrete.get()) {
                    op.set_value(v, arena);
                }
                operand
            })
            .clone()
    }

    /// Write `_resint` / `_resfloat` / `_resref` on the box and on the
    /// operand that names it.
    fn set_concrete(&self, value: Option<Value>, arena: &CompileArena) {
        self.concrete.set(value);
        self.stamp_frontend(arena);
    }

    fn stamp_frontend(&self, arena: &CompileArena) {
        let Some(op) = self.frontend.get().and_then(|operand| operand.bound_op()) else {
            return;
        };
        match self.concrete.get() {
            Some(v) => op.set_value(v, arena),
            None => op.clear_value(),
        }
    }
}

fn value_slot_index(box_id: u32, prefix: u32) -> Option<usize> {
    box_id.checked_sub(prefix).map(|i| i as usize)
}

/// opencoder.py `cut_point()` — RPython 5-tuple
/// `(_pos, _count, _index, len(_snapshot_data), len(_snapshot_array_data))`.
///
/// The byte-stream recorder (`TraceRecordBuffer`) fills in every field
/// from its byte cursor / counter state.  The legacy `Vec<Op>` recorder
/// (`recorder::Trace`, being migrated away) maps `_pos` to
/// the ops-Vec cursor (number of ops currently stored). `_count` mirrors
/// the total number of recorded ops, while `_index` mirrors the number of
/// box-yielding positions (inputargs + non-void ops), matching
/// opencoder.py's split counters even though the legacy `Vec<Op>` recorder
/// still assigns `OpRef` positions in total-op order. Snapshot lens come
/// from the recorder-owned `snapshots` side table.
///
/// `_box_id` is the front-end box-id watermark (`Trace.next_box_id`) at
/// this cut point. [`Trace::cut`] ignores it: a cut rewinds `_index`
/// (position) only, never the box-id counter.
#[derive(Clone, Copy, Debug)]
pub struct TracePosition {
    /// opencoder.py:475 `self._pos` — byte cursor for TRB, ops-Vec cursor
    /// for `recorder::Trace`.
    pub _pos: usize,
    /// opencoder.py:497 `self._count` — total op count (including voids).
    pub _count: u32,
    /// opencoder.py:498 `self._index` — count of box-yielding (non-void)
    /// ops; equals `_count` in `recorder::Trace`.
    pub _index: u32,
    /// opencoder.py `Trace.cut_point` `len(self._snapshot_data)`.
    pub snapshot_data_len: usize,
    /// opencoder.py `Trace.cut_point` `len(self._snapshot_array_data)`.
    pub snapshot_array_data_len: usize,
    /// Front-end box-id watermark (`Trace.next_box_id`). `cut` ignores it.
    pub _box_id: u32,
}

/// Cut-point equality is the opencoder 5-tuple. `_box_id` is a watermark
/// [`Trace::cut`] does not restore, so it is not part of the identity.
impl PartialEq for TracePosition {
    fn eq(&self, other: &Self) -> bool {
        self._pos == other._pos
            && self._count == other._count
            && self._index == other._index
            && self.snapshot_data_len == other.snapshot_data_len
            && self.snapshot_array_data_len == other.snapshot_array_data_len
    }
}

impl Eq for TracePosition {}

impl TracePosition {
    /// Recorded-op index into a materialized `TreeLoop.ops`.
    ///
    /// `opencoder.py cut_point` `_count` is inputargs + recorded ops;
    /// `TreeLoop.ops` is recorded ops only. `_pos` is the byte cursor
    /// in byte mode and must not be used as this index.
    pub fn tree_loop_op_index(&self, num_inputargs: usize) -> usize {
        (self._count as usize).saturating_sub(num_inputargs)
    }

    /// True when this cut point sits after at least one recorded op.
    ///
    /// `compile.py compile_loop` compares `start != (0, 0, 0, 0, 0)`.
    /// The zero tuple is a sentinel, not "byte offset 0": after
    /// `Trace.__init__` the live `_pos` is already `max_num_inputargs`.
    pub fn has_prefix_ops(&self, num_inputargs: usize) -> bool {
        (self._count as usize) > num_inputargs
    }
}

/// opencoder.py Snapshot parity: per-guard snapshot of the interpreter
/// frame state, encoded as tagged references to boxes.
///
/// RPython stores snapshots inline in the trace byte stream
/// (`_snapshot_data` / `_snapshot_array_data`).  The live recorder writes
/// that stream; `Vec<Snapshot>` is rebuilt at compile (`into_tree_loop`)
/// so TreeLoop / resume look snapshots up by `rd_resume_position`.
/// Each snapshot captures the live variables of each frame in the call
/// stack at the guard point.
#[derive(Clone, Debug)]
pub struct Snapshot {
    /// `_snapshot_data` byte offset (`opencoder.py` `create_top_snapshot`).
    /// This is `GuardResOp.rd_resume_position` / `get_snapshot_iter(index)`.
    /// Sequential 0, 1, 2… when captured on the `Vec<Snapshot>` recorder.
    /// `-1` means unset (struct literals / the encoder input).
    pub resume_position: i32,
    /// Frames in the snapshot, outermost first.
    pub frames: Vec<SnapshotFrame>,
    /// Virtualizable box references (tagged).
    pub vable_boxes: Vec<SnapshotTagged>,
    /// VirtualRef box references (tagged).
    pub vref_boxes: Vec<SnapshotTagged>,
}

impl Snapshot {
    /// `Const` ref words and `OpRef::ConstPtr` are table indexes
    /// (`history.py` `ConstPtr`). This snapshot is the holder, so the
    /// walk traces those slots. The index word itself does not move.
    pub fn walk_const_ptr_refs(&mut self, visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
        let trace_tagged =
            |tagged: &SnapshotTagged, visitor: &mut dyn FnMut(&mut majit_ir::GcRef)| match tagged {
                SnapshotTagged::Const(bits, Type::Ref) if *bits != 0 => {
                    majit_ir::const_ptr_table::trace_index(*bits as u32, visitor);
                }
                SnapshotTagged::Box(op, _) => op.trace_const_ptr(visitor),
                _ => {}
            };
        for frame in &self.frames {
            for tagged in &frame.boxes {
                trace_tagged(tagged, visitor);
            }
        }
        for tagged in self.vable_boxes.iter().chain(self.vref_boxes.iter()) {
            trace_tagged(tagged, visitor);
        }
    }

    /// Guard `rd_resume_position` is the `_snapshot_data` byte offset
    /// (`opencoder.py` `create_top_snapshot` / `get_snapshot_iter(index)`),
    /// not a dense `Vec` index. Decode pushes snapshots in increasing
    /// offset order (`decode_captured_snapshots`).
    pub fn by_resume_position(snapshots: &[Snapshot], resume_position: i32) -> Option<&Snapshot> {
        if resume_position < 0 {
            return None;
        }
        snapshots
            .binary_search_by_key(&resume_position, |s| s.resume_position)
            .ok()
            .map(|i| &snapshots[i])
    }
}

/// One frame in a snapshot — corresponds to one MIFrame/JitCode position.
#[derive(Clone, Debug)]
pub struct SnapshotFrame {
    /// Index of the jitcode (or 0 for the root portal).
    pub jitcode_index: u32,
    /// Program counter within the jitcode: the JitCode byte offset, as the
    /// MIFrame's `pc` field is upstream (`pyjitpl.py setposition`). Both
    /// writers stamp a JitCode offset — `build_state_field_snapshot` reads
    /// `MIFrame::pc` directly, and `capture_snapshot_for_last_guard_multi_frame`
    /// takes it from the walker's own `build_framestack_snapshot`. Resume
    /// recovers a Python pc with `resume_py_pc_for_jitcode_word`; the
    /// recorder does not store a copy.
    pub pc: u32,
    /// Tagged references to the live boxes in this frame.
    pub boxes: Vec<SnapshotTagged>,
}

/// opencoder.py _encode trace-snapshot encode parity: tagged reference to a
/// live value at a recorder snapshot site.  The recorder only sees Box
/// (live in deadframe fail_args) and Const (compile-time constant)
/// payloads; TAGVIRTUAL belongs to the resume-numbering layer
/// (resume.py:_number_boxes) and is synthesized later from
/// PtrInfo::is_virtual on the live Box's OpRef.  Keeping a `Virtual`
/// variant here would let a virtual index reach
/// `translate_trace_iter_opref`'s _cache as a Box position, silently
/// remapping it (recorder.rs has no Box at that integer).  The variant
/// is therefore intentionally absent — adding a virtual-tagged source
/// requires a dedicated resume enum, not this snapshot type.
///
/// TAGBOX(n)    → value lives in `fail_args[n]` (deadframe slot n)
/// TAGCONST(v)  → compile-time constant (i64 value)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotTagged {
    /// Value from deadframe fail_args slot.
    /// RPython: InputArgRef/InputArgInt carry type ('r'/'i'/'f') in
    /// the Box class itself. Pyre stores the typed `OpRef` so the
    /// variant tag (InputArg{Int,Float,Ref} / IntOp/FloatOp/RefOp)
    /// reaches `_number_boxes` (resume.py `box.type == 'r' vs
    /// 'i'`). The trailing `Type` is a redundant lockstep slot kept
    /// for callers that need the type without re-deriving it via
    /// `opref.ty()`.
    Box(majit_ir::OpRef, majit_ir::Type),
    /// Compile-time constant value with type.
    /// RPython resume.py getconst: Const boxes carry their type (INT/REF/FLOAT)
    /// for correct TAGINT/TAGCONST encoding in rd_numb.
    /// `Type::Ref` payload is a [`majit_ir::const_ptr_table`] index
    /// (`history.py` `ConstPtr`), not the referent address. Index 0 is null.
    Const(i64, majit_ir::Type),
}

impl SnapshotTagged {
    /// Intern `addr` and store the table index. Null stays 0.
    ///
    /// `opencoder.py` `Trace._encode` / `_cached_const_ptr` encode a
    /// `ConstPtr` as `TAGCONSTPTR` plus an index into `Trace._refs`.
    /// `OpRef` is a Copy word, so the intern table is that `_refs` slot.
    pub fn const_ref(addr: usize) -> Self {
        let index = majit_ir::const_ptr_table::intern(majit_ir::GcRef(addr));
        SnapshotTagged::Const(i64::from(index), majit_ir::Type::Ref)
    }

    /// Current referent. `None` when this is not a ref constant.
    pub fn ref_address(self) -> Option<majit_ir::GcRef> {
        match self {
            SnapshotTagged::Const(index, majit_ir::Type::Ref) => {
                Some(majit_ir::const_ptr_table::resolve(index as u32))
            }
            _ => None,
        }
    }
}

/// `_list_of_boxes_virtualizable` from live `TraceCtx.virtualizable_boxes`
/// without cloning the source list.
pub fn fill_vable_snapshot_from_trace(ctx: &crate::TraceCtx, out: &mut Vec<SnapshotTagged>) {
    let vable_slice: &[OpRef] = ctx.virtualizable_boxes.as_deref().unwrap_or(&[]);
    crate::pyjitpl::dispatch::fill_vable_snapshot_boxes(vable_slice, out);
}

/// `_list_of_boxes` from live `TraceCtx.virtualref_boxes` without cloning
/// the source list.
pub fn fill_vref_snapshot_from_trace(ctx: &crate::TraceCtx, out: &mut Vec<SnapshotTagged>) {
    crate::pyjitpl::dispatch::fill_vref_snapshot_boxes(&ctx.virtualref_boxes, out);
}

/// `MIFrame.parent_snapshot` (`opencoder.py Trace._ensure_parent_resumedata`).
/// The memo contains byte offsets, never untraced GC words. A new recorder
/// or a different enclosing chain cannot reuse another trace's offsets.
#[derive(Default)]
pub struct ParentSnapshotMemo(RefCell<Option<ParentSnapshotPosition>>);

#[derive(Clone)]
struct ParentSnapshotPosition {
    owner: std::rc::Weak<()>,
    previous: Option<i32>,
    coordinate: (u32, u32),
    position: i32,
}

impl Clone for ParentSnapshotMemo {
    fn clone(&self) -> Self {
        Self(RefCell::new(self.0.borrow().clone()))
    }
}

impl ParentSnapshotMemo {
    pub fn invalidate(&self) {
        self.0.borrow_mut().take();
    }
}

/// A live or paused `MIFrame` image, read only when its parent snapshot
/// has not yet been encoded (`MIFrame.get_list_of_active_boxes`).
/// Live boxes remain rooted by their frame while callbacks run; the memo
/// contains only positions in the recorder's traced snapshot storage.
pub trait SnapshotFrameSource {
    type Error;
    fn snapshot_coordinate(&self) -> Result<(u32, u32), Self::Error>;
    fn snapshot_boxes(&self) -> Result<&[OpRef], Self::Error>;
    fn parent_snapshot(&self) -> &ParentSnapshotMemo;
}

impl<F: SnapshotFrameSource + ?Sized> SnapshotFrameSource for &F {
    type Error = F::Error;
    fn snapshot_coordinate(&self) -> Result<(u32, u32), Self::Error> {
        (**self).snapshot_coordinate()
    }
    fn snapshot_boxes(&self) -> Result<&[OpRef], Self::Error> {
        (**self).snapshot_boxes()
    }
    fn parent_snapshot(&self) -> &ParentSnapshotMemo {
        (**self).parent_snapshot()
    }
}

pub struct Trace {
    /// The extra-root walkers enter this struct by address.
    _gc_aliased: majit_ir::GcAliased,
    snapshot_owner: Rc<()>,
    /// Recorded operations. Stored as `Rc<Op>` so a single `Op` identity
    /// flows from the recorder through the `TreeLoop` handoff into the
    /// optimizer (`AbstractValue` object identity).
    ops: CompilerOwned<Vec<OpRc>>,
    /// Input arguments to the trace (live variables at the loop header).
    /// `History.set_inputargs` stores the hole-filtered list: dead fail args
    /// are absent, and each live `InputArg` keeps its original TAGBOX
    /// position (`get_position()`). Stored as `InputArgRc` so the recorder's
    /// `box_args` bridge can resolve a canonical, identity-stable `Operand`
    /// per input arg (`from_bound_inputarg` carries the `Rc<InputArg>`
    /// directly), and the same `Rc<InputArg>` flows through `into_parts` /
    /// `from_oprc` into `TreeLoop.inputargs` unchanged.
    inputargs: CompilerOwned<Vec<InputArgRc>>,
    /// `opencoder.py Trace.__init__(max_num_inputargs)` reserved prefix.
    /// The byte stream's `_start` / `_count` / `_index` baseline; live
    /// `inputargs` may be shorter when a bridge drops dead fail args.
    max_num_inputargs: u32,
    /// Next OpRef index to assign.
    op_count: u32,
    /// opencoder.py `Trace._index`: count of box-yielding positions
    /// (inputargs + non-void ops). Rewound by [`Self::cut`].
    box_count: u32,
    /// Front-end box id counter. Never rewound by [`Self::cut`].
    /// Payload of a value-op `OpRef` (`IntOp` / `RefOp` / `FloatOp`).
    /// Before the first cut this equals [`Self::box_count`].
    next_box_id: u32,
    /// Live box id at each value-op position: index = position - prefix.
    /// Truncated by [`Self::cut`]. Needed because decoded ops are overlaid
    /// with front-end concretes by position (`materialize_ops`); upstream
    /// does not overlay.
    live_boxes: Vec<u32>,
    /// ConstPtr indexes of the op `record_bytes` is encoding.
    ///
    /// The index is not in `slots` until that op returns, and
    /// `_double_ops` can minor-collect while reserving opcode bytes.
    /// `walk_active_trace_refs` traces this list for that window.
    /// `history.py` `ConstPtr` is the box the collector updates; the
    /// list is the holder until the recorded slot takes over.
    live_const_indexes: Vec<u32>,
    /// QuasiImmut descrs named by the op `record_bytes` is encoding.
    ///
    /// `slots` does not hold the descr until the op returns, and
    /// `reserve_ops_bytes` can minor-collect first. `struct` and
    /// `constantfieldbox` (`quasiimmut.py QuasiImmutDescr`) are raw
    /// addresses the slot walk forwards; this list is the holder until
    /// the slot takes over.
    pending_quasi_descrs: Vec<DescrRef>,
    /// Live JIT path: `History.trace` is `opencoder.Trace`. `record_*`
    /// appends bytes and a [`FrontendSlot`]. `into_parts` / `get_iter`
    /// materializes through `ByteTraceIter` (`cls()`). Tests that
    /// construct `Trace::new()` without `metainterp_sd` lazy-attach a
    /// dummy buffer on the first `record_*`.
    trb: Option<Box<TraceRecordBuffer>>,
    slots: Vec<FrontendSlot>,
    /// Value-producing FrontendOps, dense in box id after the inputarg
    /// prefix. Append-only: index = box id - prefix. `OpRef.raw()` for a
    /// front-end value op *is* that box id.
    value_slots: Vec<ValueSlot>,
    /// Per-compile keepalive for the boxes this trace mints; `get_iter_for_optimizer` hands the same arena to the
    /// optimizer. `opencoder.py` boxes are GC objects; this arena is their owner here.
    pub(crate) arena: CompilerOwned<Rc<CompileArena>>,
    /// FrontendOp heapc records for inputargs at positions `0.._start`
    /// (`warmstate.py` `wrap` builds `RefFrontendOp(position, value)`).
    inputarg_heapc: Vec<majit_trace::heapcache::HeapcRecord>,
    /// Box ids of `value_slots` stamped with a `Value::Ref` since the last
    /// minor collection — the `young_objects_with_weakrefs` list of
    /// `incminimark.py`, which `invalidate_young_weakrefs` drains.
    /// Live boxes are forwarded by `walk_active_trace_refs` /
    /// `forward_concrete_ref` (`RefFrontendOp._resref` of a reachable box).
    /// This list settles slots that outlive their box so `materialize_ops`
    /// does not intern a freed address.
    young_ref_slots: RefCell<Vec<u32>>,
    /// InputArg `_index` values stamped with a `Value::Ref` since the last
    /// minor collection. `set_concrete_at` on an InputArg writes `_resref`
    /// on the box (`history.py` `InputArgRef`); that box is not a
    /// `value_slots` entry, so it needs its own young list. An inlined
    /// callee's `self` is this path.
    young_inputarg_positions: RefCell<Vec<u32>>,
    /// Recorded-op `_index` values stamped through the `Op.set_value`
    /// fallback (no `value_slot` for that position). Settled the same
    /// weakref way so a residual does not execute a recycled address.
    young_fallback_positions: RefCell<Vec<u32>>,
    /// Owner-root for a just-stamped `RefFrontendOp._resref` until a live
    /// box walk first observes it (`forward_concrete_ref`).
    ///
    /// history.py `_make_op` returns a FrontendOp Python object; the local
    /// that holds it is a GC root until `registers_r` stores it. `OpRef` is
    /// a Copy index, so the slot's concrete is not a root until then.
    /// Walking every `value_slots` concrete would keep residual CALL
    /// results alive for the whole trace; this pin is only the unpublished
    /// window. Indexed like `value_slots`. Publish on first
    /// `forward_concrete_ref`, not at `set_ref_reg`: a later store can
    /// overwrite the register while a Rust local still holds the OpRef.
    unpublished_resrefs: RefCell<Vec<Option<majit_gc::shadow_stack::OwnerRootGuard>>>,
    /// Dropped before [`Self::const_ptr_indexes`] (declaration order) so the
    /// extra area unregisters while the index list is still valid.
    const_ptr_area: RefCell<Option<majit_gc::shadow_stack::MutatorExtraAreaGuard>>,
    /// `history.py` `ConstPtr` table indexes this recorder still holds.
    /// `record_bytes` borrows `&mut Trace`, so `walk_const_ptr_refs` cannot
    /// visit `const_ptrs` then. This list is a separate extra-area root of
    /// those table slots (`const_ptr_table::trace_index`), the `_refs`
    /// field of a live `opencoder.py` `Trace`.
    const_ptr_indexes: Box<RefCell<Vec<u32>>>,
    /// 256-bit bloom filter over `const_ptr_indexes` so `hold_const_ptr_index`
    /// avoids an O(N) `Vec::contains` scan on fresh constants.
    const_ptr_bloom: [std::cell::Cell<u64>; 4],
    /// 16-slot direct-mapped hit cache over `const_ptr_indexes` (append-only
    /// for the trace's lifetime; 0 = empty) so repeated lookups of hot
    /// constants skip the RefCell borrow and linear scan.
    const_ptr_cache: [std::cell::Cell<u32>; 16],
}

/// TAGBOX position to the live front-end `OpRef`, without borrowing the
/// whole recorder, so a `SnapshotIterator` can hold the snapshot bytes at
/// the same time. The tagged value *is* `_index` (`opencoder.py` `_encode`
/// `tag(TAGBOX, box.get_position())`); the live box at that position is
/// looked up through `live_boxes`.
fn box_index_to_opref_parts(
    inputargs: &[InputArgRc],
    value_slots: &[ValueSlot],
    live_boxes: &[u32],
    box_index: u32,
    max_num_inputargs: u32,
) -> OpRef {
    if let Some(ia) = inputarg_at_position(inputargs, box_index) {
        return OpRef::input_arg_typed(box_index, ia.tp.get());
    }
    let live_i = box_index
        .checked_sub(max_num_inputargs)
        .and_then(|i| live_boxes.get(i as usize).copied())
        .unwrap_or_else(|| panic!("decode snapshot: TAGBOX({box_index}) has no live box"));
    let vs = value_slot_index(live_i, max_num_inputargs)
        .and_then(|i| value_slots.get(i))
        .unwrap_or_else(|| {
            panic!("decode snapshot: TAGBOX({box_index}) live box {live_i} has no value FrontendOp")
        });
    OpRef::op_typed(live_i, vs.ty)
}

/// `opencoder.py` `AbstractResOpOrInputArg.get_position()` on the
/// hole-filtered `History.set_inputargs` list.
fn inputarg_at_position(inputargs: &[InputArgRc], position: u32) -> Option<&InputArgRc> {
    if let Some(ia) = inputargs.get(position as usize)
        && ia.index == position
    {
        return Some(ia);
    }
    inputargs
        .binary_search_by_key(&position, |ia| ia.index)
        .ok()
        .map(|i| &inputargs[i])
}

/// `Trace::untag_snapshot` over already-split const pools.
fn untag_snapshot_pools(
    inputargs: &[InputArgRc],
    value_slots: &[ValueSlot],
    live_boxes: &[u32],
    trb: &TraceRecordBuffer,
    tagged: i64,
) -> SnapshotTagged {
    use crate::opencoder::{TAG_MASK, TAG_SHIFT, TAGBOX, TAGCONSTOTHER, TAGCONSTPTR, TAGINT};
    let tag = (tagged & TAG_MASK as i64) as u8;
    let v = tagged >> TAG_SHIFT;
    match tag {
        TAGBOX => {
            debug_assert!(v >= 0, "TAGBOX value must be non-negative, got {v}");
            let opref = box_index_to_opref_parts(
                inputargs,
                value_slots,
                live_boxes,
                v as u32,
                trb.max_num_inputargs,
            );
            SnapshotTagged::Box(opref, opref.ty().unwrap_or(Type::Int))
        }
        TAGINT => SnapshotTagged::Const(v, Type::Int),
        TAGCONSTPTR => SnapshotTagged::const_ref(trb.current_ref(v as usize) as usize),
        TAGCONSTOTHER => {
            let pool_idx = (v >> 1) as usize;
            if v & 1 != 0 {
                SnapshotTagged::Const(trb._floats[pool_idx] as i64, Type::Float)
            } else {
                SnapshotTagged::Const(trb._bigints[pool_idx], Type::Int)
            }
        }
        other => panic!("decode snapshot: unknown tag {other}"),
    }
}

/// Untag one snapshot word into the prepare cache's namespace.
///
/// `opencoder.py SnapshotIterator._untag` for TAGBOX is
/// `TraceIterator._get(v)`: one `_cache[i]` lookup, the box object
/// itself. Constants go through the tagged pools (`ConstInt` /
/// `ConstPtr` / `_floats` / `_bigints`) with no cache.
fn snapshot_box_from_tagged<'c>(
    tagged: i64,
    inputargs: &[InputArgRc],
    value_slots: &[ValueSlot],
    trb: &TraceRecordBuffer,
    unique_cache: &'c [Option<Operand>],
) -> (crate::resume::SnapshotBox, Option<&'c Operand>) {
    use crate::opencoder::{TAG_MASK, TAG_SHIFT, TAGBOX, TAGCONSTPTR};
    let tag = (tagged & TAG_MASK as i64) as u8;
    if tag == TAGBOX {
        let v = tagged >> TAG_SHIFT;
        debug_assert!(v >= 0, "TAGBOX value must be non-negative, got {v}");
        let cached = unique_cache
            .get(v as usize)
            .and_then(|slot| slot.as_ref())
            .unwrap_or_else(|| {
                panic!(
                    "snapshot_box_from_tagged: TraceIterator._get({v}) is None (cache_len={})",
                    unique_cache.len(),
                )
            });
        return (
            crate::resume::SnapshotBox {
                opref: cached.to_opref(),
                cached: Some(cached.clone()),
                const_gcref: None,
            },
            Some(cached),
        );
    }
    // SnapshotIterator._untag TAGCONSTPTR: ConstPtr(trace._refs[v]), no intern.
    if tag == TAGCONSTPTR {
        let v = tagged >> TAG_SHIFT;
        let addr = trb.current_ref(v as usize);
        return (
            crate::resume::SnapshotBox {
                opref: OpRef::NONE,
                cached: None,
                const_gcref: Some(GcRef(addr as usize)),
            },
            None,
        );
    }
    let decoded = untag_snapshot_pools(inputargs, value_slots, &[], trb, tagged);
    let snap_box = crate::pyjitpl::snapshot_tagged_to_box(&decoded);
    (snap_box, None)
}

/// One byte-mode bridge's resume source.
///
/// `ResumeDataLoopMemo.number` walks `Trace.get_snapshot_iter` when a guard
/// is numbered. This holds that buffer plus the prepare-time cache that
/// rewrites recording `OpRef`s into the optimizer's `_fresh` namespace.
/// A guard the optimizer never emits never builds its box vectors.
///
/// `recorder` stays valid while `MetaInterp.tracing` owns the `Trace`.
/// Dropping `OptContext` at the end of the compile drops this value
/// without reading the pointer.
pub(crate) struct ByteBridgeResume {
    recorder: *const Trace,
    unique_cache: Vec<Option<Operand>>,
}

impl ByteBridgeResume {
    pub(crate) fn from_recorder(recorder: &Trace, unique_cache: Vec<Option<Operand>>) -> Self {
        Self {
            recorder: recorder as *const Trace,
            unique_cache,
        }
    }

    pub(crate) fn unique_cache(&self) -> &[Option<Operand>] {
        &self.unique_cache
    }

    /// Highest position a numbered snapshot box can resolve to: every
    /// TAGBOX goes through `unique_cache`.
    pub(crate) fn max_box_position(&self) -> Option<u32> {
        self.unique_cache
            .iter()
            .flatten()
            .map(|operand| operand.to_opref())
            .filter(|opref| !opref.is_none() && !opref.is_constant())
            .map(|opref| opref.raw())
            .max()
    }

    pub(crate) fn contains(&self, resume_pos: i32) -> bool {
        if resume_pos < 0 {
            return false;
        }
        // resume.py `ResumeDataVirtualAdder.finish` always calls
        // `trace.get_snapshot_iter(rd_resume_position)`. That index is a
        // byte offset into `_snapshot_data` (`opencoder.py
        // TraceIterator.next`). A live guard's current descr slot is not
        // the only valid start: a superseded capture at an earlier offset
        // is still a `get_snapshot_iter` argument.
        let rec = unsafe { &*self.recorder };
        rec.trb
            .as_ref()
            .is_some_and(|trb| (resume_pos as usize) < trb._snapshot_data.len())
    }

    pub(crate) fn number_guard(
        &self,
        memo: &mut crate::resume::ResumeDataLoopMemo,
        env: &dyn crate::resume::BoxEnv,
        resume_pos: i32,
        minimum_virtualizable_size: i64,
    ) -> Result<crate::resume::NumberingState, crate::resume::TagOverflow> {
        let rec = unsafe { &*self.recorder };
        rec.number_byte_snapshot(
            resume_pos,
            &self.unique_cache,
            memo,
            env,
            minimum_virtualizable_size,
        )
    }
}

impl Trace {
    /// Create a new, empty trace recorder.
    ///
    /// opencoder.py Trace.__init__ — trace_limit is enforced at the
    /// MetaInterp / TraceCtx level by consulting warmstate.trace_limit,
    /// not stored on the recorder. The first `record_*` attaches a
    /// `TraceRecordBuffer` (`ensure_byte_buffer`); `record_input_arg`
    /// must run before that attach.
    pub fn new() -> Self {
        Trace {
            _gc_aliased: majit_ir::GcAliased::new(),
            snapshot_owner: Rc::new(()),
            ops: Vec::new().into(),
            inputargs: Vec::new().into(),
            max_num_inputargs: 0,
            op_count: 0,
            box_count: 0,
            next_box_id: 0,
            live_boxes: Vec::new(),
            live_const_indexes: Vec::new(),
            pending_quasi_descrs: Vec::new(),
            trb: None,
            slots: Vec::new(),
            value_slots: Vec::new(),
            arena: CompileArena::new().into(),
            inputarg_heapc: Vec::new(),
            young_ref_slots: RefCell::new(Vec::new()),
            young_inputarg_positions: RefCell::new(Vec::new()),
            young_fallback_positions: RefCell::new(Vec::new()),
            unpublished_resrefs: RefCell::new(Vec::new()),
            const_ptr_area: RefCell::new(None),
            const_ptr_indexes: Box::new(RefCell::new(Vec::new())),
            const_ptr_bloom: [const { std::cell::Cell::new(0u64) }; 4],
            const_ptr_cache: [const { std::cell::Cell::new(0u32) }; 16],
        }
    }

    /// Pre-reserve `inputargs` and `inputarg_heapc` for `additional` upcoming
    /// `record_input_arg` calls.
    pub fn reserve_inputargs(&mut self, additional: usize) {
        self.inputargs.reserve(additional);
        self.inputarg_heapc.reserve(additional);
    }

    /// Create a trace recorder pre-configured for retracing from a guard.
    ///
    /// The recorder starts with `num_inputs` int-typed input args,
    /// matching the guard's fail_args.
    pub fn with_num_inputs(num_inputs: usize) -> Self {
        Self::with_input_types(&vec![Type::Int; num_inputs])
    }

    /// Create a trace recorder pre-configured for retracing from a guard
    /// with explicit input arg types.
    pub fn with_input_types(input_types: &[Type]) -> Self {
        let mut recorder = Self::new();
        recorder.reserve_inputargs(input_types.len());
        for tp in input_types {
            recorder.record_input_arg(*tp);
        }
        recorder
    }

    /// Reserve the full guard failarg coordinate space while storing only
    /// live `InputArg`s, each keeping its original `get_position()`.
    /// `opencoder.py Trace.__init__(max_num_inputargs)` still reserves the
    /// dense prefix; dead fail args are simply absent from `inputargs`
    /// (`History.set_inputargs`).
    pub fn with_input_layout(input_types: &[Type], live_inputs: &[bool]) -> Self {
        assert_eq!(input_types.len(), live_inputs.len());
        let mut recorder = Self::new();
        recorder.reserve_inputargs(input_types.len());
        for (&tp, &live) in input_types.iter().zip(live_inputs.iter()) {
            if live {
                recorder.record_input_arg(tp);
            } else {
                recorder
                    .inputarg_heapc
                    .push(majit_trace::heapcache::HeapcRecord::default());
                recorder.max_num_inputargs += 1;
                recorder.op_count += 1;
                recorder.box_count += 1;
                recorder.next_box_id += 1;
            }
        }
        recorder
    }

    /// Attach `opencoder.Trace` as the live storage. `History.__init__`
    /// (`history.py`) builds that buffer with `metainterp_sd` once the
    /// inputarg cap is known — after `initialize_virtualizable` has
    /// appended every vable box (`pyjitpl.py create_empty_history`).
    /// Existing inputargs are replayed into the buffer and later
    /// `record_*` calls write bytes instead of `Rc<Op>`.
    pub fn attach_byte_buffer(
        &mut self,
        metainterp_sd: std::sync::Arc<crate::MetaInterpStaticData>,
    ) {
        if self.trb.is_some() || !self.ops.is_empty() || !self.slots.is_empty() {
            return;
        }
        let n = self.max_num_inputargs;
        let mut trb = TraceRecordBuffer::new(n, metainterp_sd);
        let mut inputargs = Vec::with_capacity(self.inputargs.len());
        inputargs.extend(
            self.inputargs
                .iter()
                .map(|ia| InputArg::from_type(ia.tp.get(), ia.index)),
        );
        trb.set_inputargs(inputargs);
        self.trb = Some(Box::new(trb));
        self.attach_const_ptr_roots();
    }

    fn byte_mode(&self) -> bool {
        self.trb.is_some()
    }

    /// Attach a dummy `opencoder.Trace` so `record_*` always writes
    /// bytes. Production attaches with the live `metainterp_sd` after
    /// every inputarg exists (`create_empty_history`). Tests that
    /// built `Trace::new()` without that sd get this buffer on the
    /// first recorded op (`history.py` `History.__init__`).
    fn ensure_byte_buffer(&mut self) {
        if self.trb.is_none() {
            self.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        }
    }

    pub fn has_byte_buffer(&self) -> bool {
        self.trb.is_some()
    }

    /// `history.py History.trace_tag_overflow` — `opencoder.py Trace.tag_overflow`.
    pub fn tag_overflow(&self) -> bool {
        self.trb.as_ref().is_some_and(|trb| trb.tag_overflow)
    }

    /// opencoder.py `Trace.tracing_done` — `compile.py compile_trace`
    /// calls this before `optimize_trace`. A tag overflow becomes
    /// `SwitchToBlackhole(ABORT_TOO_LONG)`.
    pub fn tracing_done(&mut self) -> Result<(), crate::pyjitpl::AbortReason> {
        if let Some(trb) = self.trb.as_mut() {
            return trb.tracing_done();
        }
        Ok(())
    }

    /// `opencoder.py append_int` of a value outside `[MIN_VALUE, MAX_VALUE]`.
    /// Sets `tag_overflow`; the next `tracing_done` is `ABORT_TOO_LONG`.
    #[cfg(test)]
    pub(crate) fn append_out_of_range_int(&mut self) {
        let trb = self
            .trb
            .as_mut()
            .expect("append_out_of_range_int requires opencoder.Trace");
        trb.append_int(i64::MAX);
    }

    /// Count of live captured snapshots: guards in the current op
    /// stream whose descr slot is a `_snapshot_data` offset.
    pub fn snapshot_offset_count(&self) -> usize {
        self.captured_resume_positions().len()
    }

    pub(crate) fn captured_resume_positions(&self) -> Vec<usize> {
        let Some(trb) = self.trb.as_ref() else {
            return Vec::new();
        };
        let data_len = trb._snapshot_data.len();
        let mut out = Vec::new();
        for slot in &self.slots {
            let Some(p) = slot.descr_pos else {
                continue;
            };
            let (idx, _) = crate::opencoder::decode_varint_signed(trb.ops_bytes(), p);
            if idx >= 0 {
                let u = idx as usize;
                if u < data_len && out.last().copied() != Some(u) {
                    out.push(u);
                }
            }
        }
        out
    }

    pub(crate) fn captured_frame_count_from_positions(&self, positions: &[usize]) -> usize {
        let Some(trb) = self.trb.as_ref() else {
            return 0;
        };
        let mut n = 0;
        for &offset in positions {
            n += trb.get_snapshot_iter(offset).framestack.len();
        }
        n
    }

    pub fn captured_frame_count(&self) -> usize {
        self.captured_frame_count_from_positions(&self.captured_resume_positions())
    }

    fn encode_jitcode_index(idx: u32) -> i64 {
        i64::from(idx)
    }

    pub(crate) fn decode_jitcode_index(idx: i64) -> u32 {
        idx as u32
    }

    #[inline]
    fn snapshot_tagged_to_box_parts(
        value_slots: &[ValueSlot],
        live_boxes: &[u32],
        prefix: u32,
        tagged: SnapshotTagged,
    ) -> OcBox {
        match tagged {
            SnapshotTagged::Const(v, Type::Int) => OcBox::ConstInt(v),
            SnapshotTagged::Const(v, Type::Float) => OcBox::ConstFloat(v as u64),
            SnapshotTagged::Const(v, Type::Ref) => OcBox::ConstPtrIndexed(v as u32),
            SnapshotTagged::Const(_, Type::Void) => {
                panic!("encode snapshot: Const Void is not a tagged value")
            }
            SnapshotTagged::Box(r, _) => Self::arg_to_box_parts(value_slots, live_boxes, prefix, r),
        }
    }

    pub(crate) fn untag_snapshot(&self, tagged: i64) -> SnapshotTagged {
        use crate::opencoder::{TAG_MASK, TAG_SHIFT, TAGBOX};
        let tag = (tagged & TAG_MASK as i64) as u8;
        if tag == TAGBOX {
            let v = tagged >> TAG_SHIFT;
            debug_assert!(v >= 0, "TAGBOX value must be non-negative, got {v}");
            let opref = self.live_opref_at(v as u32);
            return SnapshotTagged::Box(opref, opref.ty().unwrap_or(Type::Int));
        }
        let trb = self.trb.as_ref().expect("untag_snapshot requires TRB");
        untag_snapshot_pools(
            &self.inputargs,
            &self.value_slots,
            &self.live_boxes,
            trb,
            tagged,
        )
    }

    /// Translate a decoded snapshot box into the optimizer's position
    /// namespace (`FrontendOp.get_position`). InputArgs already carry
    /// position; a value op is reminted as `op_typed(position, ty)`.
    pub(crate) fn snapshot_tagged_for_optimizer(&self, tagged: SnapshotTagged) -> SnapshotTagged {
        match tagged {
            SnapshotTagged::Box(r, tp) if !r.is_none() && !r.is_constant() && !r.is_input_arg() => {
                let pos = self.position_of(r);
                SnapshotTagged::Box(OpRef::op_typed(pos, tp), tp)
            }
            other => other,
        }
    }

    /// `ResumeDataLoopMemo.number` for one captured snapshot.
    ///
    /// `resume_pos` is the `_snapshot_data` byte offset
    /// (`opencoder.py` `get_snapshot_iter(index)`). TAGBOX is `_index`
    /// and resolves through the prepare `_cache`, matching
    /// `opencoder.py` `SnapshotIterator._untag`.
    fn number_byte_snapshot(
        &self,
        resume_pos: i32,
        unique_cache: &[Option<Operand>],
        memo: &mut crate::resume::ResumeDataLoopMemo,
        env: &dyn crate::resume::BoxEnv,
        minimum_virtualizable_size: i64,
    ) -> Result<crate::resume::NumberingState, crate::resume::TagOverflow> {
        use crate::opencoder::SnapshotIterator;

        let offset = resume_pos as usize;
        let inputargs = self.inputargs.as_slice();
        let value_slots = self.value_slots.as_slice();
        let trb = self
            .trb
            .as_ref()
            .expect("number_byte_snapshot requires TraceRecordBuffer");
        let it = SnapshotIterator::new(&trb._snapshot_data, &trb._snapshot_array_data, offset);
        memo.number_from_snapshot_iter(
            &it,
            |tagged| snapshot_box_from_tagged(tagged, inputargs, value_slots, trb, unique_cache),
            env,
            minimum_virtualizable_size,
        )
    }

    /// `_list_of_boxes` from tagged snapshot values, encoding each box
    /// into `_snapshot_array_data` the way `opencoder.py _add_box_to_storage`
    /// does — no intermediate `Vec<i64>`.
    ///
    /// Hold `ConstPtr` indexes with `hold_tagged_const_indexes` across
    /// `new_array` / `_encode`. Resolve each box after the previous encode
    /// via `snapshot_tagged_to_box_parts` (`Const(v, Ref)` as
    /// `ConstPtrIndexed`, `Box(r, _)` through `arg_to_box_parts`), matching
    /// `record_bytes`.
    fn write_tagged_array(&mut self, boxes: &[SnapshotTagged]) -> i64 {
        let held = self.hold_tagged_const_indexes(boxes);
        let res = self.write_tagged_array_held(boxes);
        self.release_const_indexes(held);
        res
    }

    /// [`Self::write_tagged_array`] when the caller already holds `boxes`'s
    /// `ConstPtr` indexes in `live_const_indexes`.
    fn write_tagged_array_held(&mut self, boxes: &[SnapshotTagged]) -> i64 {
        let prefix = self.box_prefix();
        let value_slots = &self.value_slots;
        let live_boxes = &self.live_boxes;
        let trb = self
            .trb
            .as_mut()
            .expect("write_tagged_array requires attach_byte_buffer");
        let res = trb.new_array(boxes.len());
        for &tagged in boxes {
            let b = Self::snapshot_tagged_to_box_parts(value_slots, live_boxes, prefix, tagged);
            trb._add_box_to_storage_box(b);
        }
        res
    }

    /// `opencoder.py` `new_array` + `_add_box_to_storage` per active box
    /// (`get_list_of_active_boxes`).
    fn write_opref_array(&mut self, boxes: &[OpRef]) -> i64 {
        let prefix = self.box_prefix();
        let value_slots = &self.value_slots;
        let live_boxes = &self.live_boxes;
        let trb = self
            .trb
            .as_mut()
            .expect("write_opref_array requires attach_byte_buffer");
        let res = trb.new_array(boxes.len());
        for &r in boxes {
            let b = Self::arg_to_box_parts(value_slots, live_boxes, prefix, r);
            trb._add_box_to_storage_box(b);
        }
        res
    }

    /// `opencoder.py` `_total_snapshots` + vable/vref appends + `_encode_snapshot`
    /// after the three box arrays are already in `_snapshot_array_data`.
    fn finish_encode_top_snapshot(
        &mut self,
        vable_array: i64,
        vref_array: i64,
        jitcode: i64,
        pc: i64,
        array: i64,
        is_last: bool,
    ) -> i64 {
        let trb = self
            .trb
            .as_mut()
            .expect("encode_captured_snapshot requires attach_byte_buffer");
        trb._total_snapshots += 1;
        let s = trb._snapshot_data.len() as i64;
        trb.append_snapshot_data_int(vable_array);
        trb.append_snapshot_data_int(vref_array);
        trb._encode_snapshot(jitcode, pc, array, is_last);
        s
    }

    /// Single-frame `opencoder.py Trace.create_top_snapshot` from live
    /// `OpRef`s (`get_list_of_active_boxes`).
    pub fn encode_top_snapshot_from_oprefs(
        &mut self,
        active: &[OpRef],
        jitcode_index: u32,
        pc: u32,
        vable_boxes: &[SnapshotTagged],
        vref_boxes: &[SnapshotTagged],
    ) -> i32 {
        self.encode_snapshot_from_oprefs(&[(jitcode_index, pc, 0, active)], vable_boxes, vref_boxes)
    }

    /// `opencoder.py Trace.capture_resumedata`: encode the live frame boxes
    /// directly, as `create_top_snapshot` and `create_snapshot` do. The third
    /// tuple member is the embedding interpreter's coordinate, not part of
    /// the JitCode snapshot encoding.
    pub fn encode_snapshot_from_oprefs(
        &mut self,
        frames: &[(u32, u32, u32, &[OpRef])],
        vable_boxes: &[SnapshotTagged],
        vref_boxes: &[SnapshotTagged],
    ) -> i32 {
        let Some(last) = frames.len().checked_sub(1) else {
            return self.encode_captured_snapshot(&Snapshot {
                resume_position: -1,
                frames: Vec::new(),
                vable_boxes: vable_boxes.to_vec(),
                vref_boxes: vref_boxes.to_vec(),
            });
        };
        let patch_last = self.last_guard_has_descr_placeholder();
        let held = self.live_const_indexes.len();
        for &(_, _, _, active) in frames {
            self.hold_const_indexes(active);
        }
        self.hold_tagged_const_indexes(vable_boxes);
        self.hold_tagged_const_indexes(vref_boxes);
        let (jitcode_index, pc, _, active) = frames[last];
        let array = self.write_opref_array(active);
        let vable_array = self.write_tagged_array_held(vable_boxes);
        let vref_array = self.write_tagged_array_held(vref_boxes);
        let s = self.finish_encode_top_snapshot(
            vable_array,
            vref_array,
            Self::encode_jitcode_index(jitcode_index),
            i64::from(pc),
            array,
            last == 0,
        );
        for i in (0..last).rev() {
            let (jitcode_index, pc, _, active) = frames[i];
            let array = self.write_opref_array(active);
            self.trb
                .as_mut()
                .expect("encode_snapshot_from_oprefs requires attach_byte_buffer")
                .create_snapshot(
                    Self::encode_jitcode_index(jitcode_index),
                    i64::from(pc),
                    array,
                    i == 0,
                );
        }
        if patch_last {
            self.trb
                .as_mut()
                .expect("encode_snapshot_from_oprefs requires attach_byte_buffer")
                .patch_last_guard_descr_slot(s);
        }
        self.release_const_indexes(held);
        s as i32
    }

    /// `Trace._ensure_parent_resumedata`: a paused caller's node and its
    /// enclosing chain are shared by all subsequent callee guards. Encode
    /// parents outermost-first so the memo also checks the enclosing node.
    pub fn encode_snapshot_from_frames<F: SnapshotFrameSource>(
        &mut self,
        frames: &[F],
        vable_boxes: &[SnapshotTagged],
        vref_boxes: &[SnapshotTagged],
    ) -> Result<i32, F::Error> {
        let Some((top, parents)) = frames.split_last() else {
            return Ok(self.encode_snapshot_from_oprefs(&[], vable_boxes, vref_boxes));
        };
        let coordinate = top.snapshot_coordinate()?;
        let active = top.snapshot_boxes()?;
        let patch_last = self.last_guard_has_descr_placeholder();
        let held = self.hold_const_indexes(active);
        self.hold_tagged_const_indexes(vable_boxes);
        self.hold_tagged_const_indexes(vref_boxes);
        let result = (|| {
            let mut previous = None;
            let mut pending = Vec::new();
            for parent in parents {
                let coordinate = parent.snapshot_coordinate()?;
                let cached = if pending.is_empty() {
                    parent
                        .parent_snapshot()
                        .0
                        .borrow()
                        .as_ref()
                        .and_then(|memo| {
                            (memo.owner.as_ptr() == Rc::as_ptr(&self.snapshot_owner)
                                && memo.previous == previous
                                && memo.coordinate == coordinate)
                                .then_some(memo.position)
                        })
                } else {
                    None
                };
                if let Some(position) = cached {
                    previous = Some(position);
                    continue;
                }
                let active = parent.snapshot_boxes()?;
                self.hold_const_indexes(active);
                pending.push((parent, coordinate, active));
            }
            // `Trace._ensure_parent_resumedata` keeps every frame's boxes
            // alive while snapshot arrays grow. Pin all new ConstPtr indexes
            // before encoding any array; cached nodes already own theirs.
            for (parent, coordinate, active) in pending {
                let array = self.write_opref_array(active);
                let trb = self
                    .trb
                    .as_mut()
                    .expect("parent snapshot requires byte buffer");
                trb._total_snapshots += 1;
                let position = trb._encode_snapshot(
                    Self::encode_jitcode_index(coordinate.0),
                    i64::from(coordinate.1),
                    array,
                    previous.is_none(),
                ) as i32;
                if let Some(previous) = previous {
                    trb.snapshot_add_prev(previous);
                }
                *parent.parent_snapshot().0.borrow_mut() = Some(ParentSnapshotPosition {
                    owner: Rc::downgrade(&self.snapshot_owner),
                    previous,
                    coordinate,
                    position,
                });
                previous = Some(position);
            }
            let array = self.write_opref_array(active);
            let vable_array = self.write_tagged_array(vable_boxes);
            let vref_array = self.write_tagged_array(vref_boxes);
            let position = self.finish_encode_top_snapshot(
                vable_array,
                vref_array,
                Self::encode_jitcode_index(coordinate.0),
                i64::from(coordinate.1),
                array,
                previous.is_none(),
            );
            if let Some(previous) = previous {
                self.trb.as_mut().unwrap().snapshot_add_prev(previous);
            }
            if patch_last {
                self.trb
                    .as_mut()
                    .unwrap()
                    .patch_last_guard_descr_slot(position);
            }
            Ok(position as i32)
        })();
        self.release_const_indexes(held);
        result
    }

    /// `opencoder.py create_top_snapshot` / `create_snapshot` from a
    /// structured `Snapshot`. Returns the `_snapshot_data` byte offset
    /// (`create_top_snapshot`); that offset is `rd_resume_position`.
    pub fn encode_captured_snapshot(&mut self, snapshot: &Snapshot) -> i32 {
        // `create_top_snapshot` patches the last op's descr slot when that
        // op is the guard just recorded (`opencoder.py` `_pos -= 2`).
        // A later non-guard must not be rewritten as if it were the
        // placeholder; delayed restamp walks the named guard instead.
        let patch_last = self.last_guard_has_descr_placeholder();
        let offset = if snapshot.frames.is_empty() {
            let empty_array = self.write_tagged_array(&[]);
            let vable_array = self.write_tagged_array(&snapshot.vable_boxes);
            let vref_array = self.write_tagged_array(&snapshot.vref_boxes);
            let trb = self
                .trb
                .as_mut()
                .expect("encode_captured_snapshot requires attach_byte_buffer");
            trb._total_snapshots += 1;
            let s = trb._snapshot_data.len() as i64;
            trb.append_snapshot_data_int(vable_array);
            trb.append_snapshot_data_int(vref_array);
            trb._encode_snapshot(-1, 0, empty_array, true);
            s
        } else {
            let last = snapshot.frames.len() - 1;
            let array = self.write_tagged_array(&snapshot.frames[last].boxes);
            let vable_array = self.write_tagged_array(&snapshot.vable_boxes);
            let vref_array = self.write_tagged_array(&snapshot.vref_boxes);
            let jitcode = Self::encode_jitcode_index(snapshot.frames[last].jitcode_index);
            let pc = i64::from(snapshot.frames[last].pc);
            let is_last = snapshot.frames.len() == 1;
            let s = self.finish_encode_top_snapshot(
                vable_array,
                vref_array,
                jitcode,
                pc,
                array,
                is_last,
            );
            for i in (0..last).rev() {
                let array = self.write_tagged_array(&snapshot.frames[i].boxes);
                let jitcode = Self::encode_jitcode_index(snapshot.frames[i].jitcode_index);
                let pc = i64::from(snapshot.frames[i].pc);
                self.trb
                    .as_mut()
                    .expect("encode_captured_snapshot requires attach_byte_buffer")
                    .create_snapshot(jitcode, pc, array, i == 0);
            }
            s
        };
        if patch_last {
            self.trb
                .as_mut()
                .expect("encode_captured_snapshot requires attach_byte_buffer")
                .patch_last_guard_descr_slot(offset);
        }
        offset as i32
    }

    fn last_recorded_is_guard(&self) -> bool {
        // Byte mode keeps recording into `slots` after
        // `materialize_into_ops`; `ops` is then a stale copy and must
        // not decide whether the live last op is a guard
        // (`create_top_snapshot` / `patch_last_guard_descr_slot`).
        if self.byte_mode() {
            self.slots.last().is_some_and(|slot| slot.opcode.is_guard())
        } else {
            self.ops.last().is_some_and(|op| op.opcode.is_guard())
        }
    }

    /// `create_top_snapshot` rewinds the last op's descr slot only while
    /// that op is the guard just recorded with `descr=None`
    /// (`pyjitpl.py` `generate_guard` / `opencoder.py` `_op_end`).
    fn last_guard_has_descr_placeholder(&self) -> bool {
        self.last_recorded_is_guard()
            && self
                .trb
                .as_ref()
                .is_some_and(|trb| trb.last_descr_slot_is_placeholder())
    }

    /// opencoder.py `Trace.capture_resumedata(framestack, ...)`.
    /// Writes `_snapshot_data` from the live framestack — no
    /// `Vec<Snapshot>` / `SnapshotTagged` on the record path.
    pub fn capture_resumedata_from_framestack(
        &mut self,
        framestack: &mut [crate::pyjitpl::MIFrame],
        virtualizable_boxes: &[OpRef],
        virtualref_boxes: &[(OpRef, usize)],
        after_residual_call: bool,
        op_live: u8,
        all_liveness: &[u8],
    ) -> i32 {
        // `create_top_snapshot` patches the guard's trailing descr slot
        // (`opencoder.py`) only while that guard is still last and the
        // slot is the 0-placeholder `record_op(..., descr=None)` wrote.
        let last_is_guard = self.last_guard_has_descr_placeholder();
        // opencoder.py Trace.create_top_snapshot encodes the existing box
        // lists directly. Front-end value OpRefs are translated to
        // `_index` through `position_of` (`FrontendOp.get_position`).
        let prefix = self.box_prefix();
        let value_slots: &[ValueSlot] = &self.value_slots;
        let live_boxes: &[u32] = &self.live_boxes;
        let vable = virtualizable_boxes
            .iter()
            .map(|r| Self::arg_to_box_parts(value_slots, live_boxes, prefix, *r));
        let vref = virtualref_boxes
            .iter()
            .map(|(r, _)| Self::arg_to_box_parts(value_slots, live_boxes, prefix, *r));
        let box_position = |r: OpRef| Self::position_of_parts(value_slots, live_boxes, prefix, r);
        // The byte buffer stays in `self.trb` while it encodes: the GC walk
        // reaches `_refs` through it.
        let trb = self
            .trb
            .as_mut()
            .expect("capture_resumedata_from_framestack requires attach_byte_buffer");
        let offset = trb.capture_resumedata_mapped(
            framestack,
            vable,
            vref,
            /* clear_result_register */ true,
            op_live,
            all_liveness,
            after_residual_call,
            last_is_guard,
            &box_position,
        );
        offset as i32
    }

    /// Visit opencoder.py SnapshotIterator views of the captured byte stream.
    /// Walks guards that carry a resume position (`get_snapshot_iter(index)`).
    pub(crate) fn for_each_captured_snapshot_arrays(
        &self,
        mut f: impl FnMut(usize, &crate::opencoder::SnapshotIterator<'_>),
    ) -> bool {
        let Some(trb) = self.trb.as_ref() else {
            return false;
        };
        for offset in self.captured_resume_positions() {
            let it = trb.get_snapshot_iter(offset);
            f(offset, &it);
        }
        true
    }

    /// Rebuild `Vec<Snapshot>` from `_snapshot_data` for each live guard
    /// that carries a resume position.
    pub fn decode_captured_snapshots(&self) -> Option<Vec<Snapshot>> {
        let trb = self.trb.as_ref()?;
        let mut offsets = self.captured_resume_positions();
        if offsets.is_empty() && !trb._snapshot_data.is_empty() {
            offsets.push(0);
        }
        let mut out = Vec::with_capacity(offsets.len());
        for offset in offsets {
            // opencoder.py SnapshotIterator keeps box arrays as iterators.
            // Decode directly into the consumer's snapshot, without copying
            // every tagged array to a temporary buffer first.
            let it = trb.get_snapshot_iter(offset);
            let frames = it
                .framestack
                .iter()
                .copied()
                .map(|snap_idx| {
                    let (jc, pc) = it.unpack_jitcode_pc(snap_idx);
                    SnapshotFrame {
                        jitcode_index: Self::decode_jitcode_index(jc),
                        pc: pc as u32,
                        boxes: it
                            .iter_array(snap_idx)
                            .map(|t| self.untag_snapshot(t))
                            .collect(),
                    }
                })
                .collect();
            out.push(Snapshot {
                resume_position: offset as i32,
                frames,
                vable_boxes: it
                    .iter_vable_array()
                    .map(|t| self.untag_snapshot(t))
                    .collect(),
                vref_boxes: it
                    .iter_vref_array()
                    .map(|t| self.untag_snapshot(t))
                    .collect(),
            });
        }
        Some(out)
    }

    /// Encode an `OpRef` to an `OcBox` over the borrowed FrontendOp tables, so
    /// the byte buffer can be borrowed mutably beside them.
    fn arg_to_box_parts(
        value_slots: &[ValueSlot],
        live_boxes: &[u32],
        prefix: u32,
        r: OpRef,
    ) -> OcBox {
        if r.is_constant() {
            let value = r
                .inline_const_to_value()
                .unwrap_or_else(|| panic!("arg_to_box: constant {r:?} not inline-resolvable"));
            return match value {
                Value::Int(v) => OcBox::ConstInt(v),
                Value::Float(f) => OcBox::ConstFloat(f.to_bits()),
                Value::Ref(g) => match r.const_ptr_index() {
                    Some(index) => OcBox::ConstPtrIndexed(index),
                    None => OcBox::ConstPtr(g.as_usize() as u64),
                },
                Value::Void => panic!("arg_to_box: constant {r:?} has Void type"),
            };
        }
        assert!(
            r.ty() != Some(Type::Void) && !matches!(r, OpRef::VoidOp(_)),
            "arg_to_box: void op {r:?} used as a value box"
        );
        OcBox::ResOp(Self::position_of_parts(value_slots, live_boxes, prefix, r))
    }

    fn hold_const_indexes(&mut self, refs: &[OpRef]) -> usize {
        let base = self.live_const_indexes.len();
        for r in refs {
            if let Some(index) = r.const_ptr_index()
                && index != 0
            {
                self.live_const_indexes.push(index);
            }
        }
        base
    }

    /// Hold `ConstPtr` table indexes from tagged snapshot boxes across
    /// `new_array` / `_add_box_to_storage`, the same roots
    /// `hold_const_indexes` records for `OpRef`s.
    fn hold_tagged_const_indexes(&mut self, boxes: &[SnapshotTagged]) -> usize {
        let base = self.live_const_indexes.len();
        for tagged in boxes {
            match tagged {
                SnapshotTagged::Const(v, Type::Ref) if *v != 0 => {
                    self.live_const_indexes.push(*v as u32);
                }
                SnapshotTagged::Box(r, _) => {
                    if let Some(index) = r.const_ptr_index() {
                        if index != 0 {
                            self.live_const_indexes.push(index);
                        }
                    }
                }
                _ => {}
            }
        }
        base
    }

    fn release_const_indexes(&mut self, base: usize) {
        self.live_const_indexes.truncate(base);
    }

    /// `history.py History._make_op`: append the op and attach `value` on
    /// the FrontendOp at construction. Void ops are named by their
    /// op-sequence position (`VoidOp(slots.len())`), not `_index`.
    fn record_bytes(
        &mut self,
        opcode: OpCode,
        args: &[OpRef],
        descr: Option<DescrRef>,
        value: Option<Value>,
    ) -> OpRef {
        // Hold the indexes before any nursery growth. Reserving the
        // opcode bytes and encoding an earlier argument can both
        // minor-collect (`reserve_ops_bytes`, `WordArray::push` on
        // `_refs` / `_bigints` / `_floats`). The walk forwards these
        // slots. Resolve each ConstPtr in the encode loop, after the
        // previous argument's encode, so a prebuilt `Box::ConstPtr`
        // does not keep the from-space address.
        // `history.py` `RefFrontendOp._resref` is a GC field of the op once
        // `_make_op` attaches it. Until a live box walk observes the OpRef,
        // a Rust `Value::Ref` is not a root, and the reserve and encode
        // below can minor-collect (`stress_trace_pool_alloc` /
        // `alloc_fast_nursery_collecting`). Pin the referent across them
        // and keep the pin until `forward_concrete_ref`. Skip the sentinel
        // and addresses the collector does not own (test CPUs return a host
        // buffer). Do not owner-root every stamped slot for the whole
        // trace — that would keep residual CALL results alive after the
        // box is dead.
        let value_pin = match value {
            Some(Value::Ref(r)) if r != GcRef::NO_CONCRETE && !r.is_null() => {
                let r = GcRef(majit_gc::gc_current_object_address(r.0));
                if !r.is_null() && majit_gc::gc_owns_object(r.0) {
                    majit_gc::assert_stamped_ref_is_live_object(r.0);
                    Some(majit_gc::shadow_stack::OwnerRootGuard::new(r))
                } else {
                    None
                }
            }
            _ => None,
        };
        let held = self.hold_const_indexes(args);
        // `quasiimmut.py QuasiImmutDescr` stores raw `struct` and
        // `constantfieldbox` words. Argument indexes do not rewrite
        // those fields. Hold the descr across the reserve below;
        // `slots.push` is what the slot walk sees afterwards.
        let held_quasi = if let Some(d) = descr
            .as_ref()
            .filter(|d| d.as_quasi_immut_descr().is_some())
        {
            self.pending_quasi_descrs.push(d.clone());
            true
        } else {
            false
        };
        // Opcode byte, optional arity varint, one varint per arg, descr
        // varint. `append_int` writes at most four bytes.
        let reserve = 1usize
            .saturating_add(4)
            .saturating_add(args.len().saturating_mul(4))
            .saturating_add(4);
        let prefix = self.box_prefix();
        let value_slots: &[ValueSlot] = &self.value_slots;
        let live_boxes: &[u32] = &self.live_boxes;
        // The byte buffer stays in `self.trb` while it encodes: the GC walk
        // reaches `_refs` through it.
        let trb = self
            .trb
            .as_mut()
            .expect("record_bytes requires attach_byte_buffer");
        trb.reserve_ops_bytes(reserve);
        let void_seq = trb._count;
        // `pyjitpl.py` `generate_guard` records `descr=None`. The stream
        // descr slot is `rd_resume_position` (`opencoder.py`
        // `create_top_snapshot`); a foriter marker stays on the
        // FrontendSlot and is overlaid at materialize.
        let stream_descr = if opcode.is_guard() {
            None
        } else {
            descr.as_ref()
        };
        // Resolve each arg inside `_encode` so a ConstPtr reads the
        // forwarded table slot after an earlier argument grew `_refs`.
        let box_index = trb.record_op_resolved(opcode, args.len(), stream_descr, |i| {
            Self::arg_to_box_parts(value_slots, live_boxes, prefix, args[i])
        });
        let ty = opcode.result_type();
        // Guard `record_op` writes a 2-byte 0 placeholder; later
        // `create_top_snapshot` / a delayed restamp overwrite it.
        let descr_pos = if opcode.is_guard() && opcode.has_descr() {
            Some(trb._pos.saturating_sub(2))
        } else {
            None
        };
        self.slots.push(FrontendSlot {
            opcode,
            // Guard descrs stay on the slot; the stream descr slot is
            // `rd_resume_position`. Non-guard descrs live only in the
            // encoded stream (`_encode_descr`).
            descr: if opcode.is_guard() { descr } else { None },
            descr_pos,
        });
        let value = match value_pin {
            Some(ref pin) => Some(Value::Ref(pin.get())),
            None => value,
        };
        let opref = if ty != Type::Void {
            let box_id = self.next_box_id;
            self.next_box_id += 1;
            self.value_slots.push(ValueSlot {
                ty,
                concrete: Cell::new(value),
                opcode,
                heapc: majit_trace::heapcache::HeapcRecord::default(),
                young_listed: Cell::new(false),
                gc_referent: Cell::new(false),
                position: box_index,
                frontend: std::cell::OnceCell::new(),
            });
            self.live_boxes.push(box_id);
            let slot = self.value_slots.len() - 1;
            if let Some(v) = value {
                self.note_concrete_ref(box_id, v);
            }
            if let Some(pin) = value_pin {
                self.hold_unpublished_resref(slot, pin);
            }
            self.box_count += 1;
            OpRef::op_typed(box_id, ty)
        } else {
            // `_count` is the all-ops sequence (inputargs + recorded ops),
            // the coordinate `TraceIterator._count` assigns to a void `cls()`.
            OpRef::void_op(void_seq)
        };
        if held_quasi {
            self.pending_quasi_descrs
                .pop()
                .expect("quasi descr hold missing at slot publish");
        }
        self.op_count += 1;
        // `slots` now names the indexes. Drop the recording-window hold.
        self.release_const_indexes(held);
        opref
    }

    /// `_index` / `_count` prefix: `Trace(max_num_inputargs)` / TRB `_start`.
    fn box_prefix(&self) -> u32 {
        self.trb
            .as_ref()
            .map(|t| t._start)
            .unwrap_or(self.max_num_inputargs)
    }

    fn value_slot(&self, box_id: u32) -> Option<&ValueSlot> {
        value_slot_index(box_id, self.box_prefix()).and_then(|i| self.value_slots.get(i))
    }

    fn value_slot_mut(&mut self, box_id: u32) -> Option<&mut ValueSlot> {
        value_slot_index(box_id, self.box_prefix()).and_then(|i| self.value_slots.get_mut(i))
    }

    fn live_box_id_at(&self, position: u32) -> Option<u32> {
        let n = self.box_prefix();
        position
            .checked_sub(n)
            .and_then(|i| self.live_boxes.get(i as usize).copied())
    }

    /// `history.py` `FrontendOp.get_position`. A front-end value `OpRef`
    /// carries a box id; the byte stream and snapshots write `_index`.
    /// Encoding a dead box (id whose slot is not the live box at its
    /// position) panics: that is a front-end bug.
    pub fn position_of(&self, opref: OpRef) -> u32 {
        Self::position_of_parts(
            &self.value_slots,
            &self.live_boxes,
            self.box_prefix(),
            opref,
        )
    }

    /// [`Self::position_of`] over the borrowed FrontendOp tables.
    fn position_of_parts(
        value_slots: &[ValueSlot],
        live_boxes: &[u32],
        prefix: u32,
        opref: OpRef,
    ) -> u32 {
        if opref.is_constant() {
            panic!("position_of: constant {opref:?} has no trace position");
        }
        if opref.is_input_arg() {
            return opref.raw();
        }
        if matches!(opref, OpRef::VoidOp(_)) || opref.is_none() {
            panic!("position_of: {opref:?} is not a value box");
        }
        let live_at = |position: u32| {
            position
                .checked_sub(prefix)
                .and_then(|i| live_boxes.get(i as usize).copied())
        };
        let box_id = opref.raw();
        match value_slot_index(box_id, prefix).and_then(|i| value_slots.get(i)) {
            Some(vs) => {
                let position = vs.position;
                let live = live_at(position);
                if live != Some(box_id) {
                    panic!("encoding dead box {opref:?} at position {position} (live={live:?})");
                }
                position
            }
            None => {
                // Already a recording `_index` (`FrontendOp.get_position`):
                // `box_for_operand` after materialize, or a second remint.
                if live_at(box_id).is_some() {
                    box_id
                } else {
                    panic!("position_of: no FrontendOp for box {opref:?}")
                }
            }
        }
    }

    /// Remint a front-end value box into the optimizer's position namespace
    /// (`FrontendOp.get_position`). InputArgs already carry position; a
    /// value-slot miss is already a position. A dead box panics through
    /// [`Self::position_of`].
    pub fn opref_for_optimizer(&self, r: OpRef) -> OpRef {
        if r.is_none() || r.is_constant() || r.is_input_arg() || matches!(r, OpRef::VoidOp(_)) {
            return r;
        }
        if self.value_slot(r.raw()).is_none() {
            return r;
        }
        let ty = r
            .ty()
            .unwrap_or_else(|| panic!("opref_for_optimizer: {r:?} has no type"));
        OpRef::op_typed(self.position_of(r), ty)
    }

    /// Bind a front-end operand to the materialized producer at its
    /// recording `_index`. Already-position operands are left unchanged.
    pub(crate) fn operand_for_optimizer(&self, op: &Operand) -> Operand {
        if op.is_constant() || op.is_none() {
            return op.clone();
        }
        let r = op.to_opref();
        if r.is_input_arg() || r.is_constant() || r.is_none() || matches!(r, OpRef::VoidOp(_)) {
            return op.clone();
        }
        // An operand bound to a materialized producer already names its
        // `_index` (`opencoder.py` `TraceIterator._get`). Decide by the
        // object, not by the number: after a cut a position can equal the
        // box id of another FrontendOp.
        if let Some(bound) = op.bound_op()
            && self.ops.iter().any(|o| majit_ir::OpRc::ptr_eq(o, &bound))
        {
            return op.clone();
        }
        if self.value_slot(r.raw()).is_none() {
            return op.clone();
        }
        let pos = self.position_of(r);
        let ty = r
            .ty()
            .unwrap_or_else(|| panic!("operand_for_optimizer: {r:?} has no type"));
        // `history.py` `InputArg*.get_position`: a live jumparg can still be
        // the original input box. Bind that `InputArgRc` rather than minting
        // a same-position `Op` into the arena.
        if let Some(ia) = self.inputarg_at(pos) {
            return Operand::from_bound_inputarg(ia);
        }
        if let Some(prod) = self
            .ops
            .iter()
            .find(|o| o.opcode.result_type() != Type::Void && o.pos().get().raw() == pos)
        {
            return Operand::from_bound_op(prod);
        }
        Operand::bound_from_opref_in(OpRef::op_typed(pos, ty), &self.arena)
    }

    /// Rewrite every TAGBOX in a decoded snapshot to the optimizer
    /// position (`snapshot_tagged_for_optimizer`).
    pub(crate) fn snapshot_for_optimizer(&self, mut snap: Snapshot) -> Snapshot {
        let remint = |t: &mut SnapshotTagged| {
            *t = self.snapshot_tagged_for_optimizer(*t);
        };
        for frame in &mut snap.frames {
            for t in &mut frame.boxes {
                remint(t);
            }
        }
        for t in snap
            .vable_boxes
            .iter_mut()
            .chain(snap.vref_boxes.iter_mut())
        {
            remint(t);
        }
        snap
    }

    pub(crate) fn snapshots_for_optimizer(&self, snaps: &[Snapshot]) -> Vec<Snapshot> {
        snaps
            .iter()
            .cloned()
            .map(|s| self.snapshot_for_optimizer(s))
            .collect()
    }

    /// The front-end box behind `op`, as an operand of a new recording
    /// (`opencoder.py` `Trace._encode` reads `box.get_position()` off the
    /// box object). A producer in `ops` carries its `_index`; the box
    /// occupying that position is the one it stands for. Any other operand
    /// already names its box.
    pub(crate) fn frontend_opref(&self, op: &Operand) -> OpRef {
        let opref = op.to_opref();
        if let Some(bound) = op.bound_op()
            && self.ops.iter().any(|o| majit_ir::OpRc::ptr_eq(o, &bound))
        {
            return self.live_opref_at(opref.raw());
        }
        opref
    }

    /// Position → live front-end box (`live_boxes`).
    pub(crate) fn live_opref_at(&self, position: u32) -> OpRef {
        if let Some(ia) = self.inputarg_at(position) {
            return OpRef::input_arg_typed(position, ia.tp.get());
        }
        let box_id = self
            .live_box_id_at(position)
            .unwrap_or_else(|| panic!("live_opref_at: no live box at position {position}"));
        let vs = self.value_slot(box_id).unwrap_or_else(|| {
            panic!("live_opref_at: position {position} live box {box_id} has no FrontendOp")
        });
        OpRef::op_typed(box_id, vs.ty)
    }

    fn slot_by_seq(&self, seq: u32) -> Option<&FrontendSlot> {
        self.slots.get(seq as usize)
    }

    fn last_slot_mut(&mut self) -> Option<&mut FrontendSlot> {
        self.slots.last_mut()
    }

    /// opencoder.py `Trace.get_iter()` materialize: one `ByteTraceIter`
    /// walk. Value ops keep their `_index` position (`FrontendOp.get_position()`);
    /// void ops keep the op-sequence `VoidOp` the iterator assigned.
    pub(crate) fn materialize_ops(&self) -> Vec<OpRc> {
        let Some(trb) = self.trb.as_ref() else {
            return self.ops.clone();
        };
        // Mint into `self.arena` and keep the iterator alive while args
        // are rebound onto the recorder's `InputArgRc`. `ByteTraceIter::new`
        // used a throwaway arena; after Operand became a non-owning word,
        // dropping the iterator released the reminted InputArgs that the
        // collected ops still named.
        let mut iter = crate::opencoder::ByteTraceIter::new_with_inputargs(
            Rc::clone(&self.arena),
            trb,
            trb._start as usize,
            trb._pos,
            &trb.inputargs,
            0,
        );
        let mut ops = Vec::with_capacity(self.slots.len());
        for op in iter.by_ref() {
            ops.push(op);
        }
        let rebind = |arg: Operand| -> Operand {
            if arg.is_inputarg()
                && let Some(idx) = arg.position()
            {
                // `ByteTraceIter` remints the live list densely from
                // `start_fresh=0`, so the reminted index is the live
                // list index. Rebind onto the recorder's `InputArgRc`.
                if let Some(ours) = self.inputargs.get(idx as usize) {
                    return Operand::from_bound_inputarg(ours);
                }
            }
            arg
        };
        for op in &ops {
            for i in 0..op.num_args() {
                let arg = op.arg(i);
                if arg.is_inputarg() {
                    op.setarg(i, rebind(arg));
                }
            }
            op.map_failargs_in_place(|slot| {
                if slot.is_inputarg() {
                    *slot = rebind(*slot);
                }
            });
        }
        // `ByteTraceIter` remints live inputargs densely from
        // `start_fresh=0`, so value-op `_fresh` would collide with a
        // surviving `get_position()` (InputArg(2) vs IntAdd at compact 2).
        // Restore `FrontendOp.get_position()` = `_index` (`Trace._start`
        // plus the value-op ordinal), matching `opencoder.py` `cls()`.
        // Overlay concrete from the live front-end box at that position.
        let mut orig = trb._start;
        for (i, op) in ops.iter().enumerate() {
            if op.opcode.result_type() != Type::Void {
                let ty = op.opcode.result_type();
                op.pos().set(OpRef::op_typed(orig, ty));
                let live = self.live_opref_at(orig);
                if let Some(vs) = self.value_slot(live.raw())
                    && let Some(v) = vs.concrete.get()
                {
                    op.set_value(v, &self.arena);
                }
                orig += 1;
            }
            if let Some(d) = self.slots.get(i).and_then(|s| s.descr.clone()) {
                op.setdescr(d);
            }
        }
        ops
    }

    /// opencoder.py `Trace.get_iter()` for `optimize_bridge`: one
    /// `ByteTraceIter` walk with the hole-filtered live inputargs.
    /// Inputargs keep their original `_index` (`TraceIterator.__init__`
    /// seeds `_cache` at `force_inputargs[i].get_position()`). Overlay
    /// FrontendOp concrete; resume comes from the stream descr slot
    /// (`TraceIterator.next` `rd_resume_position`). Fail_args come from
    /// `store_final_boxes_in_guard` after numbering. The `_index`-keyed
    /// cache *is* `TraceIterator._cache`.
    pub(crate) fn get_iter_for_optimizer<A: AsRef<InputArg>>(
        &self,
        live_inputargs: &[A],
        start_fresh: u32,
    ) -> Option<(
        Vec<OpRc>,
        Vec<InputArgRc>,
        Vec<Option<Operand>>,
        Rc<CompileArena>,
    )> {
        let trb = self.trb.as_ref()?;
        // ByteTraceIter still seeds from `InputArg` (opencoder Trace.inputargs).
        // Types and values come off the same InputArgRc boxes. `start_fresh`
        // is ignored for positions: boxes keep `get_position()`.
        let live_plain: Vec<InputArg> = live_inputargs
            .iter()
            .map(|ia| {
                let ia = ia.as_ref();
                let plain = InputArg::from_type(ia.tp.get(), ia.index);
                if let Some(value) = ia.get_value() {
                    plain.set_value(value);
                }
                plain
            })
            .collect();
        let arena = Rc::clone(&self.arena);
        let mut iter = crate::opencoder::ByteTraceIter::new_with_inputargs(
            Rc::clone(&arena),
            trb,
            trb._start as usize,
            trb._pos,
            &live_plain,
            start_fresh,
        );
        let mut ops = Vec::with_capacity(self.slots.len());
        for op in iter.by_ref() {
            ops.push(op);
        }
        debug_assert_eq!(ops.len(), self.slots.len());

        // Reuse the walk's reminted Rc. A second from_type_rc splits box
        // identity. Stamp FrontendOp value onto those same boxes
        // (`inputarg_from_tp` is type-only; the value lives on the source).
        // `opencoder.py` `inputarg_from_tp` runs once; compile_bridge must
        // see the same boxes as fail_args.
        for (src, ia) in live_inputargs.iter().zip(iter.inputargs.iter()) {
            if let Some(value) = src.as_ref().get_value() {
                ia.set_value(value);
            }
        }

        // Overlay FrontendOp concrete by original `_index` through
        // `live_boxes`. `op.pos()` is the iterator's `_fresh` remint
        // (`TraceIterator` `cls()`), so it is not the slot key.
        // `opencoder.py` `TraceIterator._cache` is keyed by `_index`.
        let mut orig = trb._start;
        for (op, slot) in ops.iter().zip(self.slots.iter()) {
            if op.opcode.result_type() != Type::Void {
                let live = self.live_opref_at(orig);
                if let Some(vs) = self.value_slot(live.raw())
                    && let Some(v) = vs.concrete.get()
                {
                    op.set_value(v, &self.arena);
                }
                orig += 1;
            }
            if let Some(d) = slot.descr.clone() {
                op.setdescr(d);
            }
        }

        Some((ops, iter.inputargs, iter._cache, arena))
    }

    /// Register an input argument of the given type.
    /// Returns an OpRef that can be used as an argument to subsequent operations.
    /// Input arguments are numbered starting from 0; the OpRef index matches
    /// the input argument index.
    ///
    /// resoperation.py InputArgInt/InputArgFloat/InputArgRef pin
    /// `type = 'i'/'f'/'r'` at construction. The no-value form is
    /// `InputArgInt()` (default 0 is not stamped here — tests and
    /// `create_empty_history` attach the live value separately, or
    /// [`Self::record_input_arg_with_value`] attaches it at birth).
    pub fn record_input_arg(&mut self, tp: Type) -> OpRef {
        self.record_input_arg_with_value(tp, None)
    }

    /// `resoperation.py InputArgInt(intval)` / `InputArgRef(r)` /
    /// `InputArgFloat(f)`: the box is born with its runtime value.
    /// `resume.py ResumeDataBoxReader.load_box_from_cpu` builds
    /// `IntFrontendOp(num, cpu.get_int_value(deadframe, num))` the same way.
    /// `None` leaves `_res*` unstamped, matching `InputArgInt()`.
    pub fn record_input_arg_with_value(&mut self, tp: Type, value: Option<Value>) -> OpRef {
        assert!(
            self.ops.is_empty() && self.slots.is_empty(),
            "input args must be registered before any operations"
        );
        // opencoder.py `Trace.__init__(max_num_inputargs)` freezes the
        // reserved prefix. `create_empty_history` therefore runs after
        // `initialize_virtualizable` has appended every vable box
        // (`pyjitpl.py _compile_and_run_once`). Growing the cap after
        // `attach_byte_buffer` would shift `_start`/`_pos` under already-
        // written ops.
        assert!(
            self.trb.is_none(),
            "record_input_arg after attach_byte_buffer: History is created \
             after every inputarg exists (pyjitpl.py create_empty_history \
             after initialize_virtualizable)"
        );
        let index = self.max_num_inputargs;
        debug_assert!(self.inputargs.last().is_none_or(|prev| prev.index < index));
        let ia = InputArg::from_type_rc(tp, index);
        self.arena.adopt_inputarg(&ia);
        self.inputargs.push(ia);
        if let Some(v) = value {
            self.set_concrete_at(index, v);
        }
        self.inputarg_heapc
            .push(majit_trace::heapcache::HeapcRecord::default());
        self.max_num_inputargs += 1;
        let opref = match tp {
            Type::Int => OpRef::input_arg_int(index),
            Type::Float => OpRef::input_arg_float(index),
            Type::Ref => OpRef::input_arg_ref(index),
            Type::Void => panic!("input args cannot be Void"),
        };
        self.op_count += 1;
        self.box_count += 1;
        self.next_box_id += 1;
        opref
    }

    /// Bridge the recorder's OpRef-operand API to the `Operand`-carrying
    /// `Op.args` / `Op.fail_args` storage. Each operand resolves to its
    /// *canonical* producer `Operand` so the stored args share one producer
    /// `Rc` (`AbstractValue` object identity): `from_bound_op` /
    /// `from_bound_inputarg` carry the producer `Rc<Op>` / `Rc<InputArg>`
    /// directly. Frame registers and the public `record_*` API stay OpRef; the
    /// optimizer bridges back with `Operand::to_opref`, which round-trips to the
    /// same `OpRef` the `from_opref` view produced.
    fn box_args(&mut self, args: &[OpRef]) -> smallvec::SmallVec<[Operand; 16]> {
        args.iter().map(|&a| self.box_for_operand(a)).collect()
    }

    /// Resolve one operand `OpRef` to its canonical `Operand`. Const operands
    /// carry their `Value` inline on the `OpRef` (history.py:227/268/314) and
    /// are minted via `from_opref`; InputArg / ResOp operands resolve to the
    /// producing `InputArg` / `Op` already held in `self.inputargs` / `self.ops`.
    /// A non-const operand that does not resolve to a recorded producer is a
    /// recorder invariant violation and panics (`opencoder.py` `_encode`
    /// asserts `get_position()` rather than mint); the S0/#121 probe
    /// measured 0 hits across the corpus. `#[cfg(test)]` fixtures that build
    /// position-only synthetic operands bind a synthetic producer via
    /// `bound_from_opref_in` (`to_opref`-identical) rather than panicking.
    /// An InputArg operand always binds to the SAME `Rc` in
    /// `self.inputargs`, and a ResOp operand of the `Vec<Op>` recorder to the
    /// SAME producer in `self.ops`. A ResOp operand of the byte recorder is
    /// named by its box id (`to_opref()`), which stays the box's identity
    /// across `Trace::cut` and `materialize_into_ops`; the decoded producer
    /// at its position comes from `operand_for_optimizer`.
    pub(crate) fn box_for_operand(&mut self, r: OpRef) -> Operand {
        if let Some(index) = r.const_ptr_index()
            && index != 0
        {
            // Publish the table index before `from_opref` allocate.
            // `history.py` `ConstPtr.value` is the table slot; this list is
            // the holder `walk_const_ptr_refs` cannot borrow during
            // `record_bytes`.
            self.hold_const_ptr_index(index);
        }
        if r.is_none() || r.is_constant() {
            return Operand::from_opref_in(r, &self.arena);
        }
        if let OpRef::InputArgInt(_) | OpRef::InputArgFloat(_) | OpRef::InputArgRef(_) = r {
            if let Some(ia) = self.inputarg_at(r.raw()) {
                return Operand::from_bound_inputarg(ia);
            }
            // Live `InputArg`s keep `get_position()`; a missing position is a
            // dead failarg hole or an unrecorded operand (`opencoder.py` `_encode`).
            #[cfg(not(test))]
            panic!(
                "box_for_operand: InputArg operand {r:?} not in live \
                 inputargs (max_num_inputargs={})",
                self.max_num_inputargs
            );
            #[cfg(test)]
            return Operand::bound_from_opref_in(r, &self.arena);
        }
        // ResOp operand: value-producing `OpRef.raw()` is the box id.
        // The FrontendOp lives at `value_slots[box_id - _start]`. A
        // materialized producer is the op whose result position is
        // `ValueSlot.position` (`opencoder.py` `TraceIterator._cache[_index]`).
        if !r.is_none()
            && r.ty() != Some(Type::Void)
            && !matches!(r, OpRef::VoidOp(_))
            && let Some(vs) = self.value_slot(r.raw())
        {
            // The byte recorder's box is named by its id for as long as it
            // is traced. `ops` there is a decoded copy that a later
            // `materialize_into_ops` replaces, and its producers carry
            // `_index`; `operand_for_optimizer` hands those out.
            if self.byte_mode() {
                return vs.frontend_operand(r.raw(), &self.arena);
            }
            let position = vs.position;
            if let Some(op) = self.ops.iter().find(|op| {
                op.opcode.result_type() != Type::Void && op.pos().get().raw() == position
            }) {
                return Operand::from_bound_op(op);
            }
        }
        // S3/#124: a ResOp operand always has a dense producer in `ops`
        // (positions are `_index` order; opencoder.py `_encode` asserts).
        #[cfg(not(test))]
        panic!(
            "box_for_operand: ResOp operand {r:?} has no dense producer in \
             ops[0,{}) (opencoder.py:640)",
            self.ops.len()
        );
        #[cfg(test)]
        Operand::bound_from_opref_in(r, &self.arena)
    }

    /// Record a regular (non-guard) operation.
    /// Returns the OpRef for this operation's result.
    ///
    /// `AbstractResOp` + IntOp/FloatOp/RefOp mixins (resoperation.py)
    /// pin the result type at construction. Void-result ops keep the
    /// `AbstractResOp.type = 'v'` default (resoperation.py).
    pub fn record_op(&mut self, opcode: OpCode, args: &[OpRef]) -> OpRef {
        self.record_op_with_value(opcode, args, None)
    }

    /// `history.py History.record*` — `value` is `_make_op`'s runtime
    /// concrete (`IntFrontendOp(pos, value)`). `None` for void or an
    /// unstamped result.
    pub fn record_op_with_value(
        &mut self,
        opcode: OpCode,
        args: &[OpRef],
        value: Option<Value>,
    ) -> OpRef {
        assert!(!opcode.is_guard(), "use record_guard for guard operations");
        self.ensure_byte_buffer();
        self.record_bytes(opcode, args, None, value)
    }

    /// Record an operation with a descriptor (e.g., field access, call).
    /// Returns the OpRef for this operation's result.
    pub fn record_op_with_descr(
        &mut self,
        opcode: OpCode,
        args: &[OpRef],
        descr: DescrRef,
    ) -> OpRef {
        self.record_op_with_descr_value(opcode, args, descr, None)
    }

    pub fn record_op_with_descr_value(
        &mut self,
        opcode: OpCode,
        args: &[OpRef],
        descr: DescrRef,
        value: Option<Value>,
    ) -> OpRef {
        assert!(!opcode.is_guard(), "use record_guard for guard operations");
        self.ensure_byte_buffer();
        self.record_bytes(opcode, args, Some(descr), value)
    }

    /// Record a guard operation.
    /// `pyjitpl.py generate_guard()` parity: tracer-stage guards
    /// carry `descr=None`. The optimizer creates the FailDescr later in
    /// `store_final_boxes_in_guard` / `invent_fail_descr_for_op`
    /// (compile.py:722-730 / 924-942). Tests that need a pre-stamped
    /// descr pass `Some(descr)`.
    /// Returns the OpRef for this guard.
    pub fn record_guard(
        &mut self,
        opcode: OpCode,
        args: &[OpRef],
        descr: Option<DescrRef>,
    ) -> OpRef {
        self.record_guard_with_value(opcode, args, descr, None)
    }

    /// `history.py History.record1` / `_make_op(pos, value)` for a guard.
    /// `pyjitpl.py MetaInterp.generate_guard(GUARD_EXCEPTION)` records a
    /// `RefFrontendOp` whose result is the exception; pass that value
    /// here so the box is born with it (`record_bytes` / `record_op_with_descr_value`
    /// mechanism). `None` is the void-result / unstamped guard path.
    pub fn record_guard_with_value(
        &mut self,
        opcode: OpCode,
        args: &[OpRef],
        descr: Option<DescrRef>,
        value: Option<Value>,
    ) -> OpRef {
        assert!(opcode.is_guard(), "opcode {:?} is not a guard", opcode);
        self.ensure_byte_buffer();
        self.record_bytes(opcode, args, descr, value)
    }

    /// `resume.py ResumeDataBoxReader.load_box_from_cpu`: construct the
    /// box at the reserved failarg coordinate with
    /// `cpu.get_int_value(deadframe, num)`. `with_input_layout` is
    /// `opencoder.py Trace.__init__(max_num_inputargs)` and may have
    /// left an `InputArgInt()` placeholder; this replaces that
    /// placeholder so the live box is born with `value`.
    pub fn load_box_from_cpu(&mut self, num: u32, kind: Type, value: Value) -> OpRef {
        assert!(
            num < self.max_num_inputargs,
            "load_box_from_cpu: failarg {num} is outside the reserved prefix {}",
            self.max_num_inputargs
        );
        match self.inputargs.binary_search_by_key(&num, |ia| ia.index) {
            Ok(i) => {
                debug_assert_eq!(
                    self.inputargs[i].tp.get(),
                    kind,
                    "load_box_from_cpu: reserved type != decoded kind"
                );
                if self.inputargs[i].get_value().is_none() {
                    let ia = InputArg::from_type_rc(kind, num);
                    ia.set_value(value);
                    self.arena.adopt_inputarg(&ia);
                    self.inputargs[i] = ia;
                } else {
                    debug_assert_eq!(self.inputargs[i].get_value(), Some(value));
                }
            }
            Err(i) => {
                let ia = InputArg::from_type_rc(kind, num);
                ia.set_value(value);
                self.arena.adopt_inputarg(&ia);
                self.inputargs.insert(i, ia);
            }
        }
        OpRef::input_arg_typed(num, kind)
    }

    /// Set rd_resume_position on the last recorded op.
    /// Called after record_guard* to associate a snapshot.
    /// Byte mode patches the guard's descr slot in `_ops`
    /// (`create_top_snapshot`); the iterator reads it from the stream.
    pub fn set_last_op_resume_position(&mut self, snapshot_id: i32) {
        if self.trb.is_some() {
            self.set_guard_op_resume_position_from_end(0, snapshot_id);
            return;
        }
        if let Some(op) = self.ops.last() {
            op.set_rd_resume_position(snapshot_id);
        }
    }

    /// Set rd_resume_position on the most-recently recorded *guard* op,
    /// skipping any non-guard ops recorded after it.
    ///
    /// `set_last_op_resume_position` assumes the guard is the last op,
    /// which holds when a guard is captured immediately after recording.
    /// A guard emitted *inside* a helper (e.g. the
    /// `_nonstandard_virtualizable` PTR_EQ promote, after which
    /// `emit_force_virtualizable` records GETFIELD_GC / PTR_NE /
    /// COND_CALL) is not the last op when the caller captures, so the
    /// resume position must target the guard by its guard-ness.
    pub fn set_last_guard_op_resume_position(&mut self, snapshot_id: i32) {
        self.set_guard_op_resume_position_from_end(0, snapshot_id);
    }

    /// Set rd_resume_position on the guard op `from_end` guards back from the
    /// most recently recorded one (`0` == the most recent).
    ///
    /// One helper call can emit more than one guard: a vable array access
    /// promotes the `isstandard` PTR_EQ in `_nonstandard_virtualizable`
    /// (`pyjitpl.py`) and then the index in
    /// `_get_arrayitem_vable_index` (`:1201-1216`).  Upstream captures resume
    /// data inside each `implement_guard_value`, so both are stamped; a caller
    /// that only reaches the guards after the helper returns walks back over
    /// them with this.
    pub fn set_guard_op_resume_position_from_end(&mut self, from_end: usize, snapshot_id: i32) {
        if self.trb.is_some() {
            let descr_pos = self
                .slots
                .iter()
                .rev()
                .filter(|s| s.opcode.is_guard())
                .nth(from_end)
                .and_then(|s| s.descr_pos);
            if let Some(pos) = descr_pos
                && let Some(trb) = self.trb.as_mut()
            {
                let old_len = crate::opencoder::decode_varint_signed(trb.ops_bytes(), pos).1 - pos;
                trb.patch_descr_slot_at(pos, snapshot_id as i64);
                let new_len = crate::opencoder::decode_varint_signed(trb.ops_bytes(), pos).1 - pos;
                if new_len != old_len {
                    let delta = new_len as isize - old_len as isize;
                    let mut seen = 0;
                    let n_guards = self.slots.iter().filter(|s| s.opcode.is_guard()).count();
                    let target = n_guards.saturating_sub(from_end + 1);
                    for slot in &mut self.slots {
                        if slot.opcode.is_guard() {
                            if seen > target
                                && let Some(p) = slot.descr_pos.as_mut()
                            {
                                *p = (*p as isize + delta) as usize;
                            }
                            seen += 1;
                        }
                    }
                }
            }
        }
        if let Some(op) = self
            .ops
            .iter()
            .rev()
            .filter(|op| op.opcode.is_guard())
            .nth(from_end)
        {
            op.set_rd_resume_position(snapshot_id);
        }
    }

    /// Replace the descriptor on the last recorded operation.
    pub fn set_last_op_descr(&mut self, descr: DescrRef) {
        if let Some(slot) = self.last_slot_mut() {
            slot.descr = Some(descr);
            return;
        }
        if let Some(op) = self.ops.last() {
            op.setdescr(descr);
        }
    }

    /// Opcode of the op [`set_last_op_descr`](Self::set_last_op_descr) would
    /// stamp, for a caller that has to mint the descr subtype the opcode
    /// requires.
    pub fn last_op_opcode(&self) -> Option<OpCode> {
        if let Some(slot) = self.slots.last() {
            return Some(slot.opcode);
        }
        self.ops.last().map(|op| op.opcode)
    }

    /// Opcode of the op
    /// [`set_guard_op_descr_from_end`](Self::set_guard_op_descr_from_end)
    /// would stamp, selected by the same walk.
    pub fn guard_op_opcode_from_end(&self, from_end: usize) -> Option<OpCode> {
        if let Some(slot) = self
            .slots
            .iter()
            .rev()
            .filter(|s| s.opcode.is_guard())
            .nth(from_end)
        {
            return Some(slot.opcode);
        }
        self.ops
            .iter()
            .rev()
            .filter(|op| op.opcode.is_guard())
            .nth(from_end)
            .map(|op| op.opcode)
    }

    /// Resume position of the guard [`set_guard_op_resume_position_from_end`]
    /// would stamp, selected by the same walk. `None` when `from_end` does
    /// not name a recorded guard.
    pub fn guard_op_resume_position_from_end(&self, from_end: usize) -> Option<i32> {
        if let Some(trb) = self.trb.as_ref() {
            let slot = self
                .slots
                .iter()
                .rev()
                .filter(|s| s.opcode.is_guard())
                .nth(from_end)?;
            let p = slot.descr_pos?;
            let (idx, _) = crate::opencoder::decode_varint_signed(trb.ops_bytes(), p);
            return Some(idx as i32);
        }
        self.ops
            .iter()
            .rev()
            .filter(|op| op.opcode.is_guard())
            .nth(from_end)
            .map(|op| op.rd_resume_position())
    }

    /// Replace the descriptor on the guard `from_end` guards back from the
    /// most recently recorded one.
    pub fn set_guard_op_descr_from_end(&mut self, from_end: usize, descr: DescrRef) {
        if let Some(slot) = self
            .slots
            .iter_mut()
            .rev()
            .filter(|s| s.opcode.is_guard())
            .nth(from_end)
        {
            slot.descr = Some(descr);
            return;
        }
        if let Some(op) = self
            .ops
            .iter()
            .rev()
            .filter(|op| op.opcode.is_guard())
            .nth(from_end)
        {
            op.setdescr(descr);
        }
    }

    /// Opcode of the most recently recorded guard, if any.  Snapshot
    /// capture keys `after_residual_call` on the guard opcode itself
    /// (`pyjitpl.py generate_guard`).
    pub fn last_guard_opcode(&self) -> Option<OpCode> {
        if let Some(slot) = self.slots.iter().rev().find(|s| s.opcode.is_guard()) {
            return Some(slot.opcode);
        }
        self.ops
            .iter()
            .rev()
            .find(|op| op.opcode.is_guard())
            .map(|op| op.opcode)
    }

    /// Set fail_args on a recorded op identified by `opref`.
    ///
    /// `resoperation.py` `Op.setfailargs` on the materialized
    /// `GuardResOp`. Production recording stores none; the optimizer's
    /// `store_final_boxes_in_guard` writes them after numbering. Tests
    /// that construct a synthetic guard call this after the `Op` exists
    /// (`Vec<Op>` recorder or post-`materialize_into_ops`).
    pub fn set_op_fail_args(&mut self, opref: OpRef, fail_args: &[OpRef]) {
        self.materialize_into_ops();
        // The guard is a decoded op, so its fail args are the decoded
        // producers (`opencoder.py` `TraceIterator._get`), not the
        // front-end boxes.
        let boxed_fail_args = self
            .box_args(fail_args)
            .iter()
            .map(|operand| self.operand_for_optimizer(operand))
            .collect();
        // Materialized `op.pos()` is `_index`; a front-end value box is a
        // box id (`FrontendOp.get_position`).
        let key = if matches!(opref, OpRef::VoidOp(_)) {
            opref
        } else if self.value_slot(opref.raw()).is_some() {
            self.opref_for_optimizer(opref)
        } else {
            opref
        };
        let op = self
            .ops
            .iter()
            .rev()
            .find(|op| op.pos().get() == key)
            .unwrap_or_else(|| panic!("set_op_fail_args: no op with pos {:?}", opref));
        op.setfailargs(boxed_fail_args);
    }

    /// Close the loop: add a JUMP operation back to the start.
    /// `jump_args` are the values of the input arguments at the end of the loop.
    pub fn close_loop(&mut self, jump_args: &[OpRef]) {
        self.close_loop_with_descr(jump_args, None);
    }

    /// Close the loop with an explicit JUMP descriptor.
    ///
    /// RPython pyjitpl.py:3188-3190 records the tentative JUMP with
    /// `descr=ptoken` before compile_trace(). Plain loop recording keeps
    /// `descr=None` until optimization rewrites it.
    pub fn close_loop_with_descr(&mut self, jump_args: &[OpRef], descr: Option<DescrRef>) {
        self.ensure_byte_buffer();
        self.record_bytes(OpCode::Jump, jump_args, descr, None);
    }

    /// Finish the trace (non-looping): add a FINISH operation.
    /// `finish_args` are the values returned from the trace.
    pub fn finish(&mut self, finish_args: &[OpRef], descr: DescrRef) {
        self.ensure_byte_buffer();
        self.record_bytes(OpCode::Finish, finish_args, Some(descr), None);
    }

    /// Consume the recorder and return its parts: (inputargs, ops).
    ///
    /// history.py parity: the recording phase ends and the trace is handed
    /// to the optimizer as a `TreeLoop`. See `TraceCtx::into_tree_loop` for
    /// the snapshot-bearing path.
    /// Clone the materialized inputargs and ops without draining the recorder.
    /// `compile_retrace`'s `InvalidLoop` arm cuts the tentative JUMP off the
    /// live history (`compile_retrace` `history.cut`) and keeps tracing, so the
    /// optimizer has to see a copy.
    pub fn clone_materialized_parts(&mut self) -> (Vec<InputArgRc>, Vec<OpRc>) {
        self.materialize_into_ops();
        // `History.set_inputargs` already stores the hole-filtered list
        // (`initialize_state_from_guard_failure` drops dead failargs).
        (self.inputargs.clone(), self.ops.clone())
    }

    pub fn into_parts(mut self) -> (Vec<InputArgRc>, Vec<OpRc>) {
        // `opencoder.py Trace.get_iter`: compile walks the live byte
        // stream, not a `Vec<Op>` that an earlier `materialize_into_ops`
        // may have filled before `close_loop` recorded JUMP.
        self.materialize_into_ops();
        (self.inputargs.into_inner(), self.ops.into_inner())
    }

    /// Materialize the history's live input box list without consuming it.
    ///
    /// `pyjitpl.py initialize_state_from_guard_failure` installs the
    /// hole-filtered list with `History.set_inputargs`; each surviving box
    /// retains its original position in the recorder's reserved coordinate
    /// space.  This is the pre-`into_parts` view used while closing a bridge.
    pub fn live_inputargs_cloned(&self) -> Vec<InputArgRc> {
        self.inputargs.clone()
    }

    /// Convenience: consume the recorder and produce a `TreeLoop`.
    ///
    /// Snapshots are NOT included — callers that need them should use
    /// `TraceCtx::into_tree_loop` instead.
    pub fn get_trace(self) -> crate::history::TreeLoop {
        let arena = Rc::clone(&self.arena);
        let (inputargs, ops) = self.into_parts();
        crate::history::TreeLoop::from_oprc_in(inputargs, ops, Vec::new(), arena)
    }

    /// `TreeLoop` view of the recorded trace that leaves the recorder whole.
    ///
    /// `compile.py compile_loop` hands `metainterp.history.trace` to the
    /// optimizer and keeps the opencoder buffer alive for
    /// `ResumeDataLoopMemo.number`, which walks `trace.get_snapshot_iter`
    /// per surviving guard. `unroll.py optimize_preamble` then does
    /// `trace.get_iter()` (`ByteTraceIter`); re-walk when `slots` has
    /// grown since the last fill so JUMP from `close_loop` is included.
    pub fn to_tree_loop(&mut self) -> crate::history::TreeLoop {
        self.materialize_into_ops();
        crate::history::TreeLoop::from_oprc_in(
            self.live_inputargs_cloned(),
            self.ops.clone(),
            Vec::new(),
            Rc::clone(&self.arena),
        )
    }

    /// opencoder.py `cut_point()` — the recorder's local slice of
    /// the 5-tuple. Byte mode reports `len(_snapshot_data)` /
    /// `len(_snapshot_array_data)` (`opencoder.py cut_point`). The
    /// `Vec<Op>` recorder has no snapshot bytes; `TraceCtx::get_trace_position`
    /// fills `snapshot_data_len` from `Vec<Snapshot>` in that mode.
    #[inline]
    pub fn get_position(&self) -> TracePosition {
        if let Some(trb) = self.trb.as_ref() {
            return TracePosition {
                _pos: trb._pos,
                _count: self.op_count,
                _index: self.box_count,
                snapshot_data_len: trb._snapshot_data.len(),
                snapshot_array_data_len: trb._snapshot_array_data.len(),
                _box_id: self.next_box_id,
            };
        }
        TracePosition {
            _pos: self.ops.len(),
            _count: self.op_count,
            _index: self.box_count,
            snapshot_data_len: 0,
            snapshot_array_data_len: 0,
            _box_id: self.next_box_id,
        }
    }

    /// opencoder.py `cut_at(end)` — restore the recorder to a
    /// previously saved position.
    ///
    /// Discards all operations recorded after `pos`. Used to undo a
    /// tentative JUMP after compile_trace succeeds or fails
    /// (pyjitpl.py finally: `self.history.cut(cut_at)`).
    pub fn cut(&mut self, pos: TracePosition) {
        // `opencoder.py` `Trace.cut_at` rewinds `_pos` / `_count` / `_index`.
        // Box ids and `value_slots` stay; a later op may reuse a position
        // with a new object (`history.py` `History.cut` has no heap-cache
        // purge).
        if let Some(trb) = self.trb.as_mut() {
            let n = self.max_num_inputargs;
            trb.cut_at(crate::recorder::TracePosition {
                _pos: pos._pos,
                _count: n + (pos._count.saturating_sub(n)),
                _index: pos._index,
                snapshot_data_len: 0,
                snapshot_array_data_len: 0,
                _box_id: 0,
            });
            let nops = pos._count.saturating_sub(n) as usize;
            self.slots.truncate(nops);
            let nvalues = pos._index.saturating_sub(n) as usize;
            self.drop_cut_fallback_positions(nvalues, pos._index);
            self.live_boxes.truncate(nvalues);
            self.op_count = pos._count;
            self.box_count = pos._index;
            self.ops.clear();
            return;
        }
        self.ops.truncate(pos._pos);
        let n = self.max_num_inputargs;
        let nvalues = pos._index.saturating_sub(n) as usize;
        self.drop_cut_fallback_positions(nvalues, pos._index);
        self.live_boxes.truncate(nvalues);
        self.op_count = pos._count;
        self.box_count = pos._index;
    }

    /// `opencoder.py` `Trace.cut_at` rewinds `_pos` / `_count` / `_index`
    /// and leaves the FrontendOp objects alone: a cut box keeps its concrete
    /// value and its `_heapc_flags` / `_heapc_deps`, and its slot stays on
    /// `young_ref_slots`, so a `Value::Ref` there is settled against every
    /// collection like any other slot. Only the decoded-op fallback list is
    /// positional and follows the cut.
    fn drop_cut_fallback_positions(&mut self, keep: usize, live_index: u32) {
        let dead: Vec<u32> = self.live_boxes.get(keep..).unwrap_or(&[]).to_vec();
        {
            // A cut box's unpublished `_resref` owner-root dies with the box;
            // its slot is settled through `young_ref_slots` from here on.
            let prefix = self.box_prefix();
            let mut pins = self.unpublished_resrefs.borrow_mut();
            for box_id in &dead {
                if let Some(pin) = value_slot_index(*box_id, prefix).and_then(|i| pins.get_mut(i)) {
                    *pin = None;
                }
            }
        }
        self.young_fallback_positions
            .borrow_mut()
            .retain(|&p| p < live_index);
    }

    /// history.py `History.length`: `self.trace._count - len(self.trace.inputargs)`.
    ///
    /// `op_count` is `opencoder.py Trace._count` (`Trace.__init__` seeds it
    /// at `max_num_inputargs`; `_op_end` increments it). Live `inputargs`
    /// may be shorter than that reserved prefix (`Trace.set_inputargs`).
    /// Compared against `warmstate.trace_limit` by
    /// `MetaInterp.blackhole_if_trace_too_long` (pyjitpl.py).
    pub fn num_ops(&self) -> usize {
        (self.op_count as usize).saturating_sub(self.inputargs.len())
    }

    /// `opencoder.py Trace.max_num_inputargs` — reserved TAGBOX prefix.
    /// Live `inputargs` may be shorter when a bridge drops dead fail args.
    pub fn num_inputargs(&self) -> usize {
        self.max_num_inputargs as usize
    }

    /// Types of the live inputargs, in `History.set_inputargs` order.
    /// Dead failarg holes are absent, so this list is not indexed by
    /// `get_position()`. The type of a box is `opref.ty()` or
    /// [`Self::inputarg_type_at`].
    pub fn inputarg_types(&self) -> Vec<Type> {
        self.inputargs.iter().map(|arg| arg.tp.get()).collect()
    }

    /// Type of the live InputArg whose `get_position()` is `position`.
    /// `None` when that coordinate is a dead failarg hole.
    ///
    /// `resume.py ResumeDataBoxReader.load_box_from_cpu` yields a typed
    /// box; the type is on the box, not a compact-list index.
    pub fn inputarg_type_at(&self, position: u32) -> Option<Type> {
        self.inputarg_at(position).map(|ia| ia.tp.get())
    }

    /// Number of guards recorded so far.
    ///
    /// `opencoder.py Trace` keeps no guard counter; scan recorded opcodes
    /// (`slots` in byte mode, `ops` otherwise) with `OpCode::is_guard`.
    pub fn num_guards(&self) -> usize {
        if self.byte_mode() {
            self.slots.iter().filter(|s| s.opcode.is_guard()).count()
        } else {
            self.ops.iter().filter(|op| op.opcode.is_guard()).count()
        }
    }

    /// Access the recorded operations.
    pub fn ops(&self) -> &[OpRc] {
        &self.ops
    }

    /// Opcode at recorded-op index `i` (`slots` in byte mode, `ops` otherwise).
    pub fn opcode_at(&self, i: usize) -> Option<OpCode> {
        if let Some(slot) = self.slots.get(i) {
            return Some(slot.opcode);
        }
        self.ops.get(i).map(|op| op.opcode)
    }

    /// Number of recorded ops [`Self::opcode_at`] indexes.
    ///
    /// `slots` in byte mode, `ops` otherwise. Distinct from [`Self::num_ops`]
    /// (`History.length` = `_count - len(inputargs)`), which counts dead
    /// failarg holes and is the trace-length limit, not this index bound.
    pub fn opcode_at_len(&self) -> usize {
        if self.byte_mode() {
            self.slots.len()
        } else {
            self.ops.len()
        }
    }

    /// Opcode of the recorded op named by `opref`.
    ///
    /// Reads the op already stored at that position
    /// (`history.py AbstractResOp.getopnum`). Constants, input args,
    /// and positions that do not hold a recorded op yield `None`.
    pub fn opcode_of(&self, opref: OpRef) -> Option<OpCode> {
        if opref.is_constant() || opref.is_input_arg() || opref.is_none() {
            return None;
        }
        let n = self.box_prefix();
        if let OpRef::VoidOp(count) = opref {
            if let Some(s) = self.slot_by_seq(count.saturating_sub(n)) {
                return Some(s.opcode);
            }
            return self
                .ops
                .get(count.saturating_sub(n) as usize)
                .map(|op| op.opcode);
        }
        // Value FrontendOp is `value_slots[box_id - _start]`
        // (`history.py` FrontendOp carries its opnum).
        if let Some(vs) = self.value_slot(opref.raw()) {
            return Some(vs.opcode);
        }
        self.get_op_by_raw_pos(opref.raw()).map(|op| op.opcode)
    }

    /// Visit each `ConstPtr` once and re-key `_refs_dict` after a moving
    /// collection. TAGCONSTPTR interning is `TraceRecordBuffer._refs_dict`
    /// (`opencoder.py` `_cached_const_ptr`). Materialized `ops` are
    /// dropped so the next `get_iter` rebuilds them from the forwarded
    /// pool.
    pub(crate) fn walk_const_ptr_refs(&mut self, visitor: &mut dyn FnMut(&mut GcRef)) {
        // Indexes named by the op currently being encoded. Not in
        // `slots` yet; `_double_ops` collects before `record_op` returns.
        let mut i = 0;
        while i < self.live_const_indexes.len() {
            let index = self.live_const_indexes[i];
            majit_ir::const_ptr_table::trace_index(index, visitor);
            i += 1;
        }
        // QuasiImmut descrs named by the op currently being encoded.
        // Not in `slots` yet; `reserve_ops_bytes` collects first.
        for descr in &self.pending_quasi_descrs {
            if let Some(qd) = descr.as_quasi_immut_descr() {
                qd.walk_const_ptr_refs(visitor);
            }
        }

        if let Some(trb) = self.trb.as_mut() {
            // `_refs` is a GcArray of GCREF the collector traces itself;
            // rekey `_refs_dict` by the forwarded addresses.
            trb.refresh_from_gc();
            trb.walk_descr_const_ptr_refs(visitor);
        }
        if self.trb.is_some() {
            self.ops.clear();
        }
        for slot in &mut self.slots {
            if let Some(qd) = slot.descr.as_ref().and_then(|d| d.as_quasi_immut_descr()) {
                qd.walk_const_ptr_refs(visitor);
            }
        }
        // history.py `RefFrontendOp._resref` is a field of the FrontendOp
        // Python object. The collector traces it only while that box is
        // still reachable (`MIFrame.registers_r`, `pushed_box`, heapcache
        // boxes, …). `value_slots` is the dense FrontendOp table and is
        // not a root list; walking every `.concrete` would keep residual
        // CALL results alive for the whole trace. Live boxes are forwarded
        // by `MetaInterp::walk_active_trace_refs` via
        // `forward_concrete_ref`.
        for rec in &mut self.inputarg_heapc {
            rec.walk_const_ptr_refs(visitor);
        }
        for vs in self.value_slots.iter_mut() {
            vs.heapc.walk_const_ptr_refs(visitor);
        }
        if self.trb.is_none() {
            for op in self.ops.iter() {
                op.walk_const_ptr_refs_mut(visitor);
                if let Some(descr) = op.getdescr()
                    && let Some(qd) = descr.as_quasi_immut_descr()
                {
                    qd.walk_const_ptr_refs(visitor);
                }
            }
        }
    }

    /// Test-only direct append. Production callers go through
    /// `record_op` so `op_count` / `box_count` stay in sync; this helper
    /// is for GC walker unit tests that exercise the op-graph storage
    /// without driving the full record path.
    #[cfg(test)]
    pub fn push_op_for_test(&mut self, op: Op) {
        self.ops.push(OpRc::new(op));
    }

    /// Access the recorded live input arguments (`History.set_inputargs`).
    pub fn inputargs(&self) -> &[InputArgRc] {
        &self.inputargs
    }

    /// Lookup by `InputArg.get_position()`, not by compact list index.
    fn inputarg_at(&self, position: u32) -> Option<&InputArgRc> {
        inputarg_at_position(&self.inputargs, position)
    }

    /// Get an operation by its OpRef position.
    pub fn get_op_by_pos(&self, pos: OpRef) -> Option<&Op> {
        self.ops
            .iter()
            .find(|op| op.pos().get() == pos)
            .map(|op| &**op)
    }

    /// Byte-mode stand-in for `get_op_by_raw_pos` on a `GetfieldGcR`.
    /// Args and descr are decoded from the byte stream (`FrontendOp`
    /// does not store them). Used by `recover_ref_value` while the
    /// 240-byte `Op` does not yet exist.
    pub(crate) fn getfield_gc_r_at(&self, raw: u32) -> Option<(DescrRef, OpRef)> {
        let trb = self.trb.as_ref()?;
        let mut found = None;
        trb.for_each_encoded_op(|op| {
            if op.box_index > raw {
                return false;
            }
            if op.opcode == OpCode::GetfieldGcR
                && op.opcode.result_type() != Type::Void
                && op.box_index == raw
                && op.arity >= 1
            {
                found = Some((op.args_pos, op.descr_index));
                return false;
            }
            true
        });
        let (args_pos, descr_index) = found?;
        let descr = trb.resolve_descr_index(descr_index)?;
        let tagged =
            crate::opencoder::TraceRecordBuffer::encoded_arg_at(trb.ops_bytes(), args_pos, 0);
        let obj = match self.untag_snapshot(tagged) {
            SnapshotTagged::Box(r, _) => r,
            // `Type::Ref` payload is a const_ptr_table index (`SnapshotTagged::const_ref`).
            SnapshotTagged::Const(v, Type::Ref) => OpRef::ConstPtr(v as u32),
            SnapshotTagged::Const(v, Type::Int) => OpRef::const_int(v),
            SnapshotTagged::Const(v, Type::Float) => OpRef::const_float(f64::from_bits(v as u64)),
            SnapshotTagged::Const(_, Type::Void) => return None,
        };
        Some((descr, obj))
    }

    /// `resoperation.py getdescr` for a recorded value. A byte trace
    /// reuses positions after a cut, so look up the live box first.
    pub(crate) fn value_descr(&self, value: OpRef) -> Option<DescrRef> {
        let Some(trb) = self.trb.as_ref() else {
            return self.get_op_by_raw_pos(value.raw())?.getdescr();
        };
        let position = self.position_of(value);
        let mut index = None;
        trb.for_each_encoded_op(|op| {
            if op.box_index == position && op.opcode.result_type() != Type::Void {
                index = Some(op.descr_index);
                return false;
            }
            op.box_index <= position
        });
        trb.resolve_descr_index(index?)
    }

    /// First argument of the op that produced the live value box `opref`,
    /// the funcbox when that op is a call. Decoded from the byte stream like
    /// [`Self::getfield_gc_r_at`], which is indexed by
    /// [`Self::position_of`] and not by the box id.
    pub(crate) fn first_arg_of(&self, opref: OpRef) -> Option<OpRef> {
        let Some(trb) = self.trb.as_ref() else {
            return self
                .get_op_by_raw_pos(opref.raw())
                .map(|op| op.arg(0).to_opref());
        };
        let position = self.position_of(opref);
        let mut found = None;
        trb.for_each_encoded_op(|op| {
            if op.box_index > position {
                return false;
            }
            if op.opcode.result_type() != Type::Void && op.box_index == position {
                found = (op.arity >= 1).then_some(op.args_pos);
                return false;
            }
            true
        });
        let tagged =
            crate::opencoder::TraceRecordBuffer::encoded_arg_at(trb.ops_bytes(), found?, 0);
        Some(match self.untag_snapshot(tagged) {
            SnapshotTagged::Box(r, _) => r,
            SnapshotTagged::Const(v, Type::Ref) => OpRef::ConstPtr(v as u32),
            SnapshotTagged::Const(v, Type::Int) => OpRef::const_int(v),
            SnapshotTagged::Const(v, Type::Float) => OpRef::const_float(f64::from_bits(v as u64)),
            SnapshotTagged::Const(_, Type::Void) => return None,
        })
    }

    /// Fill `self.ops` from the byte buffer so `&[Op]` readers
    /// (`get_op_by_raw_pos`, tests after `into_recorder`) see the
    /// materialized trace. Re-walks when `slots` has grown since the last
    /// fill (`opencoder.py Trace.get_iter`).
    pub fn materialize_into_ops(&mut self) {
        if self.trb.is_some() && self.ops.len() != self.slots.len() {
            *self.ops = self.materialize_ops();
        }
    }

    /// Get an operation by its raw u32 position, ignoring the variant
    /// tag. Use this when iterating a numeric position range without
    /// knowing each op's RPython `box.type` upfront — the typed lookup
    /// `get_op_by_pos` requires the variant to match (variant-aware Eq).
    pub fn get_op_by_raw_pos(&self, raw: u32) -> Option<&Op> {
        self.ops
            .iter()
            .find(|op| op.pos().get().raw() == raw && op.opcode.result_type() != Type::Void)
            .map(|op| &**op)
    }

    /// Stamp the concrete runtime value on the canonical frontend object
    /// for `box_id` (`history.py *FrontendOp.setint` / `_make_op`).
    /// Inputargs keep their original `get_position()` as the payload;
    /// value ops use the never-rewound box id. Void ops have no value
    /// slot. Returns `false` if `box_id` is past the recorded range or a
    /// dead failarg hole.
    #[track_caller]
    pub(crate) fn set_concrete_at(&self, box_id: u32, value: Value) -> bool {
        // Follow a forwarding stub before stamping (`minimark.py`
        // `id_or_identityhash`). Do not owner-root the slot: `_resref` is
        // traced only while the box is reachable.
        // Only nursery objects can carry a forwarding stub (`gc_current_object_address`
        // returns `addr` unchanged outside the nursery), and `assert_stamped_ref_is_live_object`
        // is a no-op unless stress-trace-alloc is enabled. Guard `gc_owns_object` behind
        // the lock-free nursery check so non-nursery refs (types, dicts, code objects)
        // never contend on the GC lock just to stamp a concrete value.
        let value = match value {
            Value::Ref(r) if !r.is_null() && r != GcRef::NO_CONCRETE => {
                let r = if majit_gc::gc_is_nursery_object(r.0) && majit_gc::gc_owns_object(r.0) {
                    GcRef(majit_gc::gc_current_object_address(r.0))
                } else {
                    r
                };
                majit_gc::assert_stamped_ref_is_live_object(r.0);
                Value::Ref(r)
            }
            other => other,
        };
        if let Some(ia) = self.inputarg_at(box_id) {
            ia.set_value(value);
            Self::note_position_list(&self.young_inputarg_positions, box_id, value);
            true
        } else if box_id < self.max_num_inputargs {
            false
        } else if let Some(vs) = self.value_slot(box_id) {
            let position = vs.position;
            vs.set_concrete(Some(value), &self.arena);
            self.note_concrete_ref(box_id, value);
            // The decoded producer at `position` belongs to the box that is
            // live there. A cut box keeps its own `_resref`
            // (`history.py` `RefFrontendOp`) and shares only the number.
            if self.live_box_id_at(position) == Some(box_id)
                && let Some(op) = self
                    .ops
                    .iter()
                    .find(|op| op.pos().get().raw() == position && op.result_type() != Type::Void)
            {
                op.set_value(value, &self.arena);
            }
            true
        } else if let Some(op) = self
            .ops
            .iter()
            .find(|op| op.pos().get().raw() == box_id && op.result_type() != Type::Void)
        {
            op.set_value(value, &self.arena);
            Self::note_position_list(&self.young_fallback_positions, box_id, value);
            true
        } else {
            false
        }
    }

    fn hold_unpublished_resref(&self, slot: usize, pin: majit_gc::shadow_stack::OwnerRootGuard) {
        let mut pins = self.unpublished_resrefs.borrow_mut();
        if slot >= pins.len() {
            pins.resize_with(slot + 1, || None);
        }
        pins[slot] = Some(pin);
    }

    /// Drop the unpublished `_resref` owner-root once a live box holds
    /// this FrontendOp (`registers_r` / snapshot / heapcache).
    pub(crate) fn publish_resref(&self, opref: OpRef) {
        if opref.is_constant() || opref.is_none() {
            return;
        }
        let Some(slot) = opref.raw().checked_sub(self.box_prefix()) else {
            return;
        };
        let mut pins = self.unpublished_resrefs.borrow_mut();
        if let Some(pin) = pins.get_mut(slot as usize) {
            *pin = None;
        }
    }

    fn unpublished_resref_at(&self, slot: usize) -> Option<GcRef> {
        self.unpublished_resrefs
            .borrow()
            .get(slot)
            .and_then(|p| p.as_ref())
            .map(|p| p.get())
    }

    /// history.py `RefFrontendOp._resref`: forward the concrete GCREF of
    /// one live FrontendOp / InputArg. `ConstPtr` values live on the
    /// OpRef itself and are walked separately.
    pub(crate) fn forward_concrete_ref(&self, opref: OpRef, visitor: &mut dyn FnMut(&mut GcRef)) {
        if opref.is_constant() {
            return;
        }
        let Some(Value::Ref(mut gcref)) = self.concrete_at(opref.raw()) else {
            return;
        };
        visitor(&mut gcref);
        self.set_concrete_at(opref.raw(), Value::Ref(gcref));
        self.publish_resref(opref);
    }

    /// Put a slot just stamped with a `Value::Ref` on
    /// [`Self::young_ref_slots`], once until the next minor collection.
    fn note_concrete_ref(&self, box_id: u32, value: Value) {
        let Some(vs) = self.value_slot(box_id) else {
            return;
        };
        let Value::Ref(gcref) = value else {
            vs.gc_referent.set(false);
            return;
        };
        if gcref.is_null() || gcref == GcRef::NO_CONCRETE {
            vs.gc_referent.set(false);
            return;
        }
        // Without an ownership hook nothing can tell a raw pointer from a
        // heap object; the slot then settles like any `Value::Ref`.
        // Outside the nursery, both `classify_young_owner` (`oldgen.young_rawmalloced_contains`)
        // and major `classify_owner` (`oldgen.contains`) test exact payload membership and
        // return `Some(owner)` for non-GC/interior/stack pointers, so `gc_owns_object` is
        // only needed inside the nursery (to distinguish interior nursery pointers from
        // exact object starts before reading `owner - GcHeader::SIZE`).
        let is_gc = if majit_gc::gc_is_nursery_object(gcref.0) {
            !majit_gc::gc_owns_object_hook_installed() || majit_gc::gc_owns_object(gcref.0)
        } else {
            true
        };
        vs.gc_referent.set(is_gc);
        if !vs.young_listed.replace(true) {
            self.young_ref_slots.borrow_mut().push(box_id);
        }
    }

    fn note_position_list(list: &RefCell<Vec<u32>>, position: u32, value: Value) {
        let Value::Ref(gcref) = value else {
            return;
        };
        if gcref.is_null() || gcref == GcRef::NO_CONCRETE {
            return;
        }
        let mut list = list.borrow_mut();
        if !list.contains(&position) {
            list.push(position);
        }
    }

    /// Settle one `_resref` cell: moved to where its referent went, cleared
    /// if the referent died (`invalidate_young_weakrefs`).
    fn settle_resref_cell(
        cell: &Cell<Option<Value>>,
        classify: &mut dyn FnMut(usize) -> Option<usize>,
    ) {
        let Some(Value::Ref(gcref)) = cell.get() else {
            return;
        };
        if gcref.is_null() || gcref == GcRef::NO_CONCRETE {
            return;
        }
        match classify(gcref.0) {
            Some(addr) if addr == gcref.0 => {}
            Some(addr) => cell.set(Some(Value::Ref(GcRef(addr)))),
            None => cell.set(None),
        }
    }

    /// Settle one slot's `Value::Ref` against a collection: moved to where
    /// its referent went, cleared if the referent died. A non-GC referent
    /// (raw / interior / stack pointer) stays put: `classify == None` is
    /// not "the object died".
    fn settle_concrete_ref(
        vs: &ValueSlot,
        classify: &mut dyn FnMut(usize) -> Option<usize>,
        arena: &CompileArena,
    ) {
        if !vs.gc_referent.get() {
            return;
        }
        Self::settle_resref_cell(&vs.concrete, classify);
        vs.stamp_frontend(arena);
    }

    /// Settle the value-slot `Value::Ref`s stamped since the last minor
    /// collection (`invalidate_young_weakrefs` over
    /// `young_objects_with_weakrefs`).
    ///
    /// history.py `RefFrontendOp._resref` is a field of the FrontendOp
    /// object, so it dies with a box nothing reaches; the live boxes were
    /// already forwarded by `forward_concrete_ref`. `value_slots` is the dense
    /// FrontendOp table and outlives those boxes, so the referent of a dead
    /// slot is settled the way a weakref target is. A slot left holding a
    /// freed address would otherwise be interned again by `materialize_ops`.
    ///
    /// A referent still `in_nursery` after the collection is a pinned
    /// survivor, which a later minor collection may move or free, so its slot
    /// stays on the list. `invalidate_young_weakrefs` clears a weakref to a
    /// pinned target instead; a slot here may belong to a live box, whose
    /// value must survive. Any other slot now names an old-generation
    /// referent, which only a major collection can free.
    pub(crate) fn settle_young_concrete_refs(
        &self,
        classify: &mut dyn FnMut(usize) -> Option<usize>,
        in_nursery: &dyn Fn(usize) -> bool,
    ) {
        let young = std::mem::take(&mut *self.young_ref_slots.borrow_mut());
        for box_id in young {
            let Some(vs) = self.value_slot(box_id) else {
                continue;
            };
            vs.young_listed.set(false);
            let unpublished = value_slot_index(box_id, self.box_prefix())
                .and_then(|slot| self.unpublished_resref_at(slot));
            if let Some(gcref) = unpublished {
                vs.concrete.set(Some(Value::Ref(gcref)));
            } else {
                Self::settle_concrete_ref(vs, classify, &self.arena);
            }
            if let Some(v) = vs.concrete.get()
                && let Value::Ref(gcref) = v
                && in_nursery(gcref.0)
            {
                self.note_concrete_ref(box_id, v);
            }
        }
        let young_ia = std::mem::take(&mut *self.young_inputarg_positions.borrow_mut());
        for position in young_ia {
            let Some(ia) = self.inputarg_at(position) else {
                continue;
            };
            Self::settle_resref_cell(&ia.value, classify);
            if let Some(v) = ia.get_value()
                && let Value::Ref(gcref) = v
                && in_nursery(gcref.0)
            {
                Self::note_position_list(&self.young_inputarg_positions, position, v);
            }
        }
        let young_fb = std::mem::take(&mut *self.young_fallback_positions.borrow_mut());
        for position in young_fb {
            let Some(op) = self
                .ops
                .iter()
                .find(|op| op.pos().get().raw() == position && op.result_type() != Type::Void)
            else {
                continue;
            };
            match op.get_value() {
                Some(Value::Ref(gcref)) if !gcref.is_null() && gcref != GcRef::NO_CONCRETE => {
                    match classify(gcref.0) {
                        Some(addr) if addr == gcref.0 => {
                            if in_nursery(gcref.0) {
                                Self::note_position_list(
                                    &self.young_fallback_positions,
                                    position,
                                    Value::Ref(gcref),
                                );
                            }
                        }
                        Some(addr) => {
                            op.refresh_value_ref(GcRef(addr));
                            if in_nursery(addr) {
                                Self::note_position_list(
                                    &self.young_fallback_positions,
                                    position,
                                    Value::Ref(GcRef(addr)),
                                );
                            }
                        }
                        None => op.clear_value(),
                    }
                }
                _ => {}
            }
        }
    }

    /// Settle every value-slot `Value::Ref` before a major collection sweeps
    /// (`invalidate_old_weakrefs`). Every slot that survived a minor
    /// collection is on upstream's `old_objects_with_weakrefs`, so the list
    /// is `value_slots` itself; a slot still on `young_ref_slots` may name an
    /// old referent this major frees, so it is settled here too.
    pub(crate) fn settle_concrete_refs(&self, classify: &mut dyn FnMut(usize) -> Option<usize>) {
        for (i, vs) in self.value_slots.iter().enumerate() {
            if let Some(gcref) = self.unpublished_resref_at(i) {
                vs.concrete.set(Some(Value::Ref(gcref)));
                continue;
            }
            Self::settle_concrete_ref(vs, classify, &self.arena);
        }
        for ia in self.inputargs.iter() {
            Self::settle_resref_cell(&ia.value, classify);
        }
        let fallback = std::mem::take(&mut *self.young_fallback_positions.borrow_mut());
        for position in fallback {
            let Some(op) = self
                .ops
                .iter()
                .find(|op| op.pos().get().raw() == position && op.result_type() != Type::Void)
            else {
                continue;
            };
            match op.get_value() {
                Some(Value::Ref(gcref)) if !gcref.is_null() && gcref != GcRef::NO_CONCRETE => {
                    match classify(gcref.0) {
                        Some(addr) if addr == gcref.0 => {
                            Self::note_position_list(
                                &self.young_fallback_positions,
                                position,
                                Value::Ref(gcref),
                            );
                        }
                        Some(addr) => {
                            op.refresh_value_ref(GcRef(addr));
                            Self::note_position_list(
                                &self.young_fallback_positions,
                                position,
                                Value::Ref(GcRef(addr)),
                            );
                        }
                        None => op.clear_value(),
                    }
                }
                _ => {}
            }
        }
    }

    /// Dense index space for a live-box visited bitset: inputargs plus
    /// value-slot FrontendOps. Front-end `OpRef::raw()` is the box id
    /// (InputArg payloads stay the reserved `_index` prefix). A `Vec<bool>`
    /// of this length is the recorder-sized marker, not an OpRef side table.
    pub(crate) fn frontend_visited_len(&self) -> usize {
        (self.next_box_id as usize)
            .max(self.max_num_inputargs as usize)
            .max(self.inputarg_heapc.len())
            .saturating_add(1)
    }

    /// Visited-bitset slot for a front-end value box. `OpRef::raw()` is the
    /// box id (or the InputArg position).
    pub(crate) fn frontend_box_visited_index(op: OpRef) -> Option<usize> {
        if op.is_constant() || op.is_none() || matches!(op, OpRef::VoidOp(_)) {
            return None;
        }
        Some(op.raw() as usize)
    }

    /// history.py `RefFrontendOp._heapc_deps` — boxes stored on a live
    /// FrontendOp are reachable through that object's fields.
    pub(crate) fn heapc_dep_boxes(&self, opref: OpRef) -> Vec<OpRef> {
        match <Self as majit_trace::heapcache::HeapcBoxes>::heapc(self, opref)
            .and_then(|rec| rec.deps.as_ref())
        {
            Some(deps) => deps
                .iter()
                .flatten()
                .copied()
                .filter(|d| !d.is_constant())
                .collect(),
            None => Vec::new(),
        }
    }

    /// Read the concrete runtime value stamped on the canonical frontend
    /// object for `box_id` (`history.py *FrontendOp.getint()`).
    /// Inputargs use `get_position()`; value ops use the box id. `None`
    /// when never stamped, a dead failarg hole, or out of range.
    #[inline]
    pub(crate) fn concrete_at(&self, box_id: u32) -> Option<Value> {
        if let Some(ia) = self.inputarg_at(box_id) {
            ia.get_value()
        } else if box_id < self.max_num_inputargs {
            None
        } else if let Some(vs) = self.value_slot(box_id) {
            vs.concrete.get()
        } else {
            self.ops
                .iter()
                .find(|op| op.pos().get().raw() == box_id && op.result_type() != Type::Void)
                .and_then(|op| op.get_value())
        }
    }

    pub(crate) fn hold_live_const_ptr(&self, opref: OpRef) {
        if let Some(index) = opref.const_ptr_index() {
            self.hold_const_ptr_index(index);
        }
    }

    fn hold_const_ptr_index(&self, index: u32) {
        if index == 0 {
            return;
        }
        let slot = (index as usize) & 15;
        if self.const_ptr_cache[slot].get() == index {
            return;
        }
        let h = index.wrapping_mul(0x9E37_79B9);
        let w0 = ((h >> 24) & 3) as usize;
        let m0 = 1u64 << (index & 63);
        let w1 = ((h >> 26) & 3) as usize;
        let m1 = 1u64 << ((h >> 18) & 63);
        let b0 = self.const_ptr_bloom[w0].get();
        let b1 = self.const_ptr_bloom[w1].get();
        let definitely_absent = (b0 & m0) == 0 || (b1 & m1) == 0;
        {
            let mut list = self.const_ptr_indexes.borrow_mut();
            // `VirtualState::retain_const_ptr_indexes` dedups. `box_for_operand`
            // hits the same ConstPtr on every use; a push-only list would
            // grow with the trace length and extra-area-walk that many times.
            if !definitely_absent && (list.last().copied() == Some(index) || list.contains(&index))
            {
                self.const_ptr_cache[slot].set(index);
                return;
            }
            if w0 == w1 {
                self.const_ptr_bloom[w0].set(b0 | m0 | m1);
            } else {
                self.const_ptr_bloom[w0].set(b0 | m0);
                self.const_ptr_bloom[w1].set(b1 | m1);
            }
            list.push(index);
        }
        self.attach_const_ptr_roots();
        self.const_ptr_cache[slot].set(index);
    }

    /// Publish `opencoder.Trace._refs` as soon as the recorder reaches its
    /// stable `MetaInterp.tracing` address. `TraceRecordBuffer` attachment is
    /// later because `initialize_virtualizable` can still append inputargs.
    /// RPython's `opencoder.Trace._refs` are ordinary GC fields throughout
    /// that interval; they never spend a minor collection detached.
    pub(crate) fn attach_const_ptr_roots(&self) {
        if self.const_ptr_area.borrow().is_some() {
            return;
        }
        if !majit_gc::shadow_stack::mutator_is_registered() {
            return;
        }
        let data = (&*self.const_ptr_indexes) as *const RefCell<Vec<u32>> as *const ();
        let area = unsafe {
            majit_gc::shadow_stack::MutatorExtraAreaGuard::new(
                walk_recorder_const_ptr_indexes,
                data,
                "recorder_const_ptrs",
            )
        };
        *self.const_ptr_area.borrow_mut() = Some(area);
    }
}

/// Extra-area holder for `history.py` `ConstPtr.value` table slots this
/// recorder interned. `walk_active_trace_refs` needs `&mut Trace` and
/// cannot run while `record_bytes` holds that borrow.
unsafe fn walk_recorder_const_ptr_indexes(data: *const (), visitor: &mut dyn FnMut(&mut GcRef)) {
    let indexes = unsafe { &*(data as *const RefCell<Vec<u32>>) };
    let list = indexes
        .try_borrow()
        .expect("recorder const_ptr_indexes borrow held across collection");
    let mut i = 0;
    while i < list.len() {
        majit_ir::const_ptr_table::trace_index(list[i], visitor);
        i += 1;
    }
}

impl majit_trace::heapcache::HeapcBoxes for Trace {
    fn heapc(&self, opref: OpRef) -> Option<&majit_trace::heapcache::HeapcRecord> {
        if opref.is_constant() {
            return None;
        }
        let pos = opref.raw() as usize;
        if pos < self.inputarg_heapc.len() {
            return Some(&self.inputarg_heapc[pos]);
        }
        self.value_slot(opref.raw()).map(|vs| &vs.heapc)
    }

    fn heapc_mut(&mut self, opref: OpRef) -> Option<&mut majit_trace::heapcache::HeapcRecord> {
        if opref.is_constant() {
            return None;
        }
        let pos = opref.raw() as usize;
        if pos < self.inputarg_heapc.len() {
            return Some(&mut self.inputarg_heapc[pos]);
        }
        self.value_slot_mut(opref.raw()).map(|vs| &mut vs.heapc)
    }

    fn box_value(&self, opref: OpRef) -> Option<Value> {
        if opref.is_constant() {
            return opref.inline_const_to_value();
        }
        self.concrete_at(opref.raw())
    }
}

impl Default for Trace {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use majit_ir::{Descr, DescrRef, FailDescr, Type};
    use std::sync::Arc;

    fn iarg(pos: u32) -> OpRef {
        OpRef::input_arg_int(pos)
    }

    fn farg(pos: u32) -> OpRef {
        OpRef::input_arg_float(pos)
    }

    fn rarg(pos: u32) -> OpRef {
        OpRef::input_arg_ref(pos)
    }

    fn iop(pos: u32) -> OpRef {
        OpRef::int_op(pos)
    }

    fn opt(rec: &Trace, r: OpRef) -> OpRef {
        rec.opref_for_optimizer(r)
    }

    fn vop(pos: u32) -> OpRef {
        OpRef::void_op(pos)
    }

    /// Put the original address back. `intern` finds a slot by the address
    /// currently stored there, so a forwarded slot would mint a second index.
    struct RestoreConstPtr {
        index: u32,
        addr: GcRef,
    }

    impl Drop for RestoreConstPtr {
        fn drop(&mut self) {
            majit_ir::const_ptr_table::set_slot(self.index, self.addr);
        }
    }

    fn intern_const_ptr(addr: GcRef) -> (OpRef, RestoreConstPtr) {
        let op = OpRef::const_ptr(addr);
        let index = op
            .const_ptr_index()
            .expect("non-null const ptr has an index");
        (op, RestoreConstPtr { index, addr })
    }

    /// A minimal FailDescr implementation for testing.
    #[derive(Debug)]
    struct TestFailDescr {
        index: u32,
    }

    impl majit_ir::Descr for TestFailDescr {
        fn index(&self) -> u32 {
            self.index
        }
        fn as_fail_descr(&self) -> Option<&dyn FailDescr> {
            Some(self)
        }
        fn as_fail_descr_arc(self: std::sync::Arc<Self>) -> Option<std::sync::Arc<dyn FailDescr>> {
            Some(self)
        }
    }

    impl FailDescr for TestFailDescr {
        fn fail_arg_types(&self) -> &[Type] {
            &[]
        }
    }

    fn make_fail_descr(index: u32) -> DescrRef {
        Arc::new(TestFailDescr { index })
    }

    /// `cut(pos)` truncates the recorded ops back to the saved position.
    #[test]
    fn cut_truncates_recorded_ops() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let saved = rec.get_position();
        let _add1 = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        let _add2 = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        assert_eq!(rec.num_ops(), 2);
        rec.cut(saved);
        assert_eq!(rec.num_ops(), 0);
        assert_eq!(rec.num_inputargs(), 1);
    }

    /// `RefOp.setref_base` rebinds `_resref`. Reassignment must replace the
    /// stamp cell, so a clone that still holds the previous stamp keeps A.
    #[test]
    fn stamp_frontend_rebinds_ref_without_overwriting_shared_slot() {
        let arena = CompileArena::new();
        let slot = ValueSlot {
            ty: Type::Ref,
            concrete: Cell::new(Some(Value::Ref(GcRef(0x1000)))),
            opcode: OpCode::New,
            heapc: majit_trace::heapcache::HeapcRecord::default(),
            young_listed: Cell::new(false),
            gc_referent: Cell::new(false),
            position: 0,
            frontend: std::cell::OnceCell::new(),
        };
        let operand = slot.frontend_operand(1, &arena);
        let op = operand.bound_op().expect("frontend op");
        let a = Value::Ref(GcRef(0x1000));
        assert_eq!(op.get_value(), Some(a));
        let other = (*op).clone();
        assert_eq!(other.get_value(), Some(a));
        let b = Value::Ref(GcRef(0x2000));
        slot.set_concrete(Some(b), &arena);
        assert_eq!(op.get_value(), Some(b));
        assert_eq!(other.get_value(), Some(a));

        let null_slot = ValueSlot {
            ty: Type::Ref,
            concrete: Cell::new(Some(Value::Ref(GcRef::NULL))),
            opcode: OpCode::New,
            heapc: majit_trace::heapcache::HeapcRecord::default(),
            young_listed: Cell::new(false),
            gc_referent: Cell::new(false),
            position: 1,
            frontend: std::cell::OnceCell::new(),
        };
        let null_operand = null_slot.frontend_operand(2, &arena);
        let null_op = null_operand.bound_op().expect("frontend op");
        assert_eq!(null_op.get_value(), Some(Value::Ref(GcRef::NULL)));
        null_slot.set_concrete(Some(b), &arena);
        assert_eq!(null_op.get_value(), Some(b));
    }

    /// `cut_at` rewinds the trace and leaves the cut FrontendOp alone
    /// (`opencoder.py` `Trace.cut_at`): its concrete value stays, on the
    /// slot and on an operand handed out before the cut, and its slot
    /// stays on `young_ref_slots` so a collection still settles it.
    #[test]
    fn cut_keeps_the_concrete_value_of_a_cut_box() {
        let mut rec = Trace::new();
        rec.record_input_arg(Type::Ref);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let kept = rec.record_op(OpCode::New, &[]);
        let saved = rec.get_position();
        let dropped = rec.record_op(OpCode::New, &[]);
        let young = GcRef(0x1000);
        assert!(rec.set_concrete_at(kept.raw(), Value::Ref(young)));
        assert!(rec.set_concrete_at(dropped.raw(), Value::Ref(young)));
        let retained = rec.box_for_operand(dropped);
        assert_eq!(rec.young_ref_slots.borrow().len(), 2);
        rec.cut(saved);
        assert_eq!(retained.get_value(), Some(Value::Ref(young)));
        assert_eq!(
            *rec.young_ref_slots.borrow(),
            vec![kept.raw(), dropped.raw()]
        );
        // The referent moves: the cut box follows it like a live one.
        let moved = GcRef(0x2000);
        rec.settle_young_concrete_refs(&mut |_| Some(moved.0), &|_| false);
        assert_eq!(retained.get_value(), Some(Value::Ref(moved)));
        assert!(rec.young_ref_slots.borrow().is_empty());
    }

    /// A cut box and the box recorded after the cut share a position.
    /// Stamping the cut box leaves the decoded producer of the live one
    /// alone.
    #[test]
    fn set_concrete_at_on_a_cut_box_leaves_the_live_producer_alone() {
        let mut rec = Trace::new();
        rec.record_input_arg(Type::Ref);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let saved = rec.get_position();
        let cut = rec.record_op(OpCode::New, &[]);
        rec.cut(saved);
        let live = rec.record_op(OpCode::New, &[]);
        assert_ne!(cut, live);
        let live_ref = GcRef(0x1000);
        assert!(rec.set_concrete_at(live.raw(), Value::Ref(live_ref)));
        rec.materialize_into_ops();
        let frontend = rec.box_for_operand(live);
        let producer = rec.operand_for_optimizer(&frontend);
        assert_eq!(producer.get_value(), Some(Value::Ref(live_ref)));
        assert!(rec.set_concrete_at(cut.raw(), Value::Ref(GcRef(0x2000))));
        assert_eq!(producer.get_value(), Some(Value::Ref(live_ref)));
        assert_eq!(frontend.get_value(), Some(Value::Ref(live_ref)));
    }

    /// A flag set on a box, then `cut` before it, then a new box at the
    /// same `_index`: the new FrontendOp record has no flags.
    #[test]
    fn cut_drops_heapc_flags_on_reused_index() {
        let mut rec = Trace::new();
        rec.record_input_arg(Type::Ref);
        let saved = rec.get_position();
        let first = rec.record_op(OpCode::New, &[]);
        let mut cache = majit_trace::heapcache::HeapCache::new();
        {
            let mut view = majit_trace::heapcache::HeapCacheViewMut::new(&mut cache, &mut rec);
            view.new_object(first);
            assert!(view.is_unescaped(first));
        }
        let first_pos = rec.position_of(first);
        rec.cut(saved);
        let second = rec.record_op(OpCode::New, &[]);
        assert_ne!(first, second);
        assert_eq!(rec.position_of(second), first_pos);
        let view = majit_trace::heapcache::HeapCacheView::new(&cache, &rec);
        assert!(!view.is_unescaped(second));
        assert!(!view.is_class_known(second));
        assert!(!view.saw_allocation(second));
    }

    /// An inputarg box gets and keeps a known-class flag (`warmstate.py`
    /// `wrap` builds `RefFrontendOp` for red arguments).
    #[test]
    fn inputarg_keeps_known_class_flag() {
        let mut rec = Trace::new();
        let ia = rec.record_input_arg(Type::Ref);
        let mut cache = majit_trace::heapcache::HeapCache::new();
        {
            let mut view = majit_trace::heapcache::HeapCacheViewMut::new(&mut cache, &mut rec);
            view.class_now_known(ia);
            assert!(view.is_class_known(ia));
        }
        let _ = rec.record_op(OpCode::New, &[]);
        let view = majit_trace::heapcache::HeapCacheView::new(&cache, &rec);
        assert!(view.is_class_known(ia));
    }

    #[test]
    fn box_for_operand_is_deterministic_per_position() {
        // The front-end box is named by its id for as long as it is traced
        // (`history.py` `FrontendOp` is one object from `_make_op` on); the
        // decoded producer is a separate object the optimizer side gets
        // (`opencoder.py` `TraceIterator._cache`), one per position.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        rec.materialize_into_ops();

        // ResOp box: every call names the same box id.
        let a = rec.box_for_operand(i1);
        let b = rec.box_for_operand(i1);
        assert_eq!(a.to_opref(), i1);
        assert_eq!(a, b, "same box must yield the same operand");
        // The operand carries the box's concrete value, also when it is
        // stamped after the operand was handed out.
        assert_eq!(a.get_value(), None);
        assert!(rec.set_concrete_at(i1.raw(), Value::Int(7)));
        assert_eq!(a.get_value(), Some(Value::Int(7)));
        assert_eq!(rec.box_for_operand(i1).get_value(), Some(Value::Int(7)));
        // Both resolve to the SAME decoded producer.
        let pa = rec.operand_for_optimizer(&a);
        let pb = rec.operand_for_optimizer(&b);
        assert_eq!(pa, pb, "same box must yield ptr_eq-equal producers");
        assert_eq!(
            pa.to_opref(),
            opt(&rec, i1),
            "the producer carries the box position"
        );

        // InputArg position: same invariant.
        let ia_a = rec.box_for_operand(i0);
        let ia_b = rec.box_for_operand(i0);
        assert_eq!(ia_a, ia_b);
        assert_eq!(ia_a.to_opref(), i0);

        // Distinct positions are distinct boxes.
        assert_ne!(rec.box_for_operand(i0), rec.box_for_operand(i1));
    }

    /// `opencoder.py Trace._cached_const_ptr`: repeated non-null pointers
    /// intern once in `_refs_dict`, and a moving collection re-keys it.
    #[test]
    fn const_ptr_operands_share_the_trace_ref_pool_and_rekey_after_gc() {
        let _const_ptr_table = crate::CONST_PTR_TABLE_TEST_LOCK.lock();
        let _serial = majit_ir::const_ptr_table::test_serial();
        let mut rec = Trace::new();
        rec.record_input_arg(Type::Ref);
        let (old, _restore) = intern_const_ptr(GcRef(0x98_0000_1000));
        rec.record_op(OpCode::SameAsR, &[old]);
        rec.record_op(OpCode::SameAsR, &[old]);
        {
            let trb = rec.trb.as_ref().expect("byte buffer");
            assert_eq!(trb._refs_dict.len(), 1, "same address interned once");
            assert_eq!(
                trb._refs.iter().filter(|&&a| a == 0x98_0000_1000).count(),
                1
            );
        }

        // `_refs` is a GcArray of GCREF the collector traces itself.
        // `walk_const_ptr_refs` rekeys `_refs_dict` from that array and
        // traces ConstPtr table slots the recorder still holds.
        majit_ir::const_ptr_table::walk(&mut |gcref| {
            if gcref.0 == 0x98_0000_1000 {
                gcref.0 += 0x1000;
            }
        });
        rec.walk_const_ptr_refs(&mut |_| {});
        assert_eq!(old.as_const_ptr(), Some(GcRef(0x98_0000_2000)));
        let trb = rec.trb.as_ref().expect("byte buffer");
        assert_eq!(trb._refs_dict.len(), 1, "same address interned once");
    }

    #[test]
    fn ref_pool_gc_visits_each_box_once_and_rekeys_overlapping_addresses() {
        let _const_ptr_table = crate::CONST_PTR_TABLE_TEST_LOCK.lock();
        let _serial = majit_ir::const_ptr_table::test_serial();
        let mut rec = Trace::new();
        rec.record_input_arg(Type::Ref);
        let base = 0x99_0000_0000usize;
        let mut restores = Vec::new();
        let constants: Vec<_> = (1usize..=4)
            .map(|i| {
                let (op, restore) = intern_const_ptr(GcRef(base + i * 0x1000));
                restores.push(restore);
                op
            })
            .collect();
        let _keep_intern_slots = restores;
        for &constant in &constants {
            rec.record_op(OpCode::SameAsR, &[constant]);
        }
        rec.record_guard(OpCode::GuardTrue, &[OpRef::const_int(1)], None);
        let mut visited = Vec::new();
        majit_ir::const_ptr_table::walk(&mut |reference| {
            if (base + 0x1000..base + 5 * 0x1000).contains(&reference.0) {
                visited.push(reference.0);
                reference.0 += 0x1000;
            }
        });
        rec.walk_const_ptr_refs(&mut |_| {});
        visited.sort_unstable();
        assert_eq!(
            visited,
            vec![base + 0x1000, base + 0x2000, base + 0x3000, base + 0x4000]
        );
        for (i, &constant) in constants.iter().enumerate() {
            assert_eq!(
                constant.as_const_ptr(),
                Some(GcRef(base + (i + 2) * 0x1000))
            );
        }
        let trb = rec.trb.as_ref().expect("byte buffer");
        assert_eq!(trb._refs_dict.len(), 4);
    }

    #[test]
    fn test_record_simple_loop() {
        // Trace: i0 -> i1 = int_add(i0, i0) -> jump(i1)
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        assert_eq!(i0, iarg(0));

        let i1 = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        assert_eq!(rec.position_of(i1), 1);

        rec.close_loop(&[i1]);
        let i1_pos = opt(&rec, i1);
        let trace = rec.get_trace();
        assert!(trace.is_loop());
        assert_eq!(trace.num_inputargs(), 1);
        assert_eq!(trace.num_ops(), 2); // IntAdd + Jump
        assert_eq!(trace.ops[0].opcode, OpCode::IntAdd);
        assert_eq!(trace.ops[1].opcode, OpCode::Jump);
        assert_eq!(trace.ops[1].arg(0).to_opref(), i1_pos);
    }

    #[test]
    fn test_record_with_guard() {
        // i0 -> guard_true(i0) -> i1 = int_add(i0, i0) -> jump(i1)
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);

        let descr = make_fail_descr(0);
        let _g = rec.record_guard(OpCode::GuardTrue, &[i0], Some(descr));

        let i1 = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        rec.close_loop(&[i1]);

        let trace = rec.get_trace();
        assert_eq!(trace.num_ops(), 3); // GuardTrue + IntAdd + Jump
        assert!(trace.ops[0].opcode.is_guard());
        assert!(trace.ops[0].has_descr());
    }

    #[test]
    fn test_record_finish() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_op(OpCode::IntAdd, &[i0, i0]);

        let descr = make_fail_descr(99);
        rec.finish(&[i1], descr);

        let trace = rec.get_trace();
        assert!(trace.is_finished());
        assert!(!trace.is_loop());
    }

    #[test]
    fn test_record_multiple_inputargs() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let r0 = rec.record_input_arg(Type::Ref);
        let f0 = rec.record_input_arg(Type::Float);
        assert_eq!(i0, iarg(0));
        assert_eq!(r0, rarg(1));
        assert_eq!(f0, farg(2));
        assert_eq!(rec.num_inputargs(), 3);

        let i1 = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        rec.close_loop(&[i1, r0, f0]);

        let trace = rec.get_trace();
        assert_eq!(trace.num_inputargs(), 3);
        assert_eq!(trace.inputargs[0].tp.get(), Type::Int);
        assert_eq!(trace.inputargs[1].tp.get(), Type::Ref);
        assert_eq!(trace.inputargs[2].tp.get(), Type::Float);
    }

    #[test]
    fn test_record_input_arg_with_value_stamps_at_birth() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg_with_value(Type::Int, Some(Value::Int(42)));
        let r0 = rec.record_input_arg(Type::Ref);
        assert_eq!(rec.concrete_at(i0.raw()), Some(Value::Int(42)));
        assert_eq!(rec.concrete_at(r0.raw()), None);
    }

    #[test]
    fn test_record_guard_with_value_born_with_concrete() {
        let mut rec = Trace::new();
        let _i0 = rec.record_input_arg(Type::Int);
        let g = rec.record_guard_with_value(
            OpCode::GuardException,
            &[OpRef::const_int(1)],
            None,
            Some(Value::Ref(GcRef(0xabc))),
        );
        assert_eq!(rec.concrete_at(g.raw()), Some(Value::Ref(GcRef(0xabc))));
    }

    #[test]
    fn test_load_box_from_cpu_births_reserved_inputarg() {
        let mut rec = Trace::with_input_layout(&[Type::Int, Type::Ref], &[true, true]);
        let opref = rec.load_box_from_cpu(0, Type::Int, Value::Int(7));
        assert_eq!(opref, OpRef::input_arg_int(0));
        assert_eq!(rec.concrete_at(0), Some(Value::Int(7)));
        let r = rec.load_box_from_cpu(1, Type::Ref, Value::Ref(GcRef(0xdef)));
        assert_eq!(r, OpRef::input_arg_ref(1));
        assert_eq!(rec.concrete_at(1), Some(Value::Ref(GcRef(0xdef))));
    }

    #[test]
    fn test_opref_assignment() {
        // Value-producing `OpRef.raw()` is opencoder `_index`. Void ops
        // are named by op-sequence position, not `_index`.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_input_arg(Type::Int);
        assert_eq!(i0, iarg(0));
        assert_eq!(i1, iarg(1));

        let i2 = rec.record_op(OpCode::IntAdd, &[i0, i1]);
        assert_eq!(rec.position_of(i2), 2);

        let descr = make_fail_descr(0);
        let g0 = rec.record_guard(OpCode::GuardTrue, &[i2], Some(descr));
        assert_eq!(g0, vop(3));

        let i3 = rec.record_op(OpCode::IntSub, &[i2, i0]);
        assert_eq!(rec.position_of(i3), 3);

        rec.close_loop(&[i3, i1]);
        let trace = rec.get_trace();

        // Value ops use `_index`; void ops use the all-ops `_count`.
        assert_eq!(trace.ops[0].pos().get(), iop(2)); // IntAdd
        assert_eq!(trace.ops[1].pos().get(), vop(3)); // GuardTrue
        assert_eq!(trace.ops[2].pos().get(), iop(3)); // IntSub
        assert_eq!(trace.ops[3].pos().get(), vop(5)); // Jump
    }

    #[test]
    fn byte_buffer_materialize_keeps_index_positions() {
        // history.py record + opencoder.py get_iter: bytes during
        // record, ResOp objects only at iterate. Value `OpRef.raw()` is
        // `_index` and survives materialize so snapshots still match.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let i2 = rec.record_op(OpCode::IntAdd, &[i0, i1]);
        let g0 = rec.record_guard(OpCode::GuardTrue, &[i2], None);
        rec.set_last_op_resume_position(7);
        rec.close_loop(&[i2, i1]);
        assert_eq!(rec.num_ops(), 3);
        let i2_pos = opt(&rec, i2);
        let (inputs, ops) = rec.into_parts();
        assert_eq!(inputs.len(), 2);
        assert_eq!(ops.len(), 3);
        assert_eq!(ops[0].opcode, OpCode::IntAdd);
        assert_eq!(ops[0].pos().get(), i2_pos);
        assert_eq!(ops[1].opcode, OpCode::GuardTrue);
        assert_eq!(ops[1].pos().get(), g0);
        assert_eq!(ops[1].rd_resume_position(), 7);
        assert_eq!(ops[2].opcode, OpCode::Jump);
    }

    #[test]
    fn get_iter_for_optimizer_remints_live_inputargs_once() {
        // compile_bridge get_iter: hole-filtered live inputargs remint
        // densely. Resume comes from the slot overlay / descr varint;
        // fail_args are absent until `store_final_boxes_in_guard`.
        let mut rec =
            Trace::with_input_layout(&[Type::Int, Type::Ref, Type::Int], &[true, false, true]);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let add = rec.record_op(
            OpCode::IntAdd,
            &[OpRef::input_arg_int(0), OpRef::input_arg_int(2)],
        );
        rec.record_guard(OpCode::GuardTrue, &[add], None);
        rec.set_last_op_resume_position(4);
        rec.close_loop(&[add]);
        let live = rec.live_inputargs_cloned();
        let (ops, reminted, cache, _arena) = rec
            .get_iter_for_optimizer(&live, 1000)
            .expect("byte buffer");
        assert_eq!(
            reminted
                .iter()
                .map(|arg| (arg.index, arg.tp.get()))
                .collect::<Vec<_>>(),
            vec![(1000, Type::Int), (1001, Type::Int)]
        );
        assert_eq!(ops[0].opcode, OpCode::IntAdd);
        assert_eq!(ops[1].opcode, OpCode::GuardTrue);
        assert_eq!(ops[1].rd_resume_position(), 4);
        assert!(ops[1].guard_fail_args().is_none());
        assert!(
            cache[0]
                .as_ref()
                .is_some_and(|a| a.same_box(&ops[0].arg(0))),
            "unique_cache must reuse ByteTraceIter inputarg identity"
        );
        assert_eq!(
            cache[0].as_ref().map(|a| a.to_opref()),
            Some(OpRef::input_arg_int(1000))
        );
        assert_eq!(
            cache[2].as_ref().map(|a| a.to_opref()),
            Some(OpRef::input_arg_int(1001))
        );
    }

    #[test]
    fn byte_buffer_snapshot_roundtrip_keeps_boxes() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let add = rec.record_op(OpCode::IntAdd, &[i0, i1]);
        let _g = rec.record_guard(OpCode::GuardTrue, &[add], None);
        let snapshot = Snapshot {
            resume_position: -1,
            frames: vec![SnapshotFrame {
                jitcode_index: 3,
                pc: 11,
                boxes: vec![
                    SnapshotTagged::Box(i0, Type::Int),
                    SnapshotTagged::Box(add, Type::Int),
                    SnapshotTagged::Const(7, Type::Int),
                ],
            }],
            vable_boxes: vec![SnapshotTagged::Box(i1, Type::Int)],
            vref_boxes: Vec::new(),
        };
        let id = rec.encode_captured_snapshot(&snapshot);
        assert_eq!(id, 0);
        let decoded = rec.decode_captured_snapshots().expect("byte mode");
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].frames.len(), 1);
        assert_eq!(decoded[0].frames[0].jitcode_index, 3);
        assert_eq!(decoded[0].frames[0].pc, 11);
        assert_eq!(decoded[0].frames[0].boxes, snapshot.frames[0].boxes);
        assert_eq!(decoded[0].vable_boxes, snapshot.vable_boxes);
        assert!(decoded[0].vref_boxes.is_empty());
    }

    #[test]
    fn direct_multi_frame_snapshot_matches_tagged_encoding() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let r0 = rec.record_input_arg(Type::Ref);
        rec.attach_byte_buffer(Arc::new(crate::MetaInterpStaticData::new()));
        let add = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        let snapshot = Snapshot {
            resume_position: -1,
            frames: vec![
                SnapshotFrame {
                    jitcode_index: 3,
                    pc: 11,
                    boxes: vec![SnapshotTagged::Box(i0, Type::Int)],
                },
                SnapshotFrame {
                    jitcode_index: 5,
                    pc: 17,
                    boxes: vec![],
                },
                SnapshotFrame {
                    jitcode_index: 9,
                    pc: 23,
                    boxes: vec![
                        SnapshotTagged::Box(add, Type::Int),
                        SnapshotTagged::Const(7, Type::Int),
                        SnapshotTagged::Box(r0, Type::Ref),
                    ],
                },
            ],
            vable_boxes: vec![SnapshotTagged::Box(r0, Type::Ref)],
            vref_boxes: vec![SnapshotTagged::Box(i0, Type::Int)],
        };
        rec.record_guard(OpCode::GuardTrue, &[add], None);
        let tagged = rec.encode_captured_snapshot(&snapshot);
        rec.record_guard(OpCode::GuardTrue, &[add], None);
        let direct = rec.encode_snapshot_from_oprefs(
            &[
                (3, 11, 0, &[i0]),
                (5, 17, 0, &[]),
                (9, 23, 0, &[add, OpRef::const_int(7), r0]),
            ],
            &snapshot.vable_boxes,
            &snapshot.vref_boxes,
        );
        let decoded = rec.decode_captured_snapshots().unwrap();
        let tagged = Snapshot::by_resume_position(&decoded, tagged).unwrap();
        let direct = Snapshot::by_resume_position(&decoded, direct).unwrap();
        assert_eq!(tagged.frames.len(), direct.frames.len());
        for (tagged, direct) in tagged.frames.iter().zip(&direct.frames) {
            assert_eq!(tagged.jitcode_index, direct.jitcode_index);
            assert_eq!(tagged.pc, direct.pc);
            assert_eq!(tagged.boxes, direct.boxes);
        }
        assert_eq!(tagged.vable_boxes, direct.vable_boxes);
        assert_eq!(tagged.vref_boxes, direct.vref_boxes);
    }

    struct PausedSnapshotTestFrame {
        coordinate: (u32, u32),
        boxes: Vec<OpRef>,
        memo: ParentSnapshotMemo,
        reads: std::cell::Cell<usize>,
    }

    impl SnapshotFrameSource for PausedSnapshotTestFrame {
        type Error = std::convert::Infallible;
        fn snapshot_coordinate(&self) -> Result<(u32, u32), Self::Error> {
            Ok(self.coordinate)
        }
        fn snapshot_boxes(&self) -> Result<&[OpRef], Self::Error> {
            self.reads.set(self.reads.get() + 1);
            Ok(&self.boxes)
        }
        fn parent_snapshot(&self) -> &ParentSnapshotMemo {
            &self.memo
        }
    }

    fn paused_snapshot_test_frames() -> Vec<PausedSnapshotTestFrame> {
        (0..3)
            .map(|i| PausedSnapshotTestFrame {
                coordinate: (i + 1, i * 10),
                boxes: vec![OpRef::const_int(i as i64 + 7)],
                memo: Default::default(),
                reads: std::cell::Cell::new(0),
            })
            .collect()
    }

    #[test]
    fn paused_parent_memo_decodes_like_uncached_capture_and_reads_parents_once() {
        let mut rec = Trace::new();
        rec.attach_byte_buffer(Arc::new(crate::MetaInterpStaticData::new()));
        let frames = paused_snapshot_test_frames();
        let mut offsets = Vec::new();
        for _ in 0..2 {
            rec.record_guard(OpCode::GuardTrue, &[OpRef::const_int(1)], None);
            offsets.push(rec.encode_snapshot_from_frames(&frames, &[], &[]).unwrap());
        }
        assert_eq!(frames[0].reads.get(), 1);
        assert_eq!(frames[1].reads.get(), 1);
        assert_eq!(frames[2].reads.get(), 2);
        assert_eq!(rec.trb.as_ref().unwrap()._total_snapshots, 4);
        rec.record_guard(OpCode::GuardTrue, &[OpRef::const_int(1)], None);
        let uncached = rec.encode_snapshot_from_oprefs(
            &frames
                .iter()
                .map(|f| (f.coordinate.0, f.coordinate.1, 0, f.boxes.as_slice()))
                .collect::<Vec<_>>(),
            &[],
            &[],
        );
        let decoded = rec.decode_captured_snapshots().unwrap();
        let expected = Snapshot::by_resume_position(&decoded, uncached).unwrap();
        for offset in offsets {
            let actual = Snapshot::by_resume_position(&decoded, offset).unwrap();
            assert_eq!(actual.frames.len(), expected.frames.len());
            for (actual, expected) in actual.frames.iter().zip(&expected.frames) {
                assert_eq!(
                    (actual.jitcode_index, actual.pc),
                    (expected.jitcode_index, expected.pc)
                );
                assert_eq!(actual.boxes, expected.boxes);
            }
        }
    }

    #[test]
    fn changed_parent_invalidates_descendant_chain_and_other_recorders_do_not_reuse_it() {
        let mut rec = Trace::new();
        rec.attach_byte_buffer(Arc::new(crate::MetaInterpStaticData::new()));
        let mut frames = paused_snapshot_test_frames();
        rec.record_guard(OpCode::GuardTrue, &[OpRef::const_int(1)], None);
        let original = rec.encode_snapshot_from_frames(&frames, &[], &[]).unwrap();
        frames[0].coordinate.1 = 99;
        frames[0].boxes[0] = OpRef::const_int(42);
        frames[0].memo.invalidate();
        rec.record_guard(OpCode::GuardTrue, &[OpRef::const_int(1)], None);
        let changed = rec.encode_snapshot_from_frames(&frames, &[], &[]).unwrap();
        assert_eq!(
            frames[1].reads.get(),
            2,
            "changed enclosing node invalidates the child link"
        );
        let decoded = rec.decode_captured_snapshots().unwrap();
        let old = Snapshot::by_resume_position(&decoded, original).unwrap();
        let new = Snapshot::by_resume_position(&decoded, changed).unwrap();
        assert_eq!(old.frames[0].pc, 0);
        assert_eq!(new.frames[0].pc, 99);
        assert_eq!(
            new.frames[0].boxes,
            vec![SnapshotTagged::Const(42, Type::Int)]
        );
        let mut other = Trace::new();
        other.attach_byte_buffer(Arc::new(crate::MetaInterpStaticData::new()));
        other
            .encode_snapshot_from_frames(&frames, &[], &[])
            .unwrap();
        assert_eq!(frames[0].reads.get(), 3);
        assert_eq!(frames[1].reads.get(), 3);
    }

    #[test]
    fn cut_then_record_guard_resumes_at_byte_offsets() {
        // Cross-step blocker 3: after resume positions are byte offsets,
        // a cut that rewinds ops must leave surviving guards pointing at
        // their `_snapshot_data` offsets, and a later guard must get a
        // new offset. `cut_at` does not rewind snapshot bytes.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        rec.record_guard(OpCode::GuardTrue, &[i0], None);
        let frame = |pc: u32| SnapshotFrame {
            jitcode_index: 1,
            pc,
            boxes: vec![SnapshotTagged::Box(i0, Type::Int)],
        };
        let off0 = rec.encode_captured_snapshot(&Snapshot {
            resume_position: -1,
            frames: vec![frame(11)],
            vable_boxes: vec![],
            vref_boxes: vec![],
        });
        rec.set_last_op_resume_position(off0);
        let after_first = rec.get_position();
        let snap_bytes = after_first.snapshot_data_len;

        let add = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        rec.record_guard(OpCode::GuardFalse, &[add], None);
        let off1 = rec.encode_captured_snapshot(&Snapshot {
            resume_position: -1,
            frames: vec![frame(22)],
            vable_boxes: vec![],
            vref_boxes: vec![],
        });
        rec.set_last_op_resume_position(off1);
        assert!(off1 > off0);
        let after_second_len = rec.get_position().snapshot_data_len;
        assert!(after_second_len > snap_bytes);

        rec.cut(after_first);
        // `cut_at` does not rewind snapshot bytes. Walking live guards
        // after the cut is what drops the discarded capture.
        assert_eq!(rec.get_position().snapshot_data_len, after_second_len);
        let after_cut_len = rec.get_position().snapshot_data_len;

        rec.record_guard(OpCode::GuardValue, &[i0, OpRef::const_int(0)], None);
        let off2 = rec.encode_captured_snapshot(&Snapshot {
            resume_position: -1,
            frames: vec![frame(33)],
            vable_boxes: vec![],
            vref_boxes: vec![],
        });
        rec.set_last_op_resume_position(off2);
        assert_ne!(off0, off2);
        assert!(off2 > off0);
        assert!(rec.get_position().snapshot_data_len > after_cut_len);

        let ops = rec.materialize_ops();
        let guards: Vec<_> = ops.iter().filter(|op| op.opcode.is_guard()).collect();
        assert_eq!(guards.len(), 2);
        assert_eq!(guards[0].opcode, OpCode::GuardTrue);
        assert_eq!(guards[0].rd_resume_position(), off0);
        assert_eq!(guards[1].opcode, OpCode::GuardValue);
        assert_eq!(guards[1].rd_resume_position(), off2);
    }

    #[test]
    fn guard_with_marker_descr_keeps_stream_placeholder() {
        // `generate_guard` records descr=None; a foriter marker lives on
        // the FrontendSlot. The stream descr slot stays the 0-placeholder
        // so `create_top_snapshot` can rewind it.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let marker = make_fail_descr(7);
        rec.record_guard(OpCode::GuardTrue, &[i0], Some(marker.clone()));
        let frame = SnapshotFrame {
            jitcode_index: 1,
            pc: 11,
            boxes: vec![SnapshotTagged::Box(i0, Type::Int)],
        };
        let off = rec.encode_captured_snapshot(&Snapshot {
            resume_position: -1,
            frames: vec![frame],
            vable_boxes: vec![],
            vref_boxes: vec![],
        });
        rec.set_last_op_resume_position(off);
        let ops = rec.materialize_ops();
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].rd_resume_position(), off);
        assert!(ops[0].has_descr());
        assert!(std::sync::Arc::ptr_eq(&ops[0].getdescr().unwrap(), &marker));
    }

    #[test]
    fn recapture_of_last_guard_restamps_named_slot() {
        // First capture occupies `_snapshot_data`; a second capture while
        // the same guard is still last must not rewind a non-placeholder
        // descr slot (`create_top_snapshot` `_pos -= 2` only for `\x00\x00`).
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        rec.record_guard(OpCode::GuardTrue, &[i0], None);
        let frame = |pc: u32| SnapshotFrame {
            jitcode_index: 1,
            pc,
            boxes: vec![SnapshotTagged::Box(i0, Type::Int)],
        };
        let off0 = rec.encode_captured_snapshot(&Snapshot {
            resume_position: -1,
            frames: vec![frame(11)],
            vable_boxes: vec![],
            vref_boxes: vec![],
        });
        rec.set_last_op_resume_position(off0);
        rec.record_guard(OpCode::GuardFalse, &[i0], None);
        let off1 = rec.encode_captured_snapshot(&Snapshot {
            resume_position: -1,
            frames: vec![frame(22)],
            vable_boxes: vec![],
            vref_boxes: vec![],
        });
        rec.set_last_op_resume_position(off1);
        assert!(off1 > off0);
        let off2 = rec.encode_captured_snapshot(&Snapshot {
            resume_position: -1,
            frames: vec![frame(33)],
            vable_boxes: vec![],
            vref_boxes: vec![],
        });
        rec.set_last_op_resume_position(off2);
        assert!(off2 > off1);
        let ops = rec.materialize_ops();
        let guards: Vec<_> = ops.iter().filter(|op| op.opcode.is_guard()).collect();
        assert_eq!(guards.len(), 2);
        assert_eq!(guards[0].rd_resume_position(), off0);
        assert_eq!(guards[1].rd_resume_position(), off2);

        let decoded = rec.decode_captured_snapshots().expect("byte mode");
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].frames[0].pc, 11);
        assert_eq!(decoded[1].frames[0].pc, 33);
        assert_eq!(
            rec.captured_resume_positions(),
            vec![off0 as usize, off2 as usize]
        );
        assert_eq!(rec.snapshot_offset_count(), 2);
        assert_eq!(rec.captured_frame_count(), 2);
    }

    #[test]
    fn byte_bridge_resume_contains_offsets_in_snapshot_data() {
        // resume.py finish → get_snapshot_iter(rd_resume_position). The
        // index is a byte offset into `_snapshot_data`, including a
        // superseded capture whose descr slot was later patched.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        rec.record_guard(OpCode::GuardTrue, &[i0], None);
        let frame = |pc: u32| SnapshotFrame {
            jitcode_index: 1,
            pc,
            boxes: vec![SnapshotTagged::Box(i0, Type::Int)],
        };
        let off0 = rec.encode_captured_snapshot(&Snapshot {
            resume_position: -1,
            frames: vec![frame(11)],
            vable_boxes: vec![],
            vref_boxes: vec![],
        });
        rec.set_last_op_resume_position(off0);
        rec.record_guard(OpCode::GuardFalse, &[i0], None);
        let off1 = rec.encode_captured_snapshot(&Snapshot {
            resume_position: -1,
            frames: vec![frame(22)],
            vable_boxes: vec![],
            vref_boxes: vec![],
        });
        rec.set_last_op_resume_position(off1);
        let feed = ByteBridgeResume::from_recorder(&rec, Vec::new());
        assert!(feed.contains(off0));
        assert!(feed.contains(off1));
        assert!(!feed.contains(-1));
        let data_len = rec.get_position().snapshot_data_len as i32;
        assert!(data_len > off1);
        assert!(feed.contains(data_len - 1));
        assert!(!feed.contains(data_len));
    }

    #[test]
    fn byte_buffer_materialize_jump_over_extra_inputargs() {
        // pyjitpl.py `initialize_virtualizable` appends vable boxes onto
        // `original_boxes` before `create_empty_history`. The byte buffer
        // must be sized to that full cap so JUMP TAGBOX args past the
        // portal reds resolve.
        let mut rec = Trace::new();
        let portal = rec.record_input_arg(Type::Int);
        let extras: Vec<OpRef> = (0..8).map(|_| rec.record_input_arg(Type::Int)).collect();
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let mut jump_args = vec![portal];
        jump_args.extend(extras.iter().copied());
        rec.close_loop(&jump_args);
        let (inputs, ops) = rec.into_parts();
        assert_eq!(inputs.len(), 9);
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].opcode, OpCode::Jump);
        assert_eq!(ops[0].num_args(), 9);
    }

    #[test]
    #[should_panic(expected = "record_input_arg after attach_byte_buffer")]
    fn record_input_arg_after_attach_is_rejected() {
        let mut rec = Trace::new();
        rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        rec.record_input_arg(Type::Int);
    }

    #[test]
    fn tree_loop_cut_uses_op_count_not_byte_cursor() {
        let pos = TracePosition {
            _pos: 80,
            _count: 5,
            _index: 5,
            snapshot_data_len: 0,
            snapshot_array_data_len: 0,
            _box_id: 0,
        };
        assert!(pos.has_prefix_ops(2));
        assert_eq!(pos.tree_loop_op_index(2), 3);
        assert!(
            !TracePosition {
                _pos: 2,
                _count: 2,
                _index: 2,
                snapshot_data_len: 0,
                snapshot_array_data_len: 0,
                _box_id: 0,
            }
            .has_prefix_ops(2)
        );
    }

    #[test]
    fn into_parts_reuses_materialized_ops() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        rec.record_op(OpCode::IntAdd, &[i0, i0]);
        rec.materialize_into_ops();
        let first = rec.ops()[0].clone();
        let (_, ops) = rec.into_parts();
        assert!(OpRc::ptr_eq(&first, &ops[0]));
    }

    thread_local! {
        static BUMP_LATER_CONST: std::cell::Cell<(u32, usize)> =
            const { std::cell::Cell::new((0, 0)) };
    }

    fn bump_later_const_slot() {
        let (index, addr) = BUMP_LATER_CONST.with(|cell| cell.get());
        majit_ir::const_ptr_table::set_slot(index, GcRef(addr));
        crate::opencoder::set_after_encode_hook_for_test(None);
    }

    /// An earlier argument's `_encode` can grow a trace pool and
    /// minor-collect before a later ConstPtr is encoded. The table slot
    /// moves; the address has to be read after that encode, not copied
    /// into a `Box::ConstPtr` ahead of it.
    #[test]
    fn later_const_ptr_is_reresolved_after_an_earlier_encode() {
        struct Restore {
            index: u32,
            addr: GcRef,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::opencoder::set_after_encode_hook_for_test(None);
                majit_ir::const_ptr_table::set_slot(self.index, self.addr);
            }
        }

        // Private sentinel. A small address collides with another test's
        // slot in this process-lifetime table.
        let original = GcRef(0x96E2_2000);
        let forwarded = GcRef(0x96E2_3000);
        let later = OpRef::const_ptr(original);
        let index = later.const_ptr_index().expect("non-null const ptr");
        let _restore = Restore {
            index,
            addr: original,
        };
        let mut rec = Trace::new();
        rec.attach_byte_buffer(Arc::new(crate::MetaInterpStaticData::new()));
        BUMP_LATER_CONST.with(|cell| cell.set((index, forwarded.0)));
        crate::opencoder::set_after_encode_hook_for_test(Some(bump_later_const_slot));
        rec.record_op(OpCode::PtrEq, &[OpRef::const_int(1), later]);
        let stored = rec.trb.as_ref().expect("byte buffer").current_ref(1);
        assert_eq!(stored, forwarded.0 as u64);
    }

    /// `write_tagged_array` must re-resolve each ConstPtr after an earlier
    /// box's `_encode`, the same way `record_bytes` does. The snapshot
    /// word is a table index; resolving it only after the previous encode
    /// reads the forwarded slot into `Trace._refs`.
    #[test]
    fn snapshot_later_const_ptr_is_reresolved_after_an_earlier_encode() {
        struct Restore {
            index: u32,
            addr: GcRef,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::opencoder::set_after_encode_hook_for_test(None);
                majit_ir::const_ptr_table::set_slot(self.index, self.addr);
            }
        }

        // recorder-owned 0x96E2_4/5/6000 intern keys. A sibling intern of
        // the same word `stamp_reuse`s the process-lifetime slot.
        let original_a = GcRef(0x96E2_4000);
        let original_b = GcRef(0x96E2_5000);
        let forwarded_b = GcRef(0x96E2_6000);
        let first = OpRef::const_ptr(original_a);
        let later = OpRef::const_ptr(original_b);
        let index_a = first.const_ptr_index().expect("non-null const ptr");
        let index = later.const_ptr_index().expect("non-null const ptr");
        let _restore_a = Restore {
            index: index_a,
            addr: original_a,
        };
        let _restore = Restore {
            index,
            addr: original_b,
        };
        for direct in [false, true] {
            majit_ir::const_ptr_table::set_slot(index, original_b);
            let mut rec = Trace::new();
            rec.attach_byte_buffer(Arc::new(crate::MetaInterpStaticData::new()));
            BUMP_LATER_CONST.with(|cell| cell.set((index, forwarded_b.0)));
            crate::opencoder::set_after_encode_hook_for_test(Some(bump_later_const_slot));
            if direct {
                rec.encode_snapshot_from_oprefs(
                    &[(3, 11, 0, &[later]), (5, 17, 0, &[first])],
                    &[],
                    &[],
                );
            } else {
                rec.encode_captured_snapshot(&Snapshot {
                    resume_position: -1,
                    frames: vec![],
                    vable_boxes: vec![
                        SnapshotTagged::const_ref(original_a.0),
                        SnapshotTagged::const_ref(original_b.0),
                    ],
                    vref_boxes: vec![],
                });
            }
            let stored = rec.trb.as_ref().expect("byte buffer").current_ref(2);
            assert_eq!(stored, forwarded_b.0 as u64);
        }
    }

    #[test]
    fn memoized_parent_consts_resolve_forwarded_slots_and_stay_in_trace_storage() {
        let _const_ptr_table = crate::CONST_PTR_TABLE_TEST_LOCK.lock();
        let (first, _restore_first) = intern_const_ptr(GcRef(0x96E3_1000));
        let (later, _restore_later) = intern_const_ptr(GcRef(0x96E3_2000));
        let forwarded = GcRef(0x96E3_3000);
        let mut rec = Trace::new();
        rec.attach_byte_buffer(Arc::new(crate::MetaInterpStaticData::new()));
        let mut frames = paused_snapshot_test_frames();
        frames[0].boxes = vec![first];
        frames[1].boxes = vec![later];
        frames[2].boxes.clear();
        BUMP_LATER_CONST.with(|cell| {
            cell.set((later.const_ptr_index().unwrap(), forwarded.0));
        });
        crate::opencoder::set_after_encode_hook_for_test(Some(bump_later_const_slot));
        for _ in 0..2 {
            rec.encode_snapshot_from_frames(&frames, &[], &[]).unwrap();
            assert_eq!(rec.trb.as_ref().unwrap().current_ref(2), forwarded.0 as u64);
        }
        assert_eq!(frames[0].reads.get(), 1);
        assert_eq!(frames[1].reads.get(), 1);
        assert_eq!(rec.trb.as_ref().unwrap()._total_snapshots, 4);
    }

    /// Byte TAGCONSTPTR numbering: `_refs[v]` goes to `getconst_ref` as
    /// `Const::Ref`, and a second number of the same snapshot reuses the tag.
    #[test]
    fn number_byte_snapshot_tagconstptr_pools_the_refs_address() {
        let _const_ptr_table = crate::CONST_PTR_TABLE_TEST_LOCK.lock();
        let addr = GcRef(0x9C_0000_1000);
        let (_cptr, _restore) = intern_const_ptr(addr);
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(Arc::new(crate::MetaInterpStaticData::new()));
        rec.record_guard(OpCode::GuardTrue, &[i0], None);
        let offset = rec.encode_captured_snapshot(&Snapshot {
            resume_position: -1,
            frames: vec![SnapshotFrame {
                jitcode_index: 1,
                pc: 10,
                boxes: vec![SnapshotTagged::const_ref(addr.0)],
            }],
            vable_boxes: vec![],
            vref_boxes: vec![],
        });
        let env = crate::resume::SimpleBoxEnv::new(majit_ir::CompileArena::new());
        let mut memo = crate::resume::ResumeDataLoopMemo::new();
        let first = rec
            .number_byte_snapshot(offset, &[], &mut memo, &env, -1)
            .expect("number TAGCONSTPTR snapshot");
        assert_eq!(memo.consts()[0].getref_base(), addr);
        let first_items = crate::resumecode::unpack_numbering(&first.create_numbering());
        let second = rec
            .number_byte_snapshot(offset, &[], &mut memo, &env, -1)
            .expect("renumber TAGCONSTPTR snapshot");
        let second_items = crate::resumecode::unpack_numbering(&second.create_numbering());
        assert_eq!(first_items, second_items);
        assert_eq!(memo.consts().len(), 1);
    }

    #[test]
    fn to_tree_loop_rewalks_byte_stream_after_close_loop() {
        // `unroll.py optimize_preamble` `trace.get_iter()` walks the live
        // buffer. An earlier `materialize_into_ops` (`set_op_fail_args`)
        // must not hide JUMP recorded by `close_loop`.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        rec.record_guard(OpCode::GuardTrue, &[i0], None);
        rec.materialize_into_ops();
        assert_eq!(rec.ops().len(), 1);
        rec.close_loop(&[i0]);
        let loop_ = rec.to_tree_loop();
        assert_eq!(loop_.ops.last().map(|op| op.opcode), Some(OpCode::Jump));
        assert_eq!(loop_.ops.len(), 2);
    }

    #[test]
    fn byte_mode_walk_forwards_trb_refs() {
        let _const_ptr_table = crate::CONST_PTR_TABLE_TEST_LOCK.lock();
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Ref);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let (cptr, _restore) = intern_const_ptr(GcRef(0x9A_0000_1000));
        rec.record_op(OpCode::GetfieldGcR, &[cptr]);
        rec.record_guard(OpCode::GuardTrue, &[i0], None);
        majit_ir::const_ptr_table::walk(&mut |gcref| {
            if gcref.0 == 0x9A_0000_1000 {
                gcref.0 = 0x9A_0000_2000;
            }
        });
        assert_eq!(cptr.as_const_ptr(), Some(GcRef(0x9A_0000_2000)));
        // Materialized args come from the stream's `_refs` GcArray, which
        // the collector forwards itself; this walk only moves the table.
        rec.materialize_into_ops();
        assert!(rec.ops()[1].guard_fail_args().is_none());
    }

    #[test]
    fn recorder_refs_attach_before_byte_buffer() {
        let _test_gil = crate::test_gil();
        struct UnregisterMutator(bool);
        impl Drop for UnregisterMutator {
            fn drop(&mut self) {
                if self.0 {
                    majit_gc::shadow_stack::unregister_mutator();
                }
            }
        }
        let registered_here = !majit_gc::shadow_stack::mutator_is_registered();
        if registered_here {
            majit_gc::shadow_stack::register_mutator();
        }
        let _mutator = UnregisterMutator(registered_here);

        let recorder = Box::new(Trace::new());
        recorder.attach_const_ptr_roots();

        assert!(recorder.const_ptr_area.borrow().is_some());
        assert!(recorder.trb.is_none());
    }

    #[test]
    fn walk_forwards_quasiimmut_constantfieldbox() {
        let _serial = majit_ir::const_ptr_table::test_serial();
        #[derive(Debug)]
        struct Handle;
        impl majit_ir::QuasiImmutHandle for Handle {
            fn is_current(&self) -> bool {
                true
            }
            fn register_loop_token(
                &self,
                _token: &std::sync::Arc<dyn majit_ir::QuasiImmutLoopToken>,
            ) {
            }
            fn instance_identity(&self) -> usize {
                1
            }
        }
        let field = std::sync::Arc::new(majit_ir::SimpleFieldDescr::new(0, 8, 8, Type::Ref, false))
            as DescrRef;
        let descr = std::sync::Arc::new(majit_ir::QuasiImmutDescr::new(
            field,
            0,
            std::sync::Arc::new(Handle),
            Some(Value::Ref(GcRef(0x1000))),
        )) as DescrRef;
        let mut rec = Trace::new();
        let obj = rec.record_input_arg(Type::Ref);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        rec.record_op_with_descr(OpCode::QuasiimmutField, &[obj], descr.clone());
        rec.walk_const_ptr_refs(&mut |gcref| gcref.0 += 0x1000);
        assert_eq!(
            descr.as_quasi_immut_descr().unwrap().constantfieldbox(),
            Some(Value::Ref(GcRef(0x2000)))
        );
    }

    #[test]
    fn quasiimmut_field_materialize_keeps_the_wrapper() {
        // `opencoder.py _encode_descr` sees `AbstractDescr.get_descr_index
        // == -1` and appends the wrapper to `Trace._descrs`. Forwarding
        // the field's `setup_descrs` slot would restore the FieldDescr
        // and drop the qmut (`heap.py` `isinstance(qmutdescr,
        // QuasiImmutDescr)`).
        #[derive(Debug)]
        struct Handle;
        impl majit_ir::QuasiImmutHandle for Handle {
            fn is_current(&self) -> bool {
                true
            }
            fn register_loop_token(
                &self,
                _token: &std::sync::Arc<dyn majit_ir::QuasiImmutLoopToken>,
            ) {
            }
            fn instance_identity(&self) -> usize {
                1
            }
        }
        let field = std::sync::Arc::new(majit_ir::SimpleFieldDescr::new(0, 8, 8, Type::Ref, false));
        field.set_descr_index(0);
        let qmut = std::sync::Arc::new(majit_ir::QuasiImmutDescr::new(
            field as DescrRef,
            0x10,
            std::sync::Arc::new(Handle),
            Some(Value::Ref(GcRef(0x1000))),
        )) as DescrRef;
        let mut rec = Trace::new();
        let obj = rec.record_input_arg(Type::Ref);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        rec.record_op_with_descr(OpCode::QuasiimmutField, &[obj], qmut.clone());
        let ops = rec.materialize_ops();
        assert_eq!(ops.len(), 1);
        let restored = ops[0].getdescr().expect("stream descr");
        assert!(restored.as_quasi_immut_descr().is_some());
        assert!(std::sync::Arc::ptr_eq(&restored, &qmut));
    }

    #[test]
    fn byte_mode_opcode_of_and_getfield_skip_voids() {
        // Value OpRef.raw() is `_index`; voids are `_count`. A DebugMergePoint
        // between two value ops must not hide the GetfieldGcR from
        // `opcode_of` / `getfield_gc_r_at` (byte-mode `ops` is empty).
        let mut rec = Trace::new();
        let obj = rec.record_input_arg(Type::Ref);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let dmp = rec.record_op(OpCode::DebugMergePoint, &[]);
        assert!(matches!(dmp, OpRef::VoidOp(_)));
        let field_sd =
            std::sync::Arc::new(majit_ir::SimpleFieldDescr::new(0, 8, 8, Type::Ref, false));
        let field = field_sd as DescrRef;
        let loaded = rec.record_op_with_descr(OpCode::GetfieldGcR, &[obj], field.clone());
        rec.set_concrete_at(loaded.raw(), Value::Ref(GcRef(0x20)));
        assert_eq!(rec.opcode_of(dmp), Some(OpCode::DebugMergePoint));
        assert_eq!(rec.opcode_of(loaded), Some(OpCode::GetfieldGcR));
        assert_eq!(rec.concrete_at(loaded.raw()), Some(Value::Ref(GcRef(0x20))));
        let (descr, base) = rec
            .getfield_gc_r_at(rec.position_of(loaded))
            .expect("GetfieldGcR args from the stream");
        assert!(std::sync::Arc::ptr_eq(&descr, &field));
        assert_eq!(base, obj);
        assert!(rec.ops().is_empty());
    }

    #[test]
    fn call_descriptor_uses_the_live_box_after_a_cut() {
        let mut rec = Trace::new();
        let x = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let start = rec.get_position();
        rec.record_op(OpCode::IntNeg, &[x]);
        rec.cut(start);
        let descr: DescrRef = std::sync::Arc::new(majit_ir::SimpleCallDescr::new(
            0,
            vec![],
            Type::Int,
            false,
            8,
            majit_ir::EffectInfo::default(),
        ));
        let result = rec.record_op_with_descr(OpCode::CallI, &[x], descr.clone());
        assert_ne!(rec.position_of(result), result.raw());
        assert!(std::sync::Arc::ptr_eq(
            &rec.value_descr(result).unwrap(),
            &descr
        ));
    }

    #[test]
    fn byte_mode_first_arg_of_after_cut_reads_the_boxes_own_op() {
        // A cut reuses `_index` but not box ids, so a box recorded after it
        // sits at a position lower than its id.
        let mut rec = Trace::new();
        let x = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let start = rec.get_position();
        rec.record_op(OpCode::IntAdd, &[x, x]);
        rec.record_op(OpCode::IntSub, &[x, x]);
        rec.cut(start);
        let funcbox = OpRef::const_int(0x1234_5678_9abc);
        let first = rec.record_op(OpCode::IntNeg, &[funcbox]);
        let second = rec.record_op(OpCode::IntNeg, &[x]);
        assert_ne!(rec.position_of(first), first.raw());
        assert_eq!(rec.first_arg_of(first), Some(funcbox));
        assert_eq!(rec.first_arg_of(second), Some(x));
    }

    #[test]
    fn byte_mode_snapshot_after_materialize_does_not_patch_intadd_zero() {
        // `clone_materialized_parts` fills `ops` and recording continues
        // in `slots`. Deciding "last is guard" from the stale `ops` copy
        // plus `last_descr_slot_is_placeholder` (any trailing `00 00`,
        // including TAGINT 0) overwrote `IntAdd(x, ConstInt(0))`.
        let mut rec = Trace::new();
        let x = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        rec.record_guard(OpCode::GuardTrue, &[x], None);
        rec.materialize_into_ops();
        rec.record_op(OpCode::IntAdd, &[x, OpRef::const_int(0)]);
        let snap = Snapshot {
            resume_position: -1,
            frames: vec![SnapshotFrame {
                jitcode_index: 0,
                pc: 0,
                boxes: vec![],
            }],
            vable_boxes: Vec::new(),
            vref_boxes: Vec::new(),
        };
        rec.encode_captured_snapshot(&snap);
        let ops = rec.materialize_ops();
        let add = ops
            .iter()
            .find(|op| op.opcode == OpCode::IntAdd)
            .expect("IntAdd recorded after the guard");
        assert_eq!(
            add.arg(1).to_opref(),
            OpRef::const_int(0),
            "IntAdd ConstInt(0) argument must survive snapshot capture"
        );
    }

    #[test]
    fn walk_forwards_pending_quasiimmut_before_slot() {
        let _serial = majit_ir::const_ptr_table::test_serial();
        #[derive(Debug)]
        struct Handle;
        impl majit_ir::QuasiImmutHandle for Handle {
            fn is_current(&self) -> bool {
                true
            }
            fn register_loop_token(
                &self,
                _token: &std::sync::Arc<dyn majit_ir::QuasiImmutLoopToken>,
            ) {
            }
            fn instance_identity(&self) -> usize {
                1
            }
        }
        let field = std::sync::Arc::new(majit_ir::SimpleFieldDescr::new(0, 8, 8, Type::Ref, false))
            as DescrRef;
        let descr = std::sync::Arc::new(majit_ir::QuasiImmutDescr::new(
            field.clone(),
            0x1000,
            std::sync::Arc::new(Handle),
            Some(Value::Ref(GcRef(0x1000))),
        )) as DescrRef;
        let mut rec = Trace::new();
        rec.pending_quasi_descrs.push(descr.clone());
        assert!(rec.slots.is_empty());
        rec.walk_const_ptr_refs(&mut |gcref| gcref.0 += 0x1000);
        let qd = descr.as_quasi_immut_descr().unwrap();
        assert_eq!(qd.struct_ptr(), 0x2000);
        assert_eq!(qd.constantfieldbox(), Some(Value::Ref(GcRef(0x2000))));

        let recorded = std::sync::Arc::new(majit_ir::QuasiImmutDescr::new(
            field,
            0x1000,
            std::sync::Arc::new(Handle),
            Some(Value::Ref(GcRef(0x1000))),
        )) as DescrRef;
        let mut rec = Trace::new();
        let obj = rec.record_input_arg(Type::Ref);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        rec.record_op_with_descr(OpCode::QuasiimmutField, &[obj], recorded.clone());
        assert!(rec.pending_quasi_descrs.is_empty());
        rec.walk_const_ptr_refs(&mut |gcref| gcref.0 += 0x1000);
        let qd = recorded.as_quasi_immut_descr().unwrap();
        assert_eq!(qd.struct_ptr(), 0x2000);
        assert_eq!(qd.constantfieldbox(), Some(Value::Ref(GcRef(0x2000))));
    }

    #[test]
    fn settle_young_concrete_refs_clears_dead_inputarg_dest_stamp() {
        let mut rec = Trace::new();
        let arg = rec.record_input_arg(Type::Ref);
        rec.set_concrete_at(arg.raw(), Value::Ref(GcRef(0x5000)));
        rec.settle_young_concrete_refs(
            &mut |addr| {
                if addr == 0x5000 { None } else { Some(addr) }
            },
            &|_| false,
        );
        assert_eq!(rec.concrete_at(arg.raw()), None);
    }

    #[test]
    fn settle_young_concrete_refs_forwards_inputarg_dest_stamp() {
        let mut rec = Trace::new();
        let arg = rec.record_input_arg(Type::Ref);
        rec.set_concrete_at(arg.raw(), Value::Ref(GcRef(0x5000)));
        rec.settle_young_concrete_refs(
            &mut |addr| {
                if addr == 0x5000 {
                    Some(0x6000)
                } else {
                    Some(addr)
                }
            },
            &|_| false,
        );
        assert_eq!(rec.concrete_at(arg.raw()), Some(Value::Ref(GcRef(0x6000))));
    }

    /// `invalidate_young_weakrefs`: a live unmoved referent keeps `_resref`.
    #[test]
    fn settle_young_concrete_refs_keeps_live_unmoved_inputarg_dest_stamp() {
        let mut rec = Trace::new();
        let arg = rec.record_input_arg(Type::Ref);
        rec.set_concrete_at(arg.raw(), Value::Ref(GcRef(0x5000)));
        rec.settle_young_concrete_refs(&mut |addr| Some(addr), &|_| false);
        assert_eq!(rec.concrete_at(arg.raw()), Some(Value::Ref(GcRef(0x5000))));
    }

    #[test]
    #[should_panic(expected = "use record_guard")]
    fn test_record_op_with_guard_opcode() {
        let mut rec = Trace::new();
        rec.record_input_arg(Type::Int);
        // Should panic: guard opcodes must use record_guard
        rec.record_op(OpCode::GuardTrue, &[iarg(0)]);
    }

    #[test]
    fn test_num_ops_counts_non_inputargs() {
        // history.py History.length = trace._count - len(inputargs).
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        assert_eq!(rec.num_ops(), 0);

        rec.record_op(OpCode::IntAdd, &[i0, i0]);
        assert_eq!(rec.num_ops(), 1);
    }

    #[test]
    fn test_num_ops_reserved_prefix_minus_live_inputargs() {
        // history.py History.length with Trace.__init__(max_num_inputargs=3)
        // then set_inputargs of two live boxes and no recorded ops:
        // _count - len(inputargs) = 3 - 2 = 1.
        let rec =
            Trace::with_input_layout(&[Type::Int, Type::Int, Type::Int], &[true, true, false]);
        assert_eq!(rec.num_inputargs(), 3);
        assert_eq!(rec.live_inputargs_cloned().len(), 2);
        assert_eq!(rec.num_ops(), 1);
        // `opcode_at` indexes recorded ops, not History.length: a dead
        // failarg hole is not a recorded slot.
        assert_eq!(rec.opcode_at_len(), 0);
        assert_eq!(rec.opcode_at(0), None);
    }

    #[test]
    fn test_record_op_with_descr() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let descr = make_fail_descr(42);
        let i1 = rec.record_op_with_descr(OpCode::CallI, &[i0], descr);
        assert_eq!(rec.position_of(i1), 1);

        rec.materialize_into_ops();
        assert!(rec.ops()[0].has_descr());
    }

    #[test]
    fn test_complex_trace() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_input_arg(Type::Int);

        let i2 = rec.record_op(OpCode::IntLt, &[i0, i1]);

        let descr = make_fail_descr(0);
        rec.record_guard(OpCode::GuardTrue, &[i2], Some(descr));

        let i3 = rec.record_op(OpCode::IntAdd, &[i0, i1]);

        rec.close_loop(&[i3, i1]);

        let trace = rec.get_trace();
        assert!(trace.is_loop());
        assert_eq!(trace.num_ops(), 4);

        let guards: Vec<_> = trace.iter_guards().collect();
        assert_eq!(guards.len(), 1);
        assert_eq!(guards[0].opcode, OpCode::GuardTrue);
    }

    // Opencoder parity tests
    // Ported from rpython/jit/metainterp/test/test_opencoder.py

    #[test]
    fn test_simple_iterator() {
        // Parity: test_simple_iterator
        // Record two INT_ADD ops and verify trace structure matches.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_input_arg(Type::Int);

        let add0 = rec.record_op(OpCode::IntAdd, &[i0, i1]);
        let add1 = rec.record_op(OpCode::IntAdd, &[add0, i0]);

        rec.close_loop(&[add1, i1]);
        let add0_pos = opt(&rec, add0);
        let trace = rec.get_trace();

        // Verify the trace has the correct number of ops (2 + Jump).
        assert_eq!(trace.num_ops(), 3);
        assert_eq!(trace.ops[0].opcode, OpCode::IntAdd);
        assert_eq!(trace.ops[1].opcode, OpCode::IntAdd);
        assert_eq!(trace.ops[2].opcode, OpCode::Jump);

        // First add uses input args i0, i1.
        assert_eq!(trace.ops[0].arg(0).to_opref(), i0);
        assert_eq!(trace.ops[0].arg(1).to_opref(), i1);

        // Second add references the result of first add and i0.
        assert_eq!(trace.ops[1].arg(0).to_opref(), add0_pos);
        assert_eq!(trace.ops[1].arg(1).to_opref(), i0);
    }

    #[test]
    fn test_inputargs_preserved() {
        // Parity: Trace([i0, i1], ...) preserves input args.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_input_arg(Type::Int);
        assert_eq!(rec.num_inputargs(), 2);

        let first = rec.record_op(OpCode::IntAdd, &[i0, i1]);
        let add = rec.record_op(OpCode::IntAdd, &[first, i1]);
        rec.close_loop(&[add, i1]);

        let trace = rec.get_trace();
        assert_eq!(trace.num_inputargs(), 2);
        assert_eq!(trace.inputargs[0].tp.get(), Type::Int);
        assert_eq!(trace.inputargs[1].tp.get(), Type::Int);
    }

    #[test]
    fn test_op_references_chain() {
        // Parity: ops that reference previous ops form correct chains.
        // i0 -> add = int_add(i0, i0) -> sub = int_sub(add, i0) -> jump(sub)
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);

        let add = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        let sub = rec.record_op(OpCode::IntSub, &[add, i0]);

        rec.close_loop(&[sub]);
        let add_pos = opt(&rec, add);
        let trace = rec.get_trace();

        assert_eq!(trace.ops[0].opcode, OpCode::IntAdd);
        assert_eq!(trace.ops[0].pos().get(), iop(1)); // after 1 inputarg
        assert_eq!(trace.ops[1].opcode, OpCode::IntSub);
        assert_eq!(trace.ops[1].arg(0).to_opref(), add_pos); // references the add result
        assert_eq!(trace.ops[1].arg(1).to_opref(), i0); // references the input arg
    }

    #[test]
    fn test_guard_with_fail_args() {
        // Parity: guards can carry fail_args describing live values at guard.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_input_arg(Type::Int);

        let add = rec.record_op(OpCode::IntAdd, &[i0, i1]);
        let descr = make_fail_descr(0);
        let guard = rec.record_guard(OpCode::GuardTrue, &[add], Some(descr));

        let sub = rec.record_op(OpCode::IntSub, &[add, i0]);
        rec.close_loop(&[sub, i1]);
        rec.materialize_into_ops();
        rec.set_op_fail_args(guard, &[i0, i1, add]);
        let add_pos = opt(&rec, add);

        let trace = rec.get_trace();
        // Find the guard op.
        let guard_op = &trace.ops[1]; // after IntAdd
        assert_eq!(guard_op.pos().get(), guard);
        assert!(guard_op.opcode.is_guard());
        let fail_args = guard_op.guard_fail_args().unwrap();
        assert_eq!(fail_args.len(), 3);
        assert_eq!(fail_args[0].to_opref(), i0);
        assert_eq!(fail_args[1].to_opref(), i1);
        assert_eq!(fail_args[2].to_opref(), add_pos);
    }

    #[test]
    fn test_multiple_guards() {
        // Parity: multiple guards in one trace.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_input_arg(Type::Int);

        let descr0 = make_fail_descr(0);
        let g0 = rec.record_guard(OpCode::GuardTrue, &[i0], Some(descr0));

        let add = rec.record_op(OpCode::IntAdd, &[i0, i1]);

        let descr1 = make_fail_descr(1);
        let g1 = rec.record_guard(OpCode::GuardFalse, &[add], Some(descr1));

        let sub = rec.record_op(OpCode::IntSub, &[add, i0]);
        rec.close_loop(&[sub, i1]);
        rec.materialize_into_ops();
        rec.set_op_fail_args(g0, &[i0, i1]);
        rec.set_op_fail_args(g1, &[i0, add]);
        let add_pos = opt(&rec, add);

        let trace = rec.get_trace();
        let guards: Vec<_> = trace.iter_guards().collect();
        assert_eq!(guards.len(), 2);
        assert_eq!(guards[0].opcode, OpCode::GuardTrue);
        assert_eq!(guards[1].opcode, OpCode::GuardFalse);

        // First guard's fail_args
        let fa0 = guards[0].guard_fail_args().unwrap();
        assert_eq!(fa0.len(), 2);
        assert_eq!(fa0[0].to_opref(), i0);
        assert_eq!(fa0[1].to_opref(), i1);

        // Second guard's fail_args
        let fa1 = guards[1].guard_fail_args().unwrap();
        assert_eq!(fa1.len(), 2);
        assert_eq!(fa1[0].to_opref(), i0);
        assert_eq!(fa1[1].to_opref(), add_pos);
    }

    #[test]
    fn test_close_loop_jump_targets_inputargs() {
        // Parity: close_loop produces a JUMP whose args correspond to inputargs.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_input_arg(Type::Int);

        let add = rec.record_op(OpCode::IntAdd, &[i0, i1]);
        rec.close_loop(&[add, i1]);
        let add_pos = opt(&rec, add);

        let trace = rec.get_trace();
        let jump = trace.ops.last().unwrap();
        assert_eq!(jump.opcode, OpCode::Jump);
        assert_eq!(jump.num_args(), trace.num_inputargs());
        assert_eq!(jump.arg(0).to_opref(), add_pos);
        assert_eq!(jump.arg(1).to_opref(), i1);
    }

    #[test]
    fn test_finish_produces_finish_op() {
        // Parity: finish() produces a FINISH op with the given args.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let add = rec.record_op(OpCode::IntAdd, &[i0, i0]);

        let descr = make_fail_descr(42);
        rec.finish(&[add], descr);
        let add_pos = opt(&rec, add);

        let trace = rec.get_trace();
        assert!(trace.is_finished());
        assert!(!trace.is_loop());

        let finish_op = trace.ops.last().unwrap();
        assert_eq!(finish_op.opcode, OpCode::Finish);
        assert_eq!(finish_op.num_args(), 1);
        assert_eq!(finish_op.arg(0).to_opref(), add_pos);
        assert!(finish_op.has_descr());
    }

    #[test]
    fn test_trace_length_tracking() {
        // Parity: num_ops() tracks the count accurately.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        assert_eq!(rec.num_ops(), 0);

        let add = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        assert_eq!(rec.num_ops(), 1);

        let sub = rec.record_op(OpCode::IntSub, &[add, i0]);
        assert_eq!(rec.num_ops(), 2);

        let descr = make_fail_descr(0);
        rec.record_guard(OpCode::GuardTrue, &[sub], Some(descr));
        assert_eq!(rec.num_ops(), 3);

        rec.close_loop(&[sub]);
        // After close_loop, Jump is added.
        assert_eq!(rec.num_ops(), 4);
    }

    #[test]
    fn test_trace_position_splits_count_and_index_for_void_ops() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        let before_guard = rec.get_position();
        assert_eq!(before_guard._count, 2);
        assert_eq!(before_guard._index, 2);

        let descr = make_fail_descr(0);
        rec.record_guard(OpCode::GuardTrue, &[i1], Some(descr));
        rec.close_loop(&[i1]);
        rec.finish(&[i1], make_fail_descr(1));

        let pos = rec.get_position();
        assert_eq!(pos._count, 5);
        assert_eq!(pos._index, 2);
    }

    #[test]
    fn test_with_num_inputs_creates_inputargs() {
        // Parity: Trace::with_num_inputs pre-creates input args.
        let rec = Trace::with_num_inputs(3);
        assert_eq!(rec.num_inputargs(), 3);
        assert_eq!(rec.num_ops(), 0);
    }

    #[test]
    fn sparse_bridge_inputarg_type_is_on_the_box_not_compact_index() {
        // History.set_inputargs keeps [Int@0, Float@2]; the dead Ref at 1
        // is absent. inputarg_types() is the compact live list [Int, Float].
        // Indexing that list with get_position() 2 is OOB and would default
        // a reader to Ref (resume.py ResumeDataBoxReader.load_box_from_cpu
        // yields the typed box instead).
        let rec =
            Trace::with_input_layout(&[Type::Int, Type::Ref, Type::Float], &[true, false, true]);
        assert_eq!(rec.inputarg_types(), vec![Type::Int, Type::Float]);
        assert_eq!(
            rec.inputarg_types().get(2).copied().unwrap_or(Type::Ref),
            Type::Ref,
            "compact list indexed by position 2 is OOB and defaults to Ref"
        );

        let live = rec.live_inputargs_cloned();
        assert_eq!(
            live.iter().map(|arg| arg.opref()).collect::<Vec<_>>(),
            vec![OpRef::input_arg_int(0), OpRef::input_arg_float(2)]
        );
        assert_eq!(live[1].opref().ty(), Some(Type::Float));
        assert_eq!(rec.inputarg_type_at(0), Some(Type::Int));
        assert_eq!(rec.inputarg_type_at(1), None);
        assert_eq!(rec.inputarg_type_at(2), Some(Type::Float));
    }

    #[test]
    fn guard_failure_history_drops_holes_but_keeps_frontend_positions() {
        let mut rec =
            Trace::with_input_layout(&[Type::Int, Type::Ref, Type::Int], &[true, false, true]);
        let result = rec.record_op(OpCode::IntAdd, &[iarg(0), iarg(2)]);
        assert_eq!(
            rec.position_of(result),
            3,
            "the hole remains reserved in trace positions"
        );

        let live = rec.live_inputargs_cloned();
        assert_eq!(
            live.iter().map(|arg| arg.opref()).collect::<Vec<_>>(),
            vec![OpRef::input_arg_int(0), OpRef::input_arg_int(2)]
        );

        let (inputargs, ops) = rec.into_parts();
        assert_eq!(inputargs.len(), 2);
        assert_eq!(inputargs[0].opref(), iarg(0));
        assert_eq!(inputargs[1].opref(), iarg(2));
        assert_eq!(ops[0].arg(1).to_opref(), iarg(2));
    }

    #[test]
    fn clone_materialized_parts_drops_dead_failarg_holes() {
        // Guard-failure retrace: `History.set_inputargs` stores only live
        // InputArgs; the reserved hole stays in `max_num_inputargs`.
        // The snapshot clone is what `compile_retrace` optimizes, so it
        // has to hand over that same live list.
        let mut rec =
            Trace::with_input_layout(&[Type::Int, Type::Ref, Type::Int], &[true, false, true]);
        let result = rec.record_op(OpCode::IntAdd, &[iarg(0), iarg(2)]);
        rec.close_loop(&[result]);
        let (inputargs, ops) = rec.clone_materialized_parts();
        assert_eq!(
            inputargs.iter().map(|arg| arg.opref()).collect::<Vec<_>>(),
            vec![OpRef::input_arg_int(0), OpRef::input_arg_int(2)]
        );
        assert_eq!(ops.len(), 2);
        assert_eq!(ops[0].arg(1).to_opref(), iarg(2));
        assert_eq!(
            rec.num_inputargs(),
            3,
            "the live recorder keeps the reserved hole"
        );
    }

    #[test]
    fn test_with_num_inputs_oprefs() {
        // Input args from with_num_inputs get InputArgInt(0), InputArgInt(1), ...
        let mut rec = Trace::with_num_inputs(3);

        // The input args consumed positions 0..2, so next op gets BoxInt(3).
        let add = rec.record_op(OpCode::IntAdd, &[iarg(0), iarg(1)]);
        assert_eq!(rec.position_of(add), 3);

        rec.close_loop(&[iarg(0), iarg(1), iarg(2)]);
        let trace = rec.get_trace();
        assert_eq!(trace.num_inputargs(), 3);
        assert_eq!(trace.ops[0].pos().get(), iop(3));
    }

    #[test]
    fn test_guard_descr_preserved() {
        // Parity: guard descriptors are preserved through get_trace().
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);

        let descr = make_fail_descr(77);
        rec.record_guard(OpCode::GuardNoException, &[], Some(descr));

        rec.close_loop(&[i0]);
        let trace = rec.get_trace();
        let guard = &trace.ops[0];
        assert!(guard.has_descr());
        let d = guard.getdescr().unwrap();
        assert_eq!(d.index(), 77);
    }

    #[test]
    fn test_op_with_descr_preserved() {
        // Parity: op descriptors (e.g., for calls) are preserved.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);

        let call_descr = make_fail_descr(55);
        let result = rec.record_op_with_descr(OpCode::CallI, &[i0], call_descr);

        rec.close_loop(&[result]);
        let trace = rec.get_trace();
        let call_op = &trace.ops[0];
        assert_eq!(call_op.opcode, OpCode::CallI);
        assert!(call_op.has_descr());
        assert_eq!(call_op.getdescr().unwrap().index(), 55);
    }

    #[test]
    fn test_empty_fail_args() {
        // Parity: guard with empty fail_args is valid.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);

        let descr = make_fail_descr(0);
        rec.record_guard(OpCode::GuardTrue, &[i0], Some(descr));

        rec.close_loop(&[i0]);
        let trace = rec.get_trace();
        let guard = &trace.ops[0];
        assert!(
            guard
                .guard_fail_args()
                .map(|a| a.is_empty())
                .unwrap_or(true)
        );
    }

    #[test]
    #[should_panic(expected = "opcode")]
    fn test_record_guard_with_non_guard_opcode() {
        // Parity: record_guard rejects non-guard opcodes.
        let mut rec = Trace::new();
        rec.record_input_arg(Type::Int);
        let descr = make_fail_descr(0);
        rec.record_guard(OpCode::IntAdd, &[iarg(0)], Some(descr));
    }

    #[test]
    #[should_panic(expected = "input args must be registered before any operations")]
    fn test_inputarg_after_ops() {
        // Parity: input args must come before any operations.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        rec.record_op(OpCode::IntAdd, &[i0, i0]);
        // This should panic.
        rec.record_input_arg(Type::Int);
    }

    // Opencoder breadth tests — deeper parity with test_opencoder.py

    #[test]
    fn test_recorder_const_int_via_constant_oprefs() {
        // Constants live in a dedicated pool and keep stable OpRefs.
        // Recording ops that reference constants should preserve them.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);

        // Simulate a pooled constant reference.
        let const_ref = OpRef::const_int(0);
        let add = rec.record_op(OpCode::IntAdd, &[i0, const_ref]);

        rec.close_loop(&[add]);
        let trace = rec.get_trace();

        assert_eq!(trace.ops[0].arg(1).to_opref(), const_ref);
        assert!(trace.ops[0].arg(1).is_constant());
    }

    #[test]
    fn test_recorder_const_deduplication_by_opref() {
        // Two ops referencing the same constant OpRef share the same value.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);

        let const_ref = OpRef::const_int(1);
        let add1 = rec.record_op(OpCode::IntAdd, &[i0, const_ref]);
        let add2 = rec.record_op(OpCode::IntAdd, &[add1, const_ref]);

        rec.close_loop(&[add2]);
        let trace = rec.get_trace();

        // Both ops reference the same constant
        assert_eq!(
            trace.ops[0].arg(1).to_opref(),
            trace.ops[1].arg(1).to_opref()
        );
        assert_eq!(trace.ops[0].arg(1).to_opref(), const_ref);
    }

    #[test]
    fn test_recorder_descriptors_preserved_on_ops() {
        // Descriptors on non-guard ops should survive through get_trace().
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_input_arg(Type::Int);

        let descr1 = make_fail_descr(10);
        let descr2 = make_fail_descr(20);

        let call1 = rec.record_op_with_descr(OpCode::CallI, &[i0], descr1);
        let call2 = rec.record_op_with_descr(OpCode::CallI, &[i1], descr2);

        rec.close_loop(&[call1, call2]);
        let trace = rec.get_trace();

        assert_eq!(trace.ops[0].getdescr().unwrap().index(), 10);
        assert_eq!(trace.ops[1].getdescr().unwrap().index(), 20);
    }

    #[test]
    fn test_recorder_100_plus_ops_stress() {
        // Recording 200 ops should work without issue.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);

        let mut prev = i0;
        for _ in 0..200 {
            prev = rec.record_op(OpCode::IntAdd, &[prev, i0]);
        }
        assert_eq!(rec.num_ops(), 200);

        rec.close_loop(&[prev]);
        let trace = rec.get_trace();
        // 200 IntAdd + 1 Jump
        assert_eq!(trace.num_ops(), 201);
        assert!(trace.is_loop());

        // Verify chain: each op references the previous op's result.
        // i0 = input_arg_int(0), first IntAdd = int_op(1), second = int_op(2), ...
        for (i, op) in trace.ops[..200].iter().enumerate() {
            assert_eq!(op.opcode, OpCode::IntAdd);
            if i > 0 {
                // The previous IntAdd produced BoxInt(i) (offset by inputarg).
                assert_eq!(op.arg(0).to_opref(), iop(i as u32));
            }
        }
    }

    #[test]
    fn test_recorder_mixed_type_input_args() {
        // Mixed-type inputs (Int, Float, Ref) produce correct types.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let f0 = rec.record_input_arg(Type::Float);
        let r0 = rec.record_input_arg(Type::Ref);
        let i1 = rec.record_input_arg(Type::Int);

        assert_eq!(i0, iarg(0));
        assert_eq!(f0, farg(1));
        assert_eq!(r0, rarg(2));
        assert_eq!(i1, iarg(3));

        let add = rec.record_op(OpCode::IntAdd, &[i0, i1]);
        rec.close_loop(&[add, f0, r0, i1]);

        let trace = rec.get_trace();
        assert_eq!(trace.inputargs[0].tp.get(), Type::Int);
        assert_eq!(trace.inputargs[1].tp.get(), Type::Float);
        assert_eq!(trace.inputargs[2].tp.get(), Type::Ref);
        assert_eq!(trace.inputargs[3].tp.get(), Type::Int);
    }

    #[test]
    fn test_recorder_guard_with_many_fail_args() {
        // Guard with 10+ fail_args.
        let mut rec = Trace::new();
        let mut inputs = Vec::new();
        for _ in 0..12 {
            inputs.push(rec.record_input_arg(Type::Int));
        }

        // Record some ops
        let add = rec.record_op(OpCode::IntAdd, &[inputs[0], inputs[1]]);

        // Guard with all 12 inputs + 1 computed value as fail_args (13 total)
        let mut fail_args: Vec<OpRef> = inputs.clone();
        fail_args.push(add);

        let descr = make_fail_descr(0);
        let guard = rec.record_guard(OpCode::GuardTrue, &[add], Some(descr));

        rec.close_loop(&inputs);
        rec.materialize_into_ops();
        rec.set_op_fail_args(guard, &fail_args);
        let add_pos = opt(&rec, add);
        let trace = rec.get_trace();

        // Find the guard
        let guard_op = trace.iter_guards().next().unwrap();
        assert_eq!(guard_op.pos().get(), guard);
        let fa = guard_op.guard_fail_args().unwrap();
        assert_eq!(fa.len(), 13);

        // Verify all fail_args match what we specified
        for (i, &expected) in fail_args.iter().enumerate() {
            let expected = if expected == add { add_pos } else { expected };
            assert_eq!(fa[i].to_opref(), expected);
        }
    }

    #[test]
    fn test_recorder_guard_descr_index_survives() {
        // Each guard's descriptor index must survive through get_trace().
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);

        let d0 = make_fail_descr(100);
        let d1 = make_fail_descr(200);
        let d2 = make_fail_descr(300);

        rec.record_guard(OpCode::GuardTrue, &[i0], Some(d0));
        rec.record_guard(OpCode::GuardFalse, &[i0], Some(d1));
        rec.record_guard(OpCode::GuardNoException, &[], Some(d2));

        rec.close_loop(&[i0]);
        let trace = rec.get_trace();

        let guards: Vec<_> = trace.iter_guards().collect();
        assert_eq!(guards.len(), 3);
        assert_eq!(guards[0].getdescr().unwrap().index(), 100);
        assert_eq!(guards[1].getdescr().unwrap().index(), 200);
        assert_eq!(guards[2].getdescr().unwrap().index(), 300);
    }

    #[test]
    fn test_recorder_ops_interleaved_with_guards() {
        // Interleaved ops and guards: verify ordering is correct.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_input_arg(Type::Int);

        let add = rec.record_op(OpCode::IntAdd, &[i0, i1]);
        let d0 = make_fail_descr(0);
        rec.record_guard(OpCode::GuardTrue, &[add], Some(d0));
        let sub = rec.record_op(OpCode::IntSub, &[add, i0]);
        let d1 = make_fail_descr(1);
        rec.record_guard(OpCode::GuardFalse, &[sub], Some(d1));
        let mul = rec.record_op(OpCode::IntMul, &[sub, i1]);

        rec.close_loop(&[mul, i1]);
        let trace = rec.get_trace();

        let expected = vec![
            OpCode::IntAdd,
            OpCode::GuardTrue,
            OpCode::IntSub,
            OpCode::GuardFalse,
            OpCode::IntMul,
            OpCode::Jump,
        ];
        let actual: Vec<_> = trace.iter_ops().map(|op| op.opcode).collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_recorder_finish_with_descr() {
        // finish() records a FINISH op with the given descriptor.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let add = rec.record_op(OpCode::IntAdd, &[i0, i0]);

        let descr = make_fail_descr(999);
        rec.finish(&[add], descr);

        let trace = rec.get_trace();
        assert!(trace.is_finished());

        let finish = trace.ops.last().unwrap();
        assert_eq!(finish.opcode, OpCode::Finish);
        assert_eq!(finish.getdescr().unwrap().index(), 999);
    }

    #[test]
    fn test_recorder_no_ops_just_inputargs_and_jump() {
        // Minimal trace: input args directly jump back.
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let i1 = rec.record_input_arg(Type::Int);

        rec.close_loop(&[i0, i1]);
        let trace = rec.get_trace();

        assert_eq!(trace.num_ops(), 1); // Only Jump
        assert_eq!(trace.ops[0].opcode, OpCode::Jump);
        assert_eq!(trace.ops[0].arg(0).to_opref(), i0);
        assert_eq!(trace.ops[0].arg(1).to_opref(), i1);
    }

    #[test]
    fn test_get_position_and_cut() {
        let mut rec = Trace::with_num_inputs(2);
        let pos0 = rec.get_position();
        assert_eq!(pos0._pos, 0);
        assert_eq!(pos0._count, 2); // 2 inputargs
        assert_eq!(pos0._index, 2);
        assert_eq!(pos0.snapshot_data_len, 0);
        assert_eq!(pos0.snapshot_array_data_len, 0);

        let _a = rec.record_op(OpCode::IntAdd, &[iarg(0), iarg(1)]);
        let pos1 = rec.get_position();
        assert!(pos1._pos > pos0._pos, "byte cursor advances");
        assert_eq!(pos1._count, 3);
        assert_eq!(pos1._index, 3);

        let _b = rec.record_op(OpCode::IntSub, &[iarg(0), iarg(1)]);
        let _c = rec.record_op(OpCode::IntMul, &[iarg(0), iarg(1)]);
        assert_eq!(rec.num_ops(), 3);

        // Cut back to pos1 — should discard IntSub and IntMul
        rec.cut(pos1);
        assert_eq!(rec.num_ops(), 1);
        assert_eq!(rec.get_position(), pos1);

        // Can record more ops after cut. The new box reuses B's position
        // with a fresh box id (`history.py` `History._make_op`).
        let d = rec.record_op(OpCode::IntNeg, &[iarg(0)]);
        assert_ne!(d, iop(3));
        assert_eq!(rec.position_of(d), pos1._index);
        assert_eq!(rec.num_ops(), 2);

        // Cut back to pos0 — should discard everything
        rec.cut(pos0);
        assert_eq!(rec.num_ops(), 0);
    }

    #[test]
    fn test_get_position_tracks_count_and_index_separately() {
        let mut rec = Trace::with_num_inputs(1);
        let i0 = iarg(0);

        let add = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        let pos_after_add = rec.get_position();
        assert_eq!(pos_after_add._count, 2);
        assert_eq!(pos_after_add._index, 2);

        let descr = make_fail_descr(1);
        rec.record_guard(OpCode::GuardTrue, &[add], Some(descr));
        let pos_after_guard = rec.get_position();
        assert!(pos_after_guard._pos > pos_after_add._pos);
        assert_eq!(pos_after_guard._count, 3);
        assert_eq!(pos_after_guard._index, 2);
    }

    /// `history.py` `History._make_op`: a box after `cut` is a new object
    /// at the discarded op's `_index`.
    #[test]
    fn cut_reuses_position_with_a_fresh_box_id() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let a = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        let pos_a = rec.position_of(a);
        let saved = rec.get_position();
        let b = rec.record_op(OpCode::IntSub, &[i0, i0]);
        let pos_b = rec.position_of(b);
        rec.cut(saved);
        let c = rec.record_op(OpCode::IntMul, &[i0, i0]);
        assert_ne!(c, b);
        assert_eq!(rec.position_of(c), pos_b);
        assert_eq!(rec.position_of(a), pos_a);
    }

    /// A materialized producer names its `_index`; after a cut that number
    /// is also the box id of the discarded FrontendOp. Reminting the bound
    /// operand must not read it as that box.
    #[test]
    fn operand_for_optimizer_keeps_a_materialized_producer_after_cut() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let saved = rec.get_position();
        let a = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        rec.cut(saved);
        let b = rec.record_op(OpCode::IntSub, &[i0, i0]);
        assert_ne!(a, b);
        let pos_b = rec.position_of(b);
        rec.materialize_into_ops();
        // The front-end operand keeps the box id across materialization.
        let frontend = rec.box_for_operand(b);
        assert_eq!(frontend.to_opref(), b);
        let bound = rec.operand_for_optimizer(&frontend);
        assert_eq!(bound.to_opref().raw(), pos_b);
        let reminted = rec.operand_for_optimizer(&bound);
        assert_eq!(reminted, bound);
        assert_eq!(reminted.to_opref().raw(), pos_b);
    }

    /// Fail args set on a materialized guard are the materialized
    /// producers: after a cut the box id of a fail arg differs from its
    /// `_index`.
    #[test]
    fn set_op_fail_args_stores_materialized_producers_after_cut() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let saved = rec.get_position();
        let a = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        rec.cut(saved);
        let b = rec.record_op(OpCode::IntSub, &[i0, i0]);
        assert_ne!(a, b);
        let guard = rec.record_guard(OpCode::GuardTrue, &[b], Some(make_fail_descr(0)));
        rec.close_loop(&[i0]);
        rec.materialize_into_ops();
        let pos_b = rec.position_of(b);
        assert_ne!(pos_b, b.raw());
        rec.set_op_fail_args(guard, &[i0, b]);
        let frontend = rec.box_for_operand(b);
        let producer = rec.operand_for_optimizer(&frontend);
        let trace = rec.get_trace();
        let guard_op = trace
            .ops
            .iter()
            .find(|op| op.opcode.is_guard())
            .expect("guard");
        let fail_args = guard_op.guard_fail_args().unwrap();
        assert_eq!(fail_args[0].to_opref(), i0);
        assert_eq!(fail_args[1].to_opref().raw(), pos_b);
        assert_eq!(fail_args[1], producer);
    }

    /// A producer materialized before the closing JUMP is recorded names
    /// its `_index`. Recording it as an argument encodes the box at that
    /// position, not the cut FrontendOp whose id is the same number.
    #[test]
    fn frontend_opref_resolves_a_materialized_producer_to_its_live_box() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        rec.attach_byte_buffer(std::sync::Arc::new(crate::MetaInterpStaticData::new()));
        let saved = rec.get_position();
        let a = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        rec.cut(saved);
        let b = rec.record_op(OpCode::IntSub, &[i0, i0]);
        assert_ne!(a, b);
        rec.materialize_into_ops();
        let frontend = rec.box_for_operand(b);
        let bound = rec.operand_for_optimizer(&frontend);
        assert_ne!(bound.to_opref(), b);
        assert_eq!(rec.frontend_opref(&bound), b);
        rec.close_loop(&[rec.frontend_opref(&bound)]);
        // Recording the JUMP and decoding again leaves the front-end
        // operand unchanged, and it still resolves to its position.
        rec.materialize_into_ops();
        let frontend = rec.box_for_operand(b);
        assert_eq!(frontend.to_opref(), b);
        assert_eq!(
            rec.operand_for_optimizer(&frontend).to_opref().raw(),
            rec.position_of(b)
        );
    }

    /// Encoding a discarded FrontendOp is a front-end bug
    /// (`FrontendOp.get_position` of a box that is not live at its `_index`).
    #[test]
    #[should_panic(expected = "encoding dead box")]
    fn encoding_a_cut_box_panics() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let saved = rec.get_position();
        let b = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        rec.cut(saved);
        let _ = rec.position_of(b);
    }

    struct IdentityOracle;

    impl majit_trace::heapcache::SameConstantOracle for IdentityOracle {
        fn same_constant(&self, a: OpRef, b: OpRef) -> bool {
            a == b
        }
    }

    /// Heap cache is keyed by FrontendOp identity. A field value cut away
    /// must not be confused with a later box at the same `_index`.
    #[test]
    fn heapcache_field_lookup_does_not_return_a_reused_position() {
        let mut rec = Trace::new();
        let obj = rec.record_input_arg(Type::Ref);
        let saved = rec.get_position();
        let b = rec.record_op(OpCode::New, &[]);
        let mut cache = majit_trace::heapcache::HeapCache::new();
        {
            let mut view = majit_trace::heapcache::HeapCacheViewMut::new(&mut cache, &mut rec);
            view.getfield_now_known(obj, 1, b, &IdentityOracle);
            assert_eq!(view.getfield_cached(obj, 1, &IdentityOracle), Some(b));
        }
        rec.cut(saved);
        let c = rec.record_op(OpCode::New, &[]);
        let mut view = majit_trace::heapcache::HeapCacheViewMut::new(&mut cache, &mut rec);
        assert_ne!(view.getfield_cached(obj, 1, &IdentityOracle), Some(c));
        assert_eq!(view.getfield_cached(c, 1, &IdentityOracle), None);
    }

    /// `HeapcRecord.deps[0]` of a surviving array keeps the cut length
    /// box. A later box at that `_index` must not be returned as `arraylen`.
    /// Before this split the length OpRef was the position, so the lookup
    /// returned the new box.
    #[test]
    fn heapcache_arraylen_deps_do_not_return_a_reused_position() {
        let mut rec = Trace::new();
        let i0 = rec.record_input_arg(Type::Int);
        let array = rec.record_op(OpCode::New, &[]);
        let after_array = rec.get_position();
        let length = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        let mut cache = majit_trace::heapcache::HeapCache::new();
        {
            let mut view = majit_trace::heapcache::HeapCacheViewMut::new(&mut cache, &mut rec);
            view.new_array(array, length, false);
            assert_eq!(view.arraylen(array), Some(length));
        }
        rec.cut(after_array);
        let c = rec.record_op(OpCode::IntAdd, &[i0, i0]);
        let view = majit_trace::heapcache::HeapCacheView::new(&cache, &rec);
        assert_ne!(view.arraylen(array), Some(c));
        assert_eq!(view.arraylen(c), None);
    }
}
