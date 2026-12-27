//! Resume data: encodes the mapping from guard fail_args to full interpreter state.
//!
//! When a guard fails, the JIT needs to reconstruct the interpreter's full state
//! (program counter, local variables, stack contents) from the values stored in
//! the DeadFrame. Resume data provides this mapping.
//!
//! This is the RPython equivalent of `rpython/jit/metainterp/resume.py`.

use indexmap::IndexMap;
use rustc_hash::FxBuildHasher;
use smallvec::SmallVec;
use std::ops::{Deref, DerefMut};
use std::rc::Rc;
use std::sync::Arc;

use majit_backend::{ExitPendingFieldLayout, ExitValueSourceLayout, FailArgSource};
use majit_gc::shadow_stack::ShadowRoot;
use majit_ir::operand::Operand;
use majit_ir::{CompileArena, Const, GcRef, OpRef, Type};

// RPython resume.py TagOverflow — structural port (i16 tags).

// resume.py TagOverflow
#[derive(Debug)]
pub struct TagOverflow;

// resume.py tag
pub fn tag(value: i32, tagbits: u8) -> Result<i16, TagOverflow> {
    debug_assert!(tagbits <= 3);
    let sx = value >> 13;
    if sx != 0 && sx != -1 {
        return Err(TagOverflow);
    }
    Ok(((value << 2) | tagbits as i32) as i16)
}

// resume.py untag
pub fn untag(value: i16) -> (i32, u8) {
    let widened = value as i32;
    let tagbits = (widened & TAGMASK as i32) as u8;
    (widened >> 2, tagbits)
}

// resume.py tagged_eq
#[inline]
pub fn tagged_eq(x: i16, y: i16) -> bool {
    (x as i32) == (y as i32)
}

// resume.py tagged_list_eq
pub fn tagged_list_eq(tl1: &[i16], tl2: &[i16]) -> bool {
    if tl1.len() != tl2.len() {
        return false;
    }
    tl1.iter().zip(tl2.iter()).all(|(&a, &b)| tagged_eq(a, b))
}

// resume.py:123-132
pub const TAGCONST: u8 = 0;
pub const TAGINT: u8 = 1;
pub const TAGBOX: u8 = 2;
pub const TAGVIRTUAL: u8 = 3;
const TAGMASK: u8 = 3;

pub const UNASSIGNED: i16 = ((-1i32 << 13) << 2 | TAGBOX as i32) as i16;
pub const UNASSIGNEDVIRTUAL: i16 = ((-1i32 << 13) << 2 | TAGVIRTUAL as i32) as i16;
pub const NULLREF: i16 = ((-1i32 << 2) | TAGCONST as i32) as i16;
pub const UNINITIALIZED_TAG: i16 = ((-2i32 << 2) | TAGCONST as i32) as i16;
pub const TAG_CONST_OFFSET: i32 = 0;

/// Translated size of `resume.py ResumeDataDirectReader`: one header word and
/// the nine fields that survive translation (`cpu`, `metainterp_sd` and
/// `callinfocollection` are prebuilt constants).
const RESUME_DIRECT_READER_NURSERY_BYTES: usize = 8 + 9 * 8;
/// Translated size of `resumecode.py Reader`: one header word, `code`,
/// `cur_pos`, `items_read`.
const RESUMECODE_READER_NURSERY_BYTES: usize = 8 + 3 * 8;

/// Ordered livebox map: canonical box (`Rc::ptr_eq`) → i16 tag.
///
/// `ResumeDataLoopMemo._number_boxes` / `_number_virtuals`: RPython uses
/// `dict` keyed by the actual Box object (object `is` identity). In
/// Python 3 that dict is insertion-ordered, and `_number_virtuals`
/// iterates it directly. #160/S11 keys this map by the
/// canonical [`Operand`](majit_ir::operand::Operand) (`Rc::ptr_eq` on the
/// producer = PyPy `box is box`), the faithful port of the dict-by-`is` —
/// `Operand` IS the box object `resume.py liveboxes` stores. The backing is an
/// insertion-ordered sequence of `(box, tag)` pairs — resume numbering walks it
/// in that order — looked up by a linear identity scan while the map is small,
/// which is where IndexMap's separate hash-index allocation was the cost, and
/// through an identity index above that, which is where the scan would be.
/// Neither changes dict-assignment semantics.
/// Two reaches of one logical box
/// resolve to one producer Rc (via `from_bound_op`/`from_bound_inputarg`) and
/// collapse to one key; distinct boxes — e.g. an `InputArg` vs a `ResOp`
/// result — stay distinct, where a raw-position key could have aliased them.
///
/// Invariant: keys are never Const boxes. Per
/// `ResumeDataLoopMemo._number_boxes`, `isinstance(box, Const)`
/// short-circuits to
/// `self.getconst(box)` and the result is never written into
/// `numb_state.liveboxes`. Only the `else` branch (line 207-223,
/// non-Const Box) reaches `liveboxes[box] = tagged`. `insert` enforces
/// this via `debug_assert!` so a const-keyed insertion fails loudly in
/// debug builds rather than silently producing an out-of-RPython-shape
/// numbering state.
pub struct LiveboxMap {
    /// Insertion-order live set. Eight pairs stay inline so the common
    /// four-or-fewer liveboxes never heap-grow (24 B/pair, Vec 1→2→4 = 96 B).
    entries: SmallVec<[(majit_ir::operand::Operand, i16); 8]>,
    /// Identity index over `entries`, built once the map outgrows
    /// [`Self::LINEAR_MAX`] and maintained from then on.
    ///
    /// `dict` is O(1) at every size, and a guard's live set is not bounded:
    /// `_number_boxes` looks up (and usually inserts) once per live box, so a
    /// scan-only map is quadratic per guard and multiplies bridge-compilation
    /// time on a trace with hundreds of them. The scan is kept for the small
    /// maps the JIT workloads actually produce — where a few pointer compares
    /// beat hashing and the index's allocation is the cost being avoided —
    /// and abandoned as soon as that stops being true.
    index: Option<std::collections::HashMap<majit_ir::operand::Operand, usize, FxBuildHasher>>,
}

impl LiveboxMap {
    /// Entries held before the identity index is built. Below this a linear
    /// identity scan is a handful of pointer compares against one cache line
    /// or two; above it the scan is what the index exists to replace.
    const LINEAR_MAX: usize = 16;

    pub fn new() -> Self {
        Self {
            entries: SmallVec::new(),
            index: None,
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.index = None;
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Slot of `b` in `entries`, through the index once there is one.
    #[inline(always)]
    fn position(&self, b: &majit_ir::operand::Operand) -> Option<usize> {
        match self.index.as_ref() {
            Some(index) => index.get(b).copied(),
            None => self.entries.iter().position(|(key, _)| key == b),
        }
    }

    #[inline(always)]
    pub fn get(&self, b: &majit_ir::operand::Operand) -> Option<i16> {
        self.position(b).map(|at| self.entries[at].1)
    }

    #[inline(always)]
    pub fn insert(&mut self, b: majit_ir::operand::Operand, value: i16) {
        debug_assert!(
            b.const_value().is_none(),
            "LiveboxMap::insert: Const box {b:?} violates resume.py:204-223 \
             `_number_boxes` invariant — `isinstance(box, Const)` is encoded \
             via `getconst(box)` and never enters numb_state.liveboxes",
        );
        if let Some(at) = self.position(&b) {
            self.entries[at].1 = value;
            return;
        }
        let at = self.entries.len();
        self.entries.push((b.clone(), value));
        match self.index.as_mut() {
            Some(index) => {
                index.insert(b, at);
            }
            None if self.entries.len() > Self::LINEAR_MAX => {
                self.index = Some(
                    self.entries
                        .iter()
                        .enumerate()
                        .map(|(at, (key, _))| (key.clone(), at))
                        .collect(),
                );
            }
            None => {}
        }
    }

    #[inline(always)]
    pub fn contains_key(&self, b: &majit_ir::operand::Operand) -> bool {
        self.position(b).is_some()
    }

    /// Iterate over all (canonical box, tag) pairs in RPython dict insertion
    /// order (Rc::ptr_eq identity = PyPy `box is box`).
    pub fn iter(&self) -> impl Iterator<Item = (majit_ir::operand::Operand, i16)> + '_ {
        self.entries.iter().map(|(op, value)| (op.clone(), *value))
    }
}

impl Default for LiveboxMap {
    fn default() -> Self {
        Self::new()
    }
}

// resume.py NumberingState
pub struct NumberingState {
    pub writer: crate::resumecode::Writer,
    pub liveboxes: LiveboxMap,
    pub num_boxes: i32,
    pub num_virtuals: i32,
}

impl NumberingState {
    pub fn new(size: usize) -> Self {
        NumberingState {
            writer: crate::resumecode::Writer::new(size),
            liveboxes: LiveboxMap::new(),
            num_boxes: 0,
            num_virtuals: 0,
        }
    }
    pub fn append_short(&mut self, item: i16) {
        self.writer.append_short(item as i32);
    }
    pub fn append_int(&mut self, item: i64) {
        self.writer.append_int(item);
    }
    pub fn patch_current_size(&mut self, index: usize) {
        self.writer.patch_current_size(index);
    }
    pub fn create_numbering(&self) -> majit_ir::NumberingRef {
        self.writer.create_numbering()
    }
    pub fn create_numbering_arc(&self) -> majit_ir::NumberingRef {
        self.create_numbering()
    }
}

/// RPython snapshot: the state captured at a guard point.
/// Corresponds to RPython's SnapshotIterator output:
/// snapshot_iter.vable_array, snapshot_iter.vref_array, snapshot_iter.framestack.
///
/// NOTE: RPython does not have this struct. It uses `trace.get_snapshot_iter(position)`
/// which returns a lazy iterator over the trace's snapshot data (opencoder.py).
/// We use an eager struct because pyre's tracing records fail_args directly
/// on guard ops rather than using RPython's snapshot log format.
#[derive(Debug, Clone)]
pub struct Snapshot {
    /// Virtualizable field boxes (resume.py:234-241).
    pub vable_array: Vec<SnapshotBox>,
    /// Virtualref pairs (resume.py:243-247). Length must be even.
    pub vref_array: Vec<SnapshotBox>,
    /// Frame chain (resume.py:249-253). Multiple frames for inlined calls.
    pub framestack: Vec<SnapshotFrame>,
}

/// A snapshot entry corresponding to one RPython Box.
///
/// RPython carries `box.type` on the Box object itself. Pyre's typed
/// `OpRef` enum (resoperation.py InputArgInt/727/739 InputArg{Int,Float,Ref},
/// resoperation.py IntOp *Op mixin variants) carries the same type
/// tag intrinsically. `cached` is the box object
/// `opencoder.py TraceIterator._get` / `SnapshotIterator._untag` hold
/// for this snapshot coordinate in the current iterator; resume numbering
/// walks that instead of resolving the OpRef through a producer map.
#[derive(Debug, Clone)]
pub struct SnapshotBox {
    /// The trace-position ref this snapshot slot references. A
    /// `Const{Ptr}` slot carries its gcref inline (history.py
    /// `ConstPtr.value`); during compilation the snapshot root walker
    /// (`walk_compile_snapshot_refs`) forwards it in place through a
    /// collected `*mut OpRef` slot address.
    pub opref: majit_ir::OpRef,
    /// Box from `TraceIterator._cache` / `unique_cache` for this slot.
    /// Constants and none keep this empty. A non-const miss in
    /// `_number_one` is a bind-at-alloc / iterator-cache bug
    /// (`opencoder.py TraceIterator._get`).
    pub cached: Option<Operand>,
    /// opencoder.py SnapshotIterator._untag TAGCONSTPTR: ConstPtr(trace._refs[v]),
    /// read at the untag. Numbering passes it to getconst without an OpRef.
    pub const_gcref: Option<majit_ir::GcRef>,
}

impl SnapshotBox {
    pub fn untyped(opref: majit_ir::OpRef) -> Self {
        SnapshotBox {
            opref,
            cached: None,
            const_gcref: None,
        }
    }

    pub fn typed(opref: majit_ir::OpRef, _tp: majit_ir::Type) -> Self {
        SnapshotBox {
            opref,
            cached: None,
            const_gcref: None,
        }
    }

    /// Iterator-cache box for this snapshot coordinate
    /// (`opencoder.py TraceIterator._get` / `SnapshotIterator._untag`).
    /// Constants and none keep `cached` empty (`ConstInt.__init__`).
    pub fn from_cached(op: Operand) -> Self {
        let opref = op.to_opref();
        let cached = if op.is_none() || op.is_constant() {
            None
        } else {
            Some(op)
        };
        SnapshotBox {
            opref,
            cached,
            const_gcref: None,
        }
    }

    /// Constant or none snapshot slot. Same fields as [`Self::from_cached`]
    /// for a constant operand (`cached` empty, `const_gcref` unset).
    /// `opref` is already a const/none `OpRef`; a `ConstPtr` payload is a
    /// const-ptr-table index (`history.py` `ConstPtr`).
    pub fn constant(opref: majit_ir::OpRef) -> Self {
        debug_assert!(opref.is_none() || opref.is_constant());
        SnapshotBox {
            opref,
            cached: None,
            const_gcref: None,
        }
    }

    /// The trace-position `OpRef` view of this slot.
    pub fn opref(&self) -> majit_ir::OpRef {
        self.opref
    }

    /// history.py `Box.type` — the OpRef variant tag.
    pub fn tp(&self) -> Option<majit_ir::Type> {
        self.opref.ty()
    }

    pub fn map_opref(&self, f: impl FnOnce(majit_ir::OpRef) -> majit_ir::OpRef) -> Self {
        SnapshotBox {
            opref: f(self.opref),
            cached: self.cached.clone(),
            const_gcref: self.const_gcref,
        }
    }

    /// Bind the iterator-cache box for `self.opref` when this slot has
    /// none yet. The cache is keyed by the recording / pre-remap
    /// position (`opencoder.py TraceIterator._cache`); call this before
    /// `map_opref` rewrites the OpRef into a later namespace.
    pub fn attach_iter_cache(&mut self, cache: &[Option<Operand>]) {
        if self.cached.is_none() && !self.opref.is_none() && !self.opref.is_constant() {
            self.cached = cache.get(self.opref.raw() as usize).cloned().flatten();
        }
    }

    /// Overwrite `cached` with the current iterator's box for this slot
    /// (`opencoder.py TraceIterator._get` / `SnapshotIterator._untag`).
    /// One snapshot coordinate, one current cache box: a remapped slot
    /// never keeps an earlier namespace's box. Constants and none keep
    /// `cached` empty. A non-const miss panics (`TraceIterator._get`
    /// `assert res is not None`). Call before `map_opref` rewrites the OpRef.
    pub fn rebind_iter_cache(&mut self, cache: &[Option<Operand>]) {
        if self.opref.is_none() || self.opref.is_constant() {
            self.cached = None;
            return;
        }
        let entry = cache
            .get(self.opref.raw() as usize)
            .and_then(|slot| slot.as_ref())
            .unwrap_or_else(|| {
                panic!(
                    "rebind_iter_cache: TraceIterator._get({:?}) is None (cache_len={})",
                    self.opref,
                    cache.len(),
                )
            });
        if self
            .cached
            .as_ref()
            .is_some_and(|held| held.is_same_box(entry))
        {
            return;
        }
        self.cached = Some(entry.clone());
    }
}

impl From<majit_ir::OpRef> for SnapshotBox {
    fn from(opref: majit_ir::OpRef) -> Self {
        SnapshotBox::untyped(opref)
    }
}

#[cfg(test)]
mod snapshot_box_size {
    #[test]
    fn snapshot_box_carries_opref_and_cached_operand() {
        let _test_gil = crate::test_gil();
        assert!(
            std::mem::size_of::<super::SnapshotBox>()
                >= std::mem::size_of::<majit_ir::OpRef>()
                    + std::mem::size_of::<Option<majit_ir::operand::Operand>>(),
            "SnapshotBox carries OpRef next to the iterator-cache Operand"
        );
    }
}

/// One frame in a snapshot's frame chain.
#[derive(Debug, Clone)]
pub struct SnapshotFrame {
    /// Index into the jitcode table (resume.py:250 jitcode_index).
    pub jitcode_index: i32,
    /// JitCode byte offset (`resume.py` `ResumeDataLoopMemo.number`).
    pub pc: i32,
    /// Python instruction coordinate captured with the snapshot. Not a
    /// numbering word: `ResumeDataLoopMemo.number` writes `jitcode_index`
    /// and `pc` only. Resume recovers the Python pc from those two via
    /// `resume_py_pc_for_jitcode_word`.
    pub py_pc: i32,
    /// Live boxes for this frame's registers (resume.py:253).
    pub boxes: Vec<SnapshotBox>,
}

impl Snapshot {
    /// Create a simple single-frame snapshot (pyre common case).
    ///
    /// `jitcode_index` identifies the code this frame is running — the
    /// index into `METAINTERP_SD.jitcodes`. Required so the decoder's
    /// `frame_value_count_at(jitcode_index, pc)` query resolves the
    /// frame's liveness in the correct jitcode instead of silently
    /// falling through the pc-out-of-range LiveVars path on `jitcodes[0]`.
    pub fn single_frame(jitcode_index: i32, pc: i32, boxes: Vec<majit_ir::OpRef>) -> Self {
        Self::single_frame_boxes(
            jitcode_index,
            pc,
            boxes.into_iter().map(SnapshotBox::from).collect(),
        )
    }

    pub fn single_frame_boxes(jitcode_index: i32, pc: i32, boxes: Vec<SnapshotBox>) -> Self {
        Snapshot {
            vable_array: Vec::new(),
            vref_array: Vec::new(),
            framestack: vec![SnapshotFrame {
                jitcode_index,
                pc,
                py_pc: pc,
                boxes,
            }],
        }
    }

    /// Create a multi-frame snapshot from per-frame (jitcode_index, pc,
    /// boxes) tuples. Read-side ordering matches upstream: after
    /// `SnapshotIterator.__init__` calls `self.framestack.reverse()`
    /// (`opencoder.py`), `framestack[0]` is the outermost/caller
    /// frame and the last element is the innermost/callee — as asserted
    /// by `test_opencoder.py` (jc_index=2 at `framestack[0]`,
    /// jc_index=4 at `framestack[1]`). Input tuples for this factory
    /// follow the same caller-first order.
    pub fn multi_frame(frames: Vec<(i32, i32, Vec<majit_ir::OpRef>)>) -> Self {
        Self::multi_frame_boxes(
            frames
                .into_iter()
                .map(|(jitcode_index, pc, boxes)| {
                    (
                        jitcode_index,
                        pc,
                        boxes.into_iter().map(SnapshotBox::from).collect(),
                    )
                })
                .collect(),
        )
    }

    pub fn multi_frame_boxes(frames: Vec<(i32, i32, Vec<SnapshotBox>)>) -> Self {
        Snapshot {
            vable_array: Vec::new(),
            vref_array: Vec::new(),
            framestack: frames
                .into_iter()
                .map(|(jitcode_index, pc, boxes)| SnapshotFrame {
                    jitcode_index,
                    pc,
                    py_pc: pc,
                    boxes,
                })
                .collect(),
        }
    }
}

/// Re-export BoxEnv from majit-ir.
pub use majit_ir::BoxEnv;

/// Simple BoxEnv implementation backed by constant/type associative containers.
/// Used in tests and for simple snapshot numbering.
pub struct SimpleBoxEnv {
    pub constants: indexmap::IndexMap<u32, (i64, majit_ir::Type)>,
    pub replacements: indexmap::IndexMap<u32, majit_ir::OpRef>,
    pub types: indexmap::IndexMap<u32, majit_ir::Type>,
    pub virtuals: indexmap::IndexSet<u32>,
    pub virtual_fields: indexmap::IndexMap<u32, majit_ir::VirtualFieldsInfo>,
    /// #160/S11: one canonical box `Operand` per replacement-walked OpRef. This
    /// env holds no producer Ops, so it memoizes here to give `Rc::ptr_eq` dedup
    /// parity with production (where `from_bound_op` memoizes on the Op).
    box_cache: std::cell::RefCell<indexmap::IndexMap<majit_ir::OpRef, majit_ir::operand::Operand>>,
    arena: Rc<CompileArena>,
}

impl Default for SimpleBoxEnv {
    fn default() -> Self {
        Self::new(CompileArena::new())
    }
}

impl SimpleBoxEnv {
    pub fn new(arena: Rc<CompileArena>) -> Self {
        SimpleBoxEnv {
            constants: indexmap::IndexMap::new(),
            replacements: indexmap::IndexMap::new(),
            types: indexmap::IndexMap::new(),
            virtuals: indexmap::IndexSet::new(),
            virtual_fields: indexmap::IndexMap::new(),
            box_cache: std::cell::RefCell::new(indexmap::IndexMap::new()),
            arena,
        }
    }
}

impl BoxEnv for SimpleBoxEnv {
    // resoperation.py get_box_replacement walks the chain
    // op -> op._forwarded -> ... until None / AbstractInfo, returning the
    // last item before that. Iterate the replacement map the same way.
    fn get_box_replacement(&self, opref: majit_ir::OpRef) -> majit_ir::OpRef {
        // history.py/268/314 inline-Const is its own forwarding root
        // (Const objects never participate in `_forwarded` per
        // resoperation.py default `_forwarded = None`).
        if opref.inline_const_bits().is_some() {
            return opref;
        }
        let mut opref = opref;
        while !opref.is_constant() {
            let Some(next) = self.replacements.get(&opref.raw()).copied() else {
                break;
            };
            if next == opref {
                return opref;
            }
            opref = next;
        }
        opref
    }

    fn get_box_replacement_operand(&self, opref: majit_ir::OpRef) -> majit_ir::operand::Operand {
        // #160/S11: no producer Ops here, so memoize one Operand per
        // replacement-walked OpRef to mirror production's from_bound_op
        // memoization — two reaches of one logical box share an Rc (ptr_eq).
        let root = self.get_box_replacement(opref);
        if let Some(b) = self.box_cache.borrow().get(&root) {
            return b.clone();
        }
        // This env holds no producer Ops; in tests, synthesize a rooted bound
        // producer so the box sheds to `Operand::Op`/`InputArg` (the Operand-
        // keyed liveboxes/cached maps reject a position-only box). The method
        // is never reached in non-test builds, where `from_opref` is retained.
        #[cfg(test)]
        let b = crate::history::test_support::rooted_operand_from_opref(root, &self.arena);
        #[cfg(not(test))]
        let b = majit_ir::operand::Operand::from_opref_in(root, &self.arena);
        self.box_cache.borrow_mut().insert(root, b.clone());
        b
    }

    // resoperation.py:64-65 not_const arm: stop one hop before reaching
    // a Const target, returning the predecessor.
    fn get_box_replacement_not_const(&self, opref: majit_ir::OpRef) -> majit_ir::OpRef {
        if opref.inline_const_bits().is_some() {
            return opref;
        }
        let mut opref = opref;
        while let Some(next) = self.replacements.get(&opref.raw()).copied() {
            if next == opref {
                return opref;
            }
            if next.is_constant() {
                return opref;
            }
            // Legacy idx Const sentinel in side table.
            if next.inline_const_bits().is_none() && self.constants.contains_key(&next.raw()) {
                return opref;
            }
            opref = next;
        }
        opref
    }

    fn is_const(&self, box_: &majit_ir::operand::Operand) -> bool {
        let opref = box_.to_opref();
        // history.py/268/314 inline-Const variants are constants by tag.
        if opref.is_constant() {
            return true;
        }
        if opref.is_input_arg() {
            return false;
        }
        self.constants.contains_key(&opref.raw())
    }
    fn get_const(&self, box_: &majit_ir::operand::Operand) -> (i64, majit_ir::Type) {
        let opref = box_.to_opref();
        // history.py ConstInt.value / :268 ConstFloat.value / :314 ConstPtr.value
        // inline on the Box; read directly without side-table.
        if let (Some(bits), Some(tp)) = (opref.inline_const_bits(), opref.ty()) {
            return (bits, tp);
        }
        self.constants
            .get(&opref.raw())
            .copied()
            .unwrap_or((0, majit_ir::Type::Int))
    }
    fn get_type(&self, opref: majit_ir::OpRef) -> majit_ir::Type {
        // resoperation.py opclasses[opnum].type — every typed OpRef
        // variant pins `.type` (history.py:220/261/307 + resoperation.py/589/615).  allow-line-citation
        if let Some(tp) = opref.ty() {
            return tp;
        }
        self.types
            .get(&opref.raw())
            .copied()
            .unwrap_or(majit_ir::Type::Int)
    }
    fn is_virtual_ref(&self, box_: &majit_ir::operand::Operand) -> bool {
        let opref = box_.to_opref();
        if opref.inline_const_bits().is_some() {
            return false;
        }
        self.virtuals.contains(&opref.raw())
    }
    fn is_virtual_raw(&self, box_: &majit_ir::operand::Operand) -> bool {
        let opref = box_.to_opref();
        if opref.inline_const_bits().is_some() {
            return false;
        }
        self.virtuals.contains(&opref.raw())
    }
    fn get_virtual_fields(
        &self,
        box_: &majit_ir::operand::Operand,
    ) -> Option<majit_ir::VirtualFieldsInfo> {
        let opref = box_.to_opref();
        if opref.inline_const_bits().is_some() {
            return None;
        }
        self.virtual_fields.get(&opref.raw()).cloned()
    }
}

// resume.py — tag constants (i64 widened for rd_numb encoding).
// Same values as the i16 TAGCONST/TAGINT/TAGBOX/TAGVIRTUAL above.
const TAGMASK_I64: i64 = TAGMASK as i64;
// resume.py `NULLREF = tag(-1, TAGCONST)` — pre-shift num for
// `Const::Ref(NULL)`. Shared by the i16 `NULLREF` constant and the
// i64 `getconst_i64`/`decode_box` pair.
const ENCODED_NULLREF: i64 = -1;
const ENCODED_UNINITIALIZED: i64 = -2;
const ENCODED_UNAVAILABLE: i64 = -3;

// Two low bits are reserved for the tag.
const INLINE_TAGGED_MIN: i64 = -(1_i64 << 61);
const INLINE_TAGGED_MAX: i64 = (1_i64 << 61) - 1;

/// `compile.py ResumeGuardDescr.get_resumestorage(): return self`.
/// The resume storage is the guard descr itself: `rd_numb` / `rd_consts` /
/// `rd_virtuals` / `rd_pendingfields` are its own attributes, so every
/// reader — bridge retrace, blackhole resume, the GC root walker — holds
/// the one descr and nothing is copied per failure. A
/// `ResumeGuardCopiedDescr` hops to `prev`
/// (`ResumeGuardCopiedDescr.get_resumestorage`).
pub type ResumeStorage = dyn majit_ir::FailDescr;

/// `get_resumestorage()` on a descr handle: the descr itself, or the donor
/// for a `ResumeGuardCopiedDescr` (`get_resumestorage(): return prev`).
/// `None` for a descr that carries no resume payload (the
/// `_DoneWithThisFrameDescr` family / `ExitFrameWithExceptionDescrRef`),
/// matching the `_attrs_`-only-on-`AbstractResumeGuardDescr` contract.
pub fn get_resumestorage(descr: &majit_ir::DescrRef) -> Option<Arc<ResumeStorage>> {
    crate::compile::get_resumestorage(descr)
        .as_fail_descr_arc()
        .filter(|fd| fd.rd_numb().is_some())
}

/// A resume guard descr carrying the given payload, the way
/// `ResumeDataVirtualAdder.finish` leaves one (`storage.rd_numb = ...`).
/// Fixtures that need a storage without a compiled trace build it here.
pub fn new_resume_storage(
    rd_numb: majit_ir::NumberingRef,
    rd_consts: Vec<Const>,
    rd_virtuals: Vec<std::rc::Rc<majit_ir::RdVirtualInfo>>,
    rd_pendingfields: Vec<majit_ir::GuardPendingFieldEntry>,
) -> Arc<ResumeStorage> {
    let descr = crate::compile::make_resume_guard_descr_typed(vec![]);
    let fd = descr.as_fail_descr().expect("resume guard descr");
    fd.set_rd_numb_arc(Some(rd_numb));
    fd.set_rd_consts(Some(rd_consts));
    fd.set_rd_virtuals(Some(rd_virtuals));
    fd.set_rd_pendingfields(Some(rd_pendingfields));
    descr.as_fail_descr_arc().expect("resume guard descr")
}

/// Summary of `rd_pendingfields` as exit-slot sources. The consume path
/// (`eval.rs` `replay_pending_fields`, `ResumeDataDirectReader._prepare_pendingfields`)
/// iterates the tagged `GuardPendingFieldEntry` list and calls
/// `ResumeDataDirectReader.decode_ref` at use; this helper must not be
/// the source of Ref bits at resume.
pub fn exit_pending_field_layouts(
    descr: &dyn majit_ir::FailDescr,
    num_failargs: i32,
) -> Vec<ExitPendingFieldLayout> {
    let rd_consts = descr.rd_consts().unwrap_or(&[]);
    let num_virtuals = descr.rd_virtuals().map_or(0, <[_]>::len) as i32;
    descr
        .rd_pendingfields()
        .unwrap_or(&[])
        .iter()
        .map(|pf| exit_pending_field_layout(pf, num_failargs, rd_consts, num_virtuals))
        .collect()
}

/// One `resume.py` PENDINGFIELDSTRUCT entry (lldescr / num / fieldnum /
/// itemindex) as the layout the replayers consume: `itemindex >= 0` names a
/// setarrayitem, a field descr a setfield; target and value are the tagged
/// resume slots decoded by [`exit_source_from_tagged`].
pub fn exit_pending_field_layout(
    pf: &majit_ir::GuardPendingFieldEntry,
    num_failargs: i32,
    rd_consts: &[Const],
    num_virtuals: i32,
) -> ExitPendingFieldLayout {
    // The lldescr is always present: it is captured off the SETFIELD_GC /
    // SETARRAYITEM_GC that produced the pending field (heap.py
    // `force_lazy_sets_for_guard`); pyre's producer in `optimizer.rs`'s
    // `emit_guard_operation` mirrors this with `pf.descr = pf_op.getdescr()`.
    let descr = &pf.descr;
    let item_index = if descr.as_array_descr().is_some() {
        Some(
            usize::try_from(pf.item_index)
                .expect("resume.py `setarrayitem` pending field requires non-negative item_index"),
        )
    } else if descr.as_field_descr().is_some() {
        None
    } else {
        panic!(
            "pending field descr must be FieldDescr or ArrayDescr (descr={:?})",
            descr,
        );
    };
    ExitPendingFieldLayout {
        descr: Some(pf.descr.clone()),
        is_array_item: item_index.is_some(),
        item_index,
        target: exit_source_from_tagged(pf.target_tagged, num_failargs, rd_consts, num_virtuals),
        value: exit_source_from_tagged(pf.value_tagged, num_failargs, rd_consts, num_virtuals),
    }
}

/// `resume.py` tag decoding of one `fieldnums` / `rd_pendingfields` entry
/// into the exit-slot source the recovery readers consume: TAGBOX names a
/// deadframe slot (negative counts from the end), TAGVIRTUAL an
/// `rd_virtuals` entry (negative for the nested virtuals
/// `resume.py assign_number_to_virtual` numbers that way, resolved as
/// `resume.py AbstractResumeDataReader.getvirtual_ptr` does), TAGINT an inline
/// int and TAGCONST an `rd_consts` entry (`resume.py` `self.consts[num -
/// TAG_CONST_OFFSET]`).
pub fn exit_source_from_tagged(
    tagged: i16,
    num_failargs: i32,
    rd_consts: &[Const],
    num_virtuals: i32,
) -> ExitValueSourceLayout {
    let (val, tagbits) = majit_ir::resumedata::untag(tagged);
    match tagbits {
        majit_ir::resumedata::TAGBOX => {
            let idx = if val >= 0 {
                val as usize
            } else {
                (num_failargs + val) as usize
            };
            ExitValueSourceLayout::ExitValue(idx)
        }
        majit_ir::resumedata::TAGVIRTUAL => {
            let idx = if val >= 0 {
                val as usize
            } else {
                (num_virtuals + val) as usize
            };
            ExitValueSourceLayout::Virtual(idx)
        }
        majit_ir::resumedata::TAGINT => ExitValueSourceLayout::Constant(val as i64, Type::Int),
        majit_ir::resumedata::TAGCONST => {
            // resume.py ResumeDataDirectReader.decode_ref: NULLREF is
            // ConstPtr.null, not a pool index. A `-1` index would wrap.
            if tagged == majit_ir::resumedata::NULLREF {
                return ExitValueSourceLayout::Constant(0, Type::Ref);
            }
            let idx = (val - majit_ir::resumedata::TAG_CONST_OFFSET) as usize;
            let c = rd_consts.get(idx).copied().unwrap_or(Const::Int(0));
            ExitValueSourceLayout::Constant(c.as_raw_i64(), c.get_type())
        }
        _ => ExitValueSourceLayout::Constant(0, Type::Int),
    }
}

/// The `pc` of the first frame section of `rd_numb`, the frame
/// `rebuild_from_resumedata` builds first. The numbering is laid out as
/// `resume.py ResumeDataVirtualAdder.number` writes it and
/// `rebuild_from_numbering` reads it: `total_size, num_failargs, vable_len,
/// vable..., vref_len, vref pairs..., (jitcode_index, pc, values...)...`.
pub fn outermost_frame_pc(rd_numb: &[u8]) -> Option<i32> {
    let mut reader = crate::resumecode::Reader::new(rd_numb);
    if !reader.has_more() {
        return None;
    }
    let total_size = reader.next_item();
    let _num_failargs = reader.next_item();
    let vable_len = reader.next_item();
    reader.jump(vable_len.max(0) as usize);
    let vref_len = reader.next_item();
    reader.jump((vref_len.max(0) * 2) as usize);
    if reader.items_read >= total_size as usize || !reader.has_more() {
        return None;
    }
    let _jitcode_index = reader.next_item();
    if !reader.has_more() {
        return None;
    }
    Some(reader.next_item())
}

// Pyre is single-threaded; UnsafeCell prevents auto-Send/Sync so
// provide them explicitly (matches RPython's non-thread-safe
// ResumeGuardDescr).
/// resume.py: ResumeGuardDescr storage fields.
///
/// `rd_numb` is a flat encoded numbering section (resume.py:466):
/// 1. items_resume_section (total rd_numb length)
/// 2. count (number of liveboxes, resume.py)
/// 3. number of frames
/// 4. per-frame `(pc, slot_count, slot_sources...)`
///
/// Fields match RPython's `ResumeGuardDescr`:
/// - `rd_numb`: encoded numbering (resume.py)
/// - `rd_consts`: shared constant pool (resume.py)
/// - `rd_virtuals`: live VirtualInfo objects (compile.py:858)
/// - `rd_pendingfields`: pending field writes (resume.py)
#[derive(Debug, Clone)]
pub struct EncodedResumeData {
    /// resume.py:466 storage.rd_numb — flat encoded numbering section.
    pub rd_numb: Vec<i64>,
    /// resume.py:467 storage.rd_consts — shared constant pool.
    ///
    /// RPython stores `list[Const]` (history.py/261/307). We keep the
    /// same shape so Ref entries stay visible to the minor-collection root
    /// walker (framework.py `root_walker.walk_roots` parity).
    pub rd_consts: Vec<Const>,
    /// resume.py:468 storage.rd_pendingfields — pending field writes.
    pub rd_pendingfields: Vec<EncodedPendingFieldWrite>,
    /// compile.py:858 storage.rd_virtuals — live VirtualInfo objects.
    pub rd_virtuals: Vec<VirtualInfo>,
    /// resume.py liveboxes — compact TAGBOX(n) → original FailArg index.
    /// In RPython, `liveboxes[n]` is the Box object that was assigned TAGBOX(n).
    /// Here, `liveboxes[n]` is the original deadframe slot index.
    pub liveboxes: Vec<usize>,
    /// Per-frame slot count — equivalent to jitcode liveness info.
    /// RPython uses jitcode.get_live_vars_info(pc) at decode time;
    /// we store the counts at encode time since this path lacks jitcodes.
    pub frame_sizes: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecodedResumeLayout {
    pub vable_array: Vec<ResumeValueSource>,
    pub vref_array: Vec<ResumeValueSource>,
    pub frames: Vec<FrameInfo>,
    pub virtuals: Vec<VirtualInfo>,
    pub pending_fields: Vec<PendingFieldInfo>,
}

// ResumeValueKind / ResumeValueLayoutSummary moved to
// majit-ir::resumedata (Phase C-1 cascade) so backend codepaths can
// reference the resume-value tag discriminator + summary without a
// metainterp dependency.
pub use majit_ir::resumedata::{ResumeValueKind, ResumeValueLayoutSummary};

// ResumeFrameLayoutSummary moved to majit-ir::resumedata (Phase C-1
// cascade); re-exported for caller compatibility.
pub use majit_ir::resumedata::ResumeFrameLayoutSummary;

// ResumeVirtualKind moved to majit-ir::resumedata (Phase C-1
// cascade); re-exported for caller compatibility.
pub use majit_ir::resumedata::ResumeVirtualKind;

// ResumeVirtualLayoutSummary moved to majit-ir::resumedata (Phase C-1
// cascade); re-exported for caller compatibility.
pub use majit_ir::resumedata::ResumeVirtualLayoutSummary;

// PendingFieldLayoutSummary moved to majit-ir::resumedata along with
// opt_descr_arc_ptr_eq helper (Phase C-1 cascade); re-exported for
// caller compatibility.
pub use majit_ir::resumedata::{PendingFieldLayoutSummary, opt_descr_arc_ptr_eq};

#[derive(Debug, Clone)]
pub struct ResumeLayoutSummary {
    pub num_frames: usize,
    pub frame_pcs: Vec<u64>,
    pub frame_slot_counts: Vec<usize>,
    pub frame_layouts: Vec<ResumeFrameLayoutSummary>,
    pub num_virtuals: usize,
    pub virtual_kinds: Vec<ResumeVirtualKind>,
    pub virtual_layouts: Vec<ResumeVirtualLayoutSummary>,

    pub pending_field_count: usize,
    pub pending_field_layouts: Vec<PendingFieldLayoutSummary>,
    pub const_pool_size: usize,
}

// ResumeValueLayoutSummary inherent impls moved to
// majit-backend::resume_value (Phase C-1 cascade).  The conversion
// methods (raw_fail_arg_position, to_resume_source) are available
// through the ResumeValueLayoutSummaryExt trait re-exported above.

// ResumeFrameLayoutSummary inherent impls extracted as free functions
// (cross-crate orphan rule after the type moved to majit-ir::resumedata).
fn resume_frame_layout_to_frame_info(layout: &ResumeFrameLayoutSummary) -> FrameInfo {
    FrameInfo {
        jitcode_index: layout.jitcode_index,
        pc: layout.pc,
        slot_map: layout
            .slot_layouts
            .iter()
            .map(|slot| slot.to_resume_source())
            .collect(),
    }
}

// `to_virtual_info` extracted as a free function after
// `ResumeVirtualLayoutSummary` moved to `majit-ir::resumedata`
// (cross-crate orphan rule).
fn resume_virtual_layout_to_virtual_info(layout: &ResumeVirtualLayoutSummary) -> VirtualInfo {
    let s = layout;
    {
        match s {
            ResumeVirtualLayoutSummary::Object {
                descr,
                type_id,
                known_class,
                fields,
                fielddescrs,
                descr_size,
            } => VirtualInfo::VirtualObj {
                descr: descr.clone(),
                type_id: *type_id,
                known_class: *known_class,
                fields: fields
                    .iter()
                    .map(|(fd, src)| (*fd, src.to_resume_source()))
                    .collect(),
                fielddescrs: fielddescrs.clone(),
                descr_size: *descr_size,
            },
            ResumeVirtualLayoutSummary::Struct {
                typedescr,
                type_id,
                fields,
                fielddescrs,
                descr_size,
            } => VirtualInfo::VStruct {
                typedescr: typedescr.clone(),
                type_id: *type_id,
                fields: fields
                    .iter()
                    .map(|(fd, src)| (*fd, src.to_resume_source()))
                    .collect(),
                fielddescrs: fielddescrs.clone(),
                descr_size: *descr_size,
            },
            ResumeVirtualLayoutSummary::Array {
                arraydescr,
                clear,
                items,
            } => VirtualInfo::VArray {
                arraydescr: arraydescr.clone(),
                clear: *clear,
                items: items
                    .iter()
                    .map(|source| source.to_resume_source())
                    .collect(),
            },
            ResumeVirtualLayoutSummary::ArrayStruct {
                arraydescr,
                fielddescrs,
                element_fields,
                ..
            } => VirtualInfo::VArrayStruct {
                arraydescr: arraydescr.clone(),
                fielddescrs: fielddescrs.clone(),
                element_fields: element_fields
                    .iter()
                    .map(|fields| {
                        fields
                            .iter()
                            .map(|(field_descr, source)| (*field_descr, source.to_resume_source()))
                            .collect()
                    })
                    .collect(),
            },
            ResumeVirtualLayoutSummary::RawBuffer {
                func,
                size,
                offsets,
                descrs,
                values,
            } => VirtualInfo::VRawBuffer {
                func: *func,
                size: *size,
                offsets: offsets.clone(),
                descrs: descrs.clone(),
                values: values
                    .iter()
                    .map(|source| source.to_resume_source())
                    .collect(),
            },
            ResumeVirtualLayoutSummary::RawSlice { offset, parent } => VirtualInfo::VRawSlice {
                offset: *offset,
                parent: parent.to_resume_source(),
            },
            ResumeVirtualLayoutSummary::StrPlain { chars } => VirtualInfo::VStrPlain {
                chars: chars
                    .iter()
                    .map(|source| source.to_resume_source())
                    .collect(),
            },
            ResumeVirtualLayoutSummary::StrConcat { left, right } => VirtualInfo::VStrConcat {
                left: Box::new(left.to_resume_source()),
                right: Box::new(right.to_resume_source()),
            },
            ResumeVirtualLayoutSummary::StrSlice {
                source,
                start,
                length,
            } => VirtualInfo::VStrSlice {
                source: Box::new(source.to_resume_source()),
                start: Box::new(start.to_resume_source()),
                length: Box::new(length.to_resume_source()),
            },
            ResumeVirtualLayoutSummary::UniPlain { chars } => VirtualInfo::VUniPlain {
                chars: chars
                    .iter()
                    .map(|source| source.to_resume_source())
                    .collect(),
            },
            ResumeVirtualLayoutSummary::UniConcat { left, right } => VirtualInfo::VUniConcat {
                left: Box::new(left.to_resume_source()),
                right: Box::new(right.to_resume_source()),
            },
            ResumeVirtualLayoutSummary::UniSlice {
                source,
                start,
                length,
            } => VirtualInfo::VUniSlice {
                source: Box::new(source.to_resume_source()),
                start: Box::new(start.to_resume_source()),
                length: Box::new(length.to_resume_source()),
            },
            ResumeVirtualLayoutSummary::Hole => VirtualInfo::Empty,
        }
    }
}

// PendingFieldLayoutSummary inherent impls extracted as free
// functions (cross-crate orphan rule after the type moved to
// majit-ir::resumedata).
fn pending_field_layout_to_pending_field_info(
    layout: &PendingFieldLayoutSummary,
) -> PendingFieldInfo {
    PendingFieldInfo {
        descr: layout.descr.clone(),
        target: layout.target.to_resume_source(),
        value: layout.value.to_resume_source(),
        item_index: layout.item_index,
    }
}

impl ResumeLayoutSummary {
    pub fn to_resume_data(&self) -> ResumeData {
        ResumeData {
            vable_array: Vec::new(),
            vref_array: Vec::new(),
            frames: self
                .frame_layouts
                .iter()
                .map(resume_frame_layout_to_frame_info)
                .collect(),
            virtuals: self
                .virtual_layouts
                .iter()
                .map(resume_virtual_layout_to_virtual_info)
                .collect(),
            pending_fields: self
                .pending_field_layouts
                .iter()
                .map(pending_field_layout_to_pending_field_info)
                .collect(),
        }
    }

    pub fn reconstruct_state(&self, fail_values: &[i64]) -> ReconstructedState {
        let resume_data = self.to_resume_data();
        let virtuals = resume_data.materialize_virtuals(fail_values);
        let pending_fields =
            ResumeData::resolve_pending_field_writes(&resume_data.pending_fields, fail_values);
        let frames = self
            .frame_layouts
            .iter()
            .map(|frame| ReconstructedFrame {
                trace_id: frame.trace_id,
                header_pc: frame.header_pc,
                pc: frame.pc,
                jitcode_index: frame.jitcode_index,
                slot_types: frame.slot_types.clone(),
                values: frame
                    .slot_layouts
                    .iter()
                    .map(|slot| {
                        ResumeData::resolve_frame_slot_source(&slot.to_resume_source(), fail_values)
                    })
                    .collect(),
            })
            .collect();
        ReconstructedState {
            frames,
            virtuals,
            pending_fields,
        }
    }

    pub fn reconstruct(&self, fail_values: &[i64]) -> Vec<ReconstructedFrame> {
        self.reconstruct_state(fail_values).frames
    }

    pub fn materialize_virtuals(&self, fail_values: &[i64]) -> Vec<MaterializedVirtual> {
        self.to_resume_data().materialize_virtuals(fail_values)
    }

    pub fn resolve_pending_field_writes(
        &self,
        fail_values: &[i64],
    ) -> Vec<ResolvedPendingFieldWrite> {
        let resume_data = self.to_resume_data();
        ResumeData::resolve_pending_field_writes(&resume_data.pending_fields, fail_values)
    }
}

fn can_inline_tagged(value: i64) -> bool {
    (INLINE_TAGGED_MIN..=INLINE_TAGGED_MAX).contains(&value)
}

// `encode_tagged_source` has been promoted to a method on
// `ResumeDataLoopMemo` (see `ResumeDataLoopMemo::encode_tagged_source`)
// so it can share `self.consts` with `getconst`/`newconst` — matching
// RPython's single `self.consts: list[Const]` pool (resume.py).

/// resume.py tag() — i64 widened variant for rd_numb encoding.
fn tag_i64(value: i64, tagbits: u8) -> i64 {
    debug_assert!(tagbits <= 3);
    debug_assert!(
        can_inline_tagged(value),
        "tagged resume value {value} exceeds inline range"
    );
    (value << 2) | tagbits as i64
}

/// resume.py untag() — i64 widened variant for rd_numb decoding.
fn untag_i64(encoded: i64) -> (i64, u8) {
    ((encoded >> 2), (encoded & TAGMASK_I64) as u8)
}

fn encode_len(value: usize) -> i64 {
    i64::try_from(value).expect("resume length exceeds i64")
}

fn decode_len(value: i64) -> usize {
    usize::try_from(value).expect("negative or oversized resume length")
}

fn encode_u64(value: u64) -> i64 {
    value as i64
}

fn decode_u64(value: i64) -> u64 {
    value as u64
}

// FrameInfo moved to majit-backend::resume_value (Phase C-1 cascade).
// Re-exported so existing crate::resume::FrameInfo references stay
// resolvable.
pub use majit_backend::FrameInfo;

// ResumeData moved to majit-backend::resume_value (Phase C-1 cascade);
// re-exported for caller compatibility.  Inherent impl methods are
// provided by ResumeDataExt trait declared below.
pub use majit_backend::ResumeData;

// ResumeValueSource moved to majit-backend::resume_value (Phase C-1
// cascade) so the resume-data type chain can live in a
// backend-accessible crate.  Re-export so existing
// crate::resume::ResumeValueSource references stay resolvable.
pub use majit_backend::ResumeValueLayoutSummaryExt;
pub use majit_backend::ResumeValueSource;

// FrameSlotSource type alias re-exported from majit-backend
// (Phase C-1 cascade) alongside FrameInfo.
pub use majit_backend::FrameSlotSource;

// VirtualInfo moved to majit-backend::resume_value (Phase C-1
// cascade) along with its PartialEq + first impl block
// (field_sources / kind / layout_summary).  The second impl block
// (allocate / is_about_raw, line ~5577) stays in metainterp since it
// depends on ResumeDataDirectReader + BlackholeAllocator which are
// metainterp-specific.  Re-exported here for caller compatibility.
pub use majit_backend::VirtualInfo;

// VirtualFieldSource type alias re-exported from majit-backend
// (Phase C-1 cascade), same as FrameSlotSource.
pub use majit_backend::VirtualFieldSource;

/// Convert an `RdVirtualInfo` (IR-level, from compile.rs/pyjitpl.rs)
/// to a `VirtualInfo` (resume-level, used by ResumeDataDirectReader).
///
/// Keep `fieldnums` tagged until `ResumeDataDirectReader` consumes them.
/// RPython's `AbstractVirtualInfo.fieldnums` has exactly this shape: a
/// TAGCONST is resolved through the live `rd_consts` list only after any
/// allocation-triggered collection has forwarded that list.
///
/// The numbering sentinels are not values and must remain semantic markers:
/// RPython tests `UNINITIALIZED` before decoding string fields, while pyre's
/// `VirtualInfo` also uses `Unavailable` for an unassigned field.
fn rd_virtual_field_source(tagged: i16) -> VirtualFieldSource {
    if tagged_eq(tagged, UNINITIALIZED_TAG) {
        ResumeValueSource::Uninitialized
    } else if tagged_eq(tagged, UNASSIGNED) || tagged_eq(tagged, UNASSIGNEDVIRTUAL) {
        ResumeValueSource::Unavailable
    } else {
        ResumeValueSource::Tagged(tagged)
    }
}

pub fn rd_virtual_to_virtual_info(
    rd: &majit_ir::RdVirtualInfo,
    _consts: &[majit_ir::Const],
    _count: i32,
    _num_virtuals: usize,
) -> VirtualInfo {
    virtual_info_from_rd(rd)
}

/// `resume.py` `ResumeDataVirtualAdder._number_virtuals` stores
/// `storage.rd_virtuals` once. Resume reads that list
/// (`AbstractResumeDataReader._prepare_virtuals`).
pub(crate) enum GuardVirtualInfos<'a> {
    Cached(&'a [VirtualInfo]),
    Fresh(Vec<VirtualInfo>),
}

impl GuardVirtualInfos<'_> {
    pub(crate) fn as_slice(&self) -> &[VirtualInfo] {
        match self {
            Self::Cached(slice) => slice,
            Self::Fresh(infos) => infos.as_slice(),
        }
    }
}

fn shaped_virtual_infos(fd: &dyn majit_ir::FailDescr) -> Option<&[VirtualInfo]> {
    let infos = fd
        .shaped_virtuals_any()?
        .downcast_ref::<Vec<VirtualInfo>>()?;
    if infos.is_empty() {
        None
    } else {
        Some(infos.as_slice())
    }
}

/// The guard's decoded virtual infos. The first resume that sees a
/// non-empty `rd_virtuals` stores the decoding on the descr; later
/// resumes borrow it. A descr that cannot store the box returns
/// [`GuardVirtualInfos::Fresh`].
pub(crate) fn guard_virtual_infos<'a>(
    fd: &'a dyn majit_ir::FailDescr,
) -> Option<GuardVirtualInfos<'a>> {
    if let Some(infos) = shaped_virtual_infos(fd) {
        return Some(GuardVirtualInfos::Cached(infos));
    }
    let built = {
        match fd.rd_virtuals() {
            Some(rds) if !rds.is_empty() => rds
                .iter()
                .map(|rd| virtual_info_from_rd(rd))
                .collect::<Vec<_>>(),
            _ => return None,
        }
    };
    match fd.cache_shaped_virtuals(Box::new(built)) {
        Ok(()) => {
            let infos = shaped_virtual_infos(fd).expect("shaped virtuals were just stored");
            Some(GuardVirtualInfos::Cached(infos))
        }
        Err(boxed) => match boxed.downcast::<Vec<VirtualInfo>>() {
            Ok(infos) => {
                if infos.is_empty() {
                    None
                } else {
                    Some(GuardVirtualInfos::Fresh(*infos))
                }
            }
            Err(_) => None,
        },
    }
}

/// The conversion itself.
///
/// It reads nothing but `rd`: the tagged `fieldnums` stay tagged for
/// `ResumeDataDirectReader` to resolve against the live pool, so the constant
/// pool, the deadframe width and the virtual count that a reader would need to
/// resolve them play no part here. Callers holding those may go through
/// `rd_virtual_to_virtual_info`, which names them for the reader-shaped call
/// sites; the purity is what lets `guard_virtual_infos` build the
/// result once.
pub fn virtual_info_from_rd(rd: &majit_ir::RdVirtualInfo) -> VirtualInfo {
    match rd {
        majit_ir::RdVirtualInfo::VirtualInfo {
            descr,
            type_id,
            known_class,
            fielddescrs,
            fieldnums,
            descr_size,
        } => {
            // AbstractVirtualStructInfo.setfields is 1:1 fielddescrs[i] /
            // fieldnums[i]. Two flattened leaves can share
            // FieldDescrInfo.index (stable_field_index of the same
            // offset/size/field_type); keying the vec by that hash makes
            // a later find return the first fieldnum for every duplicate.
            let fields = fielddescrs
                .iter()
                .zip(fieldnums.iter())
                .enumerate()
                .map(|(i, (_, &tagged))| (i as u32, rd_virtual_field_source(tagged)))
                .collect();
            VirtualInfo::VirtualObj {
                descr: descr.clone(),
                type_id: *type_id,
                known_class: *known_class,
                fields,
                fielddescrs: fielddescrs.clone(),
                descr_size: *descr_size,
            }
        }
        majit_ir::RdVirtualInfo::VStructInfo {
            typedescr,
            type_id,
            fielddescrs,
            fieldnums,
            descr_size,
        } => {
            let fields = fielddescrs
                .iter()
                .zip(fieldnums.iter())
                .enumerate()
                .map(|(i, (_, &tagged))| (i as u32, rd_virtual_field_source(tagged)))
                .collect();
            VirtualInfo::VStruct {
                typedescr: typedescr.clone(),
                type_id: *type_id,
                fields,
                fielddescrs: fielddescrs.clone(),
                descr_size: *descr_size,
            }
        }
        majit_ir::RdVirtualInfo::VArrayInfoClear {
            arraydescr,
            fieldnums,
            ..
        } => {
            let items = fieldnums
                .iter()
                .map(|&tagged| rd_virtual_field_source(tagged))
                .collect();
            VirtualInfo::VArray {
                arraydescr: arraydescr.clone(),
                clear: true,
                items,
            }
        }
        majit_ir::RdVirtualInfo::VArrayInfoNotClear {
            arraydescr,
            fieldnums,
            ..
        } => {
            let items = fieldnums
                .iter()
                .map(|&tagged| rd_virtual_field_source(tagged))
                .collect();
            VirtualInfo::VArray {
                arraydescr: arraydescr.clone(),
                clear: false,
                items,
            }
        }
        majit_ir::RdVirtualInfo::VArrayStructInfo {
            arraydescr,
            size,
            fielddescrs: rd_fielddescrs,
            fieldnums,
            ..
        } => {
            // resume.py: VArrayStructInfo(arraydescr, size, fielddescrs)
            // fieldnums is flat: size * len(fielddescrs) entries
            let num_fields = rd_fielddescrs.len().max(1);
            let mut element_fields = Vec::with_capacity(*size);
            for chunk in fieldnums.chunks(num_fields) {
                // resume.py:754: for j in range(len(self.fielddescrs)):
                let elem: Vec<(u32, VirtualFieldSource)> = chunk
                    .iter()
                    .enumerate()
                    .map(|(j, &tagged)| (j as u32, rd_virtual_field_source(tagged)))
                    .collect();
                element_fields.push(elem);
            }
            while element_fields.len() < *size {
                element_fields.push(vec![]);
            }
            VirtualInfo::VArrayStruct {
                arraydescr: arraydescr.clone(),
                fielddescrs: rd_fielddescrs.clone(),
                element_fields,
            }
        }
        majit_ir::RdVirtualInfo::VRawBufferInfo {
            func,
            size,
            offsets,
            descrs,
            fieldnums,
        } => {
            assert_eq!(offsets.len(), descrs.len());
            assert_eq!(offsets.len(), fieldnums.len());
            let values = fieldnums
                .iter()
                .map(|&tagged| rd_virtual_field_source(tagged))
                .collect();
            VirtualInfo::VRawBuffer {
                func: *func,
                size: *size,
                offsets: offsets.clone(),
                descrs: descrs.clone(),
                values,
            }
        }
        majit_ir::RdVirtualInfo::VRawSliceInfo { offset, fieldnums } => {
            // resume.py VRawSliceInfo.allocate_int: assert len(self.fieldnums) == 1
            assert_eq!(fieldnums.len(), 1, "VRawSliceInfo has exactly one parent");
            let parent = rd_virtual_field_source(fieldnums[0]);
            VirtualInfo::VRawSlice {
                offset: *offset,
                parent,
            }
        }
        majit_ir::RdVirtualInfo::VStrPlainInfo { fieldnums } => {
            let chars = fieldnums
                .iter()
                .map(|&tagged| rd_virtual_field_source(tagged))
                .collect();
            VirtualInfo::VStrPlain { chars }
        }
        majit_ir::RdVirtualInfo::VStrConcatInfo { fieldnums } => {
            let left = Box::new(rd_virtual_field_source(fieldnums[0]));
            let right = Box::new(rd_virtual_field_source(fieldnums[1]));
            VirtualInfo::VStrConcat { left, right }
        }
        majit_ir::RdVirtualInfo::VStrSliceInfo { fieldnums } => {
            let source = Box::new(rd_virtual_field_source(fieldnums[0]));
            let start = Box::new(rd_virtual_field_source(fieldnums[1]));
            let length = Box::new(rd_virtual_field_source(fieldnums[2]));
            VirtualInfo::VStrSlice {
                source,
                start,
                length,
            }
        }
        majit_ir::RdVirtualInfo::VUniPlainInfo { fieldnums } => {
            let chars = fieldnums
                .iter()
                .map(|&tagged| rd_virtual_field_source(tagged))
                .collect();
            VirtualInfo::VUniPlain { chars }
        }
        majit_ir::RdVirtualInfo::VUniConcatInfo { fieldnums } => {
            let left = Box::new(rd_virtual_field_source(fieldnums[0]));
            let right = Box::new(rd_virtual_field_source(fieldnums[1]));
            VirtualInfo::VUniConcat { left, right }
        }
        majit_ir::RdVirtualInfo::VUniSliceInfo { fieldnums } => {
            let source = Box::new(rd_virtual_field_source(fieldnums[0]));
            let start = Box::new(rd_virtual_field_source(fieldnums[1]));
            let length = Box::new(rd_virtual_field_source(fieldnums[2]));
            VirtualInfo::VUniSlice {
                source,
                start,
                length,
            }
        }
        majit_ir::RdVirtualInfo::Empty => VirtualInfo::Empty,
    }
}

// PendingFieldInfo moved to majit-backend::resume_value (Phase C-1
// cascade) along with its PartialEq and layout_summary impl.
// Re-exported for caller compatibility.
pub use majit_backend::PendingFieldInfo;

/// Concrete pending heap write reconstructed from resume data.
///
/// `resume.py _prepare_pendingfields` parity — RPython
/// hands the live `descr` Arc into `setfield` / `setarrayitem` and
/// they dispatch via `descr.is_pointer_field()` /
/// `descr.is_array_of_pointers()` etc.
#[derive(Debug, Clone)]
pub struct ResolvedPendingFieldWrite {
    /// `resume.py:88 lldescr` — the field/array descriptor itself.
    pub descr: Option<majit_ir::DescrRef>,
    /// Concrete object/array pointer.
    pub target: MaterializedValue,
    /// Concrete value to write.
    pub value: MaterializedValue,
    /// Array item index. `None` means a plain field write.
    pub item_index: Option<usize>,
}

impl PartialEq for ResolvedPendingFieldWrite {
    fn eq(&self, other: &Self) -> bool {
        // `history.py:125 id(descr)` parity — descr identity via Arc::ptr_eq.
        majit_ir::resumedata::opt_descr_arc_ptr_eq(&self.descr, &other.descr)
            && self.target == other.target
            && self.value == other.value
            && self.item_index == other.item_index
    }
}
impl Eq for ResolvedPendingFieldWrite {}

/// Encoded pending field write stored alongside an encoded resume snapshot.
///
/// `resume.py PENDINGFIELDSTRUCT` parity — the encoded form
/// carries `lldescr` (the descriptor object itself) so decoding can
/// hand back a live `Arc<dyn Descr>` via `descr.clone()` rather than
/// rebuilding it through an index lookup
/// (`resume.py cast_base_ptr_to_instance`).
#[derive(Debug, Clone)]
pub struct EncodedPendingFieldWrite {
    /// `resume.py:88 lldescr` — the field/array descriptor itself.
    pub descr: Option<majit_ir::DescrRef>,
    pub target: i64,
    pub value: i64,
    pub item_index: Option<usize>,
}

impl PartialEq for EncodedPendingFieldWrite {
    fn eq(&self, other: &Self) -> bool {
        // `history.py:125 id(descr)` parity — descr identity via Arc::ptr_eq.
        majit_ir::resumedata::opt_descr_arc_ptr_eq(&self.descr, &other.descr)
            && self.target == other.target
            && self.value == other.value
            && self.item_index == other.item_index
    }
}
impl Eq for EncodedPendingFieldWrite {}

impl EncodedResumeData {
    pub fn encode(rd: &ResumeData) -> Self {
        Self::from_semantic(
            &rd.vable_array,
            &rd.vref_array,
            &rd.frames,
            &rd.virtuals,
            &rd.pending_fields,
        )
    }

    /// resume.py number + resume.py finish
    ///
    /// Walks all frames via _number_boxes, assigning compact sequential
    /// TAGBOX numbers to unique liveboxes (resume.py).
    ///
    /// Single-shot encoder (no cross-guard dedup). It builds a local memo
    /// that shares the production numbering path (`encode_tagged_source`)
    /// so the tagged output is bit-compatible with `ResumeDataLoopMemo`.
    /// Used by tests and standalone embedders that don't carry a memo
    /// instance.
    fn from_semantic(
        vable_array: &[ResumeValueSource],
        vref_array: &[ResumeValueSource],
        frames: &[FrameInfo],
        virtuals: &[VirtualInfo],
        pending_fields: &[PendingFieldInfo],
    ) -> Self {
        let mut memo = ResumeDataLoopMemo::new();
        let mut rd_numb = Vec::new();
        // resume.py numb_state.liveboxes — compact TAGBOX numbering state.
        let mut liveboxes: Vec<usize> = Vec::new();
        let mut box_map: indexmap::IndexMap<usize, usize> = indexmap::IndexMap::new();

        // resume.py:234-235: reserve slots for items_resume_section and count.
        rd_numb.push(0); // [0] = items_resume_section (patched later)
        rd_numb.push(0); // [1] = count (patched later)
        rd_numb.push(encode_len(vable_array.len()));
        for source in vable_array {
            let tagged = memo.encode_tagged_source(source, &mut liveboxes, &mut box_map);
            rd_numb.push(tagged);
        }
        // resume.py:243-247: vref_array (pairs).
        assert!(
            vref_array.len().is_multiple_of(2),
            "vref_array must have even length (pairs)"
        );
        rd_numb.push(encode_len(vref_array.len() / 2));
        for source in vref_array {
            let tagged = memo.encode_tagged_source(source, &mut liveboxes, &mut box_map);
            rd_numb.push(tagged);
        }

        // resume.py: per-frame encoding via _number_boxes.
        let mut frame_sizes = Vec::with_capacity(frames.len());
        for frame in frames {
            rd_numb.push(frame.jitcode_index as i64);
            rd_numb.push(encode_u64(frame.pc));
            // resume.py _number_boxes(snapshot_iter, iter_array(snapshot), numb_state)
            for source in &frame.slot_map {
                let tagged = memo.encode_tagged_source(source, &mut liveboxes, &mut box_map);
                rd_numb.push(tagged);
            }
            frame_sizes.push(frame.slot_map.len());
        }

        // compile.py:858 rd_virtuals — stored as live objects, not serialized.
        let rd_virtuals = virtuals.to_vec();

        // resume.py:412-418: visitor_walk_recursive — register virtual field boxes.
        for vinfo in &rd_virtuals {
            for source in vinfo.field_sources() {
                if let ResumeValueSource::FailArg(index) = source {
                    box_map.entry(*index).or_insert_with(|| {
                        let n = liveboxes.len();
                        liveboxes.push(*index);
                        n
                    });
                }
            }
        }

        // resume.py:420-430: walk pending fields — register + encode.
        let rd_pendingfields: Vec<_> = pending_fields
            .iter()
            .map(|pending| EncodedPendingFieldWrite {
                // resume.py:547 lldescr = cast_instance_to_base_ptr(descr) —
                // the encoded form carries the descr itself, not a handle.
                descr: pending.descr.clone(),
                target: memo.encode_tagged_source(&pending.target, &mut liveboxes, &mut box_map),
                value: memo.encode_tagged_source(&pending.value, &mut liveboxes, &mut box_map),
                item_index: pending.item_index,
            })
            .collect();
        let rd_consts = memo.take_consts();

        // resume.py:260: numb_state.patch_current_size(0) → items_resume_section
        rd_numb[0] = encode_len(rd_numb.len());
        // resume.py:464: numb_state.patch(1, len(liveboxes)) → count
        rd_numb[1] = encode_len(liveboxes.len());

        EncodedResumeData {
            rd_numb,
            rd_consts,
            rd_pendingfields,
            rd_virtuals,
            liveboxes,
            frame_sizes,
        }
    }

    /// resume.py AbstractResumeDataReader._init — decode rd_numb.
    fn decode_layout(&self) -> DecodedResumeLayout {
        let mut cursor = 0usize;
        // resume.py:919 items_resume_section
        let items_resume_section = self.next_word(&mut cursor);
        assert_eq!(
            decode_len(items_resume_section),
            self.rd_numb.len(),
            "resume item count mismatch"
        );
        // resume.py self.count — number of liveboxes in the deadframe.
        let _count = decode_len(self.next_word(&mut cursor));

        let vable_count = decode_len(self.next_word(&mut cursor));
        let mut vable_array = Vec::with_capacity(vable_count);
        for _ in 0..vable_count {
            vable_array.push(self.decode_box(self.next_word(&mut cursor)));
        }
        let vref_count = decode_len(self.next_word(&mut cursor));
        let mut vref_array = Vec::with_capacity(vref_count * 2);
        for _ in 0..(vref_count * 2) {
            vref_array.push(self.decode_box(self.next_word(&mut cursor)));
        }
        // resume.py number: per-frame jitcode_index, pc, [tagged_values...].
        // jitcode.get_live_vars_info(pc) is the frame boundary;
        // self.frame_sizes[] stored at encode time is that count.
        let items_resume_len = decode_len(items_resume_section);
        let mut frames = Vec::new();
        let mut frame_idx = 0usize;
        while cursor < items_resume_len {
            let jitcode_index = self.next_word(&mut cursor) as i32;
            let pc = decode_u64(self.next_word(&mut cursor));
            let slot_count = if frame_idx < self.frame_sizes.len() {
                self.frame_sizes[frame_idx]
            } else {
                // Single-frame fallback: consume all remaining items.
                items_resume_len - cursor
            };
            let mut slot_map = Vec::with_capacity(slot_count);
            for _ in 0..slot_count {
                slot_map.push(self.decode_box(self.next_word(&mut cursor)));
            }
            frames.push(FrameInfo {
                jitcode_index,
                pc,
                slot_map,
            });
            frame_idx += 1;
        }

        // compile.py:858 rd_virtuals — live objects, not deserialized from rd_numb.
        let virtuals = self.rd_virtuals.clone();

        assert_eq!(
            cursor,
            self.rd_numb.len(),
            "resume decoder left trailing data"
        );
        // resume.py _prepare_pendingfields — lldescr is restored
        // directly from `PENDINGFIELDSTRUCT.lldescr` via
        // `cast_base_ptr_to_instance(AbstractDescr, lldescr)`; pyre keeps
        // the live `Arc<dyn Descr>` on the encoded record, so decoding is
        // a clone.
        let pending_fields = self
            .rd_pendingfields
            .iter()
            .map(|pending| PendingFieldInfo {
                descr: pending.descr.clone(),
                target: self.decode_box(pending.target),
                value: self.decode_box(pending.value),
                item_index: pending.item_index,
            })
            .collect();
        DecodedResumeLayout {
            vable_array,
            vref_array,
            frames,
            virtuals,
            pending_fields,
        }
    }

    /// resume.py:919 resumecodereader.next_item()
    fn next_word(&self, cursor: &mut usize) -> i64 {
        let word = self
            .rd_numb
            .get(*cursor)
            .copied()
            .expect("truncated encoded resume data");
        *cursor += 1;
        word
    }

    /// resume.py decode_box — decode a tagged value from rd_numb.
    fn decode_box(&self, encoded: i64) -> ResumeValueSource {
        let (value, tag) = untag_i64(encoded);
        match tag {
            // resume.py:1257 ConstInt(num).
            TAGINT => ResumeValueSource::Constant(majit_ir::Const::Int(value)),
            // resume.py self.liveboxes[num] — compact TAGBOX → original FailArg.
            TAGBOX => {
                let compact_idx = decode_len(value);
                let original_idx = self.liveboxes[compact_idx];
                ResumeValueSource::FailArg(original_idx)
            }
            TAGVIRTUAL => ResumeValueSource::Virtual(decode_len(value)),
            TAGCONST => match value {
                // resume.py decode_ref: `if tagged_eq(tagged,
                // NULLREF): return CONST_NULL`. The i64 decoder mirrors
                // the free `decode_box(tagged: i16, ..)`'s NULLREF
                // fast-path so encoder/decoder stay symmetric.
                ENCODED_NULLREF => {
                    ResumeValueSource::Constant(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL))
                }
                ENCODED_UNINITIALIZED => ResumeValueSource::Uninitialized,
                ENCODED_UNAVAILABLE => ResumeValueSource::Unavailable,
                index if index >= 0 => {
                    // resume.py/1571/1583 self.consts[num - TAG_CONST_OFFSET]
                    // — the Const carries its own type.
                    let c = *self
                        .rd_consts
                        .get(decode_len(index))
                        .expect("resume const pool index out of bounds");
                    ResumeValueSource::Constant(c)
                }
                other => panic!("unknown CONST-tagged resume sentinel {other}"),
            },
            other => panic!("unknown resume tag {other}"),
        }
    }

    /// Decode this encoded snapshot back into a `ResumeData`.
    pub fn decode(&self) -> ResumeData {
        let layout = self.decode_layout();
        ResumeData {
            vable_array: layout.vable_array,
            vref_array: layout.vref_array,
            frames: layout.frames,
            virtuals: layout.virtuals,
            pending_fields: layout.pending_fields,
        }
    }

    /// Return a compact summary of this snapshot's frame/jitframe layout.
    pub fn layout_summary(&self) -> ResumeLayoutSummary {
        let layout = self.decode_layout();
        ResumeLayoutSummary {
            num_frames: layout.frames.len(),
            frame_pcs: Vec::new(),
            frame_slot_counts: Vec::new(),
            frame_layouts: layout
                .frames
                .iter()
                .map(|frame| ResumeFrameLayoutSummary {
                    trace_id: None,
                    header_pc: None,
                    jitcode_index: frame.jitcode_index,
                    pc: frame.pc,
                    slot_sources: Vec::new(),
                    slot_layouts: frame
                        .slot_map
                        .iter()
                        .map(|source| source.layout_summary())
                        .collect(),
                    slot_types: None,
                })
                .collect(),
            num_virtuals: layout.virtuals.len(),
            virtual_kinds: layout.virtuals.iter().map(VirtualInfo::kind).collect(),
            virtual_layouts: layout
                .virtuals
                .iter()
                .map(|virt| virt.layout_summary())
                .collect(),

            pending_field_count: layout.pending_fields.len(),
            pending_field_layouts: layout
                .pending_fields
                .iter()
                .map(|pending| pending.layout_summary())
                .collect(),
            const_pool_size: self.rd_consts.len(),
        }
    }

    /// Reconstruct the full interpreter state directly from the encoded snapshot.
    pub fn reconstruct_state(&self, fail_values: &[i64]) -> ReconstructedState {
        let layout = self.decode_layout();
        let virtuals = ResumeData::materialize_virtuals_from_infos(&layout.virtuals, fail_values);
        let pending_fields =
            ResumeData::resolve_pending_field_writes(&layout.pending_fields, fail_values);
        let frames = layout
            .frames
            .iter()
            .map(|frame| ReconstructedFrame {
                trace_id: None,
                header_pc: None,
                pc: frame.pc,
                jitcode_index: frame.jitcode_index,
                slot_types: None,
                values: frame
                    .slot_map
                    .iter()
                    .map(|slot| ResumeData::resolve_frame_slot_source(slot, fail_values))
                    .collect(),
            })
            .collect();
        ReconstructedState {
            frames,
            virtuals,
            pending_fields,
        }
    }

    /// Reconstruct only the interpreter frames from the encoded snapshot.
    pub fn reconstruct(&self, fail_values: &[i64]) -> Vec<ReconstructedFrame> {
        self.reconstruct_state(fail_values).frames
    }

    /// Materialize virtual objects referenced by this encoded snapshot.
    pub fn materialize_virtuals(&self, fail_values: &[i64]) -> Vec<MaterializedVirtual> {
        let layout = self.decode_layout();
        ResumeData::materialize_virtuals_from_infos(&layout.virtuals, fail_values)
    }

    /// Resolve pending heap writes referenced by this encoded snapshot.
    pub fn resolve_pending_field_writes(
        &self,
        fail_values: &[i64],
    ) -> Vec<ResolvedPendingFieldWrite> {
        let layout = self.decode_layout();
        ResumeData::resolve_pending_field_writes(&layout.pending_fields, fail_values)
    }
}

/// Metainterp-side extension trait for `ResumeData` (which lives in
/// `majit-backend::resume_value` after the Phase C-1 cascade).
///
/// All inherent methods on `ResumeData` move here as trait methods
/// (with default impls) — the trait sits in metainterp because the
/// methods reference metainterp-specific types (`EncodedResumeData`,
/// `DecodedResumeLayout`, `ReconstructedState`, `ReconstructedFrame`,
/// `MaterializedVirtual`, `MaterializedValue`, `ReconstructedValue`,
/// `ResolvedPendingFieldWrite`) and the orphan rule forbids inherent
/// impls on a foreign type.
///
/// Callers reach the methods through `use ResumeDataExt;` plus the
/// usual receiver syntax (`data.encode()`, `data.reconstruct_state(...)`,
/// etc.) or the static-method syntax (`ResumeData::simple(...)`,
/// `ResumeData::resolve_field_source(...)`) — both work for trait
/// associated items as long as the trait is in scope.
pub trait ResumeDataExt {
    /// Create a simple ResumeData for a single-frame trace.
    fn simple(pc: u64, num_slots: usize) -> Self
    where
        Self: Sized;

    /// Encode this resume snapshot into a compact RPython-style numbering.
    fn encode(&self) -> EncodedResumeData;

    /// Decode the encoded resume snapshot back into a layout summary.
    fn decode_layout(&self) -> DecodedResumeLayout;

    /// Reconstruct the full resume state from fail_args data.
    fn reconstruct_state(&self, fail_values: &[i64]) -> ReconstructedState;

    /// Reconstruct frame slots from fail_args data.
    fn reconstruct(&self, fail_values: &[i64]) -> Vec<ReconstructedFrame>;

    /// Materialize virtual objects from resume data.
    fn materialize_virtuals(&self, fail_values: &[i64]) -> Vec<MaterializedVirtual>;

    fn materialize_virtuals_from_infos(
        virtuals: &[VirtualInfo],
        fail_values: &[i64],
    ) -> Vec<MaterializedVirtual>;

    /// Resolve pending heap writes into concrete values.
    fn resolve_pending_field_writes(
        pending_fields: &[PendingFieldInfo],
        fail_values: &[i64],
    ) -> Vec<ResolvedPendingFieldWrite>;

    /// Resolve a single VirtualFieldSource to a concrete i64 value.
    fn resolve_field_source(source: &VirtualFieldSource, fail_values: &[i64]) -> i64;

    fn resolve_materialized_source(
        source: &VirtualFieldSource,
        fail_values: &[i64],
    ) -> MaterializedValue;

    /// Resolve a single frame-slot source into a reconstructed value.
    fn resolve_frame_slot_source(
        source: &FrameSlotSource,
        fail_values: &[i64],
    ) -> ReconstructedValue;
}

impl ResumeDataExt for ResumeData {
    fn simple(pc: u64, num_slots: usize) -> Self {
        let slot_map: Vec<FrameSlotSource> = (0..num_slots).map(FrameSlotSource::FailArg).collect();
        ResumeData {
            vable_array: Vec::new(),
            vref_array: Vec::new(),
            frames: vec![FrameInfo {
                jitcode_index: 0,
                pc,
                slot_map,
            }],
            virtuals: Vec::new(),
            pending_fields: Vec::new(),
        }
    }

    fn encode(&self) -> EncodedResumeData {
        EncodedResumeData::from_semantic(
            &self.vable_array,
            &self.vref_array,
            &self.frames,
            &self.virtuals,
            &self.pending_fields,
        )
    }

    fn decode_layout(&self) -> DecodedResumeLayout {
        self.encode().decode_layout()
    }

    fn reconstruct_state(&self, fail_values: &[i64]) -> ReconstructedState {
        let decoded = self.decode_layout();
        let materialized_virtuals = <ResumeData as ResumeDataExt>::materialize_virtuals_from_infos(
            &decoded.virtuals,
            fail_values,
        );
        let frames = decoded
            .frames
            .iter()
            .map(|frame| {
                let values = frame
                    .slot_map
                    .iter()
                    .map(|slot| {
                        <ResumeData as ResumeDataExt>::resolve_frame_slot_source(slot, fail_values)
                    })
                    .collect();
                ReconstructedFrame {
                    trace_id: None,
                    header_pc: None,
                    pc: frame.pc,
                    jitcode_index: frame.jitcode_index,
                    slot_types: None,
                    values,
                }
            })
            .collect();
        ReconstructedState {
            frames,
            virtuals: materialized_virtuals,
            pending_fields: <ResumeData as ResumeDataExt>::resolve_pending_field_writes(
                &decoded.pending_fields,
                fail_values,
            ),
        }
    }

    fn reconstruct(&self, fail_values: &[i64]) -> Vec<ReconstructedFrame> {
        self.reconstruct_state(fail_values).frames
    }

    fn materialize_virtuals(&self, fail_values: &[i64]) -> Vec<MaterializedVirtual> {
        let decoded = self.decode_layout();
        <ResumeData as ResumeDataExt>::materialize_virtuals_from_infos(
            &decoded.virtuals,
            fail_values,
        )
    }

    fn materialize_virtuals_from_infos(
        virtuals: &[VirtualInfo],
        fail_values: &[i64],
    ) -> Vec<MaterializedVirtual> {
        let mut result = Vec::with_capacity(virtuals.len());
        for vinfo in virtuals {
            result.push(MaterializedVirtual::from_info(vinfo));
        }
        for (i, vinfo) in virtuals.iter().enumerate() {
            result[i].resolve_fields(vinfo, fail_values);
        }
        result
    }

    fn resolve_pending_field_writes(
        pending_fields: &[PendingFieldInfo],
        fail_values: &[i64],
    ) -> Vec<ResolvedPendingFieldWrite> {
        pending_fields
            .iter()
            .map(|pending| ResolvedPendingFieldWrite {
                descr: pending.descr.clone(),
                target: <ResumeData as ResumeDataExt>::resolve_materialized_source(
                    &pending.target,
                    fail_values,
                ),
                value: <ResumeData as ResumeDataExt>::resolve_materialized_source(
                    &pending.value,
                    fail_values,
                ),
                item_index: pending.item_index,
            })
            .collect()
    }

    fn resolve_field_source(source: &VirtualFieldSource, fail_values: &[i64]) -> i64 {
        match <ResumeData as ResumeDataExt>::resolve_materialized_source(source, fail_values) {
            MaterializedValue::Value(value) => value,
            MaterializedValue::VirtualRef(_) => 0,
        }
    }

    fn resolve_materialized_source(
        source: &VirtualFieldSource,
        fail_values: &[i64],
    ) -> MaterializedValue {
        match source {
            ResumeValueSource::FailArg(idx) => {
                MaterializedValue::Value(fail_values.get(*idx).copied().unwrap_or(0))
            }
            ResumeValueSource::Constant(c) => MaterializedValue::Value(c.as_raw_i64()),
            ResumeValueSource::Virtual(idx) => MaterializedValue::VirtualRef(*idx),
            ResumeValueSource::Tagged(_) => {
                panic!("runtime tagged source requires ResumeDataDirectReader")
            }
            ResumeValueSource::Uninitialized | ResumeValueSource::Unavailable => {
                MaterializedValue::Value(0)
            }
        }
    }

    fn resolve_frame_slot_source(
        source: &FrameSlotSource,
        fail_values: &[i64],
    ) -> ReconstructedValue {
        match source {
            ResumeValueSource::FailArg(idx) => {
                ReconstructedValue::Value(fail_values.get(*idx).copied().unwrap_or(0))
            }
            ResumeValueSource::Constant(c) => ReconstructedValue::Value(c.as_raw_i64()),
            ResumeValueSource::Virtual(idx) => ReconstructedValue::Virtual(*idx),
            ResumeValueSource::Tagged(_) => {
                panic!("runtime tagged source requires ResumeDataDirectReader")
            }
            ResumeValueSource::Uninitialized => ReconstructedValue::Uninitialized,
            ResumeValueSource::Unavailable => ReconstructedValue::Unavailable,
        }
    }
}

/// A reconstructed interpreter frame from resume data.
#[derive(Debug, Clone)]
pub struct ReconstructedFrame {
    /// Compiled trace identifier for this frame, when known.
    pub trace_id: Option<u64>,
    /// Trace header pc associated with this frame, when known.
    pub header_pc: Option<u64>,
    /// Program counter for this frame.
    pub pc: u64,
    /// resume.py:1051: jitcode index for CodeObject lookup.
    pub jitcode_index: i32,
    /// Typed layout of the reconstructed slots, when known.
    pub slot_types: Option<Vec<Type>>,
    /// Reconstructed values for each slot.
    pub values: Vec<ReconstructedValue>,
}

impl ReconstructedFrame {
    /// Lossy conversion: extract integer values, dropping virtual/unavailable info.
    pub fn lossy_values(&self) -> Vec<i64> {
        self.values
            .iter()
            .map(ReconstructedValue::lossy_i64)
            .collect()
    }
}

/// Full reconstructed state for a guard recovery.
#[derive(Debug, Clone)]
pub struct ReconstructedState {
    /// Reconstructed interpreter frames, outermost first.
    pub frames: Vec<ReconstructedFrame>,
    /// Materialized virtual objects referenced by frame slots.
    pub virtuals: Vec<MaterializedVirtual>,
    /// Deferred heap writes that the interpreter must replay after reconstruction.
    pub pending_fields: Vec<ResolvedPendingFieldWrite>,
}

/// Reconstructed slot value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReconstructedValue {
    /// Concrete raw value, including ints, refs, and float bits.
    Value(i64),
    /// Reference to a materialized virtual in `ReconstructedState.virtuals`.
    Virtual(usize),
    /// Slot exists but remains uninitialized.
    Uninitialized,
    /// Slot is dead/unavailable at this guard.
    Unavailable,
}

impl ReconstructedValue {
    /// Lossy conversion used by the current integer-only compatibility layer.
    pub fn lossy_i64(&self) -> i64 {
        match self {
            ReconstructedValue::Value(value) => *value,
            ReconstructedValue::Virtual(_)
            | ReconstructedValue::Uninitialized
            | ReconstructedValue::Unavailable => 0,
        }
    }
}

/// A materialized virtual object, ready for the interpreter to allocate.
///
/// After a guard failure, virtual objects must be allocated on the heap
/// and their fields populated from the DeadFrame values. This struct
/// holds the resolved field values for a single virtual object.
///
/// Mirrors RPython's `_materialize_virtual()` in resume.py.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaterializedValue {
    Value(i64),
    VirtualRef(usize),
}

impl MaterializedValue {
    pub fn resolve_with_refs(&self, materialized_refs: &[Option<GcRef>]) -> Option<i64> {
        match self {
            MaterializedValue::Value(value) => Some(*value),
            MaterializedValue::VirtualRef(index) => materialized_refs
                .get(*index)
                .copied()
                .flatten()
                .map(|gc_ref| gc_ref.as_usize() as i64),
        }
    }
}

#[derive(Debug, Clone)]
pub enum MaterializedVirtual {
    /// Object with vtable — resume.py VirtualInfo.
    /// Carries `descr` (resume.py self.descr) so the deopt path can
    /// `allocate_with_vtable(descr=self.descr)` and replay fields generically,
    /// without special-casing the vtable at the JIT-state layer.
    Obj {
        /// SizeDescr for allocation (exposes vtable + obj_size).
        descr: Option<majit_ir::DescrRef>,
        type_id: u32,
        /// (field_descr_index, concrete_value).
        fields: Vec<(u32, MaterializedValue)>,
    },
    /// Plain struct — resume.py VStructInfo.
    Struct {
        /// resume.py:631 self.typedescr.
        descr: Option<majit_ir::DescrRef>,
        type_id: u32,
        fields: Vec<(u32, MaterializedValue)>,
    },
    /// Array — resume.py:646 VArrayInfo*.
    Array {
        /// resume.py:646 self.arraydescr.
        descr: Option<majit_ir::DescrRef>,
        items: Vec<MaterializedValue>,
    },
    /// Array of structs — resume.py VArrayStructInfo.
    ArrayStruct {
        /// resume.py:739 self.arraydescr.
        descr: Option<majit_ir::DescrRef>,
        /// Per-element: Vec<(field_index, value)>.
        elements: Vec<Vec<(u32, MaterializedValue)>>,
    },
    /// Raw buffer.
    RawBuffer {
        func: i64,
        size: usize,
        /// rawbuffer.py __init__ stores offsets as RPython unbounded ints.
        offsets: Vec<i64>,
        descrs: Vec<majit_ir::DescrRef>,
        values: Vec<MaterializedValue>,
    },
}

impl MaterializedVirtual {
    /// Create an empty shell from a VirtualInfo (forward-reference safe).
    fn from_info(info: &VirtualInfo) -> Self {
        match info {
            VirtualInfo::VirtualObj { descr, type_id, .. } => MaterializedVirtual::Obj {
                descr: descr.clone(),
                type_id: *type_id,
                fields: Vec::new(),
            },
            VirtualInfo::VStruct {
                typedescr, type_id, ..
            } => MaterializedVirtual::Struct {
                descr: typedescr.clone(),
                type_id: *type_id,
                fields: Vec::new(),
            },
            VirtualInfo::VArray {
                arraydescr,
                clear: _,
                items,
                ..
            } => MaterializedVirtual::Array {
                descr: arraydescr.clone(),
                items: vec![MaterializedValue::Value(0); items.len()],
            },
            VirtualInfo::VArrayStruct {
                arraydescr,
                fielddescrs: _,
                element_fields,
                ..
            } => MaterializedVirtual::ArrayStruct {
                descr: arraydescr.clone(),
                elements: vec![Vec::new(); element_fields.len()],
            },
            VirtualInfo::VRawBuffer {
                func,
                size,
                offsets,
                descrs,
                ..
            } => MaterializedVirtual::RawBuffer {
                func: *func,
                size: *size,
                offsets: offsets.clone(),
                descrs: descrs.clone(),
                values: vec![MaterializedValue::Value(0); offsets.len()],
            },
            VirtualInfo::VRawSlice { .. } => MaterializedVirtual::Struct {
                descr: None,
                type_id: 0,
                fields: Vec::new(),
            },
            // resume.py VStrPlainInfo VStr/VUni*Info — virtual string shells
            // reserved for future vstring.py port. Represented as struct
            // shells for now (zero fields) so the materializer doesn't
            // walk into them; actual allocate_string / string_setitem /
            // concat_strings / slice_string still live on the roadmap.
            VirtualInfo::VStrPlain { .. }
            | VirtualInfo::VStrConcat { .. }
            | VirtualInfo::VStrSlice { .. }
            | VirtualInfo::VUniPlain { .. }
            | VirtualInfo::VUniConcat { .. }
            | VirtualInfo::VUniSlice { .. } => MaterializedVirtual::Struct {
                descr: None,
                type_id: 0,
                fields: Vec::new(),
            },
            VirtualInfo::Empty => panic!("resume.py: null rd_virtuals[index]"),
        }
    }

    /// Resolve fields from fail_values.
    fn resolve_fields(&mut self, info: &VirtualInfo, fail_values: &[i64]) {
        match (self, info) {
            (
                MaterializedVirtual::Obj { fields, .. },
                VirtualInfo::VirtualObj {
                    fields: src_fields, ..
                },
            )
            | (
                MaterializedVirtual::Struct { fields, .. },
                VirtualInfo::VStruct {
                    fields: src_fields, ..
                },
            ) => {
                *fields = src_fields
                    .iter()
                    .map(|(idx, src)| {
                        (
                            *idx,
                            ResumeData::resolve_materialized_source(src, fail_values),
                        )
                    })
                    .collect();
            }
            (
                MaterializedVirtual::Array { items, .. },
                VirtualInfo::VArray {
                    items: src_items, ..
                },
            ) => {
                *items = src_items
                    .iter()
                    .map(|src| ResumeData::resolve_materialized_source(src, fail_values))
                    .collect();
            }
            (
                MaterializedVirtual::ArrayStruct { elements, .. },
                VirtualInfo::VArrayStruct {
                    element_fields: src_elems,
                    ..
                },
            ) => {
                *elements = src_elems
                    .iter()
                    .map(|elem_fields| {
                        elem_fields
                            .iter()
                            .map(|(idx, src)| {
                                (
                                    *idx,
                                    ResumeData::resolve_materialized_source(src, fail_values),
                                )
                            })
                            .collect()
                    })
                    .collect();
            }
            (
                MaterializedVirtual::RawBuffer { values, .. },
                VirtualInfo::VRawBuffer {
                    values: src_values, ..
                },
            ) => {
                *values = src_values
                    .iter()
                    .map(|src| ResumeData::resolve_materialized_source(src, fail_values))
                    .collect();
            }
            _ => {} // type mismatch — should not happen
        }
    }

    pub fn resolve_with_refs(
        &self,
        materialized_refs: &[Option<GcRef>],
    ) -> Option<MaterializedVirtual> {
        match self {
            MaterializedVirtual::Obj {
                descr,
                type_id,
                fields,
            } => Some(MaterializedVirtual::Obj {
                descr: descr.clone(),
                type_id: *type_id,
                fields: fields
                    .iter()
                    .map(|(idx, value)| {
                        Some((
                            *idx,
                            MaterializedValue::Value(value.resolve_with_refs(materialized_refs)?),
                        ))
                    })
                    .collect::<Option<Vec<_>>>()?,
            }),
            MaterializedVirtual::Struct {
                descr,
                type_id,
                fields,
            } => Some(MaterializedVirtual::Struct {
                descr: descr.clone(),
                type_id: *type_id,
                fields: fields
                    .iter()
                    .map(|(idx, value)| {
                        Some((
                            *idx,
                            MaterializedValue::Value(value.resolve_with_refs(materialized_refs)?),
                        ))
                    })
                    .collect::<Option<Vec<_>>>()?,
            }),
            MaterializedVirtual::Array { descr, items } => Some(MaterializedVirtual::Array {
                descr: descr.clone(),
                items: items
                    .iter()
                    .map(|value| {
                        Some(MaterializedValue::Value(
                            value.resolve_with_refs(materialized_refs)?,
                        ))
                    })
                    .collect::<Option<Vec<_>>>()?,
            }),
            MaterializedVirtual::ArrayStruct { descr, elements } => {
                Some(MaterializedVirtual::ArrayStruct {
                    descr: descr.clone(),
                    elements: elements
                        .iter()
                        .map(|fields| {
                            fields
                                .iter()
                                .map(|(idx, value)| {
                                    Some((
                                        *idx,
                                        MaterializedValue::Value(
                                            value.resolve_with_refs(materialized_refs)?,
                                        ),
                                    ))
                                })
                                .collect::<Option<Vec<_>>>()
                        })
                        .collect::<Option<Vec<_>>>()?,
                })
            }
            MaterializedVirtual::RawBuffer {
                func,
                size,
                offsets,
                descrs,
                values,
            } => Some(MaterializedVirtual::RawBuffer {
                func: *func,
                size: *size,
                offsets: offsets.clone(),
                descrs: descrs.clone(),
                values: values
                    .iter()
                    .map(|value| {
                        Some(MaterializedValue::Value(
                            value.resolve_with_refs(materialized_refs)?,
                        ))
                    })
                    .collect::<Option<Vec<_>>>()?,
            }),
        }
    }
}

/// Builder for constructing ResumeData during trace compilation.
///
/// resume.py ResumeDataVirtualAdder.finish() is implemented
/// across two functions in majit:
/// - `store_final_boxes_in_guard` (mod.rs) — numbering + rd_numb/rd_consts
/// - `store_final_boxes_in_guard` (optimizer.rs) — virtual expansion + rd_virtuals
pub struct ResumeDataVirtualAdder {
    vable_array: Vec<ResumeValueSource>,
    vref_array: Vec<ResumeValueSource>,
    frames: Vec<FrameInfoBuilder>,
    virtuals: Vec<VirtualInfo>,
    pending_fields: Vec<PendingFieldInfo>,
}

struct FrameInfoBuilder {
    jitcode_index: i32,
    pc: u64,
    slot_map: Vec<FrameSlotSource>,
}

impl ResumeDataVirtualAdder {
    /// Create a new builder.
    pub fn new() -> Self {
        ResumeDataVirtualAdder {
            vable_array: Vec::new(),
            vref_array: Vec::new(),
            frames: Vec::new(),
            virtuals: Vec::new(),
            pending_fields: Vec::new(),
        }
    }

    /// Push a new frame onto the stack.
    /// resume.py `ResumeDataLoopMemo.number`: jitcode_index, pc per frame.
    pub fn push_frame(&mut self, jitcode_index: i32, pc: u64) {
        self.frames.push(FrameInfoBuilder {
            jitcode_index,
            pc,
            slot_map: Vec::new(),
        });
    }

    /// Map a slot in the current frame to a fail_arg index.
    pub fn map_slot(&mut self, slot_idx: usize, fail_arg_idx: usize) {
        self.set_slot_source(slot_idx, FrameSlotSource::FailArg(fail_arg_idx));
    }

    /// Set a slot in the current frame to a tagged source.
    pub fn set_slot_source(&mut self, slot_idx: usize, source: FrameSlotSource) {
        let frame = self.frames.last_mut().expect("no frame pushed");
        while frame.slot_map.len() <= slot_idx {
            frame.slot_map.push(FrameSlotSource::Unavailable);
        }
        frame.slot_map[slot_idx] = source;
    }

    /// Set a frame slot to a compile-time constant.
    pub fn set_slot_constant(&mut self, slot_idx: usize, constant: majit_ir::Const) {
        self.set_slot_source(slot_idx, FrameSlotSource::Constant(constant));
    }

    /// Set a frame slot to reference a virtual object.
    pub fn set_slot_virtual(&mut self, slot_idx: usize, virtual_idx: usize) {
        self.set_slot_source(slot_idx, FrameSlotSource::Virtual(virtual_idx));
    }

    /// Mark a frame slot as present but uninitialized.
    pub fn set_slot_uninitialized(&mut self, slot_idx: usize) {
        self.set_slot_source(slot_idx, FrameSlotSource::Uninitialized);
    }

    /// Add a virtual object description. Returns the index in the virtuals array.
    pub fn add_virtual(&mut self, info: VirtualInfo) -> usize {
        let idx = self.virtuals.len();
        self.virtuals.push(info);
        idx
    }

    /// Convenience: add a virtual object (NEW_WITH_VTABLE).
    pub fn add_virtual_obj(
        &mut self,
        descr: Option<majit_ir::DescrRef>,
        type_id: u32,
        known_class: Option<i64>,
        fields: Vec<(u32, VirtualFieldSource)>,
        fielddescrs: Vec<majit_ir::FieldDescrInfo>,
        descr_size: usize,
    ) -> usize {
        self.add_virtual(VirtualInfo::VirtualObj {
            descr,
            type_id,
            known_class,
            fields,
            fielddescrs,
            descr_size,
        })
    }

    /// Convenience: add a virtual struct (NEW).
    pub fn add_virtual_struct(
        &mut self,
        typedescr: Option<majit_ir::DescrRef>,
        type_id: u32,
        fields: Vec<(u32, VirtualFieldSource)>,
        fielddescrs: Vec<majit_ir::FieldDescrInfo>,
        descr_size: usize,
    ) -> usize {
        self.add_virtual(VirtualInfo::VStruct {
            typedescr,
            type_id,
            fields,
            fielddescrs,
            descr_size,
        })
    }

    /// Add a deferred field write to replay on resume.
    ///
    /// `resume.py PENDINGFIELDSTRUCT.lldescr` — RPython always
    /// captures a live descr off the originating SetfieldGc op.
    pub fn add_pending_field_write(
        &mut self,
        descr: Option<majit_ir::DescrRef>,
        target: ResumeValueSource,
        value: ResumeValueSource,
    ) {
        self.pending_fields.push(PendingFieldInfo {
            descr,
            target,
            value,
            item_index: None,
        });
    }

    /// Add a deferred array item write to replay on resume.
    pub fn add_pending_arrayitem_write(
        &mut self,
        descr: Option<majit_ir::DescrRef>,
        target: ResumeValueSource,
        item_index: usize,
        value: ResumeValueSource,
    ) {
        self.pending_fields.push(PendingFieldInfo {
            descr,
            target,
            value,
            item_index: Some(item_index),
        });
    }

    /// Build the final ResumeData.
    pub fn build(self) -> ResumeData {
        ResumeData {
            vable_array: self.vable_array,
            vref_array: self.vref_array,
            frames: self
                .frames
                .into_iter()
                .map(|f| FrameInfo {
                    jitcode_index: f.jitcode_index,
                    pc: f.pc,
                    slot_map: f.slot_map,
                })
                .collect(),
            virtuals: self.virtuals,
            pending_fields: self.pending_fields,
        }
    }
}

impl Default for ResumeDataVirtualAdder {
    fn default() -> Self {
        Self::new()
    }
}

/// Strong handle to a `ResumeDataLoopMemo` an in-flight compile numbered.
///
/// `resume.py ResumeDataVirtualAdder.finish` does
/// `storage.rd_consts = self.memo.consts`. The `Optimizer` that owns the
/// memo is dropped when `optimize_trace` returns, and
/// `backend.compile_loop` can collect before `insert_compiled_loop`
/// publishes the same `Arc` on `exit_layouts`. Keep the memo until
/// `CompileSnapshotRootsGuard` drops (after that insert) so
/// `walk_rd_consts_refs` still forwards the pool in that window.
pub type LiveResumeMemo = std::rc::Rc<std::cell::RefCell<ResumeDataLoopMemo>>;

/// Shared resume data storage that deduplicates common snapshot sections
/// across multiple guards in the same trace.
///
/// RPython's `ResumeDataLoopMemo` shares constant pools and frame sections
/// across guards. We use a shared `ResumeEncoder` state so that the same
/// large constant only appears once in the pool.
/// RPython resume.py ResumeDataLoopMemo.
/// Shared constant pool + box numbering cache across all guards in a loop.
///
/// NOTE: RPython's ResumeDataLoopMemo also stores `metainterp_sd` and `cpu`
/// (for box allocation during rebuild). pyre doesn't need these: the BoxEnv
/// trait provides box access. The canonical decoder lives in
/// `majit_ir::resumedata::rebuild_from_numbering`.
/// RPython's nvirtuals/nvholes/nvreused stats are kept for monitoring.
pub struct ResumeDataLoopMemo {
    /// The extra-root walkers enter this struct by address.
    _gc_aliased: majit_ir::GcAliased,
    /// resume.py:147 — shared constant pool.
    /// RPython stores Const objects (with type INT/REF/FLOAT).
    /// We store (value, type) pairs to preserve type information.
    consts: Arc<majit_ir::SharedConstPool>,
    /// resume.py — large integers (outside TAGINT range) → tagged const.
    large_ints: indexmap::IndexMap<i64, i16, rustc_hash::FxBuildHasher>,
    /// resume.py:149 — ref pointers → tagged const.
    refs: indexmap::IndexMap<i64, i16, rustc_hash::FxBuildHasher>,
    /// resume.py self.consts — shared constant pool.
    /// Becomes storage.rd_consts (resume.py:467).
    ///
    /// resume.py:150-151 — cached box/virtual numbering.
    pub cached_boxes: indexmap::IndexMap<majit_ir::operand::Operand, i32>,
    pub cached_virtuals: indexmap::IndexMap<majit_ir::operand::Operand, i32>,
    /// resume.py:153-155 — statistics.
    pub nvirtuals: usize,
    pub nvholes: usize,
    pub nvreused: usize,
    /// Reused by `number_slices` / `finish` so timed-section guards do not
    /// mint a fresh writer `Vec` and livebox hole list on every bridge.
    writer_scratch: Vec<i32>,
    livebox_opt_scratch: Vec<Option<majit_ir::operand::Operand>>,
    ordered_livebox_scratch: Vec<majit_ir::operand::Operand>,
    livebox_map_scratch: LiveboxMap,
    new_livebox_map_scratch: LiveboxMap,
    virtual_fields_scratch:
        indexmap::IndexMap<majit_ir::operand::Operand, majit_ir::VirtualFieldsInfo>,
    virtual_worklist_scratch: Vec<majit_ir::operand::Operand>,
}

/// Live address plus an owner-root pin across `identityhash`.
///
/// `resume.py` getconst keys the cache by `identityhash` then `_newconst`
/// appends `ConstPtr.value`. The hash follows a forwarding stub; storing
/// the original word leaves `rd_consts` holding a from-space address.
#[inline]
fn pin_resume_ref(addr: usize) -> (usize, Option<majit_gc::shadow_stack::OwnerRootGuard>) {
    // An address outside the published singleton nursery window cannot be a
    // nursery forwarding stub and `id_or_identityhash` returns it immediately
    // without allocating a shadow or collecting (`minimark.py
    // id_or_identityhash`).
    if let Some((start, end, _)) = majit_gc::published_nursery_window()
        && (addr < start || addr >= end)
    {
        return (addr, None);
    }
    pin_resume_ref_slow(addr)
}

#[inline(never)]
fn pin_resume_ref_slow(addr: usize) -> (usize, Option<majit_gc::shadow_stack::OwnerRootGuard>) {
    let pin = (addr != 0 && majit_gc::gc_owns_object(addr))
        .then(|| majit_gc::shadow_stack::OwnerRootGuard::new(majit_ir::GcRef(addr)));
    let addr = pin.as_ref().map(|p| p.get().0).unwrap_or(addr);
    (addr, pin)
}

fn resume_ref_after_collect(
    addr: usize,
    pin: &Option<majit_gc::shadow_stack::OwnerRootGuard>,
) -> usize {
    pin.as_ref().map(|p| p.get().0).unwrap_or(addr)
}

impl ResumeDataLoopMemo {
    pub fn new() -> Self {
        ResumeDataLoopMemo {
            _gc_aliased: majit_ir::GcAliased::new(),
            consts: majit_ir::SharedConstPool::new(Vec::new()),
            large_ints: indexmap::IndexMap::default(),
            refs: indexmap::IndexMap::default(),
            cached_boxes: indexmap::IndexMap::new(),
            cached_virtuals: indexmap::IndexMap::new(),
            nvirtuals: 0,
            nvholes: 0,
            nvreused: 0,
            writer_scratch: Vec::new(),
            livebox_opt_scratch: Vec::new(),
            ordered_livebox_scratch: Vec::new(),
            livebox_map_scratch: LiveboxMap::new(),
            new_livebox_map_scratch: LiveboxMap::new(),
            virtual_fields_scratch: indexmap::IndexMap::new(),
            virtual_worklist_scratch: Vec::new(),
        }
    }

    fn take_livebox_map(&mut self) -> LiveboxMap {
        let mut map = std::mem::take(&mut self.livebox_map_scratch);
        map.clear();
        map
    }

    fn return_livebox_map(&mut self, mut map: LiveboxMap) {
        map.clear();
        if map.entries.capacity() > self.livebox_map_scratch.entries.capacity() {
            self.livebox_map_scratch = map;
        }
    }

    fn take_new_livebox_map(&mut self) -> LiveboxMap {
        let mut map = std::mem::take(&mut self.new_livebox_map_scratch);
        map.clear();
        map
    }

    fn return_new_livebox_map(&mut self, mut map: LiveboxMap) {
        map.clear();
        if map.entries.capacity() > self.new_livebox_map_scratch.entries.capacity() {
            self.new_livebox_map_scratch = map;
        }
    }

    fn take_virtual_fields(
        &mut self,
    ) -> indexmap::IndexMap<majit_ir::operand::Operand, majit_ir::VirtualFieldsInfo> {
        let mut fields = std::mem::take(&mut self.virtual_fields_scratch);
        fields.clear();
        fields
    }

    fn return_virtual_fields(
        &mut self,
        mut fields: indexmap::IndexMap<majit_ir::operand::Operand, majit_ir::VirtualFieldsInfo>,
    ) {
        fields.clear();
        if fields.capacity() > self.virtual_fields_scratch.capacity() {
            self.virtual_fields_scratch = fields;
        }
    }

    fn take_virtual_worklist(&mut self) -> Vec<majit_ir::operand::Operand> {
        let mut worklist = std::mem::take(&mut self.virtual_worklist_scratch);
        worklist.clear();
        worklist
    }

    fn return_virtual_worklist(&mut self, mut worklist: Vec<majit_ir::operand::Operand>) {
        worklist.clear();
        if worklist.capacity() > self.virtual_worklist_scratch.capacity() {
            self.virtual_worklist_scratch = worklist;
        }
    }

    /// Return the `finish` livebox list so the next guard reuses its
    /// allocation. The caller must be done reading the boxes.
    pub fn recycle_ordered_liveboxes(&mut self, mut liveboxes: Vec<majit_ir::operand::Operand>) {
        liveboxes.clear();
        if liveboxes.capacity() > self.ordered_livebox_scratch.capacity() {
            self.ordered_livebox_scratch = liveboxes;
        }
    }

    /// resume.py `_number_boxes` + resume.py `getconst` parity.
    ///
    /// Encode one `ResumeValueSource` into the i64 tagged form written to
    /// `rd_numb`. `liveboxes` / `box_map` track compact TAGBOX numbering
    /// identical to RPython's `numb_state.liveboxes` dict.
    ///
    /// Pushes Ref/Float/large-Int constants through `getconst_i64`, which
    /// shares `self.consts` with the i16 `getconst` path — so there is
    /// exactly one pool per memo (RPython parity: `self.consts: list[Const]`).
    pub fn encode_tagged_source(
        &mut self,
        source: &ResumeValueSource,
        liveboxes: &mut Vec<usize>,
        box_map: &mut indexmap::IndexMap<usize, usize>,
    ) -> i64 {
        match source {
            // resume.py: new box → liveboxes[box] = tag(num_boxes, TAGBOX)
            ResumeValueSource::FailArg(index) => {
                let compact = *box_map.entry(*index).or_insert_with(|| {
                    let n = liveboxes.len();
                    liveboxes.push(*index);
                    n
                });
                tag_i64(encode_len(compact), TAGBOX)
            }
            // resume.py: isinstance(box, Const) → self.getconst(box).
            ResumeValueSource::Constant(c) => self.getconst_i64(c),
            // resume.py: virtual → tag(num_virtuals, TAGVIRTUAL)
            ResumeValueSource::Virtual(index) => tag_i64(encode_len(*index), TAGVIRTUAL),
            ResumeValueSource::Tagged(_) => {
                panic!("runtime tagged source cannot be encoded into a new resume stream")
            }
            ResumeValueSource::Uninitialized => tag_i64(ENCODED_UNINITIALIZED, TAGCONST),
            ResumeValueSource::Unavailable => tag_i64(ENCODED_UNAVAILABLE, TAGCONST),
        }
    }

    /// resume.py getconst(const) — tag a constant value.
    /// Unified entry point matching RPython's getconst(const) which
    /// dispatches on const.type (INT, REF, FLOAT).
    ///
    /// `Err(TagOverflow)` when the constant pool has outgrown the tag's 14-bit
    /// signed field; RPython lets `tag`'s exception out of `getconst` the same
    /// way, up to `optimizer.py`'s `except resume.TagOverflow: raise
    /// compile.giveup()`.
    /// Forward every `Const::Ref` the pool holds, then re-key the `refs`
    /// cache from the forwarded pool.
    ///
    /// `resume.py ResumeDataLoopMemo.__init__` keys `self.refs` with
    /// `new_ref_dict()`, whose hash is `identityhash` (`history.py`).
    /// `getconst_ref` looks up that same key (`gc_id_or_identityhash`).
    /// Rebuild inserts the live referent under that hash so a later
    /// lookup after a move hits the tag the pool already holds. A raw
    /// address key would miss for a nursery object whose identity hash
    /// is an old-generation shadow.
    ///
    /// `large_ints` needs no such pass — an integer key does not move.
    pub fn walk_const_ptr_refs_mut(&mut self, visitor: &mut dyn FnMut(&mut GcRef)) {
        // SAFETY: the stop-the-world root walker is the only code running and
        // holds exclusive access to this optimizer memo.
        let consts = unsafe { self.consts.as_mut_vec_for_gc() };
        for c in consts.iter_mut() {
            if let majit_ir::Const::Ref(gcref) = c {
                visitor(gcref);
            }
        }
        if self.refs.is_empty() {
            return;
        }
        let mut rebuilt: IndexMap<i64, i16, rustc_hash::FxBuildHasher> =
            IndexMap::with_capacity_and_hasher(self.refs.len(), rustc_hash::FxBuildHasher);
        for (_, &tagged) in self.refs.iter() {
            let (num, _) = untag(tagged);
            let idx = (num - TAG_CONST_OFFSET) as usize;
            if let Some(majit_ir::Const::Ref(gcref)) = self.consts.get(idx) {
                if gcref.is_null() {
                    continue;
                }
                rebuilt.insert(majit_ir::gc_id_or_identityhash(gcref.0) as i64, tagged);
            }
        }
        self.refs = rebuilt;
    }

    pub fn getconst(&mut self, val: i64, tp: majit_ir::Type) -> Result<i16, TagOverflow> {
        match tp {
            majit_ir::Type::Int => self.getconst_int(val),
            majit_ir::Type::Ref => self.getconst_ref(val),
            majit_ir::Type::Float => self.getconst_float(val),
            majit_ir::Type::Void => self.newconst(val, tp),
        }
    }

    /// resume.py getconst for INT type.
    pub fn getconst_int(&mut self, val: i64) -> Result<i16, TagOverflow> {
        // Try inline TAGINT (-8191..8190 in RPython's i16 range).
        let shifted = val >> 13;
        if shifted == 0 || shifted == -1 {
            return Ok(((val << 2) | TAGINT as i64) as i16);
        }
        // Large int: check cache.
        if let Some(&tagged) = self.large_ints.get(&val) {
            return Ok(tagged);
        }
        let tagged = self.newconst(val, majit_ir::Type::Int)?;
        self.large_ints.insert(val, tagged);
        Ok(tagged)
    }

    /// resume.py getconst for REF type.
    ///
    /// `history.py` `ConstPtr.value` is the referent; `_newconst` appends
    /// that box. `resume.py` `new_ref_dict` keys the cache by `identityhash`.
    pub fn getconst_ref(&mut self, val: i64) -> Result<i16, TagOverflow> {
        if val == 0 {
            return Ok(NULLREF);
        }
        let (addr, pin) = pin_resume_ref(val as usize);
        if addr == 0 {
            return Ok(NULLREF);
        }
        let key = majit_ir::gc_id_or_identityhash(addr) as i64;
        let addr = resume_ref_after_collect(addr, &pin);
        if let Some(&tagged) = self.refs.get(&key) {
            return Ok(tagged);
        }
        let tagged = tag(self.consts.len() as i32 + TAG_CONST_OFFSET, TAGCONST)?;
        unsafe {
            self.consts
                .push_during_optimization(majit_ir::Const::Ref(majit_ir::GcRef(addr)));
        }
        self.refs.insert(key, tagged);
        Ok(tagged)
    }

    /// resume.py getconst fallback for FLOAT type.
    pub fn getconst_float(&mut self, val: i64) -> Result<i16, TagOverflow> {
        // FLOAT constants always go to the pool (no inline encoding).
        // RPython: return self._newconst(const)
        self.newconst(val, majit_ir::Type::Float)
    }

    /// resume.py `_newconst` — add to consts pool, return TAGCONST-tagged.
    ///
    /// ```python
    /// result = tag(len(self.consts) + TAG_CONST_OFFSET, TAGCONST)
    /// self.consts.append(const)
    /// return result
    /// ```
    ///
    /// The tag is minted through [`tag`] rather than by an inline shift-and-
    /// cast, so a pool larger than the 14-bit signed field answers
    /// `Err(TagOverflow)` instead of wrapping. A wrapped tag names a different
    /// pool slot, and the deopt then restores a different constant than the
    /// one the guard captured — with no diagnostic anywhere.
    ///
    /// The pool entry is pushed only after the tag is minted, so a rejected
    /// tag leaves the pool exactly as it was.
    fn newconst(&mut self, val: i64, tp: majit_ir::Type) -> Result<i16, TagOverflow> {
        let tagged = tag(self.consts.len() as i32 + TAG_CONST_OFFSET, TAGCONST)?;
        // SAFETY: numbering is the sole mutator and no resume reader exists
        // until the optimized trace is published.
        unsafe {
            self.consts
                .push_during_optimization(majit_ir::Const::from_raw_i64(val, tp));
        }
        Ok(tagged)
    }

    /// resume.py getconst — i64-sized variant used by the rd_numb
    /// encoder (`encode_tagged_source`). Shares the pool (`self.consts`)
    /// with the i16 variant (`getconst`) so there is exactly one
    /// `rd_consts` per memo, matching RPython's single
    /// `self.consts: list[Const]`.
    fn getconst_i64(&mut self, c: &majit_ir::Const) -> i64 {
        match c {
            // resume.py: try tag(val, TAGINT).
            majit_ir::Const::Int(value) if can_inline_tagged(*value) => tag_i64(*value, TAGINT),
            majit_ir::Const::Int(value) => {
                // resume.py:168-172 large int.
                if let Some(&tagged_i16) = self.large_ints.get(value) {
                    let (num, _) = untag(tagged_i16);
                    return tag_i64(encode_len((num - TAG_CONST_OFFSET) as usize), TAGCONST);
                }
                let index = self.consts.len();
                unsafe {
                    self.consts
                        .push_during_optimization(majit_ir::Const::Int(*value));
                }
                // Also publish through the i16 cache so that a later
                // `getconst_int(value)` returns the same pool slot
                // (resume.py:171 self.large_ints[val] = tagged). The cache
                // records only slots an i16 tag can name: this encoder's own
                // result is i64 and never truncates, so a slot past the tag's
                // range is still encodable here, and skipping the entry leaves
                // a later `getconst_int` to mint a fresh one and answer
                // `Err(TagOverflow)` itself rather than be handed a wrapped
                // tag naming somebody else's constant.
                if let Ok(tagged_i16) = tag((index as i32) + TAG_CONST_OFFSET, TAGCONST) {
                    self.large_ints.insert(*value, tagged_i16);
                }
                tag_i64(encode_len(index), TAGCONST)
            }
            majit_ir::Const::Ref(gcref) => {
                // resume.py val = 0 → NULLREF sentinel (no pool
                // entry allocated). `NULLREF = tag(-1, TAGCONST)` —
                // encoder emits `tag_i64(-1, TAGCONST)` and the
                // matching decoder in `decode_box` recognizes
                // `ENCODED_NULLREF` before the positive-index branch.
                let raw = gcref.0;
                if raw == 0 {
                    return tag_i64(ENCODED_NULLREF, TAGCONST);
                }
                let (addr, pin) = pin_resume_ref(raw);
                if addr == 0 {
                    return tag_i64(ENCODED_NULLREF, TAGCONST);
                }
                let key = majit_ir::gc_id_or_identityhash(addr) as i64;
                let addr = resume_ref_after_collect(addr, &pin);
                if let Some(&tagged_i16) = self.refs.get(&key) {
                    let (num, _) = untag(tagged_i16);
                    return tag_i64(encode_len((num - TAG_CONST_OFFSET) as usize), TAGCONST);
                }
                let pool_index = self.consts.len();
                unsafe {
                    self.consts
                        .push_during_optimization(majit_ir::Const::Ref(majit_ir::GcRef(addr)));
                }
                // See the Int arm on why an unrepresentable tag skips the cache.
                if let Ok(tagged_i16) = tag((pool_index as i32) + TAG_CONST_OFFSET, TAGCONST) {
                    self.refs.insert(key, tagged_i16);
                }
                tag_i64(encode_len(pool_index), TAGCONST)
            }
            majit_ir::Const::Float(v) => {
                // resume.py _newconst (no dedup for floats in RPython).
                let index = self.consts.len();
                unsafe {
                    self.consts
                        .push_during_optimization(majit_ir::Const::Float(*v));
                }
                tag_i64(encode_len(index), TAGCONST)
            }
        }
    }

    /// resume.py num_cached_boxes — length of the box dedup cache.
    pub fn num_cached_boxes(&self) -> usize {
        self.cached_boxes.len()
    }

    /// resume.py num_cached_virtuals — length of the virtual dedup cache.
    pub fn num_cached_virtuals(&self) -> usize {
        self.cached_virtuals.len()
    }

    /// resume.py assign_number_to_box — returns a negative number.
    /// resume.py assign_number_to_box(box, boxes).
    ///
    /// RPython version mutates `boxes` list:
    /// - cached: `boxes[-num - 1] = box`
    /// - new: `boxes.append(box); num = -len(boxes)`
    pub fn assign_number_to_box(
        &mut self,
        b: &majit_ir::operand::Operand,
        boxes: &mut Vec<OpRef>,
    ) -> i32 {
        if let Some(&num) = self.cached_boxes.get(b) {
            // resume.py:268: boxes[-num - 1] = box
            let idx = (-num - 1) as usize;
            if idx < boxes.len() {
                boxes[idx] = b.to_opref();
            }
            return num;
        }
        // resume.py:270-271: boxes.append(box); num = -len(boxes)
        boxes.push(b.to_opref());
        let num = -(boxes.len() as i32);
        self.cached_boxes.insert(b.clone(), num);
        num
    }

    /// `ResumeDataLoopMemo.assign_number_to_box` retains the box object.
    /// RPython's `new_liveboxes = [None] * memo.num_cached_boxes()`.
    pub fn assign_number_to_box_opt(
        &mut self,
        b: &majit_ir::operand::Operand,
        boxes: &mut Vec<Option<majit_ir::operand::Operand>>,
    ) -> i32 {
        if let Some(&num) = self.cached_boxes.get(b) {
            let idx = (-num - 1) as usize;
            if idx < boxes.len() {
                boxes[idx] = Some(b.clone());
            }
            return num;
        }
        boxes.push(Some(b.clone()));
        let num = -(boxes.len() as i32);
        self.cached_boxes.insert(b.clone(), num);
        num
    }

    /// resume.py assign_number_to_virtual — returns a negative number.
    pub fn assign_number_to_virtual(&mut self, b: &majit_ir::operand::Operand) -> i32 {
        if let Some(&num) = self.cached_virtuals.get(b) {
            return num;
        }
        // resume.py:283: num = self.cached_virtuals[box] = -len(self.cached_virtuals) - 1
        let num = -(self.num_cached_virtuals() as i32) - 1;
        self.cached_virtuals.insert(b.clone(), num);
        num
    }

    /// resume.py update_counters(profiler).
    ///
    /// Roll the memo's cumulative NVIRTUALS / NVHOLES / NVREUSED into the
    /// caller-supplied profiler. Called from optimizeopt/optimizer.py:557
    /// once per trace compilation. The caller owns the profiler state;
    /// the memo only exposes its counters.
    pub fn update_counters(&self, profiler: &crate::jitprof::JitProfiler) {
        profiler.count(crate::pyjitpl::counters::NVIRTUALS, self.nvirtuals);
        profiler.count(crate::pyjitpl::counters::NVHOLES, self.nvholes);
        profiler.count(crate::pyjitpl::counters::NVREUSED, self.nvreused);
    }

    /// resume.py clear_box_virtual_numbers.
    pub fn clear_box_virtual_numbers(&mut self) {
        self.cached_boxes.clear();
        self.cached_virtuals.clear();
    }

    /// Access the shared constant pool (value, type) pairs. Parity with
    /// RPython `memo.consts` list access (resume.py).
    pub fn consts(&self) -> &[majit_ir::Const] {
        self.consts.as_slice()
    }

    /// Take ownership of the shared constant pool — used by single-shot
    /// encoders that discard the memo after encoding.
    pub fn take_consts(&mut self) -> Vec<majit_ir::Const> {
        self.consts.snapshot()
    }

    /// resume.py register_box — add a non-const, non-seen box to
    /// new_liveboxes with `UNASSIGNED`. The virtual classification is
    /// applied separately by `register_virtual_fields` (resume.py),
    /// which overwrites the entry with `UNASSIGNEDVIRTUAL` (or a
    /// pre-numbered tag from `liveboxes_from_env`). RPython's
    /// `register_box` does not consult `env.is_virtual` — see
    /// resume.py:
    ///     if (box is not None and not isinstance(box, Const)
    ///         and box not in self.liveboxes_from_env
    ///         and box not in self.liveboxes):
    ///         self.liveboxes[box] = UNASSIGNED
    fn register_box(
        &self,
        box_: &majit_ir::operand::Operand,
        env: &dyn majit_ir::BoxEnv,
        liveboxes_from_env: &LiveboxMap,
        new_liveboxes: &mut LiveboxMap,
    ) {
        if box_.is_none() {
            return;
        }
        // resume.py — constants are handled by _gettagged
        // (TAGCONST/TAGINT) and don't need livebox slots.
        let b = box_.get_box_replacement(false);
        if b.is_none() || env.is_const(&b) {
            return;
        }
        if liveboxes_from_env.contains_key(&b) || new_liveboxes.contains_key(&b) {
            return;
        }
        new_liveboxes.insert(b, UNASSIGNED);
    }

    /// resume.py register_virtual_fields — stamp a virtual
    /// box's livebox tag and queue it for visitor_walk_recursive.
    ///
    /// `tagged = liveboxes_from_env.get(virtualbox, UNASSIGNEDVIRTUAL)`
    /// then `self.liveboxes[virtualbox] = tagged` unconditionally
    /// (overwriting any UNASSIGNED a prior `register_box` may have
    /// installed). The pre-numbered branch lets a virtual that was
    /// already TAGVIRTUAL'd in numbering keep its negative index.
    fn register_virtual_box(
        &self,
        virtualbox: &majit_ir::operand::Operand,
        _env: &dyn majit_ir::BoxEnv,
        liveboxes_from_env: &LiveboxMap,
        new_liveboxes: &mut LiveboxMap,
    ) {
        // ResumeDataVirtualAdder.register_virtual_fields keys by the
        // canonical box (AbstractValue.same_box / producer Rc). virtualbox
        // is replacement-walked by the caller; re-walking is idempotent.
        let b = virtualbox.get_box_replacement(false);
        let tagged = liveboxes_from_env.get(&b).unwrap_or(UNASSIGNEDVIRTUAL);
        new_liveboxes.insert(b, tagged);
    }

    /// resume.py `_number_virtuals(liveboxes, num_env_virtuals)`.
    ///
    /// Walks `new_liveboxes` in insertion order, converts UNASSIGNED /
    /// UNASSIGNEDVIRTUAL tags into real negative numbers via
    /// `assign_number_to_box` / `assign_number_to_virtual`, then
    /// materializes each virtual's fieldnums through
    /// `env.make_virtual_info` and stores them into the returned
    /// `rd_virtuals` Vec.
    ///
    /// `liveboxes` is extended in place with the freshly numbered boxes
    /// (resume.py `liveboxes.extend(new_liveboxes)`). Returns
    /// `(rd_virtuals, nholes)` where nholes is used for the
    /// `_invalidation_needed` heuristic check by the caller.
    #[allow(clippy::too_many_arguments)]
    fn _number_virtuals(
        &mut self,
        liveboxes: &mut Vec<Option<majit_ir::operand::Operand>>,
        new_liveboxes: &mut LiveboxMap,
        virtual_fields: &indexmap::IndexMap<
            majit_ir::operand::Operand,
            majit_ir::VirtualFieldsInfo,
        >,
        num_env_virtuals: usize,
        numb_state: &NumberingState,
        env: &dyn majit_ir::BoxEnv,
    ) -> Result<(Vec<std::rc::Rc<majit_ir::RdVirtualInfo>>, usize), TagOverflow> {
        // resume.py: new_liveboxes = [None] * memo.num_cached_boxes()
        // then reverse + extend onto `liveboxes`. When this finish() saw no
        // field-walk boxes and no virtuals, that list is all holes — extend
        // them in place and skip the intermediate Vec the memo's cached-box
        // count would otherwise allocate on every timed-section guard.
        if new_liveboxes.is_empty() && virtual_fields.is_empty() {
            let n = self.num_cached_boxes();
            liveboxes.extend(std::iter::repeat_n(None, n));
            return Ok((Vec::new(), n));
        }
        let mut new_boxes_list = vec![None; self.num_cached_boxes()];
        let mut count = 0;
        // Iterate in insertion order (RPython dict iteration = insertion order).
        // resoperation.py same_box parity: keys carry the typed OpRef
        // each entry was inserted with so virtual numbering preserves
        // `box.type` (history.py:220).
        // #160/S11: new_liveboxes.iter() yields the canonical box directly.
        let keys: Vec<(majit_ir::operand::Operand, i16)> = new_liveboxes.iter().collect();
        for (box_id, tagged) in keys {
            let (_, tagbits) = untag(tagged);
            if tagbits == TAGBOX {
                // resume.py: index = assign_number_to_box; liveboxes[box] = tag(index, TAGBOX)
                // `tag` raises `TagOverflow`; `compile.py giveup` abandons the compile.
                let index = self.assign_number_to_box_opt(&box_id, &mut new_boxes_list);
                new_liveboxes.insert(box_id, tag(index, TAGBOX)?);
                count += 1;
            } else {
                debug_assert_eq!(tagbits, TAGVIRTUAL);
                if tagged_eq(tagged, UNASSIGNEDVIRTUAL) {
                    // resume.py: index = assign_number_to_virtual; liveboxes[box] = tag(index, TAGVIRTUAL)
                    let index = self.assign_number_to_virtual(&box_id);
                    new_liveboxes.insert(box_id, tag(index, TAGVIRTUAL)?);
                }
            }
        }
        // resume.py:483-484: new_liveboxes.reverse(); liveboxes.extend(new_liveboxes)
        new_boxes_list.reverse();
        for box_id in &new_boxes_list {
            liveboxes.push(box_id.clone());
        }
        let nholes = new_boxes_list.len() - count;

        // resume.py:488-506: create rd_virtuals
        // resume.py: make_virtual_info(info, fieldnums) via BoxEnv dispatch
        let mut rd_virtuals: Vec<std::rc::Rc<majit_ir::RdVirtualInfo>> = Vec::new();
        if !virtual_fields.is_empty() {
            // resume.py: length = num_env_virtuals + memo.num_cached_virtuals()
            let length = num_env_virtuals + self.num_cached_virtuals();
            // resume.py `virtuals = [None] * length`. The inner
            // element is not Option because descr-side `rd_virtuals`
            // is `Arc<[Rc<RdVirtualInfo>]>`; `RdVirtualInfo::Empty` /
            // `VirtualInfo::Empty` is that None.
            rd_virtuals.resize(length, std::rc::Rc::new(majit_ir::RdVirtualInfo::Empty));
            // resume.py:493-494: memo.nvirtuals += length; memo.nvholes += length - len(vfieldboxes)
            self.nvirtuals += length;
            self.nvholes += length - virtual_fields.len();

            for (head, vf) in virtual_fields {
                // resume.py: num, _ = untag(self.liveboxes[virtualbox])
                // Check both numb_state.liveboxes (env virtuals) and
                // new_liveboxes (nested virtuals discovered via worklist).
                let b = head.get_box_replacement(false);
                let tagged = numb_state
                    .liveboxes
                    .get(&b)
                    .or_else(|| new_liveboxes.get(&b))
                    .unwrap_or(UNASSIGNEDVIRTUAL);
                let (num, _) = untag(tagged);
                // RPython uses Python negative indexing: virtuals[-1] = virtuals[len-1].
                // Negative nums come from assign_number_to_virtual for nested virtuals.
                let num_idx = if num >= 0 {
                    num as usize
                } else {
                    (rd_virtuals.len() as i32 + num) as usize
                };
                if num_idx < rd_virtuals.len() {
                    // resume.py: fieldnums = [self._gettagged(box) for box in fieldboxes]
                    // Prefer the field descr's kind when the replacement Const
                    // disagrees (`history.py` `getkind` of a raw Ptr is
                    // `'int'`). `W_UnicodeObject.index_storage` is
                    // `*mut Vec` (`rrustvec.rs` `rust_vec_lltype`); a
                    // constructor nullptr numbered as NULLREF makes
                    // `decode_int` index `consts[-1]`.
                    let field_kinds = field_kinds_for_virtual(vf);
                    let mut fieldnums: Vec<i16> = Vec::with_capacity(vf.field_boxes.len());
                    for (i, field) in vf.field_boxes.iter().enumerate() {
                        fieldnums.push(self._gettagged_kind(
                            field,
                            env,
                            &numb_state.liveboxes,
                            new_liveboxes,
                            field_kinds[i],
                        )?);
                    }
                    let reused = env.virtual_info_would_be_reused(head, &fieldnums);
                    // resume.py: vinfo = self.make_virtual_info(info, fieldnums)
                    if let Some(rd_virt) = env.make_virtual_info(head, fieldnums) {
                        if reused {
                            // resume.py:504-505: cached `_cached_vinfo` reused.
                            self.nvreused += 1;
                        }
                        rd_virtuals[num_idx] = rd_virt;
                    }
                }
            }
        }
        Ok((rd_virtuals, nholes))
    }

    /// resume.py `_add_pending_fields(pending_setfields)`.
    ///
    /// Tags the target/value boxes of each pending SETFIELD_GC/SETARRAYITEM_GC
    /// operation so the resume path can replay them against rehydrated
    /// struct instances. RPython decodes descr/opnum/itemindex from a
    /// `ResOperation` inline; the pending op's args are already boxes on
    /// `GuardPendingFieldEntry` by the time finish() is called, so this
    /// method tags them in place (`ResumeDataVirtualAdder._add_pending_fields`).
    /// After numbering, `target` / `value` are cleared: stored
    /// `PENDINGFIELDSTRUCT` holds only `num` / `fieldnum`.
    fn _add_pending_fields(
        &mut self,
        pending_setfields: &mut [majit_ir::GuardPendingFieldEntry],
        env: &dyn majit_ir::BoxEnv,
        liveboxes_from_env: &LiveboxMap,
        new_liveboxes: &LiveboxMap,
    ) -> Result<(), TagOverflow> {
        for pf in pending_setfields.iter_mut() {
            let target = pf.target.get_box_replacement(false);
            let value = pf.value.get_box_replacement(false);
            // resume.py num = self._gettagged(box); fieldnum = self._gettagged(fieldbox)
            pf.target_tagged = self._gettagged(&target, env, liveboxes_from_env, new_liveboxes)?;
            pf.value_tagged = self._gettagged(&value, env, liveboxes_from_env, new_liveboxes)?;
            pf.target = Operand::none();
            pf.value = Operand::none();
        }
        Ok(())
    }

    /// resume.py `_add_optimizer_sections(numb_state, liveboxes, liveboxes_from_env)`.
    ///
    /// Delegates to bridgeopt.py `serialize_optimizer_knowledge(optimizer,
    /// numb_state, liveboxes, liveboxes_from_env, memo)`. Emits three
    /// serialized sections on every guard (RPython emits zeros when the
    /// optheap/optrewrite caches are empty; the deserializer relies on the
    /// sections always being present):
    ///
    /// 1. known-class bitfield per Ref livebox (bridgeopt.py)
    /// 2. heap field + array item triples (bridgeopt.py)
    /// 3. loopinvariant call results (bridgeopt.py)
    ///
    /// RPython's `memo` is `self`; `numb_state.liveboxes` plays the role of
    /// the caller's `liveboxes_from_env` (the dict-like live-set). Pyre
    /// additionally carries an explicit `new_liveboxes` map so the per-
    /// guard tagged numbers assigned during `_number_virtuals` line up with
    /// the optimizer_knowledge lookup.
    fn _add_optimizer_sections(
        &mut self,
        numb_state: &mut NumberingState,
        liveboxes: &[Option<majit_ir::operand::Operand>],
        new_liveboxes: &LiveboxMap,
        env: &dyn majit_ir::BoxEnv,
        optimizer_knowledge: Option<&OptimizerKnowledgeForResume>,
    ) -> Result<(), TagOverflow> {
        // resume.py:572-574: serialize_optimizer_knowledge(
        //     self.optimizer, numb_state, liveboxes, liveboxes_from_env, self.memo)
        crate::optimizeopt::bridgeopt::serialize_optimizer_knowledge(
            self,
            numb_state,
            liveboxes,
            new_liveboxes,
            env,
            optimizer_knowledge,
        )
    }

    /// resume.py `_invalidation_needed(nliveboxes, nholes)`.
    ///
    /// Heuristic for when the shared memo's cached-box dedup should be
    /// flushed after a successful resume encoding:
    ///
    /// ```python
    /// def _invalidation_needed(self, nliveboxes, nholes):
    ///     failargs_limit = memo.metainterp_sd.options.failargs_limit
    ///     if nliveboxes > (failargs_limit // 2):
    ///         if nholes > nliveboxes // 3:
    ///             return True
    ///     return False
    /// ```
    ///
    /// pyre uses the IR's compile-time `FAILARGS_LIMIT` (majit_ir `value.rs`)
    /// as the metainterp option isn't wired yet. Matches RPython semantics
    /// exactly: "lots of live boxes, many of them holes" → invalidate.
    fn _invalidation_needed(&self, nliveboxes: usize, nholes: usize) -> bool {
        // resume.py:514-517
        let failargs_limit = majit_ir::FAILARGS_LIMIT;
        if nliveboxes > failargs_limit / 2 && nholes > nliveboxes / 3 {
            return true;
        }
        false
    }

    /// resume.py `_gettagged` — resolve a box to its tagged number.
    /// Looks up in liveboxes_from_env first, then new_liveboxes, then constant.
    ///
    /// Only the constant arm can fail, and it fails the way `getconst` does.
    pub(crate) fn _gettagged(
        &mut self,
        box_: &majit_ir::operand::Operand,
        env: &dyn majit_ir::BoxEnv,
        liveboxes_from_env: &LiveboxMap,
        new_liveboxes: &LiveboxMap,
    ) -> Result<i16, TagOverflow> {
        self._gettagged_kind(box_, env, liveboxes_from_env, new_liveboxes, None)
    }

    /// `_gettagged` with a field descr kind. A raw-Ptr Int field whose
    /// replacement is `ConstPtr` still numbers as `ConstInt`
    /// (`history.py` `getkind` `'int'`).
    fn _gettagged_kind(
        &mut self,
        box_: &majit_ir::operand::Operand,
        env: &dyn majit_ir::BoxEnv,
        liveboxes_from_env: &LiveboxMap,
        new_liveboxes: &LiveboxMap,
        kind: Option<majit_ir::Type>,
    ) -> Result<i16, TagOverflow> {
        if box_.is_none() {
            return Ok(UNINITIALIZED_TAG);
        }
        let b = box_.get_box_replacement(false);
        if b.is_none() {
            return Ok(UNINITIALIZED_TAG);
        }
        // resume.py: isinstance(box, Const) → getconst
        if env.is_const(&b) {
            let (val, tp) = env.get_const(&b);
            let tp = kind.unwrap_or(tp);
            return self.getconst(val, tp);
        }
        // resume.py: liveboxes_from_env → existing tag
        if let Some(tagged) = liveboxes_from_env.get(&b) {
            return Ok(tagged);
        }
        if let Some(tagged) = new_liveboxes.get(&b) {
            // Resolve UNASSIGNED to real cached number
            if tagged_eq(tagged, UNASSIGNED)
                && let Some(&num) = self.cached_boxes.get(&b)
            {
                // `resume.py tag` raises `TagOverflow`; `compile.py giveup`
                // abandons the compile rather than writing `UNASSIGNED`.
                return tag(num, TAGBOX);
            }
            if tagged_eq(tagged, UNASSIGNEDVIRTUAL)
                && let Some(&num) = self.cached_virtuals.get(&b)
            {
                return tag(num, TAGVIRTUAL);
            }
            return Ok(tagged);
        }
        Ok(UNASSIGNED)
    }

    /// `ResumeDataLoopMemo._number_boxes` tags each box in a snapshot section.
    ///
    /// `env` supplies the operations used by the upstream method: replacement
    /// lookup, constant lookup, box type lookup, and virtual Ref/raw-pointer
    /// classification.
    pub fn _number_boxes(
        &mut self,
        boxes: &[SnapshotBox],
        numb_state: &mut NumberingState,
        env: &dyn BoxEnv,
    ) -> Result<(), TagOverflow> {
        for snapshot_box in boxes {
            self._number_one(
                snapshot_box.clone(),
                snapshot_box.cached.as_ref(),
                numb_state,
                env,
            )?;
        }
        Ok(())
    }

    /// One iteration of `ResumeDataLoopMemo._number_boxes`.
    ///
    /// `ResumeDataLoopMemo.number` pulls each box from `SnapshotIterator`
    /// (`iter_vable_array` / `iter_vref_array` / `iter_array`) and numbers it
    /// before the next box is decoded. Callers that already hold a slice use
    /// `_number_boxes`; the byte-bridge walk calls this directly.
    ///
    /// `cached` is the box object `opencoder.py TraceIterator._get` /
    /// `SnapshotIterator._untag` hold for the slot when the caller has it,
    /// so the replacement walk starts from the current iterator's box.
    #[inline(always)]
    fn _number_one(
        &mut self,
        snapshot_box: SnapshotBox,
        cached: Option<&Operand>,
        numb_state: &mut NumberingState,
        env: &dyn BoxEnv,
    ) -> Result<(), TagOverflow> {
        if let Some(g) = snapshot_box.const_gcref {
            numb_state.append_short(self.getconst_ref(g.0 as i64)?); // null → NULLREF
            return Ok(());
        }
        let raw_opref = snapshot_box.opref();
        if raw_opref.is_none() {
            numb_state.append_short(NULLREF);
            return Ok(());
        }
        // resume.py ResumeDataLoopMemo._number_boxes retains the resolved
        // box for both classification and the liveboxes identity lookup.
        // Inline constants need no producer object or identity-map entry.
        if let Some(bits) = raw_opref.inline_const_bits() {
            numb_state.append_short(self.getconst(bits, raw_opref.ty().unwrap())?);
            return Ok(());
        }
        // TraceIterator._get / SnapshotIterator._untag hold the slot's
        // box in `cached`; ResumeDataLoopMemo._number_boxes walks that
        // object. A miss is a bind-at-alloc / iterator-cache bug.
        let held = cached.or(snapshot_box.cached.as_ref());
        let Some(held) = held else {
            panic!(
                "_number_one: snapshot slot {raw_opref:?} has no iterator-cache box \
                 (TraceIterator._get)"
            );
        };
        // resume.py ResumeDataLoopMemo._number_boxes:
        //     box = iter.get(...)
        //     box = box.get_box_replacement()
        // Walk the held box; clone only when liveboxes stores the terminal.
        let b = held.get_box_replacement(false);
        if b.is_none() || (b.is_resop() && b.to_opref().is_none()) {
            numb_state.append_short(NULLREF);
            return Ok(());
        }
        // resume.py: isinstance(box, Const) → getconst
        if env.is_const(&b) {
            let (val, tp) = env.get_const(&b);
            let tagged = self.getconst(val, tp)?;
            numb_state.append_short(tagged);
            return Ok(());
        }
        // ResumeDataLoopMemo._number_boxes: liveboxes
        if let Some(tagged) = numb_state.liveboxes.get(&b) {
            numb_state.append_short(tagged);
            return Ok(());
        }
        let box_type = b.type_();
        let is_virtual = match box_type {
            majit_ir::Type::Ref => env.is_virtual_ref(&b),
            majit_ir::Type::Int => env.is_virtual_raw(&b),
            _ => false,
        };
        let tagged = if is_virtual {
            let t = tag(numb_state.num_virtuals, TAGVIRTUAL)?;
            numb_state.num_virtuals += 1;
            t
        } else {
            // resume.py `_number_boxes` reads `box.type` off the box.
            let t = tag(numb_state.num_boxes, TAGBOX)?;
            numb_state.num_boxes += 1;
            t
        };
        numb_state.liveboxes.insert(b, tagged);
        numb_state.append_short(tagged);
        Ok(())
    }

    /// `resume.py ResumeDataLoopMemo._number_boxes(self, iter, iterator, numb_state)`.
    ///
    /// `get_box` is `SnapshotIterator.get` / `TraceIterator._untag` for one
    /// tagged snapshot word. Each box is numbered before the next word is
    /// decoded — the same order `number` walks `vable_array` / `vref_array`
    /// / `iter_array(snapshot)`.
    fn _number_boxes_from_tagged<'c, I, F>(
        &mut self,
        iterator: I,
        get_box: &mut F,
        numb_state: &mut NumberingState,
        env: &dyn BoxEnv,
    ) -> Result<(), TagOverflow>
    where
        I: IntoIterator<Item = i64>,
        F: FnMut(i64) -> (SnapshotBox, Option<&'c Operand>),
    {
        for item in iterator {
            let (snapshot_box, cached) = get_box(item);
            self._number_one(snapshot_box, cached, numb_state, env)?;
        }
        Ok(())
    }

    /// `resume.py ResumeDataLoopMemo.number(self, position, trace, ...)`.
    ///
    /// Walks `SnapshotIterator` in place: `vable_array`, `vref_array`, then
    /// each `framestack` snapshot (`unpack_jitcode_pc` then `iter_array`).
    /// Does not copy `framestack` / headers / per-frame iterators into
    /// `SmallVec`s — those copies existed only so `number_sections` could
    /// be fed closures after a first walk.
    pub(crate) fn number_from_snapshot_iter<'c, F>(
        &mut self,
        snapshot_iter: &crate::opencoder::SnapshotIterator<'_>,
        mut get_box: F,
        env: &dyn BoxEnv,
        minimum_virtualizable_size: i64,
    ) -> Result<NumberingState, TagOverflow>
    where
        F: FnMut(i64) -> (SnapshotBox, Option<&'c Operand>),
    {
        // `NumberingState(snapshot_iter.size)` (`resume.py`).
        let size_hint = snapshot_iter.size.max(0) as usize + 1;
        let mut writer = majit_ir::resumecode::Writer {
            current: std::mem::take(&mut self.writer_scratch),
        };
        writer.current.clear();
        writer.current.reserve(size_hint);
        let mut numb_state = NumberingState {
            writer,
            liveboxes: self.take_livebox_map(),
            num_boxes: 0,
            num_virtuals: 0,
        };

        // resume.py number: patch later
        numb_state.append_int(0); // slot 0: size of resume section
        numb_state.append_int(0); // slot 1: number of failargs (patched by finish())

        let array_iter = snapshot_iter.iter_vable_array();
        if minimum_virtualizable_size != -1 {
            // it's > and not >=, because the virtualizable itself is one entry
            // in the array too
            assert!(
                array_iter.total_length > minimum_virtualizable_size,
                "vable_array length {} not > minimum_virtualizable_size {}",
                array_iter.total_length,
                minimum_virtualizable_size
            );
        }
        numb_state.append_int(array_iter.total_length);
        self._number_boxes_from_tagged(array_iter, &mut get_box, &mut numb_state, env)?;

        let array_iter = snapshot_iter.iter_vref_array();
        let n = array_iter.total_length;
        debug_assert!(n & 1 == 0, "vref_array length must be even");
        numb_state.append_int(n >> 1);
        self._number_boxes_from_tagged(array_iter, &mut get_box, &mut numb_state, env)?;

        // resume.py: `for snapshot in snapshot_iter.framestack`. Index so
        // `unpack_jitcode_pc` / `iter_array` can borrow `snapshot_iter`
        // after copying the `usize` offset out of `framestack`.
        for i in 0..snapshot_iter.framestack.len() {
            let snapshot = snapshot_iter.framestack[i];
            let (jitcode_index, pc) = snapshot_iter.unpack_jitcode_pc(snapshot);
            numb_state.append_int(
                crate::recorder::Trace::decode_jitcode_index(jitcode_index) as i32 as i64,
            );
            numb_state.append_int(pc as i32 as i64);
            self._number_boxes_from_tagged(
                snapshot_iter.iter_array(snapshot),
                &mut get_box,
                &mut numb_state,
                env,
            )?;
        }

        numb_state.patch_current_size(0);
        Ok(numb_state)
    }

    /// `ResumeDataLoopMemo.number` section order, fed one box at a time.
    ///
    /// `vable_len` / `vref_len` are the array lengths (`vref_len` is the
    /// pair count times two, matching `vref_array` before the `>> 1`
    /// stored in the resume bytes). `frames` is
    /// `(jitcode_index, pc, box_count)`. `next_vable`, `next_vref`,
    /// and `next_frame_box` are pulled that many times, in that order —
    /// the same order `SnapshotIterator` yields. Each pull may also hand
    /// out the slot's `TraceIterator._cache` box (see [`Self::_number_one`]).
    pub(crate) fn number_sections<'c>(
        &mut self,
        vable_len: i64,
        mut next_vable: impl FnMut() -> (SnapshotBox, Option<&'c Operand>),
        vref_len: i64,
        mut next_vref: impl FnMut() -> (SnapshotBox, Option<&'c Operand>),
        frames: &[(i32, i32, usize)],
        mut next_frame_box: impl FnMut() -> (SnapshotBox, Option<&'c Operand>),
        env: &dyn BoxEnv,
        minimum_virtualizable_size: i64,
    ) -> Result<NumberingState, TagOverflow> {
        let size_hint = (vable_len.max(0) as usize)
            + (vref_len.max(0) as usize)
            + frames.iter().map(|(_, _, boxes)| boxes + 2).sum::<usize>()
            + 4;
        let mut writer = majit_ir::resumecode::Writer {
            current: std::mem::take(&mut self.writer_scratch),
        };
        writer.current.clear();
        writer.current.reserve(size_hint);
        let mut numb_state = NumberingState {
            writer,
            liveboxes: self.take_livebox_map(),
            num_boxes: 0,
            num_virtuals: 0,
        };

        // resume.py number: patch later
        numb_state.append_int(0); // slot 0: size of resume section
        numb_state.append_int(0); // slot 1: number of failargs (patched by finish())

        // resume.py number: if minimum_virtualizable_size != -1, the
        // virtualizable itself is one entry in the array too, so use '>'.
        if minimum_virtualizable_size != -1 {
            assert!(
                vable_len > minimum_virtualizable_size,
                "vable_array length {} not > minimum_virtualizable_size {}",
                vable_len,
                minimum_virtualizable_size
            );
        }

        // resume.py number: virtualizable array, identity-first, unchanged.
        numb_state.append_int(vable_len);
        for _ in 0..vable_len.max(0) as usize {
            let (snapshot_box, cached) = next_vable();
            self._number_one(snapshot_box, cached, &mut numb_state, env)?;
        }

        // resume.py number: virtualref array. The stored count is pairs.
        debug_assert!(vref_len & 1 == 0, "vref_array length must be even");
        numb_state.append_int(vref_len >> 1);
        for _ in 0..vref_len.max(0) as usize {
            let (snapshot_box, cached) = next_vref();
            self._number_one(snapshot_box, cached, &mut numb_state, env)?;
        }

        // resume.py number: frame chain.
        // Per-frame: jitcode_index, pc, [tagged_values...].
        for &(jitcode_index, pc, nboxes) in frames {
            numb_state.append_int(jitcode_index as i64);
            numb_state.append_int(pc as i64);
            for _ in 0..nboxes {
                let (snapshot_box, cached) = next_frame_box();
                self._number_one(snapshot_box, cached, &mut numb_state, env)?;
            }
        }

        // resume.py number: patch total size
        numb_state.patch_current_size(0);
        Ok(numb_state)
    }

    /// resume.py number() — serialize a guard's full snapshot.
    ///
    /// Output format (in NumberingState):
    /// ```text
    /// [0]  size (patched later)
    /// [1]  number of failargs (patched later)
    /// [2]  vable_array_length  (0 if no virtualizable)
    ///      [tagged boxes for vable_array]
    /// [n]  vref_array_length   (0 if no virtualrefs)
    ///      [tagged boxes for vref_array]
    /// [m]  frame0_jitcode_index frame0_pc frame0_slots...
    /// [m+] frame1_jitcode_index frame1_pc frame1_slots...
    /// ...
    /// ```
    ///
    /// `frames` carries `(jitcode_index, pc, fail_args_slice)` for each frame.
    /// In pyre (single frame), this is typically one frame.
    /// resume.py number() — serialize a guard's full snapshot.
    ///
    /// Exact port of RPython's `number(self, position, trace, ...)`.
    ///
    /// `snapshot` describes the guard's state:
    /// - `vable_array`: virtualizable field boxes
    /// - `vref_array`: virtualref pairs
    /// - `framestack`: list of (jitcode_index, pc, boxes) per frame
    ///
    /// `env` implements BoxEnv for box operations.
    ///
    /// Returns `Err(TagOverflow)` if any box index exceeds the tag range.
    /// RPython: raises TagOverflow → caller does compile.giveup().
    ///
    /// NOTE: Slot 1 (number of failargs) is left as 0 here.
    /// RPython patches it later in ResumeDataVirtualAdder.finish()
    /// (resume.py). Callers must call
    /// `numb_state.writer.patch(1, num_liveboxes)` after finish().
    fn number_slices<'c>(
        &mut self,
        vable_array: &'c [SnapshotBox],
        vref_array: &'c [SnapshotBox],
        frames: &'c [(i32, i32, &'c [SnapshotBox])],
        env: &dyn BoxEnv,
        minimum_virtualizable_size: i64,
    ) -> Result<NumberingState, TagOverflow> {
        let frame_meta: SmallVec<[(i32, i32, usize); 16]> = frames
            .iter()
            .map(|(jc, pc, boxes)| (*jc, *pc, boxes.len()))
            .collect();
        let mut vable_i = 0usize;
        let mut vref_i = 0usize;
        let mut frame_i = 0usize;
        let mut box_i = 0usize;
        self.number_sections(
            vable_array.len() as i64,
            || {
                let cached = vable_array[vable_i].cached.as_ref();
                let snap_box = vable_array[vable_i].clone();
                vable_i += 1;
                (snap_box, cached)
            },
            vref_array.len() as i64,
            || {
                let cached = vref_array[vref_i].cached.as_ref();
                let snap_box = vref_array[vref_i].clone();
                vref_i += 1;
                (snap_box, cached)
            },
            &frame_meta,
            || {
                while frames[frame_i].2.is_empty() || box_i == frames[frame_i].2.len() {
                    frame_i += 1;
                    box_i = 0;
                }
                let cached = frames[frame_i].2[box_i].cached.as_ref();
                let snap_box = frames[frame_i].2[box_i].clone();
                box_i += 1;
                (snap_box, cached)
            },
            env,
            minimum_virtualizable_size,
        )
    }

    pub fn number(
        &mut self,
        snapshot: &Snapshot,
        env: &dyn BoxEnv,
        minimum_virtualizable_size: i64,
    ) -> Result<NumberingState, TagOverflow> {
        let frames: SmallVec<[(i32, i32, &[SnapshotBox]); 16]> = snapshot
            .framestack
            .iter()
            .map(|frame| (frame.jitcode_index, frame.pc, frame.boxes.as_slice()))
            .collect();
        self.number_slices(
            &snapshot.vable_array,
            &snapshot.vref_array,
            &frames,
            env,
            minimum_virtualizable_size,
        )
    }

    /// `resume.py ResumeDataLoopMemo.number` over the trace's existing
    /// snapshot arrays.
    ///
    /// RPython's `SnapshotIterator` reads the opencoder buffer lazily; it does
    /// not copy every live-box array once per guard. The optimizer stores the
    /// equivalent arrays separately, so this entry point borrows those slices
    /// and only builds the frame descriptor inline for the common
    /// sixteen-or-fewer-frame case (regex `and`/`or` inlines past eight).
    pub fn number_from_parts(
        &mut self,
        snapshot_boxes: &[SnapshotBox],
        frame_sizes: Option<&[usize]>,
        frame_pcs: &[(i32, i32)],
        vable_array: &[SnapshotBox],
        vref_array: &[SnapshotBox],
        env: &dyn BoxEnv,
        minimum_virtualizable_size: i64,
    ) -> Result<NumberingState, TagOverflow> {
        let mut frames: SmallVec<[(i32, i32, &[SnapshotBox]); 16]> = SmallVec::new();
        // An explicitly empty framestack is the terminal force snapshot
        // (opencoder.py create_empty_top_snapshot), not an absent layout.
        // A one-frame sizes vector is the default single-frame case
        // (`number` already emits that layout); keep it on the fallback
        // so a size that does not cover every snapshot box cannot drop
        // the remainder. Multi-frame and empty stay explicit.
        if let Some(sizes) = frame_sizes.filter(|sizes| sizes.len() != 1) {
            let mut offset = 0;
            for (i, &size) in sizes.iter().enumerate() {
                let end = (offset + size).min(snapshot_boxes.len());
                let (jitcode_index, pc) = frame_pcs.get(i).copied().unwrap_or((0, 0));
                frames.push((jitcode_index, pc, &snapshot_boxes[offset..end]));
                offset = end;
            }
        } else {
            let (jitcode_index, pc) = frame_pcs.first().copied().unwrap_or((0, 0));
            frames.push((jitcode_index, pc, snapshot_boxes));
        }
        self.number_slices(
            vable_array,
            vref_array,
            &frames,
            env,
            minimum_virtualizable_size,
        )
    }

    /// resume.py ResumeDataVirtualAdder.finish() — exact port.
    ///
    /// `numb_state`: output of `number()`
    /// `env`: BoxEnv for resolving box properties (constants, types).
    ///   Virtual fields are discovered via `env.get_virtual_fields()`,
    ///   matching RPython's `visitor_walk_recursive` callback pattern.
    /// `pending_setfields`: resume.py register_box + visitor_walk_recursive,
    ///   resume.py _add_pending_fields tagging.
    ///   target_tagged/value_tagged are filled in-place.
    /// `optimizer_knowledge`: bridgeopt.py serialize_optimizer_knowledge.
    ///   Heap field triples and known-class info for bridge compilation.
    ///
    /// Returns `(rd_numb, rd_consts, rd_virtuals, liveboxes)`.
    #[expect(
        clippy::type_complexity,
        reason = "This is the literal nested tuple/list/dict/callable shape at an RPython parity boundary; a wrapper would change structural ownership, while a one-use alias would conceal the audited upstream shape"
    )]
    pub fn finish(
        &mut self,
        mut numb_state: NumberingState,
        env: &dyn majit_ir::BoxEnv,
        pending_setfields: &mut [majit_ir::GuardPendingFieldEntry],
        optimizer_knowledge: Option<&OptimizerKnowledgeForResume>,
    ) -> Result<
        (
            majit_ir::NumberingRef,
            Arc<majit_ir::SharedConstPool>,
            Vec<std::rc::Rc<majit_ir::RdVirtualInfo>>,
            Vec<majit_ir::operand::Operand>,
        ),
        TagOverflow,
    > {
        let num_env_virtuals = numb_state.num_virtuals;

        // resume.py: split liveboxes_from_env into TAGBOX/TAGVIRTUAL
        let mut liveboxes = std::mem::take(&mut self.livebox_opt_scratch);
        liveboxes.clear();
        liveboxes.resize(numb_state.num_boxes as usize, None);

        // resume.py:413: self.vfieldboxes collected by virtual walk
        // resume.py:408: self.liveboxes — newly discovered boxes from field walk
        let mut new_liveboxes = self.take_new_livebox_map();

        // resume.py:414-426: iterate liveboxes_from_env, discover virtual
        // fields. RPython walks the dict in insertion order; pyre's
        // `LiveboxMap` keeps that order in `entries` so the
        // `.iter()` sequence already matches, which the
        // virtual worklist drain below relies on for byte-identical
        // visitor_walk_recursive sequencing. Sorting by tag would
        // observably re-order virtuals across builds.
        //
        // TAGBOX placement at `liveboxes[i] = box` uses the
        // tag-derived index (resume.py), so it is iteration-order-
        // invariant; only the TAGVIRTUAL worklist push order matters.
        //
        // Keep each dictionary key's box identity in the livebox list.

        // Collect virtual fields discovered via env.get_virtual_fields()
        // (resume.py:419-426 visitor_walk_recursive pattern). Keyed by
        // the liveboxes box (`AbstractValue.same_box` / producer Rc).
        let mut virtual_fields = self.take_virtual_fields();

        // resume.py:419-426: visitor_walk_recursive — worklist for nested virtuals.
        let mut virtual_worklist = self.take_virtual_worklist();

        for (b, tagged) in numb_state.liveboxes.iter() {
            let (i, tagbits) = untag(tagged);
            if tagbits == TAGBOX {
                if (i as usize) < liveboxes.len() {
                    liveboxes[i as usize] = Some(b);
                }
            } else {
                debug_assert_eq!(tagbits, TAGVIRTUAL);
                virtual_worklist.push(b.clone());
            }
        }

        // Worklist-based recursive virtual discovery (RPython visitor_walk_recursive).
        // Process each virtual: register its field boxes, and if any field is
        // itself a virtual, add it to the worklist for later processing.
        let mut worklist_idx = 0;
        while worklist_idx < virtual_worklist.len() {
            let head = virtual_worklist[worklist_idx].clone();
            worklist_idx += 1;

            if virtual_fields.contains_key(&head) {
                continue; // already_seen_virtual
            }
            let vf_result = env.get_virtual_fields(&head);
            if let Some(vf) = vf_result {
                // resume.py: register_virtual_fields
                for field in &vf.field_boxes {
                    // resume.py: register_box (UNASSIGNED for
                    // non-virtual fields).
                    self.register_box(field, env, &numb_state.liveboxes, &mut new_liveboxes);
                    // resume.py:419-426 visitor_walk_recursive: if the
                    // field is a virtual, register_virtual_fields
                    // overwrites the UNASSIGNED stamp with the env-
                    // pre-numbered tag (or UNASSIGNEDVIRTUAL).
                    let resolved = field.get_box_replacement(false);
                    if !resolved.is_none()
                        && !virtual_fields.contains_key(&resolved)
                        && (env.is_virtual_ref(&resolved) || env.is_virtual_raw(&resolved))
                    {
                        self.register_virtual_box(
                            &resolved,
                            env,
                            &numb_state.liveboxes,
                            &mut new_liveboxes,
                        );
                        virtual_worklist.push(resolved);
                    }
                }
                virtual_fields.insert(head, vf);
            }
        }

        // resume.py: process pending_setfields — register_box on
        // target and value, then visitor_walk_recursive on virtual fieldbox.
        for pf in pending_setfields.iter() {
            let target = pf.target.get_box_replacement(false);
            let fieldbox = pf.value.get_box_replacement(false);
            // resume.py: self.register_box(box); self.register_box(fieldbox)
            self.register_box(&target, env, &numb_state.liveboxes, &mut new_liveboxes);
            self.register_box(&fieldbox, env, &numb_state.liveboxes, &mut new_liveboxes);
            // resume.py:440-442 — info.visitor_walk_recursive requires
            // the fieldbox to be a virtual:
            //     info = getptrinfo(fieldbox)
            //     assert info is not None and info.is_virtual()
            // A non-virtual fieldbox in pending_setfields is an
            // invariant violation in the optheap producer side; the
            // previous silent skip masked it.
            let vf = env.get_virtual_fields(&fieldbox).unwrap_or_else(|| {
                panic!(
                    "pending_setfields fieldbox {:?} (target={:?}) is not virtual \
                     (resume.py:441 assert info is not None and info.is_virtual())",
                    fieldbox, target
                )
            });
            // resume.py register_virtual_fields: stamp the virtual fieldbox
            // UNASSIGNEDVIRTUAL (overwriting the UNASSIGNED that register_box
            // installed above) so _number_virtuals numbers it as a virtual
            // rather than a livebox — otherwise it would be force-boxed.
            self.register_virtual_box(&fieldbox, env, &numb_state.liveboxes, &mut new_liveboxes);
            for field in &vf.field_boxes {
                self.register_box(field, env, &numb_state.liveboxes, &mut new_liveboxes);
                let resolved = field.get_box_replacement(false);
                if !resolved.is_none()
                    && !virtual_fields.contains_key(&resolved)
                    && (env.is_virtual_ref(&resolved) || env.is_virtual_raw(&resolved))
                {
                    self.register_virtual_box(
                        &resolved,
                        env,
                        &numb_state.liveboxes,
                        &mut new_liveboxes,
                    );
                    virtual_worklist.push(resolved);
                }
            }
            virtual_fields.insert(fieldbox, vf);
        }

        // resume.py:440-442 parity: drain worklist for nested virtuals
        // discovered from pending_setfields. RPython's visitor_walk_recursive
        // recursively processes all levels; our worklist pattern resumes here.
        while worklist_idx < virtual_worklist.len() {
            let head = virtual_worklist[worklist_idx].clone();
            worklist_idx += 1;
            if virtual_fields.contains_key(&head) {
                continue;
            }
            if let Some(vf) = env.get_virtual_fields(&head) {
                for field in &vf.field_boxes {
                    self.register_box(field, env, &numb_state.liveboxes, &mut new_liveboxes);
                    let resolved = field.get_box_replacement(false);
                    if !resolved.is_none()
                        && !virtual_fields.contains_key(&resolved)
                        && (env.is_virtual_ref(&resolved) || env.is_virtual_raw(&resolved))
                    {
                        self.register_virtual_box(
                            &resolved,
                            env,
                            &numb_state.liveboxes,
                            &mut new_liveboxes,
                        );
                        virtual_worklist.push(resolved);
                    }
                }
                virtual_fields.insert(head, vf);
            }
        }

        // resume.py self._number_virtuals(liveboxes, num_env_virtuals)
        let (rd_virtuals, nholes) = self._number_virtuals(
            &mut liveboxes,
            &mut new_liveboxes,
            &virtual_fields,
            num_env_virtuals as usize,
            &numb_state,
            env,
        )?;

        // resume.py: if self._invalidation_needed(...): memo.clear_box_virtual_numbers()
        if self._invalidation_needed(liveboxes.len(), nholes) {
            self.clear_box_virtual_numbers();
        }

        // resume.py self._add_pending_fields(pending_setfields)
        self._add_pending_fields(
            pending_setfields,
            env,
            &numb_state.liveboxes,
            &new_liveboxes,
        )?;

        // resume.py:447: numb_state.patch(1, len(liveboxes))
        numb_state.writer.patch(1, liveboxes.len() as i32);

        // resume.py: self._add_optimizer_sections(numb_state, liveboxes, liveboxes_from_env)
        self._add_optimizer_sections(
            &mut numb_state,
            &liveboxes,
            &new_liveboxes,
            env,
            optimizer_knowledge,
        )?;

        // resume.py:450-451: storage.rd_numb, storage.rd_consts
        let rd_numb = numb_state.create_numbering_arc();
        self.writer_scratch = std::mem::take(&mut numb_state.writer.current);
        let rd_consts = self.consts.clone();

        // resume.py ResumeDataVirtualAdder.finish returns liveboxes[:]. Keep
        // those exact numbered objects: looking up their positions again can
        // bind a different producer and collapse two TAGBOX slots onto one box.
        let mut ordered_liveboxes = std::mem::take(&mut self.ordered_livebox_scratch);
        ordered_liveboxes.clear();
        ordered_liveboxes.extend(
            liveboxes
                .iter()
                .map(|b| b.clone().unwrap_or_else(majit_ir::operand::Operand::none)),
        );
        liveboxes.clear();
        self.livebox_opt_scratch = liveboxes;
        self.return_livebox_map(std::mem::take(&mut numb_state.liveboxes));
        self.return_new_livebox_map(new_liveboxes);
        self.return_virtual_fields(virtual_fields);
        self.return_virtual_worklist(virtual_worklist);

        Ok((rd_numb, rd_consts, rd_virtuals, ordered_liveboxes))
    }
}

impl Default for ResumeDataLoopMemo {
    fn default() -> Self {
        Self::new()
    }
}

/// resume.py VirtualInfo parity.
/// Describes a virtual object's fields for materialization.
/// RPython uses a class hierarchy (VirtualInfo, VStructInfo, VArrayInfoClear, etc.).
/// We use a single struct with tagged field values.
#[derive(Debug, Clone, Default)]
pub struct VirtualFieldValues {
    /// Descriptor (type/class) for the virtual object.
    pub descr: Option<majit_ir::DescrRef>,
    /// Known class pointer (ob_type for NewWithVtable).
    pub known_class: Option<i64>,
    /// Tagged field values (i16 tags referencing consts/boxes/other virtuals).
    pub fieldnums: Vec<i16>,
}

/// resume.py:554-557 — tagged pending field entry.
/// RPython stores (lldescr, num, fieldnum, itemindex) where num and fieldnum
/// are tagged references into the numbering system.
#[derive(Debug, Clone)]
pub struct TaggedPendingField {
    pub descr_index: u32,
    pub item_index: i32,
    /// Tagged reference to target box (from _gettagged).
    pub num: i16,
    /// Tagged reference to value box (from _gettagged).
    pub fieldnum: i16,
}

/// bridgeopt.py serialize_optimizer_knowledge — optimizer knowledge for resume data encoding.
/// Passed into finish() for _add_optimizer_sections.
pub struct OptimizerKnowledgeForResume {
    /// (obj, descr_index, val) heap field triples.
    /// `bridgeopt.py serialize_optimizer_knowledge` — boxes stay Operands until serialize tags them.
    pub heap_fields: Vec<(majit_ir::operand::Operand, i32, majit_ir::operand::Operand)>,
    /// (array, index, descr_index, val) heap array item quads.
    /// bridgeopt.py:102-108
    pub heap_arrayitems: Vec<(
        majit_ir::operand::Operand,
        i64,
        i32,
        majit_ir::operand::Operand,
    )>,
    /// (const_func_ptr, result) loop-invariant call results.
    pub loopinvariant_results: Vec<(i64, majit_ir::operand::Operand)>,
}

impl OptimizerKnowledgeForResume {
    pub fn is_empty(&self) -> bool {
        self.heap_fields.is_empty()
            && self.heap_arrayitems.is_empty()
            && self.loopinvariant_results.is_empty()
    }
}

/// bridgeopt.py decode_box return type.
///
/// RPython's decode_box returns actual Const/Box objects. Two Rust
/// variants mirror that: `LiveBox` for `Box` references (TAGBOX) and
/// `Const` for all Const subtypes (TAGINT/TAGCONST/NULLREF), collapsing
/// into a single `majit_ir::Const` that carries its own type.
#[derive(Clone, Debug, PartialEq)]
pub enum DecodedBox {
    /// TAGBOX → `liveboxes[num]` (bridge inputarg / optimizer box).
    LiveBox(majit_ir::OpRef),
    /// TAGINT / TAGCONST / NULLREF — all Const subtypes.
    Const(majit_ir::Const),
}

/// bridgeopt.py decode_box: untag a tagged value from rd_numb.
///
/// Line-by-line port of PyPy's decode_box(). Returns DecodedBox to
/// preserve the Const vs Box distinction that RPython encodes via
/// Python class hierarchy.
pub fn decode_box(
    tagged: i16,
    rd_consts: &[majit_ir::Const],
    liveboxes: &[majit_ir::OpRef],
) -> DecodedBox {
    let (num, tag_type) = untag(tagged);
    // NB: the TAGVIRTUAL case can't happen here, because this code runs after
    // virtuals are already forced again.
    match tag_type {
        TAGCONST => {
            if tagged_eq(tagged, NULLREF) {
                // bridgeopt.py:51: box = CONST_NULL (history.py).
                DecodedBox::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL))
            } else {
                // bridgeopt.py:54: box = resumestorage.rd_consts[num - TAG_CONST_OFFSET]
                // — direct list index, IndexError on out-of-range. A
                // bridgeopt-knowledge stream that names a const slot
                // outside `rd_consts` is corrupt, and silently swapping
                // in CONST_NULL hides the corruption from the optimizer.
                let idx = (num - TAG_CONST_OFFSET) as usize;
                let c = rd_consts.get(idx).copied().unwrap_or_else(|| {
                    panic!(
                        "bridgeopt decode_box TAGCONST out-of-range: idx={} \
                         rd_consts.len()={} (corrupt knowledge stream — see \
                         bridgeopt.py:54)",
                        idx,
                        rd_consts.len()
                    )
                });
                DecodedBox::Const(c)
            }
        }
        // bridgeopt.py:56: box = ConstInt(num)
        TAGINT => DecodedBox::Const(majit_ir::Const::Int(num as i64)),
        TAGBOX => {
            // bridgeopt.py:58: box = liveboxes[num] — direct list index,
            // IndexError on out-of-range. See TAGCONST comment above.
            let idx = num as usize;
            let lb = *liveboxes.get(idx).unwrap_or_else(|| {
                panic!(
                    "bridgeopt decode_box TAGBOX out-of-range: idx={} \
                     liveboxes.len()={} (corrupt knowledge stream — see \
                     bridgeopt.py:58)",
                    idx,
                    liveboxes.len()
                )
            });
            DecodedBox::LiveBox(lb)
        }
        _ => {
            // bridgeopt.py:60: raise AssertionError("unreachable")
            unreachable!("bridgeopt decode_box: unexpected tag type {}", tag_type);
        }
    }
}

// VirtualFieldInfo removed: replaced by majit_ir::VirtualFieldsInfo.
// finish() now discovers virtual fields via env.get_virtual_fields().

#[cfg(test)]
mod tests {
    fn planted(opref: majit_ir::OpRef, arena: &majit_ir::CompileArena) -> super::SnapshotBox {
        super::SnapshotBox::from_cached(crate::history::test_support::rooted_operand_from_opref(
            opref, arena,
        ))
    }

    /// A collection between two guards of one optimizer moves a `ConstPtr`
    /// the memo already pooled. The walk must forward the pool entry and
    /// re-key `refs`, so the next guard's `getconst_ref` answers the moved
    /// address with the tag that already names it — and answers the vacated
    /// address with a fresh one.
    #[test]
    fn walking_the_memo_forwards_its_ref_consts_and_rekeys_the_cache() {
        let _test_gil = crate::test_gil();
        let mut memo = super::ResumeDataLoopMemo::new();
        let before = 0x9B_0000_1000i64;
        let after = 0x9B_0000_2000i64;
        let tagged = memo.getconst_ref(before).expect("pool the ref const");
        assert_eq!(
            memo.getconst_ref(before).unwrap(),
            tagged,
            "cached before the move"
        );

        memo.walk_const_ptr_refs_mut(&mut |slot| {
            if slot.0 == before as usize {
                *slot = majit_ir::GcRef(after as usize);
            }
        });

        assert_eq!(
            memo.getconst_ref(after).unwrap(),
            tagged,
            "the moved object keeps the tag its pool slot already holds"
        );
        let vacated = memo.getconst_ref(before).unwrap();
        assert_ne!(
            vacated, tagged,
            "the pre-move address names nothing; a later object there must not \
             inherit the moved object's pool slot"
        );
    }

    #[test]
    fn exit_source_from_tagged_nullref_is_constant_ref_zero() {
        let _test_gil = crate::test_gil();
        let layout = super::exit_source_from_tagged(super::NULLREF, 0, &[], 0);
        assert_eq!(
            layout,
            majit_backend::ExitValueSourceLayout::Constant(0, majit_ir::Type::Ref),
            "resume.py ResumeDataDirectReader.decode_ref: NULLREF is ConstPtr.null"
        );
    }

    /// resume.py getconst keyed by identityhash: a forwarded word reuses
    /// the tag that already names the pool slot (`_newconst` is not a
    /// second append). The vacated address must not inherit that slot.
    #[test]
    fn getconst_ref_reuses_the_pool_slot_after_a_move() {
        let _test_gil = crate::test_gil();
        let mut memo = super::ResumeDataLoopMemo::new();
        let before = 0x9B_0000_3000i64;
        let after = 0x9B_0000_4000i64;
        let tagged = memo.getconst_ref(before).expect("pool the ref const");
        memo.walk_const_ptr_refs_mut(&mut |s| {
            if s.0 == before as usize {
                *s = majit_ir::GcRef(after as usize);
            }
        });
        assert_eq!(
            memo.getconst_ref(after).unwrap(),
            tagged,
            "the forwarded word reuses the tag its pool slot already holds"
        );
        assert_ne!(
            memo.getconst_ref(before).unwrap(),
            tagged,
            "the vacated address names nothing; a later object there must not \
             inherit the moved object's pool slot"
        );
        assert_eq!(
            memo.consts()[0].getref_base(),
            majit_ir::GcRef(after as usize),
            "the same pool slot holds the forwarded address"
        );
    }

    use super::*;
    use majit_ir::resumedata::{RebuiltValue, rebuild_from_numbering};

    #[test]
    fn orthodox_resume_shaped_virtuals_are_built_once() {
        let _test_gil = crate::test_gil();
        let descr = majit_backend::make_resume_guard_descr_typed(vec![]);
        let fd = descr.as_fail_descr().expect("resume guard");
        fd.set_rd_virtuals(Some(vec![std::rc::Rc::new(
            majit_ir::RdVirtualInfo::VRawSliceInfo {
                offset: 3,
                fieldnums: vec![tag(0, TAGBOX).unwrap()],
            },
        )]));
        let first = super::guard_virtual_infos(fd).expect("virtuals");
        let second = super::guard_virtual_infos(fd).expect("virtuals");
        assert_eq!(first.as_slice().as_ptr(), second.as_slice().as_ptr());
        assert!(matches!(
            first.as_slice()[0],
            VirtualInfo::VRawSlice { offset: 3, .. }
        ));
        drop(first);
        drop(second);
        fd.set_rd_virtuals(Some(vec![std::rc::Rc::new(
            majit_ir::RdVirtualInfo::VRawSliceInfo {
                offset: 4,
                fieldnums: vec![tag(0, TAGBOX).unwrap()],
            },
        )]));
        let third = super::guard_virtual_infos(fd).expect("rebuilt");
        assert!(matches!(
            third.as_slice()[0],
            VirtualInfo::VRawSlice { offset: 4, .. }
        ));
        let fourth = super::guard_virtual_infos(fd).expect("cached rebuild");
        assert_eq!(third.as_slice().as_ptr(), fourth.as_slice().as_ptr());
    }

    #[test]
    fn resume_register_box_pairs_failargs_and_consts() {
        let _test_gil = crate::test_gil();
        let fail_values = [11i64, 22];
        let (op, bits) = super::resume_register_box(
            &RebuiltValue::Box(1, majit_ir::Type::Int),
            &fail_values,
            &[],
        );
        assert_eq!(op, majit_ir::OpRef::input_arg_typed(1, majit_ir::Type::Int));
        assert_eq!(bits, 22);
        let (op, bits) = super::resume_register_box(
            &RebuiltValue::Const(majit_ir::Const::Int(7)),
            &fail_values,
            &[],
        );
        assert_eq!(op, majit_ir::OpRef::const_int(7));
        assert_eq!(bits, 7);
    }

    #[test]
    #[should_panic(expected = "liveboxes[4] is past the deadframe")]
    fn resume_register_box_box_past_deadframe_panics() {
        let _test_gil = crate::test_gil();
        let fail_values = [11i64, 22];
        let _ = super::resume_register_box(
            &RebuiltValue::Box(4, majit_ir::Type::Int),
            &fail_values,
            &[],
        );
    }

    #[test]
    #[should_panic(expected = "UNINITIALIZED is not a live-register box")]
    fn resume_register_box_unassigned_panics() {
        let _test_gil = crate::test_gil();
        let _ = super::resume_register_box(&RebuiltValue::Unassigned, &[], &[]);
    }

    #[test]
    #[should_panic(expected = "TAGVIRTUAL is getvirtual_ptr")]
    fn resume_register_box_leftover_virtual_panics() {
        let _test_gil = crate::test_gil();
        let _ = super::resume_register_box(&RebuiltValue::Virtual(0), &[], &[]);
    }

    #[test]
    fn numbering_keeps_the_resolved_box_for_identity_lookup() {
        let _test_gil = crate::test_gil();
        struct Env {
            inner: SimpleBoxEnv,
            resolutions: std::cell::Cell<usize>,
        }
        impl BoxEnv for Env {
            fn get_box_replacement(&self, _: majit_ir::OpRef) -> majit_ir::OpRef {
                panic!("numbering must retain its resolved box, not resolve its position again")
            }
            fn get_box_replacement_operand(
                &self,
                opref: majit_ir::OpRef,
            ) -> majit_ir::operand::Operand {
                self.resolutions.set(self.resolutions.get() + 1);
                self.inner.get_box_replacement_operand(opref)
            }
            fn is_const(&self, box_: &majit_ir::operand::Operand) -> bool {
                self.inner.is_const(box_)
            }
            fn get_const(&self, box_: &majit_ir::operand::Operand) -> (i64, majit_ir::Type) {
                self.inner.get_const(box_)
            }
            fn get_type(&self, opref: majit_ir::OpRef) -> majit_ir::Type {
                self.inner.get_type(opref)
            }
            fn is_virtual_ref(&self, box_: &majit_ir::operand::Operand) -> bool {
                self.inner.is_virtual_ref(box_)
            }
            fn is_virtual_raw(&self, box_: &majit_ir::operand::Operand) -> bool {
                self.inner.is_virtual_raw(box_)
            }
        }
        let arena = CompileArena::new();
        let env = Env {
            inner: SimpleBoxEnv::new(arena.clone()),
            resolutions: std::cell::Cell::new(0),
        };
        let (canon, canon_op) =
            crate::history::test_support::bound_resop_operand(majit_ir::Type::Int, 0);
        let (src, _src_op) =
            crate::history::test_support::bound_resop_operand(majit_ir::Type::Int, 1);
        src.set_forwarded_op(&canon_op);
        let (fwd_const, _fwd_op) =
            crate::history::test_support::bound_resop_operand(majit_ir::Type::Int, 2);
        fwd_const.set_forwarded_const(majit_ir::Const::Int(7), &arena);
        let boxes = [
            SnapshotBox::from_cached(src.clone()),
            SnapshotBox::from_cached(src.clone()),
            SnapshotBox::from_cached(fwd_const),
            SnapshotBox::from_cached(crate::history::test_support::rooted_operand_from_opref(
                majit_ir::OpRef::const_int(9),
                &arena,
            )),
        ];
        let mut state = NumberingState::new(4);
        ResumeDataLoopMemo::new()
            ._number_boxes(&boxes, &mut state, &env)
            .unwrap();
        assert_eq!(state.num_boxes, 1);
        assert_eq!(state.liveboxes.iter().count(), 1);
        assert!(
            state
                .liveboxes
                .iter()
                .next()
                .is_some_and(|(b, _)| b.same_box(&canon))
        );
        assert_eq!(env.resolutions.get(), 0);
    }

    #[test]
    fn livebox_map_preserves_box_identity_and_insertion_order() {
        let _test_gil = crate::test_gil();
        let mut liveboxes = LiveboxMap::new();
        // Two distinct logical boxes — an InputArg and a ResOp result, each
        // bound to a rooted producer so they shed to Operand::InputArg / Op.
        // Under ptr_eq keying they stay distinct keys (PyPy `box is box`),
        // never collapsed by a shared raw slot index.
        let arena = CompileArena::new();
        let input = crate::history::test_support::rooted_operand_from_opref(
            majit_ir::OpRef::input_arg_int(0),
            &arena,
        );
        let op = crate::history::test_support::rooted_operand_from_opref(
            majit_ir::OpRef::int_op(0),
            &arena,
        );

        liveboxes.insert(input.clone(), UNASSIGNED);
        liveboxes.insert(op.clone(), UNASSIGNEDVIRTUAL);

        assert_eq!(liveboxes.get(&input), Some(UNASSIGNED));
        assert_eq!(liveboxes.get(&op), Some(UNASSIGNEDVIRTUAL));
        // iter() yields each key's Operand directly, so compare by the stable
        // (type, position) OpRef identity + order.
        assert_eq!(
            liveboxes
                .iter()
                .map(|(b, t)| (b.to_opref(), t))
                .collect::<Vec<_>>(),
            vec![
                (input.to_opref(), UNASSIGNED),
                (op.to_opref(), UNASSIGNEDVIRTUAL)
            ]
        );
    }

    #[test]
    fn test_simple_resume_data() {
        let _test_gil = crate::test_gil();
        let rd = ResumeData::simple(42, 3);
        let fail_values = vec![10, 20, 30];
        let frames = rd.reconstruct(&fail_values);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].pc, 42);
        assert_eq!(
            frames[0].values,
            vec![
                ReconstructedValue::Value(10),
                ReconstructedValue::Value(20),
                ReconstructedValue::Value(30),
            ]
        );
    }

    #[test]
    fn test_resume_data_with_gaps() {
        let _test_gil = crate::test_gil();
        let rd = ResumeData {
            frames: vec![FrameInfo {
                jitcode_index: 0,
                pc: 100,
                slot_map: vec![
                    FrameSlotSource::FailArg(2),
                    FrameSlotSource::Unavailable,
                    FrameSlotSource::FailArg(0),
                ],
            }],
            virtuals: Vec::new(),
            vable_array: Vec::new(),
            vref_array: Vec::new(),
            pending_fields: Vec::new(),
        };
        let fail_values = vec![10, 20, 30];
        let frames = rd.reconstruct(&fail_values);
        assert_eq!(
            frames[0].values,
            vec![
                ReconstructedValue::Value(30),
                ReconstructedValue::Unavailable,
                ReconstructedValue::Value(10),
            ]
        );
        assert_eq!(frames[0].lossy_values(), vec![30, 0, 10]);
    }

    #[test]
    fn test_multi_frame_resume() {
        let _test_gil = crate::test_gil();
        let rd = ResumeData {
            frames: vec![
                FrameInfo {
                    jitcode_index: 0,
                    pc: 10,
                    slot_map: vec![FrameSlotSource::FailArg(0), FrameSlotSource::FailArg(1)],
                },
                FrameInfo {
                    jitcode_index: 1,
                    pc: 20,
                    slot_map: vec![FrameSlotSource::FailArg(2), FrameSlotSource::FailArg(3)],
                },
            ],
            virtuals: Vec::new(),
            vable_array: Vec::new(),
            vref_array: Vec::new(),
            pending_fields: Vec::new(),
        };
        let fail_values = vec![1, 2, 3, 4];
        let frames = rd.reconstruct(&fail_values);
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].pc, 10);
        assert_eq!(
            frames[0].values,
            vec![ReconstructedValue::Value(1), ReconstructedValue::Value(2)]
        );
        assert_eq!(frames[1].pc, 20);
        assert_eq!(
            frames[1].values,
            vec![ReconstructedValue::Value(3), ReconstructedValue::Value(4)]
        );
    }

    #[test]
    fn test_builder() {
        let _test_gil = crate::test_gil();
        let mut builder = ResumeDataVirtualAdder::new();
        builder.push_frame(0, 42);
        builder.map_slot(0, 0);
        builder.map_slot(2, 1); // gap at slot 1
        let rd = builder.build();

        assert_eq!(rd.frames.len(), 1);
        assert_eq!(rd.frames[0].pc, 42);
        assert_eq!(
            rd.frames[0].slot_map,
            vec![
                FrameSlotSource::FailArg(0),
                FrameSlotSource::Unavailable,
                FrameSlotSource::FailArg(1),
            ]
        );
    }

    #[test]
    fn test_memo_number_simple() {
        let _test_gil = crate::test_gil();
        use majit_ir::OpRef;
        let mut memo = ResumeDataLoopMemo::new();
        let arena = CompileArena::new();
        let env = SimpleBoxEnv::new(arena.clone());
        let snapshot = Snapshot::single_frame_boxes(
            0,
            8,
            vec![
                planted(OpRef::const_int(42), &arena),
                planted(OpRef::int_op(1), &arena),
                planted(OpRef::int_op(2), &arena),
            ],
        );
        let numb_state = memo.number(&snapshot, &env, -1).unwrap();
        // Should have: [size, num_failargs, 0(vable), 0(vref), 0(jitcode), 8(pc), tagged...]
        let items = crate::resumecode::unpack_numbering(&numb_state.create_numbering());
        // items[0] = total size
        assert!(items[0] > 0);
        // items[1] = num_failargs: 0 (not patched yet — RPython patches in finish())
        // After finish: patch(1, numb_state.liveboxes.len()) would set to 2.
        assert_eq!(items[1], 0);
        // items[2] = vable_array_length = 0
        assert_eq!(items[2], 0);
        // items[3] = vref_array_length = 0
        assert_eq!(items[3], 0);
        // items[4] = jitcode_index = 0
        assert_eq!(items[4], 0);
        // items[5] = pc = 8
        assert_eq!(items[5], 8);
        // items[6] = inline-Const(42) tagged as TAGINT(42) since 42 fits in 13 bits
        let (val, tagbits) = untag(items[6] as i16);
        assert_eq!(tagbits, TAGINT);
        assert_eq!(val, 42);
        // items[7] = OpRef::int_op(1) tagged as TAGBOX(0) — first live box
        let (val, tagbits) = untag(items[7] as i16);
        assert_eq!(tagbits, TAGBOX);
        assert_eq!(val, 0);
        // items[8] = OpRef::int_op(2) tagged as TAGBOX(1) — second live box
        let (val, tagbits) = untag(items[8] as i16);
        assert_eq!(tagbits, TAGBOX);
        assert_eq!(val, 1);
    }

    #[test]
    fn number_from_parts_preserves_an_empty_framestack_with_vable_state() {
        let _test_gil = crate::test_gil();
        // opencoder.py create_empty_top_snapshot, reached after
        // pyjitpl.py finishframe has popped the last MIFrame.
        let arena = CompileArena::new();
        let snapshot = Snapshot {
            framestack: Vec::new(),
            vable_array: vec![
                planted(OpRef::ref_op(0), &arena),
                planted(OpRef::const_int(7), &arena),
            ],
            vref_array: Vec::new(),
        };
        let env = SimpleBoxEnv::new(arena.clone());
        let expected = ResumeDataLoopMemo::new()
            .number(&snapshot, &env, -1)
            .unwrap()
            .create_numbering();
        let actual = ResumeDataLoopMemo::new()
            .number_from_parts(&[], Some(&[]), &[], &snapshot.vable_array, &[], &env, -1)
            .unwrap()
            .create_numbering();
        assert_eq!(actual, expected, "no synthetic (0, 0, 0) frame at FINISH");
    }

    #[test]
    fn number_from_parts_keeps_a_one_frame_sizes_vector_on_the_default_path() {
        let _test_gil = crate::test_gil();
        // A single-frame sizes entry is the implicit layout `number` already
        // emits. Using it as an explicit split would drop snapshot boxes
        // past that count.
        let arena = CompileArena::new();
        let snapshot = Snapshot {
            framestack: vec![SnapshotFrame {
                jitcode_index: 3,
                pc: 4,
                py_pc: 5,
                boxes: vec![
                    planted(OpRef::ref_op(0), &arena),
                    planted(OpRef::const_int(9), &arena),
                    planted(OpRef::ref_op(1), &arena),
                ],
            }],
            vable_array: Vec::new(),
            vref_array: Vec::new(),
        };
        let env = SimpleBoxEnv::new(arena.clone());
        let expected = ResumeDataLoopMemo::new()
            .number(&snapshot, &env, -1)
            .unwrap()
            .create_numbering();
        let boxes = snapshot.framestack[0].boxes.clone();
        let short_size = Some(&[1usize][..]);
        let actual = ResumeDataLoopMemo::new()
            .number_from_parts(&boxes, short_size, &[(3, 4)], &[], &[], &env, -1)
            .unwrap()
            .create_numbering();
        assert_eq!(
            actual, expected,
            "a one-frame sizes vector must not truncate snapshot boxes"
        );
    }

    #[test]
    fn test_number_rebuild_roundtrip() {
        let _test_gil = crate::test_gil();
        use majit_ir::OpRef;
        let mut memo = ResumeDataLoopMemo::new();
        let arena = CompileArena::new();
        let env = SimpleBoxEnv::new(arena.clone());
        let snapshot = Snapshot::single_frame_boxes(
            0,
            8,
            vec![
                planted(OpRef::const_int(42), &arena),
                planted(OpRef::int_op(1), &arena),
                planted(OpRef::int_op(2), &arena),
            ],
        );
        let mut numb_state = memo.number(&snapshot, &env, -1).unwrap();
        // RPython: ResumeDataVirtualAdder.finish() patches slot 1 with num_boxes.
        numb_state.writer.patch(1, numb_state.num_boxes);
        let rd_numb = numb_state.create_numbering();

        let fail_arg_types = vec![majit_ir::Type::Int, majit_ir::Type::Int];
        let (num_failargs, _vable_values, _vref_values, rebuilt_frames) =
            rebuild_from_numbering(&rd_numb, memo.consts(), &fail_arg_types, None, 0);
        assert_eq!(num_failargs, 2);
        assert_eq!(rebuilt_frames.len(), 1);
        assert_eq!(rebuilt_frames[0].pc, 8);
        assert_eq!(rebuilt_frames[0].values.len(), 3);
        assert_eq!(
            rebuilt_frames[0].values[0],
            RebuiltValue::Const(majit_ir::Const::Int(42))
        );
        assert_eq!(
            rebuilt_frames[0].values[1],
            RebuiltValue::Box(0, majit_ir::Type::Int)
        );
        assert_eq!(
            rebuilt_frames[0].values[2],
            RebuiltValue::Box(1, majit_ir::Type::Int)
        );
    }

    #[test]
    fn test_number_rebuild_with_virtual() {
        let _test_gil = crate::test_gil();
        use majit_ir::OpRef;
        let mut memo = ResumeDataLoopMemo::new();
        let arena = CompileArena::new();
        let mut env = SimpleBoxEnv::new(arena.clone());
        env.virtuals.insert(2); // OpRef::ref_op(2) is virtual (Ref type)
        env.types.insert(2, majit_ir::Type::Ref);
        let snapshot = Snapshot::single_frame_boxes(
            0,
            10,
            vec![
                planted(OpRef::int_op(1), &arena),
                planted(OpRef::ref_op(2), &arena),
                planted(OpRef::int_op(3), &arena),
            ],
        );
        let mut numb_state = memo.number(&snapshot, &env, -1).unwrap();
        // RPython: finish() patches with len(newboxes) which is num_boxes
        // (not liveboxes which includes virtuals).
        numb_state.writer.patch(1, numb_state.num_boxes);
        let rd_numb = numb_state.create_numbering();

        let fail_arg_types = vec![majit_ir::Type::Int, majit_ir::Type::Int];
        let (num_failargs, _vable_values, _vref_values, rebuilt_frames) =
            rebuild_from_numbering(&rd_numb, memo.consts(), &fail_arg_types, None, 0);
        assert_eq!(num_failargs, 2); // OpRef::int_op(1) and OpRef::int_op(3) are boxes
        assert_eq!(rebuilt_frames[0].values.len(), 3);
        assert_eq!(
            rebuilt_frames[0].values[0],
            RebuiltValue::Box(0, majit_ir::Type::Int)
        );
        assert_eq!(rebuilt_frames[0].values[1], RebuiltValue::Virtual(0));
        assert_eq!(
            rebuilt_frames[0].values[2],
            RebuiltValue::Box(1, majit_ir::Type::Int)
        );
    }

    #[test]
    fn test_memo_number_with_virtual() {
        let _test_gil = crate::test_gil();
        use majit_ir::OpRef;
        let mut memo = ResumeDataLoopMemo::new();
        let arena = CompileArena::new();
        let mut env = SimpleBoxEnv::new(arena.clone());
        env.virtuals.insert(2);
        env.types.insert(2, majit_ir::Type::Ref);
        let snapshot = Snapshot::single_frame_boxes(
            0,
            10,
            vec![
                planted(OpRef::int_op(1), &arena),
                planted(OpRef::ref_op(2), &arena),
                planted(OpRef::int_op(3), &arena),
            ],
        );
        let numb_state = memo.number(&snapshot, &env, -1).unwrap();
        let items = crate::resumecode::unpack_numbering(&numb_state.create_numbering());
        // items[1] = num_failargs: 0 (not patched — RPython patches in finish())
        assert_eq!(items[1], 0);
        // items[6] = OpRef::int_op(1) → TAGBOX(0)
        let (val, tagbits) = untag(items[6] as i16);
        assert_eq!(tagbits, TAGBOX);
        assert_eq!(val, 0);
        // items[7] = OpRef::ref_op(2) → TAGVIRTUAL(0)
        let (val, tagbits) = untag(items[7] as i16);
        assert_eq!(tagbits, TAGVIRTUAL);
        assert_eq!(val, 0);
        // items[8] = OpRef::int_op(3) → TAGBOX(1)
        let (val, tagbits) = untag(items[8] as i16);
        assert_eq!(tagbits, TAGBOX);
        assert_eq!(val, 1);
    }

    #[test]
    fn test_number_boxes_uses_replacement_type_for_virtual_classification() {
        let _test_gil = crate::test_gil();
        struct RefOnlyVirtualEnv {
            constants: indexmap::IndexMap<u32, (i64, majit_ir::Type)>,
            replacements: indexmap::IndexMap<u32, majit_ir::OpRef>,
            types: indexmap::IndexMap<u32, majit_ir::Type>,
            virtuals: indexmap::IndexSet<u32>,
            virtual_fields: indexmap::IndexMap<u32, majit_ir::VirtualFieldsInfo>,
            box_cache:
                std::cell::RefCell<indexmap::IndexMap<majit_ir::OpRef, majit_ir::operand::Operand>>,
        }

        impl RefOnlyVirtualEnv {
            fn new() -> Self {
                Self {
                    constants: indexmap::IndexMap::new(),
                    replacements: indexmap::IndexMap::new(),
                    types: indexmap::IndexMap::new(),
                    virtuals: indexmap::IndexSet::new(),
                    virtual_fields: indexmap::IndexMap::new(),
                    box_cache: std::cell::RefCell::new(indexmap::IndexMap::new()),
                }
            }
        }

        impl BoxEnv for RefOnlyVirtualEnv {
            fn get_box_replacement(&self, opref: majit_ir::OpRef) -> majit_ir::OpRef {
                self.replacements
                    .get(&opref.raw())
                    .copied()
                    .unwrap_or(opref)
            }

            fn get_box_replacement_operand(
                &self,
                opref: majit_ir::OpRef,
            ) -> majit_ir::operand::Operand {
                // #160/S11: memoize one Operand per replacement-walked OpRef.
                let root = self.get_box_replacement(opref);
                if let Some(b) = self.box_cache.borrow().get(&root) {
                    return b.clone();
                }
                // Synthesize a rooted bound producer so the box sheds to
                // `Operand::Op`/`InputArg` for the Operand-keyed liveboxes map.
                let arena = CompileArena::new();
                let b = crate::history::test_support::rooted_operand_from_opref(root, &arena);
                self.box_cache.borrow_mut().insert(root, b.clone());
                b
            }

            fn get_box_replacement_not_const(&self, opref: majit_ir::OpRef) -> majit_ir::OpRef {
                self.get_box_replacement(opref)
            }

            fn is_const(&self, box_: &majit_ir::operand::Operand) -> bool {
                let opref = box_.to_opref();
                self.constants.contains_key(&opref.raw())
            }

            fn get_const(&self, box_: &majit_ir::operand::Operand) -> (i64, majit_ir::Type) {
                let opref = box_.to_opref();
                self.constants
                    .get(&opref.raw())
                    .copied()
                    .unwrap_or((0, majit_ir::Type::Int))
            }

            fn get_type(&self, opref: majit_ir::OpRef) -> majit_ir::Type {
                self.types
                    .get(&opref.raw())
                    .copied()
                    .unwrap_or(majit_ir::Type::Int)
            }

            fn is_virtual_ref(&self, box_: &majit_ir::operand::Operand) -> bool {
                let opref = box_.to_opref();
                self.virtuals.contains(&opref.raw())
            }

            fn is_virtual_raw(&self, _box: &majit_ir::operand::Operand) -> bool {
                false
            }

            fn get_virtual_fields(
                &self,
                box_: &majit_ir::operand::Operand,
            ) -> Option<majit_ir::VirtualFieldsInfo> {
                self.virtual_fields.get(&box_.to_opref().raw()).cloned()
            }
        }

        let mut memo = ResumeDataLoopMemo::new();
        let mut env = RefOnlyVirtualEnv::new();

        // RPython resume.py reads box.type after get_box_replacement().
        // Model a stale Int-typed snapshot slot that now forwards to a Ref
        // virtual, the shape produced by optimized boxed-int locals.
        let (source, _source_op) =
            crate::history::test_support::bound_resop_operand(majit_ir::Type::Int, 1);
        let (target, target_op) =
            crate::history::test_support::bound_resop_operand(majit_ir::Type::Ref, 2);
        source.set_forwarded_op(&target_op);
        env.virtuals.insert(target.to_opref().raw());
        env.types
            .insert(target.to_opref().raw(), majit_ir::Type::Ref);

        let snapshot = Snapshot::single_frame_boxes(0, 10, vec![SnapshotBox::from_cached(source)]);
        let numb_state = memo.number(&snapshot, &env, -1).unwrap();
        let items = crate::resumecode::unpack_numbering(&numb_state.create_numbering());

        // items[6] = the frame's box.
        let (val, tagbits) = untag(items[6] as i16);
        assert_eq!(tagbits, TAGVIRTUAL);
        assert_eq!(val, 0);
        assert_eq!(numb_state.num_boxes, 0);
        assert_eq!(numb_state.num_virtuals, 1);
    }

    #[test]
    fn test_multi_frame_snapshot() {
        let _test_gil = crate::test_gil();
        use majit_ir::OpRef;
        let mut memo = ResumeDataLoopMemo::new();
        let arena = CompileArena::new();
        let env = SimpleBoxEnv::new(arena.clone());

        let snapshot = Snapshot {
            vable_array: vec![],
            vref_array: vec![],
            framestack: vec![
                SnapshotFrame {
                    jitcode_index: 0,
                    pc: 10,
                    py_pc: 10,
                    boxes: vec![
                        planted(OpRef::int_op(1), &arena),
                        planted(OpRef::const_int(99), &arena),
                    ],
                },
                SnapshotFrame {
                    jitcode_index: 1,
                    pc: 20,
                    py_pc: 20,
                    boxes: vec![
                        planted(OpRef::int_op(2), &arena),
                        planted(OpRef::int_op(3), &arena),
                    ],
                },
            ],
        };

        let mut numb_state = memo.number(&snapshot, &env, -1).unwrap();
        numb_state.writer.patch(1, numb_state.num_boxes);
        let rd_numb = numb_state.create_numbering();

        // Multi-frame encoding: no box_count, RPython parity.
        let items = crate::resumecode::unpack_numbering(&rd_numb);
        assert_eq!(items[1], 3); // num_failargs: 3 boxes patched
        // Frame 0: items[4]=jitcode(0), items[5]=pc(10), items[6..7]=tagged.
        assert_eq!(items[4], 0);
        assert_eq!(items[5], 10);
        // Frame 1: items[8]=jitcode(1), items[9]=pc(20).
        assert_eq!(items[8], 1);
        assert_eq!(items[9], 20);

        // Roundtrip with liveness-based closure.
        let rd_consts: Vec<majit_ir::Const> = memo.consts().to_vec();
        let frame_count = |jitcode_index: i32, _pc: i32| -> usize {
            match jitcode_index {
                0 => 2, // Frame 0 has 2 boxes
                1 => 2, // Frame 1 has 2 boxes
                _ => 0,
            }
        };
        let fail_arg_types = vec![
            majit_ir::Type::Int,
            majit_ir::Type::Int,
            majit_ir::Type::Int,
        ];
        let (num_failargs, _vable_values, _vref_values, rebuilt_frames) =
            rebuild_from_numbering(&rd_numb, &rd_consts, &fail_arg_types, Some(&frame_count), 0);
        assert_eq!(num_failargs, 3);
        assert_eq!(rebuilt_frames.len(), 2);
        assert_eq!(rebuilt_frames[0].jitcode_index, 0);
        assert_eq!(rebuilt_frames[0].pc, 10);
        assert_eq!(rebuilt_frames[0].values.len(), 2);
        assert_eq!(rebuilt_frames[1].jitcode_index, 1);
        assert_eq!(rebuilt_frames[1].pc, 20);
        assert_eq!(rebuilt_frames[1].values.len(), 2);
    }

    #[test]
    fn test_finish_produces_rd_numb_and_liveboxes() {
        let _test_gil = crate::test_gil();
        use majit_ir::OpRef;
        let mut memo = ResumeDataLoopMemo::new();
        let arena = CompileArena::new();
        let mut env = SimpleBoxEnv::new(arena.clone());
        env.virtuals.insert(2);
        env.types.insert(2, majit_ir::Type::Ref);

        let snapshot = Snapshot::single_frame_boxes(
            0,
            8,
            vec![
                planted(OpRef::const_int(42), &arena),
                planted(OpRef::int_op(1), &arena),
                planted(OpRef::ref_op(2), &arena),
                planted(OpRef::int_op(3), &arena),
            ],
        );
        let numb_state = memo.number(&snapshot, &env, -1).unwrap();
        let (rd_numb, rd_consts, _rd_virtuals, liveboxes) =
            memo.finish(numb_state, &env, &mut [], None).unwrap();

        // liveboxes should contain only TAGBOX entries: OpRef::int_op(1) and OpRef::int_op(3)
        assert_eq!(liveboxes.len(), 2);
        assert_eq!(liveboxes[0].to_opref(), OpRef::int_op(1)); // box #0
        assert_eq!(liveboxes[1].to_opref(), OpRef::int_op(3)); // box #1

        // rd_numb should be valid
        let fail_arg_types = vec![majit_ir::Type::Int, majit_ir::Type::Int];
        let (num_failargs, _vable_values, _vref_values, rebuilt_frames) =
            rebuild_from_numbering(&rd_numb, &rd_consts, &fail_arg_types, None, 0);
        assert_eq!(num_failargs, 2);
        assert_eq!(rebuilt_frames.len(), 1);
        assert_eq!(
            rebuilt_frames[0].values[0],
            RebuiltValue::Const(majit_ir::Const::Int(42))
        );
        assert_eq!(
            rebuilt_frames[0].values[1],
            RebuiltValue::Box(0, majit_ir::Type::Int)
        );
        assert_eq!(rebuilt_frames[0].values[2], RebuiltValue::Virtual(0));
        assert_eq!(
            rebuilt_frames[0].values[3],
            RebuiltValue::Box(1, majit_ir::Type::Int)
        );
    }

    #[test]
    fn finish_preserves_canonical_numbered_box_identity() {
        let _test_gil = crate::test_gil();
        // Every spelling of one replacement must return its canonical
        // producer so ResumeDataVirtualAdder.finish retains one box identity.
        use majit_ir::OpRef;

        struct KeepNumberedInputArgEnv {
            inner: SimpleBoxEnv,
            numbered: OpRef,
            collapsed: OpRef,
            collapsed_operand: majit_ir::operand::Operand,
        }

        impl BoxEnv for KeepNumberedInputArgEnv {
            fn get_box_replacement(&self, opref: OpRef) -> OpRef {
                if opref == self.numbered {
                    return self.numbered;
                }
                self.inner.get_box_replacement(opref)
            }

            fn get_box_replacement_operand(&self, opref: OpRef) -> majit_ir::operand::Operand {
                if opref == self.numbered || opref == self.collapsed {
                    return self.collapsed_operand.clone();
                }
                self.inner.get_box_replacement_operand(opref)
            }

            fn get_box_replacement_not_const(&self, _: OpRef) -> OpRef {
                panic!("finish must retain the numbered box, not resolve its position again")
            }

            fn is_const(&self, box_: &majit_ir::operand::Operand) -> bool {
                self.inner.is_const(box_)
            }
            fn get_const(&self, box_: &majit_ir::operand::Operand) -> (i64, majit_ir::Type) {
                self.inner.get_const(box_)
            }
            fn get_type(&self, opref: OpRef) -> majit_ir::Type {
                self.inner.get_type(opref)
            }
            fn is_virtual_ref(&self, box_: &majit_ir::operand::Operand) -> bool {
                self.inner.is_virtual_ref(box_)
            }
            fn is_virtual_raw(&self, box_: &majit_ir::operand::Operand) -> bool {
                self.inner.is_virtual_raw(box_)
            }
            fn get_virtual_fields(
                &self,
                box_: &majit_ir::operand::Operand,
            ) -> Option<majit_ir::VirtualFieldsInfo> {
                self.inner.get_virtual_fields(box_)
            }
        }

        let numbered = OpRef::input_arg_ref(231);
        let collapsed = OpRef::input_arg_ref(1);
        let arena = CompileArena::new();
        let env = KeepNumberedInputArgEnv {
            inner: SimpleBoxEnv::new(arena.clone()),
            numbered,
            collapsed,
            collapsed_operand: crate::history::test_support::rooted_operand_from_opref(
                collapsed, &arena,
            ),
        };
        assert_eq!(env.get_box_replacement(numbered), numbered);
        assert_eq!(
            env.get_box_replacement_operand(numbered).to_opref(),
            collapsed
        );

        let mut memo = ResumeDataLoopMemo::new();
        let first = env.get_box_replacement_operand(numbered);
        let second = env.get_box_replacement_operand(collapsed);
        assert!(first.same_box(&second));
        assert_eq!(first.to_opref(), second.to_opref());
        let snap = SnapshotBox::from_cached(env.collapsed_operand.clone());
        let snapshot = Snapshot::single_frame_boxes(0, 8, vec![snap.clone(), snap.clone(), snap]);
        let numb_state = memo.number(&snapshot, &env, -1).unwrap();
        // `_number_boxes` inserts the canonical replacement producer.
        assert_eq!(
            numb_state
                .liveboxes
                .iter()
                .next()
                .map(|(op, _)| op.to_opref()),
            Some(collapsed),
        );
        let (rd_numb, rd_consts, _rd_virtuals, liveboxes) =
            memo.finish(numb_state, &env, &mut [], None).unwrap();

        // resume.py `_number_boxes` keys the canonical replacement object.
        assert_eq!(liveboxes.len(), 1);
        assert!(liveboxes[0].to_opref() == collapsed);
        let guard = majit_ir::Op::new(majit_ir::OpCode::GuardTrue, &[first.clone()]);
        guard.store_final_boxes(liveboxes);
        let (_, _, _, frames) =
            rebuild_from_numbering(&rd_numb, &rd_consts, &[majit_ir::Type::Ref; 1], None, 0);
        assert_eq!(
            frames[0].values,
            vec![
                RebuiltValue::Box(0, majit_ir::Type::Ref),
                RebuiltValue::Box(0, majit_ir::Type::Ref),
                RebuiltValue::Box(0, majit_ir::Type::Ref),
            ]
        );
        // initialize_state_from_guard_failure creates one recorder InputArg
        // per TAGBOX number. Repeated frame references must share that object
        // before bridge knowledge and optimization, not be merged by location
        // later in the backend.
        let mut recorder = crate::recorder::Trace::with_input_types(&[majit_ir::Type::Ref; 1]);
        let restored: Vec<_> = frames[0]
            .values
            .iter()
            .map(|value| match value {
                RebuiltValue::Box(index, tp) => {
                    recorder.box_for_operand(OpRef::input_arg_typed(*index as u32, *tp))
                }
                _ => unreachable!(),
            })
            .collect();
        assert!(restored[0].same_box(&restored[1]));
        assert!(restored[0].same_box(&restored[2]));
    }

    #[test]
    fn guard_storages_share_the_memos_growing_const_pool() {
        let _test_gil = crate::test_gil();
        let mut memo = ResumeDataLoopMemo::new();
        let arena = CompileArena::new();
        let env = SimpleBoxEnv::new(arena.clone());

        let first = Snapshot::single_frame_boxes(0, 1, vec![planted(OpRef::const_int(1), &arena)]);
        let first_state = memo.number(&first, &env, -1).unwrap();
        let (_, first_pool, _, _) = memo.finish(first_state, &env, &mut [], None).unwrap();
        assert!(first_pool.is_empty());

        let second =
            Snapshot::single_frame_boxes(0, 2, vec![planted(OpRef::const_int(100_000), &arena)]);
        let second_state = memo.number(&second, &env, -1).unwrap();
        let (_, second_pool, _, _) = memo.finish(second_state, &env, &mut [], None).unwrap();

        assert!(std::sync::Arc::ptr_eq(&first_pool, &second_pool));
        assert_eq!(first_pool.as_slice(), &[majit_ir::Const::Int(100_000)]);
    }

    #[test]
    fn test_number_virtualizable_array_preserves_payload_then_identity_order() {
        let _test_gil = crate::test_gil();
        use majit_ir::OpRef;

        let mut memo = ResumeDataLoopMemo::new();
        let arena = CompileArena::new();
        let mut env = SimpleBoxEnv::new(arena.clone());
        env.types.insert(7, majit_ir::Type::Ref);
        env.types.insert(1, majit_ir::Type::Int);

        let payload =
            crate::history::test_support::rooted_operand_from_opref(OpRef::int_op(1), &arena);
        let ident =
            crate::history::test_support::rooted_operand_from_opref(OpRef::ref_op(7), &arena);
        let snapshot = Snapshot {
            // pyjitpl.py:3326-3330 parity: payload slots first,
            // virtualizable identity (`virtualizable_boxes[-1]`) last.
            vable_array: vec![
                SnapshotBox::from_cached(payload.clone()),
                SnapshotBox::from_cached(ident),
            ],
            vref_array: vec![],
            framestack: vec![SnapshotFrame {
                jitcode_index: 0,
                pc: 8,
                py_pc: 8,
                boxes: vec![SnapshotBox::from_cached(payload)],
            }],
        };

        let numb_state = memo.number(&snapshot, &env, 0).unwrap();
        let items = crate::resumecode::unpack_numbering(&numb_state.create_numbering());

        assert_eq!(items[2], 2);
        let (val, tagbits) = untag(items[3] as i16);
        assert_eq!(tagbits, TAGBOX);
        assert_eq!(val, 0);

        let (val, tagbits) = untag(items[4] as i16);
        assert_eq!(tagbits, TAGBOX);
        assert_eq!(val, 1);

        assert_eq!(items[5], 0); // vref_array_length
        assert_eq!(items[6], 0); // jitcode_index
        assert_eq!(items[7], 8); // pc

        // The frame slot reuses the payload tag because numbering follows
        // Box identity exactly: upstream dedups only when the same Box object
        // appears twice, and in this test we passed the same OpRef twice.
        let (val, tagbits) = untag(items[8] as i16);
        assert_eq!(tagbits, TAGBOX);
        assert_eq!(val, 0);
    }

    #[test]
    fn blackhole_from_resumedata_accepts_runtime_jitcode_without_canonical_pair() {
        let _test_gil = crate::test_gil();
        use crate::blackhole::BlackholeInterpBuilder;
        use crate::jitcode::JitCodeBuilder;
        use crate::jitcode::insns::{BC_ABORT, BC_CATCH_EXCEPTION, BC_LIVE, BC_RVMPROF_CODE};

        let mut writer = crate::resumecode::Writer::new(7);
        writer.append_int(0); // items_resume_section (patched below)
        writer.append_int(0); // count: no failargs
        writer.append_int(0); // vable_array length
        writer.append_int(0); // vref_array length
        writer.append_int(0); // jitcode_pos
        writer.append_int(0); // pc
        writer.patch_current_size(0);
        let rd_numb = writer.create_numbering();

        let mut runtime = JitCodeBuilder::default().finish();
        runtime.body_mut().code = vec![BC_LIVE, 0, 0, BC_ABORT];
        runtime.body_mut().c_num_regs_i = 1;
        runtime.body_mut().constants_i = vec![321];
        // Hand-crafted body bypasses the builder's `start_instr` path,
        // so populate `startpoints` explicitly: BC_LIVE at 0,
        // BC_ABORT at 3.  RPython `jitcode.py:85-90` asserts
        // `pc in self._startpoints`.
        runtime.body_mut().startpoints = Some([0_usize, 3].into_iter().collect());
        let runtime = std::sync::Arc::new(runtime);

        let mut builder = BlackholeInterpBuilder::new();
        builder.setup_cached_control_opcodes(
            BC_LIVE as i32,
            BC_CATCH_EXCEPTION as i32,
            BC_RVMPROF_CODE as i32,
        );
        let all_liveness: Vec<u8> = vec![0, 0, 0];
        let (bh, virtualizable_ptr) = blackhole_from_resumedata(
            &mut builder,
            std::slice::from_ref(&runtime),
            &[],
            &all_liveness,
            None,
            FailArgSource::Slice(&[]),
            None,
            None,
            None,
            None,
            None,
            None, // all_virtuals
            &NullAllocator,
            &rd_numb,
        );

        assert_eq!(virtualizable_ptr, 0);
        assert!(std::sync::Arc::ptr_eq(&bh.jitcode, &runtime));
        assert_eq!(bh.position, 0);
        assert_eq!(bh.registers_i, vec![0, 321]);
    }

    /// A guard recorded inside a helper after an effect encodes the helper
    /// section at the guard's resume pc (`capture_resumedata` walks the
    /// whole framestack). `blackhole_from_resumedata` / `setposition` then
    /// resume inside the helper, so `run_forever` does not replay the
    /// skipped `int_mul`. Starting the helper at 0 would return 82.
    #[test]
    fn blackhole_from_resumedata_helper_guard_after_effect_does_not_replay() {
        let _test_gil = crate::test_gil();
        use crate::blackhole::BlackholeInterpBuilder;
        use crate::jitcode::JitCodeBuilder;
        use crate::jitcode::insns::{BC_CATCH_EXCEPTION, BC_LIVE, BC_RVMPROF_CODE};
        use majit_ir::OpCode;

        let mut helper = JitCodeBuilder::default();
        helper.record_binop_i(0, OpCode::IntMul, 0, 1);
        let add_pc = helper.current_pos();
        let helper_live = helper.live_placeholder();
        helper.patch_live_offset(helper_live, 3);
        helper.record_binop_i(2, OpCode::IntAdd, 0, 1);
        helper.int_return(2);
        let helper_jc = std::sync::Arc::new(helper.finish());

        let mut parent = JitCodeBuilder::default();
        parent.inline_call_r_i(0, &[], Some(7));
        let after_call = parent.current_pos();
        let _parent_live = parent.live_placeholder();
        parent.int_return(7);
        let parent_jc = std::sync::Arc::new(parent.finish());
        assert_eq!(
            parent_jc.code[after_call - 1],
            7,
            "caller resumes on the inline_call result register"
        );
        assert_eq!(
            helper_jc.code[add_pc], BC_LIVE,
            "helper resume pc is the -live- after the skipped effect"
        );

        let mut writer = crate::resumecode::Writer::new(10);
        writer.append_int(0); // items_resume_section (patched below)
        writer.append_int(0); // count: no failargs
        writer.append_int(0); // vable_array length
        writer.append_int(0); // vref_array length
        writer.append_int(0); // parent jitcode_pos
        writer.append_int(after_call as i64);
        writer.append_int(1); // helper jitcode_pos
        writer.append_int(add_pc as i64);
        writer.append_int(tag(40, TAGINT).unwrap() as i64);
        writer.append_int(tag(2, TAGINT).unwrap() as i64);
        writer.patch_current_size(0);
        let rd_numb = writer.create_numbering();

        let mut all_liveness = vec![0, 0, 0];
        all_liveness.extend_from_slice(&[2, 0, 0]);
        all_liveness.extend(majit_jitcode::liveness::encode_liveness(&[0, 1]));

        let mut builder = BlackholeInterpBuilder::new();
        let mut entries: indexmap::IndexMap<String, u8> = indexmap::IndexMap::new();
        entries.insert("int_add/ii>i".to_string(), majit_jitcode::insns::BC_INT_ADD);
        entries.insert("int_mul/ii>i".to_string(), majit_jitcode::insns::BC_INT_MUL);
        entries.insert(
            "int_return/i".to_string(),
            majit_jitcode::insns::BC_INT_RETURN,
        );
        entries.insert("live/".to_string(), BC_LIVE);
        builder.setup_insns(&entries);
        crate::blackhole::wire_bhimpl_handlers(&mut builder);
        builder.setup_cached_control_opcodes(
            BC_LIVE as i32,
            BC_CATCH_EXCEPTION as i32,
            BC_RVMPROF_CODE as i32,
        );
        let jitcodes = [parent_jc.clone(), helper_jc.clone()];
        let (bh, virtualizable_ptr) = blackhole_from_resumedata(
            &mut builder,
            &jitcodes,
            &[],
            &all_liveness,
            None,
            FailArgSource::Slice(&[]),
            None,
            None,
            None,
            None,
            None,
            None,
            &NullAllocator,
            &rd_numb,
        );
        assert_eq!(virtualizable_ptr, 0);
        assert!(std::sync::Arc::ptr_eq(&bh.jitcode, &helper_jc));
        assert_eq!(bh.position, add_pc);
        assert_eq!(bh.registers_i[0], 40);
        assert_eq!(bh.registers_i[1], 2);

        let outcome = crate::blackhole::run_forever(&mut builder, bh, 0);
        assert_eq!(
            outcome,
            crate::jitexc::JitException::DoneWithThisFrameInt(42),
            "helper must resume after the skipped mul (40*2) and return 40+2"
        );
    }

    /// A guard in front of a call through a Rust function pointer fails: the
    /// blackhole makes the call, through the call stub on the calldescr
    /// (`descr.py CallDescr.create_call_stub`). `Err` leaves the frame with
    /// the exception the stub published.
    #[test]
    fn blackhole_resumed_before_a_rust_pointer_call_runs_its_stub() {
        let _test_gil = crate::test_gil();
        use crate::blackhole::{BH_LAST_EXC_VALUE, BlackholeInterpBuilder};
        use crate::jitcode::insns::{BC_CATCH_EXCEPTION, BC_LIVE, BC_RVMPROF_CODE};
        use crate::jitcode::{JitCallArg, JitCodeBuilder};

        static EXC: usize = 0xc1a55;
        // Three result words against the one of the calldescr.
        fn callee(value: i64) -> Result<(i64, i64), i64> {
            if value < 0 {
                Err(value)
            } else {
                Ok((value, 2))
            }
        }
        extern "C" fn stub(func: i64, value: i64) -> i64 {
            let func: fn(i64) -> Result<(i64, i64), i64> =
                unsafe { std::mem::transmute(func as usize) };
            match func(value) {
                Ok((a, b)) => a + b,
                Err(_) => {
                    BH_LAST_EXC_VALUE.with(|c| c.set(&EXC as *const usize as i64));
                    0
                }
            }
        }

        let mut body = JitCodeBuilder::default();
        let guard_pc = body.current_pos();
        let live = body.live_placeholder();
        body.patch_live_offset(live, 3);
        let func = body.add_fn_ptr(callee as *const ());
        body.residual_call_int_canonical_via_target_with_effect_info(
            func,
            &[JitCallArg::int(0)],
            1,
            majit_ir::descr::EffectInfo::MOST_GENERAL,
        );
        body.live_placeholder();
        body.int_return(1);
        let body = body.finish();
        assert!(!body.blackhole_may_reject_unresolved_call());
        let unresolved =
            majit_jitcode::codewriter::call::symbolic_fnaddr_for_segments(["unlinked_call_stub"]);
        assert!(
            body.clone()
                .with_fn_ptr_stub_for_tests(unresolved)
                .blackhole_may_reject_unresolved_call()
        );
        let body = std::sync::Arc::new(body.with_fn_ptr_stub_for_tests(stub as *const () as i64));

        let mut all_liveness = vec![0, 0, 0];
        all_liveness.extend_from_slice(&[1, 0, 0]);
        all_liveness.extend(majit_jitcode::liveness::encode_liveness(&[0]));

        let mut entries: indexmap::IndexMap<String, u8> = indexmap::IndexMap::new();
        entries.insert(
            "residual_call_ir_i/iIRd>i".to_string(),
            majit_jitcode::insns::BC_RESIDUAL_CALL_IR_I,
        );
        entries.insert(
            "int_return/i".to_string(),
            majit_jitcode::insns::BC_INT_RETURN,
        );
        entries.insert("live/".to_string(), BC_LIVE);

        let run = |value: i64| {
            let mut writer = crate::resumecode::Writer::new(7);
            writer.append_int(0); // items_resume_section (patched below)
            writer.append_int(0); // count: no failargs
            writer.append_int(0); // vable_array length
            writer.append_int(0); // vref_array length
            writer.append_int(0); // jitcode_pos
            writer.append_int(guard_pc as i64);
            writer.append_int(tag(value as i32, TAGINT).unwrap() as i64);
            writer.patch_current_size(0);
            let rd_numb = writer.create_numbering();

            let cpu = crate::pyjitpl::BackendImpl::new();
            let mut builder = BlackholeInterpBuilder::new();
            builder.set_cpu(&cpu);
            builder.setup_insns(&entries);
            crate::blackhole::wire_bhimpl_handlers(&mut builder);
            builder.setup_cached_control_opcodes(
                BC_LIVE as i32,
                BC_CATCH_EXCEPTION as i32,
                BC_RVMPROF_CODE as i32,
            );
            let (bh, _) = blackhole_from_resumedata(
                &mut builder,
                std::slice::from_ref(&body),
                &[],
                &all_liveness,
                None,
                FailArgSource::Slice(&[]),
                None,
                None,
                None,
                None,
                None,
                None,
                &NullAllocator,
                &rd_numb,
            );
            assert_eq!(bh.registers_i[0], value);
            crate::blackhole::run_forever(&mut builder, bh, 0)
        };
        assert_eq!(
            run(40),
            crate::jitexc::JitException::DoneWithThisFrameInt(42)
        );
        let raised = run(-1);
        BH_LAST_EXC_VALUE.with(|c| c.set(0));
        assert_eq!(
            raised,
            crate::jitexc::JitException::ExitFrameWithExceptionRef(majit_ir::GcRef(
                &EXC as *const usize as usize
            ))
        );
    }

    struct TestVirtualizableInfo;

    impl VirtualizableInfo for TestVirtualizableInfo {
        fn get_total_size(&self, _virtualizable: i64) -> usize {
            0
        }

        fn reset_token_gcref(&self, _virtualizable: i64) {}

        fn write_from_resume_data_partial(
            &self,
            _virtualizable: i64,
            _reader: &mut ResumeDataDirectReader,
        ) {
        }
    }

    #[test]
    #[should_panic(expected = "vable_size > 0")]
    fn test_consume_vref_and_vable_asserts_zero_vable_size_when_vinfo_present() {
        let _test_gil = crate::test_gil();
        let mut writer = crate::resumecode::Writer::new(3);
        writer.append_int(0); // items_resume_section (patched below)
        writer.append_int(0); // count
        writer.append_int(0); // vable_size
        writer.patch_current_size(0);
        let rd_numb = writer.create_numbering();

        let mut reader = ResumeDataDirectReader::new(
            &rd_numb,
            &[],
            &[],
            None,
            FailArgSource::Slice(&[]),
            None,
            &NullAllocator,
        );
        reader.resumecodereader.bind_numbering(&rd_numb);
        reader.consume_vref_and_vable(None, Some(&TestVirtualizableInfo), None);
    }

    /// resume.py:1368-1375 / compile.py:956-963 — the GUARD_NOT_FORCED resume
    /// path.  `handle_async_forcing` already materialized the virtuals and
    /// already rewrote the virtualizable, so this resume must reuse that cache
    /// and leave the virtualizable alone: `consume_vref_and_vable` jumps the
    /// vable and vref sections (resume.py) instead of consuming them.
    #[test]
    fn blackhole_from_resumedata_with_all_virtuals_skips_the_vable_section() {
        let _test_gil = crate::test_gil();
        use crate::blackhole::BlackholeInterpBuilder;
        use crate::jitcode::JitCodeBuilder;
        use crate::jitcode::insns::{BC_ABORT, BC_CATCH_EXCEPTION, BC_LIVE, BC_RVMPROF_CODE};

        let mut writer = crate::resumecode::Writer::new(8);
        writer.append_int(0); // items_resume_section (patched below)
        writer.append_int(1); // count
        writer.append_int(1); // vable_size: the identity only (get_total_size == 0)
        writer.append_int(tag(0, TAGBOX).unwrap() as i64); // virtualizable identity
        writer.append_int(0); // vref_array length
        writer.append_int(0); // jitcode_pos
        writer.append_int(0); // pc
        writer.patch_current_size(0);
        let rd_numb = writer.create_numbering();

        let mut runtime = JitCodeBuilder::default().finish();
        runtime.body_mut().code = vec![BC_LIVE, 0, 0, BC_ABORT];
        runtime.body_mut().c_num_regs_i = 1;
        runtime.body_mut().constants_i = vec![321];
        runtime.body_mut().startpoints = Some([0_usize, 3].into_iter().collect());
        let runtime = std::sync::Arc::new(runtime);
        let all_liveness: Vec<u8> = vec![0, 0, 0];
        let deadframe = [0x4000_i64];

        let resume = |all_virtuals: Option<(Vec<i64>, Vec<i64>)>| {
            let mut builder = BlackholeInterpBuilder::new();
            builder.setup_cached_control_opcodes(
                BC_LIVE as i32,
                BC_CATCH_EXCEPTION as i32,
                BC_RVMPROF_CODE as i32,
            );
            blackhole_from_resumedata(
                &mut builder,
                std::slice::from_ref(&runtime),
                &[],
                &all_liveness,
                None,
                FailArgSource::Slice(&deadframe),
                None, // rd_virtuals
                None, // rd_guard_pendingfields
                None,
                Some(&TestVirtualizableInfo),
                None,
                all_virtuals,
                &NullAllocator,
                &rd_numb,
            )
        };

        // resume.py:1427-1428: the ordinary path consumes the vable section, so
        // the reader surfaces the virtualizable the identity item named.
        let (bh, virtualizable_ptr) = resume(None);
        assert_eq!(virtualizable_ptr, 0x4000);
        assert_eq!(bh.position, 0);

        // resume.py:1433-1435: with a GUARD_NOT_FORCED cache the same items are
        // jumped — no virtualizable is surfaced, and the frame section behind
        // them still decodes, which is what proves the jump lengths line up.
        let (bh, virtualizable_ptr) = resume(Some((vec![0x1234], vec![7])));
        assert_eq!(virtualizable_ptr, 0);
        assert_eq!(bh.position, 0);
    }

    /// `resume.py` `decode_ref` leaves a `NULLREF` register null.
    /// `consume_vable_info` reads the virtualizable with `next_ref` and does
    /// not reuse that word for any other resume slot.
    fn leaf3_resume_null_identity() -> (i64, i64) {
        use crate::blackhole::BlackholeInterpBuilder;
        use crate::jitcode::JitCodeBuilder;
        use crate::jitcode::insns::{BC_ABORT, BC_CATCH_EXCEPTION, BC_LIVE, BC_RVMPROF_CODE};

        let mut writer = crate::resumecode::Writer::new(9);
        writer.append_int(0); // items_resume_section (patched below)
        writer.append_int(1); // count
        writer.append_int(1); // vable_size: the identity only (get_total_size == 0)
        writer.append_int(NULLREF as i64); // identity: folded out, so no box
        writer.append_int(0); // vref_array length
        writer.append_int(0); // jitcode_pos
        writer.append_int(0); // pc
        writer.append_int(NULLREF as i64); // frame ref register r0: null
        writer.patch_current_size(0);
        let rd_numb = writer.create_numbering();

        let mut runtime = JitCodeBuilder::default().finish();
        runtime.body_mut().code = vec![BC_LIVE, 0, 0, BC_ABORT];
        runtime.body_mut().c_num_regs_r = 1;
        runtime.body_mut().startpoints = Some([0_usize, 3].into_iter().collect());
        let runtime = std::sync::Arc::new(runtime);
        // length_i=0, length_r=1, length_f=0, then the live-register BITMASK
        // (`LivenessIterator` scans set bits, it does not read indices): bit 0
        // set names r0 as the one live ref register.
        let all_liveness: Vec<u8> = vec![0, 1, 0, 0b0000_0001];
        let deadframe = [0x4000_i64];

        let mut builder = BlackholeInterpBuilder::new();
        builder.setup_cached_control_opcodes(
            BC_LIVE as i32,
            BC_CATCH_EXCEPTION as i32,
            BC_RVMPROF_CODE as i32,
        );
        let (bh, virtualizable_ptr) = blackhole_from_resumedata(
            &mut builder,
            std::slice::from_ref(&runtime),
            &[],
            &all_liveness,
            None,
            FailArgSource::Slice(&deadframe),
            None, // rd_virtuals
            None, // rd_guard_pendingfields
            None, // vrefinfo
            Some(&TestVirtualizableInfo),
            None, // ginfo
            None, // all_virtuals
            &NullAllocator,
            &rd_numb,
        );
        (virtualizable_ptr, bh.registers_r[0])
    }

    /// CONTROL for [`leaf3_resume_null_identity`]. With no override the
    /// substitution cannot happen, so this pins two things the subject test
    /// cannot: that the fixture REACHES the register (NULLREF survives the
    /// writer, the liveness names r0, and the seeding path runs), and that the
    /// refusal added to `consume_vable_info` does NOT fire without an override.
    ///
    /// Without it, a subject test that panics and a register that was never
    /// written are the same observation.
    #[test]
    fn a_null_ref_register_is_seeded_when_no_identity_override_is_supplied() {
        let _test_gil = crate::test_gil();
        let (virtualizable_ptr, r0) = leaf3_resume_null_identity();
        assert_eq!(virtualizable_ptr, 0, "NULLREF identity decodes to null");
        assert_eq!(r0, 0, "control: r0 is seeded, and null");
    }

    /// resume.py `_prepare_virtuals` resets `virtuals_cache` to zeros.
    /// That is why `blackhole_from_resumedata` must not run `_prepare` on the
    /// GUARD_NOT_FORCED path (resume.py): there the preloaded cache is
    /// the resume's only source of virtuals, and `rd_virtuals` stays None.
    #[test]
    fn prepare_virtuals_resets_a_preloaded_guard_not_forced_cache() {
        let _test_gil = crate::test_gil();
        let rd = majit_ir::RdVirtualInfo::VRawSliceInfo {
            offset: 0,
            fieldnums: vec![tag(0, TAGBOX).unwrap()],
        };
        let virtuals = [virtual_info_from_rd(&rd)];
        let mut reader = ResumeDataDirectReader::new(
            &[0, 0],
            &[],
            &[],
            None,
            FailArgSource::Slice(&[]),
            Some((vec![0x1234], vec![7])),
            &NullAllocator,
        );
        assert_eq!(reader.resume_after_guard_not_forced, 2);
        assert_eq!(reader.virtuals_cache.get_ptr(0), 0x1234);
        assert_eq!(reader.virtuals_cache.get_int(0), 7);

        reader._prepare(Some(&virtuals), None);
        assert_eq!(reader.virtuals_cache.get_ptr(0), 0);
        assert_eq!(reader.virtuals_cache.get_int(0), 0);
    }

    #[test]
    #[should_panic(expected = "load_next_value_of_type: unexpected type Void")]
    fn test_next_value_of_type_rejects_void() {
        let _test_gil = crate::test_gil();
        let mut reader = ResumeDataDirectReader::new(
            &[0, 0],
            &[],
            &[],
            None,
            FailArgSource::Slice(&[]),
            None,
            &NullAllocator,
        );
        let _ = reader.load_next_value_of_type(majit_ir::Type::Void);
    }

    #[test]
    fn rd_virtual_keeps_const_tag_until_direct_reader_decode() {
        let _test_gil = crate::test_gil();
        // resume.py keeps AbstractVirtualInfo.fieldnums tagged and
        // calls decoder.setfield(..., num, ...). In particular it does not
        // copy ConstPtr.value out of rd_consts before allocate(), because that
        // allocation may collect and forward rd_consts.
        let tagged = tag(TAG_CONST_OFFSET, TAGCONST).unwrap();
        let rd = majit_ir::RdVirtualInfo::VRawSliceInfo {
            offset: 0,
            fieldnums: vec![tagged],
        };
        let mut consts = vec![majit_ir::Const::from_gcref(majit_ir::GcRef(0x1000))];
        let virtual_info = virtual_info_from_rd(&rd);
        let VirtualInfo::VRawSlice { parent, .. } = virtual_info else {
            panic!("expected VRawSlice");
        };
        assert_eq!(parent, ResumeValueSource::Tagged(tagged));

        // Model the root walker forwarding rd_consts during the allocation
        // window. The later field decode must observe the new pointer.
        consts[0] = majit_ir::Const::from_gcref(majit_ir::GcRef(0x2000));
        let mut reader = ResumeDataDirectReader::new(
            &[0, 0],
            &consts,
            &[],
            None,
            FailArgSource::Slice(&[]),
            None,
            &NullAllocator,
        );
        assert_eq!(reader.decode_field_source(&parent), 0x2000);
    }

    #[test]
    fn rd_virtual_normalizes_numbering_sentinels_before_decode() {
        let _test_gil = crate::test_gil();
        assert_eq!(
            rd_virtual_field_source(UNINITIALIZED_TAG),
            ResumeValueSource::Uninitialized
        );
        assert_eq!(
            rd_virtual_field_source(UNASSIGNED),
            ResumeValueSource::Unavailable
        );
        assert_eq!(
            rd_virtual_field_source(UNASSIGNEDVIRTUAL),
            ResumeValueSource::Unavailable
        );
    }

    /// The TAGCONST field is 14 signed bits, so pool index 8192 is the first
    /// one it cannot name. Minting through `tag` makes that index an error;
    /// the shift-and-cast it replaced produced `-8192`, a tag that reads back
    /// as a *different* pool slot with no diagnostic anywhere.
    #[test]
    fn a_const_pool_past_the_tag_field_gives_up_instead_of_wrapping() {
        let _test_gil = crate::test_gil();
        let mut memo = ResumeDataLoopMemo::new();
        // Floats never take the inline encoding, so each one is a pool entry.
        for i in 0..8192 {
            let tagged = memo
                .getconst_float(i as i64)
                .expect("index 0..8191 fits the 14-bit field");
            assert_eq!(untag(tagged), (i, TAGCONST));
        }
        assert_eq!(memo.consts().len(), 8192);

        // The whole getconst family gives up once the pool is full, and none
        // of them leaves a half-written entry behind: `newconst` mints the
        // tag before it pushes.
        assert!(memo.getconst_float(0).is_err());
        assert!(memo.getconst_ref(0x1234).is_err());
        assert!(memo.getconst_int(1 << 40).is_err());
        assert!(
            memo.getconst(2.5f64.to_bits() as i64, majit_ir::Type::Float)
                .is_err()
        );
        assert_eq!(memo.consts().len(), 8192);

        // A wrapped tag would have been silently accepted: it stays in i16
        // range and untags to a live pool slot that holds someone else's
        // constant.
        let wrapped = ((8192i32 << 2) | TAGCONST as i32) as i16;
        assert_eq!(untag(wrapped), (-8192, TAGCONST));
    }
}

// resume.py AbstractResumeDataReader
// resume.py ResumeDataDirectReader
//
// Direct reader that decodes resume data and fills blackhole
// interpreter registers with concrete values from the deadframe.

use crate::blackhole::BlackholeInterpreter;
use crate::resumecode::Reader;

/// RPython virtualref_info interface for resume data consumption.
///
/// Corresponds to `metainterp_sd.virtualref_info` (VirtualRefInfo).
pub trait VRefInfo {
    /// resume.py:1397 vrefinfo.continue_tracing(vref, virtual)
    fn continue_tracing(&self, vref: i64, virtual_ref: i64);
}

/// RPython virtualizable_info interface for resume data consumption.
///
/// Corresponds to `jitdriver_sd.virtualizable_info` (VirtualizableInfo).
pub trait VirtualizableInfo {
    /// resume.py:1406 vinfo.get_total_size(virtualizable)
    fn get_total_size(&self, virtualizable: i64) -> usize;

    /// resume.py:1407 vinfo.reset_token_gcref(virtualizable)
    fn reset_token_gcref(&self, virtualizable: i64);

    /// pyre: register virtualizable-owned Ref buffers for the resume
    /// construction window. RPython keeps the virtualizable object and its
    /// array fields GC-traced while `blackhole_from_resumedata` fills frames.
    fn push_resume_ref_roots(&self, _virtualizable: i64) {}

    /// pyre: register virtualizable-owned Ref buffers for any virtualizable
    /// object already present in a blackhole Ref register bank.
    fn push_resume_ref_roots_for_value(&self, _value: i64) {}

    /// False for a state-field machine with no heap `vable_token`.
    /// `consume_one_section` asks once so it can skip the per-ref dyn call.
    fn has_vable_token(&self) -> bool {
        false
    }

    /// pyre: register virtualizable-owned Ref buffers for any virtualizable
    /// object already present in a blackhole Ref register bank.
    fn push_resume_ref_roots_for_registers(&self, registers_r: &[i64]) {
        for &value in registers_r {
            self.push_resume_ref_roots_for_value(value);
        }
    }

    fn push_resume_ref_roots_for_registers_skipping(&self, registers_r: &[i64], skip: i64) {
        for &value in registers_r {
            if value != skip {
                self.push_resume_ref_roots_for_value(value);
            }
        }
    }

    /// resume.py:1408 vinfo.write_from_resume_data_partial(virtualizable, self)
    ///
    /// Read fields from the resume reader and write them into the virtualizable.
    fn write_from_resume_data_partial(
        &self,
        virtualizable: i64,
        reader: &mut ResumeDataDirectReader,
    );
}

/// RPython greenfield_info interface for resume data consumption.
///
/// Corresponds to `jitdriver_sd.greenfield_info`.
pub trait GreenfieldInfo {}

/// resume.py ResumeDataDirectReader
///
/// Reads encoded resume data (rd_numb) and fills blackhole interpreter
/// resume.py AbstractVirtualCache / get_VirtualCache_class
///
/// ```text
/// class AbstractVirtualCache(object):
///     pass
///
/// def get_VirtualCache_class(suffix):
///     class VirtualCache(AbstractVirtualCache):
///         def __init__(self, virtuals_ptr_cache, virtuals_int_cache):
///             self.virtuals_ptr_cache = virtuals_ptr_cache
///             self.virtuals_int_cache = virtuals_int_cache
///
///         def get_ptr(self, i):  return self.virtuals_ptr_cache[i]
///         def get_int(self, i):  return self.virtuals_int_cache[i]
///         def set_ptr(self, i, v): self.virtuals_ptr_cache[i] = v
///         def set_int(self, i, v): self.virtuals_int_cache[i] = v
/// ```
///
/// RPython generates two flavours of this class — one for
/// `ResumeDataDirectReader` (raw `i64` slots) and one for the future
/// `ResumeDataBoxReader` (boxed). majit only emits the direct flavour at
/// runtime, so a single struct backs both.
#[derive(Default)]
pub struct VirtualCache {
    pub virtuals_ptr_cache: Vec<i64>,
    pub virtuals_int_cache: Vec<i64>,
}

impl VirtualCache {
    pub fn new() -> Self {
        VirtualCache::default()
    }

    /// resume.py __init__
    pub fn from_caches(virtuals_ptr_cache: Vec<i64>, virtuals_int_cache: Vec<i64>) -> Self {
        VirtualCache {
            virtuals_ptr_cache,
            virtuals_int_cache,
        }
    }

    /// resume.py get_ptr
    #[inline]
    pub fn get_ptr(&self, i: usize) -> i64 {
        self.virtuals_ptr_cache[i]
    }

    /// resume.py get_int
    #[inline]
    pub fn get_int(&self, i: usize) -> i64 {
        self.virtuals_int_cache[i]
    }

    /// resume.py set_ptr
    #[inline]
    pub fn set_ptr(&mut self, i: usize, v: i64) {
        self.virtuals_ptr_cache[i] = v;
    }

    /// resume.py set_int
    #[inline]
    pub fn set_int(&mut self, i: usize, v: i64) {
        self.virtuals_int_cache[i] = v;
    }

    /// `len(self.virtuals_ptr_cache)` — both halves stay the same length.
    pub fn len(&self) -> usize {
        self.virtuals_ptr_cache.len()
    }

    pub fn is_empty(&self) -> bool {
        self.virtuals_ptr_cache.is_empty()
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResumeDecodeCall {
    Ref(i16),
    Int(i16),
    Float(i16),
}

/// registers directly from the deadframe's fail_args values.
///
/// Combines AbstractResumeDataReader (resume.py) mixin with
/// ResumeDataDirectReader (resume.py) concrete class.
pub struct ResumeDataDirectReader<'a> {
    // AbstractResumeDataReader fields (resume.py)
    /// resume.py resumecodereader
    pub resumecodereader: Reader<'a>,
    /// resume.py:919 items_resume_section — total items in resume section
    pub items_resume_section: i32,
    /// resume.py count — number of failargs
    pub count: i32,
    /// resume.py:922 consts — constant pool from rd_consts.
    ///
    /// RPython stores `list[Const]` where each `Const` carries its own type
    /// (history.py ConstInt / :261 ConstFloat / :307 ConstPtr). In the
    /// Rust port we represent each entry as `(raw_i64, Type)` so that
    /// `ConstPtr.getref_base()` parity (returning a GC-tracked pointer) can
    /// be surfaced to the minor-collection root walker — see
    /// `walk_rd_consts_refs` on `MetaInterp`. Raw `Vec<i64>` hid the
    /// Ref-typed entries from the GC and caused nursery use-after-free in
    /// TAGCONST decode paths (resume.py decode_int / :1566 decode_ref /
    /// :1578 decode_float).
    pub consts: &'a [majit_ir::Const],

    // ResumeDataDirectReader fields (resume.py)
    /// resume.py `ResumeDataDirectReader.deadframe` — the jitframe GCREF
    /// `cpu.get_int_value(self.deadframe, num)` / `get_ref_value` load.
    /// Zero means the test-only dense-slice arm (`FailArgSource::Slice`).
    /// A `FailArgSource::JitFrame` arm also holds `deadframe_owner`; TAGBOX
    /// loads reread that slot (`live_deadframe`).
    pub deadframe: i64,
    /// `FailArgSource::from_held_root`: the `DeadFrame` owner slot
    /// `compile.py` `ResumeGuardDescr.handle_fail` keeps for
    /// `resume.py` `blackhole_from_resumedata`. None on Slice / Libc.
    deadframe_owner: Option<&'a ShadowRoot>,
    /// `llmodel.py _decode_pos`: `descr.rd_locs` already fetched off the
    /// failing guard. Empty on the Slice arm (identity index).
    deadframe_rd_locs: &'a [u16],
    /// Dense fail-arg list used only when `deadframe` is 0.
    deadframe_slice: &'a [i64],
    /// GC jitframe. When `deadframe_owner` is set, that owner slot is
    /// the only root for the jitframe; bind does not push a copy.
    deadframe_on_heap: bool,
    deadframe_roots: Option<majit_gc::shadow_stack::ResumeRefRootsDepthGuard>,
    // resume.py:1358 resume_after_guard_not_forced
    //   0: not a GUARD_NOT_FORCED
    //   1: in handle_async_forcing
    //   2: resuming from the GUARD_NOT_FORCED
    pub resume_after_guard_not_forced: u8,

    // resume.py:909 rd_virtuals
    rd_virtuals: Option<&'a [VirtualInfo]>,

    /// resume.py:910 virtuals_cache — lazy-allocated virtual objects.
    /// Wraps both the ptr and int half so callers go through the RPython
    /// `VirtualCache` API (`get_ptr`/`set_ptr`/`get_int`/`set_int`).
    pub virtuals_cache: VirtualCache,

    virtualizable_root_base_depth: Option<usize>,

    /// resume.py:1367 — CPU allocation backend.
    /// RPython uses self.cpu (from metainterp_sd.cpu) for allocate_with_vtable etc.
    allocator: &'a dyn BlackholeAllocator,

    /// resume.py `self.callinfocollection = metainterp_sd.callinfocollection`:
    /// the helpers `concat_strings` / `slice_string` call and the
    /// calldescr `allocate_raw_buffer` uses. Held directly for the same
    /// reason as `all_liveness`.
    callinfocollection: Option<&'a majit_ir::CallInfoCollection>,

    /// resume.py `self.metainterp_sd.liveness_info` — shared
    /// packed `all_liveness` buffer used by `_prepare_next_section` /
    /// `enumerate_vars`. RPython reaches it through `self.metainterp_sd`;
    /// pyre holds the slice directly because `ResumeDataDirectReader`
    /// lives outside the `MetaInterpStaticData` ownership graph.
    pub all_liveness: &'a [u8],

    /// resume.py: virtualizable pointer read by consume_vable_info.
    /// Stored so the caller (blackhole_from_resumedata) can access it
    /// after consume_vref_and_vable completes.
    pub virtualizable_ptr: i64,

    /// Test-only log of `decode_ref` / `decode_int` / `decode_float` calls.
    #[cfg(test)]
    decode_calls: Vec<ResumeDecodeCall>,
}

/// Holds `&mut ResumeDataDirectReader` while `Reader.code` (and, on the
/// Slice/Libc path, `self.deadframe`) are resume GCREF roots. `resume.py`
/// `ResumeDataDirectReader.__init__` traces those fields; the borrow
/// keeps the reader from moving while the collector can rewrite them
/// in place. A `FailArgSource::JitFrame` jitframe is the `DeadFrame`
/// owner slot, not a resume-ref copy.
#[must_use]
pub struct DeadframeRootGuard<'r, 'a> {
    reader: &'r mut ResumeDataDirectReader<'a>,
}

impl Drop for DeadframeRootGuard<'_, '_> {
    fn drop(&mut self) {
        self.reader.deadframe_roots.take();
    }
}

impl<'a> Deref for DeadframeRootGuard<'_, 'a> {
    type Target = ResumeDataDirectReader<'a>;

    fn deref(&self) -> &Self::Target {
        self.reader
    }
}

impl<'a> DerefMut for DeadframeRootGuard<'_, 'a> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.reader
    }
}

/// resume.py:1433-1456 CPU allocation interface for virtual materialization.
///
/// ResumeDataDirectReader calls these methods when TAGVIRTUAL values
/// need to be lazily allocated during decode_ref/decode_int.
pub trait BlackholeAllocator {
    /// resume.py allocate_with_vtable(known_class, descr) →
    ///   exec_new_with_vtable(self.cpu, descr)
    fn allocate_with_vtable(&self, descr: &majit_ir::DescrRef, vtable: usize) -> i64 {
        let _ = (descr, vtable);
        0
    }
    /// resume.py:1442 cpu.bh_new(typedescr)
    fn bh_new(&self, typedescr: &majit_ir::DescrRef) -> i64 {
        let _ = typedescr;
        0
    }
    /// resume.py:1446 cpu.bh_new_array_clear(length, arraydescr)
    fn bh_new_array_clear(&self, length: usize, arraydescr: &majit_ir::DescrRef) -> i64 {
        let _ = (length, arraydescr);
        0
    }
    /// resume.py:1447 cpu.bh_new_array(length, arraydescr)
    fn bh_new_array(&self, length: usize, arraydescr: &majit_ir::DescrRef) -> i64 {
        let _ = (length, arraydescr);
        0
    }
    /// resume.py:1533 cpu.bh_setarrayitem_gc_i(array, i, value, arraydescr)
    fn bh_setarrayitem_gc_i(
        &self,
        array: i64,
        index: usize,
        value: i64,
        descr: &majit_ir::DescrRef,
    ) {
        let _ = (array, index, value, descr);
    }
    /// resume.py:1537 cpu.bh_setarrayitem_gc_r(array, i, value, arraydescr)
    fn bh_setarrayitem_gc_r(
        &self,
        array: i64,
        index: usize,
        value: i64,
        descr: &majit_ir::DescrRef,
    ) {
        let _ = (array, index, value, descr);
    }
    /// resume.py:1541 cpu.bh_setarrayitem_gc_f(array, i, value, arraydescr)
    fn bh_setarrayitem_gc_f(
        &self,
        array: i64,
        index: usize,
        value: i64,
        descr: &majit_ir::DescrRef,
    ) {
        let _ = (array, index, value, descr);
    }
    /// resume.py setinteriorfield(index, array, fieldnum, descr)
    /// RPython passes the live descr object; backend reads offset/size/type from it.
    fn bh_setinteriorfield_gc_i(
        &self,
        array: i64,
        index: usize,
        value: i64,
        descr: &majit_ir::DescrRef,
    ) {
        let _ = (array, index, value, descr);
    }
    fn bh_setinteriorfield_gc_r(
        &self,
        array: i64,
        index: usize,
        value: i64,
        descr: &majit_ir::DescrRef,
    ) {
        let _ = (array, index, value, descr);
    }
    fn bh_setinteriorfield_gc_f(
        &self,
        array: i64,
        index: usize,
        value: i64,
        descr: &majit_ir::DescrRef,
    ) {
        let _ = (array, index, value, descr);
    }
    /// resume.py allocate_string(length) → cpu.bh_newstr(length)
    fn bh_newstr(&self, length: usize) -> i64 {
        let _ = length;
        0
    }
    /// resume.py string_setitem(str, index, charnum) →
    /// cpu.bh_strsetitem(str, index, char) — `char` is the decoded
    /// integer from the tagged `charnum`.
    fn bh_strsetitem(&self, string: i64, index: usize, char: i64) {
        let _ = (string, index, char);
    }
    /// resume.py allocate_unicode(length) →
    /// cpu.bh_newunicode(length)
    fn bh_newunicode(&self, length: usize) -> i64 {
        let _ = length;
        0
    }
    /// resume.py unicode_setitem(str, index, charnum) →
    /// cpu.bh_unicodesetitem(str, index, char)
    fn bh_unicodesetitem(&self, string: i64, index: usize, char: i64) {
        let _ = (string, index, char);
    }
    /// `cpu.bh_call_i(func, args_i, None, None, calldescr)`, which
    /// resume.py `allocate_raw_buffer` runs on the
    /// `OS_RAW_MALLOC_VARSIZE_CHAR` calldescr. The default dispatches
    /// through the calldescr's ABI (`llmodel.py` call stub).
    fn bh_call_i(&self, func: i64, args_i: &[i64], calldescr: &majit_ir::DescrRef) -> i64 {
        let cd = calldescr
            .as_call_descr()
            .expect("bh_call_i: calldescr must be a CallDescr");
        crate::executor::do_call_positional(cd, func, args_i)
    }
    /// resume.py:1547 cpu.bh_raw_store_f(buffer, offset, value, descr) —
    /// float raw store dispatched from setrawbuffer_item when
    /// `descr.is_array_of_floats()`.  `offset` mirrors
    /// `RawBuffer.offsets[i]` and is signed (rawbuffer.py).
    fn bh_raw_store_f(&self, buffer: i64, offset: i64, value: i64, descr: &majit_ir::DescrRef) {
        let _ = (buffer, offset, value, descr);
    }
    /// resume.py:1550 cpu.bh_raw_store_i(buffer, offset, value, descr) —
    /// integer raw store dispatched from setrawbuffer_item (default
    /// branch — descr is not an array of pointers / floats).
    fn bh_raw_store_i(&self, buffer: i64, offset: i64, value: i64, descr: &majit_ir::DescrRef) {
        let _ = (buffer, offset, value, descr);
    }
    /// `resume.py:1517 cpu.bh_setfield_gc_i(struct, value, descr)` —
    /// integer setfield dispatched from `resume.py setfield`.
    fn bh_setfield_gc_i(&self, struct_ptr: i64, value: i64, descr_info: &majit_ir::FieldDescrInfo) {
        let _ = (struct_ptr, value, descr_info);
    }
    /// `resume.py:1512 cpu.bh_setfield_gc_r(struct, value, descr)` —
    /// pointer setfield dispatched when `descr.is_pointer_field()`.
    fn bh_setfield_gc_r(&self, struct_ptr: i64, value: i64, descr_info: &majit_ir::FieldDescrInfo) {
        let _ = (struct_ptr, value, descr_info);
    }
    /// `resume.py:1515 cpu.bh_setfield_gc_f(struct, value, descr)` —
    /// float setfield dispatched when `descr.is_float_field()`.
    fn bh_setfield_gc_f(&self, struct_ptr: i64, value: i64, descr_info: &majit_ir::FieldDescrInfo) {
        let _ = (struct_ptr, value, descr_info);
    }
    /// Pyre-specific: box a raw int to a PyObject ref.
    ///
    /// RPython equivalent: cpu.get_ref_value always returns GCREF because
    /// the jitframe stores typed values. Pyre's deadframe is untyped i64;
    /// when a slot typed as Int is read through decode_ref, this method
    /// wraps it into a valid GCREF (W_IntObject).
    fn box_int(&self, value: i64) -> i64 {
        value // default: return raw value (override in pyre allocator)
    }
    /// Pyre-specific: box raw float bits to a PyObject ref.
    fn box_float(&self, value: i64) -> i64 {
        value
    }
}

/// Default no-op allocator.
pub struct NullAllocator;
impl BlackholeAllocator for NullAllocator {}

/// `cpu.bh_setfield_gc_*` / `cpu.bh_setarrayitem_gc_*` (`llmodel.py`).
///
/// The applying reader records a deferred store *and* writes it. A
/// frontend that has no object-model override still owes those writes
/// — otherwise `start_bridge_tracing` marks the replay incomplete and
/// every pending field declines to the blackhole.
pub struct LlmodelBlackholeAllocator;

/// `cpu.bh_new` / `bh_new_array` (`llmodel.py`): `_bh_malloc` →
/// `do_malloc_fixedsize_clear` when a GC owns the heap, otherwise a zeroed
/// raw block. A GC that is installed but cannot satisfy the request returns
/// 0 rather than a raw pointer the collector will not trace.
///
/// The nursery birth may run a minor collection first. Every resume caller
/// stores the result into its rooted `virtuals_ptr_cache` slot before the
/// next allocation and re-reads it from there after each nested decode.
fn llmodel_alloc(type_id: u32, size: usize) -> i64 {
    let size = size.max(1);
    // Same order as `BC_NEW_ARRAY`: typed allocator, then the published
    // hook (`GcLLDescr_boehm.malloc_fixedsize`), then the raw allocator.
    // `GC_malloc` is zero-filled; do not clear the hook's block again.
    // The nursery is not (`malloc_zero_filled = False`), so clear it here.
    let gc = majit_gc::alloc_nursery_collecting_typed(type_id, size);
    if gc.0 != 0 {
        unsafe { std::ptr::write_bytes(gc.0 as *mut u8, 0, size) };
        return gc.0 as i64;
    }
    let malloc_addr = majit_gc::malloc_fixedsize_addr();
    if malloc_addr != 0 {
        let malloc: extern "C" fn(usize) -> *mut u8 = unsafe { std::mem::transmute(malloc_addr) };
        let ptr = malloc(size);
        if ptr.is_null() {
            return 0;
        }
        return ptr as i64;
    }
    if majit_gc::gc_allocator_installed() {
        return 0;
    }
    let mut block = vec![0u8; size].into_boxed_slice();
    let ptr = block.as_mut_ptr();
    std::mem::forget(block);
    ptr as i64
}

/// Byte offset of `chars` in the low-level STR and UNICODE (`hash`,
/// `length`, `chars`), as the backends' `bh_strsetitem` use it.
const LOWLEVEL_STRING_CHARS_OFFSET: usize = 2 * std::mem::size_of::<usize>();

/// `gc_ll_descr.gc_malloc_str` / `gc_malloc_unicode`: a varsize birth of the
/// published low-level string type with `length` stamped at
/// `BUILTIN_STRING_LEN_OFFSET`. A GC that owns the heap needs the type id;
/// without one the zeroed raw block of `llmodel_alloc` is the string.
/// gc.py `malloc_array` returns null when
/// `ovfcheck(basesize + ovfcheck(itemsize * num_elem))` overflows.
fn llmodel_alloc_lowlevel_string(
    type_id: u32,
    base_size: usize,
    item_size: usize,
    length: usize,
) -> i64 {
    assert!(
        type_id != 0 || !majit_gc::gc_allocator_installed(),
        "llmodel bh_newstr/bh_newunicode: the low-level string type is unpublished"
    );
    let Some(size) = item_size
        .checked_mul(length)
        .and_then(|items| base_size.checked_add(items))
    else {
        return 0;
    };
    let ptr = llmodel_alloc(type_id, size);
    if ptr != 0 {
        unsafe {
            majit_backend::llmodel::write_int_at_mem(
                ptr as usize,
                majit_backend::BUILTIN_STRING_LEN_OFFSET,
                std::mem::size_of::<usize>(),
                length as i64,
                false,
            );
        }
    }
    ptr
}

/// descr.py `unpack_interiorfielddescr`: `(ofs, itemsize, fieldsize)`
/// with `ofs = arraydescr.basesize + fielddescr.offset`. The store then
/// adds `itemindex * itemsize` (`llmodel.py bh_setinteriorfield_gc_*`).
fn unpack_interiorfielddescr(descr: &majit_ir::DescrRef) -> Option<(usize, usize, usize)> {
    let ifd = descr.as_interior_field_descr()?;
    let ad = ifd.array_descr();
    let fd = ifd.field_descr();
    Some((
        ad.base_size().wrapping_add(fd.offset()),
        ad.item_size(),
        fd.field_size(),
    ))
}

impl BlackholeAllocator for LlmodelBlackholeAllocator {
    fn allocate_with_vtable(&self, descr: &majit_ir::DescrRef, vtable: usize) -> i64 {
        let Some(sd) = descr.as_size_descr() else {
            return 0;
        };
        let ptr = llmodel_alloc(sd.type_id(), sd.size());
        if ptr != 0 && vtable != 0 {
            unsafe {
                majit_backend::llmodel::write_ref_at_mem(ptr as usize, 0, vtable, false);
            }
        }
        ptr
    }

    fn bh_new(&self, typedescr: &majit_ir::DescrRef) -> i64 {
        let Some(sd) = typedescr.as_size_descr() else {
            return 0;
        };
        llmodel_alloc(sd.type_id(), sd.size())
    }

    fn bh_new_array(&self, length: usize, arraydescr: &majit_ir::DescrRef) -> i64 {
        let Some(ad) = arraydescr.as_array_descr() else {
            return 0;
        };
        let size = ad
            .base_size()
            .saturating_add(length.saturating_mul(ad.item_size()));
        let ptr = llmodel_alloc(ad.type_id(), size);
        if ptr != 0
            && let Some(ld) = ad.len_descr()
        {
            // `llmodel.py bh_new_array` → `gc_malloc_array` writes
            // `length` at `arraydescr.lendescr`. Dynasm does the same
            // via `dynasm_alloc_oldgen_varsize_typed_and_set_len`.
            unsafe {
                majit_backend::llmodel::write_int_at_mem(
                    ptr as usize,
                    ld.offset(),
                    ld.field_size(),
                    length as i64,
                    ld.store_is_release(),
                );
            }
        }
        ptr
    }

    fn bh_new_array_clear(&self, length: usize, arraydescr: &majit_ir::DescrRef) -> i64 {
        self.bh_new_array(length, arraydescr)
    }

    /// `llmodel.py bh_newstr` → `gc_ll_descr.gc_malloc_str(length)`.
    fn bh_newstr(&self, length: usize) -> i64 {
        llmodel_alloc_lowlevel_string(
            majit_gc::lowlevel_str_type_id(),
            majit_backend::BUILTIN_STR_TOKEN_BASE_SIZE,
            1,
            length,
        )
    }

    /// `llmodel.py bh_strsetitem`: `s.chars[index] = chr(newvalue)`.
    fn bh_strsetitem(&self, string: i64, index: usize, char: i64) {
        let char = majit_backend::checked_str_char(char);
        unsafe {
            majit_backend::llmodel::write_int_at_mem(
                string as usize,
                LOWLEVEL_STRING_CHARS_OFFSET + index,
                1,
                i64::from(char),
                false,
            );
        }
    }

    /// `llmodel.py bh_newunicode` → `gc_ll_descr.gc_malloc_unicode(length)`.
    fn bh_newunicode(&self, length: usize) -> i64 {
        llmodel_alloc_lowlevel_string(
            majit_gc::lowlevel_unicode_type_id(),
            LOWLEVEL_STRING_CHARS_OFFSET,
            4,
            length,
        )
    }

    /// `llmodel.py bh_unicodesetitem`: `u.chars[index] = unichr(newvalue)`.
    fn bh_unicodesetitem(&self, string: i64, index: usize, char: i64) {
        let char = majit_backend::checked_unicode_char(char);
        unsafe {
            majit_backend::llmodel::write_int_at_mem(
                string as usize,
                LOWLEVEL_STRING_CHARS_OFFSET + 4 * index,
                4,
                i64::from(char),
                false,
            );
        }
    }

    /// `llmodel.py bh_raw_store_i`: `ofs, size, sign =
    /// unpack_arraydescr_size(descr)`, `assert ofs == 0`, then
    /// `write_int_at_mem(addr, offset, size, newvalue)`.
    fn bh_raw_store_i(&self, buffer: i64, offset: i64, value: i64, descr: &majit_ir::DescrRef) {
        let ad = descr
            .as_array_descr()
            .expect("llmodel.py bh_raw_store_i requires an ArrayDescr");
        assert_eq!(
            ad.base_size(),
            0,
            "bh_raw_store_i requires a lengthless raw array"
        );
        unsafe {
            majit_backend::llmodel::write_int_at_mem(
                buffer as usize,
                offset as usize,
                ad.item_size(),
                value,
                false,
            );
        }
    }

    /// `llmodel.py bh_raw_store_f`: `write_float_at_mem(addr, offset, newvalue)`.
    fn bh_raw_store_f(&self, buffer: i64, offset: i64, value: i64, _descr: &majit_ir::DescrRef) {
        unsafe {
            majit_backend::llmodel::write_float_at_mem(
                buffer as usize,
                offset as usize,
                f64::from_bits(value as u64),
            );
        }
    }

    fn bh_setfield_gc_i(&self, struct_ptr: i64, value: i64, descr_info: &majit_ir::FieldDescrInfo) {
        if struct_ptr == 0 {
            return;
        }
        unsafe {
            majit_backend::llmodel::write_int_at_mem(
                struct_ptr as usize,
                descr_info.offset,
                descr_info.field_size,
                value,
                false,
            );
        }
    }

    fn bh_setfield_gc_r(&self, struct_ptr: i64, value: i64, descr_info: &majit_ir::FieldDescrInfo) {
        if struct_ptr == 0 {
            return;
        }
        // Barrier first: `gc_write_barrier` must run before the store so
        // a concurrent minor cannot miss the young referent.
        majit_gc::gc_write_barrier(majit_ir::GcRef(struct_ptr as usize));
        unsafe {
            majit_backend::llmodel::write_ref_at_mem(
                struct_ptr as usize,
                descr_info.offset,
                value as usize,
                false,
            );
        }
    }

    fn bh_setfield_gc_f(&self, struct_ptr: i64, value: i64, descr_info: &majit_ir::FieldDescrInfo) {
        if struct_ptr == 0 {
            return;
        }
        unsafe {
            majit_backend::llmodel::write_float_at_mem(
                struct_ptr as usize,
                descr_info.offset,
                f64::from_bits(value as u64),
            );
        }
    }

    fn bh_setarrayitem_gc_i(
        &self,
        array: i64,
        index: usize,
        value: i64,
        descr: &majit_ir::DescrRef,
    ) {
        let Some(ad) = descr.as_array_descr() else {
            return;
        };
        let ofs = ad
            .base_size()
            .wrapping_add(index.wrapping_mul(ad.item_size()));
        unsafe {
            majit_backend::llmodel::write_int_at_mem(
                array as usize,
                ofs,
                ad.item_size(),
                value,
                false,
            );
        }
    }

    fn bh_setarrayitem_gc_r(
        &self,
        array: i64,
        index: usize,
        value: i64,
        descr: &majit_ir::DescrRef,
    ) {
        let Some(ad) = descr.as_array_descr() else {
            return;
        };
        let ofs = ad
            .base_size()
            .wrapping_add(index.wrapping_mul(ad.item_size()));
        majit_gc::gc_write_barrier(majit_ir::GcRef(array as usize));
        unsafe {
            majit_backend::llmodel::write_ref_at_mem(array as usize, ofs, value as usize, false);
        }
    }

    fn bh_setarrayitem_gc_f(
        &self,
        array: i64,
        index: usize,
        value: i64,
        descr: &majit_ir::DescrRef,
    ) {
        let Some(ad) = descr.as_array_descr() else {
            return;
        };
        let ofs = ad
            .base_size()
            .wrapping_add(index.wrapping_mul(ad.item_size()));
        unsafe {
            majit_backend::llmodel::write_float_at_mem(
                array as usize,
                ofs,
                f64::from_bits(value as u64),
            );
        }
    }

    fn bh_setinteriorfield_gc_i(
        &self,
        array: i64,
        index: usize,
        value: i64,
        descr: &majit_ir::DescrRef,
    ) {
        // llmodel.py AbstractLLCPU.bh_setinteriorfield_gc_i:
        // unpack_arraydescr_size + unpack_fielddescr_size, then
        // ofs += itemindex * itemsize + field_offset.
        let Some((ofs, itemsize, fieldsize)) = unpack_interiorfielddescr(descr) else {
            return;
        };
        let ofs = ofs.wrapping_add(index.wrapping_mul(itemsize));
        let release = descr
            .as_interior_field_descr()
            .is_some_and(|ifd| ifd.field_descr().store_is_release());
        unsafe {
            majit_backend::llmodel::write_int_at_mem(
                array as usize,
                ofs,
                fieldsize,
                value,
                release,
            );
        }
    }

    fn bh_setinteriorfield_gc_r(
        &self,
        array: i64,
        index: usize,
        value: i64,
        descr: &majit_ir::DescrRef,
    ) {
        // llmodel.py AbstractLLCPU.bh_setinteriorfield_gc_r:
        // ofs = basesize + itemindex * itemsize + fielddescr.offset.
        let Some((ofs, itemsize, _)) = unpack_interiorfielddescr(descr) else {
            return;
        };
        let ofs = ofs.wrapping_add(index.wrapping_mul(itemsize));
        // Barrier first: same as `bh_setarrayitem_gc_r` on this allocator.
        majit_gc::gc_write_barrier(majit_ir::GcRef(array as usize));
        let release = descr
            .as_interior_field_descr()
            .is_some_and(|ifd| ifd.field_descr().store_is_release());
        unsafe {
            majit_backend::llmodel::write_ref_at_mem(array as usize, ofs, value as usize, release);
        }
    }

    fn bh_setinteriorfield_gc_f(
        &self,
        array: i64,
        index: usize,
        value: i64,
        descr: &majit_ir::DescrRef,
    ) {
        // llmodel.py AbstractLLCPU.bh_setinteriorfield_gc_f:
        // ofs = basesize + itemindex * itemsize + fielddescr.offset.
        let Some((ofs, itemsize, _)) = unpack_interiorfielddescr(descr) else {
            return;
        };
        let ofs = ofs.wrapping_add(index.wrapping_mul(itemsize));
        unsafe {
            majit_backend::llmodel::write_float_at_mem(
                array as usize,
                ofs,
                f64::from_bits(value as u64),
            );
        }
    }
}

#[cfg(test)]
mod llmodel_interiorfield_tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn llmodel_allocator_setinteriorfield_writes_memory() {
        let _test_gil = crate::test_gil();
        let allocator = LlmodelBlackholeAllocator;
        let arr = Arc::new(majit_ir::descr::SimpleArrayDescr::with_flag(
            0,
            16,
            24,
            0,
            majit_ir::Type::Int,
            majit_ir::ArrayFlag::Struct,
        ));
        let int_fd: Arc<dyn majit_ir::FieldDescr> = Arc::new(majit_ir::SimpleFieldDescr::new(
            0,
            0,
            8,
            majit_ir::Type::Int,
            false,
        ));
        let ref_fd: Arc<dyn majit_ir::FieldDescr> = Arc::new(majit_ir::SimpleFieldDescr::new(
            1,
            8,
            8,
            majit_ir::Type::Ref,
            false,
        ));
        let float_fd: Arc<dyn majit_ir::FieldDescr> = Arc::new(majit_ir::SimpleFieldDescr::new(
            2,
            16,
            8,
            majit_ir::Type::Float,
            false,
        ));
        let int_d: majit_ir::DescrRef = Arc::new(majit_ir::descr::SimpleInteriorFieldDescr::new(
            0,
            arr.clone(),
            int_fd,
        ));
        let ref_d: majit_ir::DescrRef = Arc::new(majit_ir::descr::SimpleInteriorFieldDescr::new(
            1,
            arr.clone(),
            ref_fd,
        ));
        let float_d: majit_ir::DescrRef = Arc::new(majit_ir::descr::SimpleInteriorFieldDescr::new(
            2,
            arr.clone(),
            float_fd,
        ));
        let arraydescr: majit_ir::DescrRef = arr;
        let ptr = allocator.bh_new_array_clear(1, &arraydescr);
        assert_ne!(ptr, 0);
        allocator.bh_setinteriorfield_gc_i(ptr, 0, 7, &int_d);
        allocator.bh_setinteriorfield_gc_r(ptr, 0, 0xBEEF, &ref_d);
        allocator.bh_setinteriorfield_gc_f(ptr, 0, 1.5f64.to_bits() as i64, &float_d);
        let base = ptr as usize;
        unsafe {
            assert_eq!((base.wrapping_add(16) as *const i64).read_unaligned(), 7);
            assert_eq!(
                (base.wrapping_add(24) as *const usize).read_unaligned(),
                0xBEEF
            );
            assert_eq!((base.wrapping_add(32) as *const f64).read_unaligned(), 1.5);
        }
    }

    /// `llmodel.py bh_newstr` / `bh_strsetitem` and the unicode pair build a
    /// real low-level string: `length` stamped, `chars` written.
    #[test]
    fn llmodel_allocator_builds_lowlevel_strings() {
        let _test_gil = crate::test_gil();
        let allocator = LlmodelBlackholeAllocator;
        let word = std::mem::size_of::<usize>();
        let s = allocator.bh_newstr(3);
        assert_ne!(s, 0);
        for (i, c) in b"abc".iter().enumerate() {
            allocator.bh_strsetitem(s, i, i64::from(*c));
        }
        let u = allocator.bh_newunicode(2);
        assert_ne!(u, 0);
        allocator.bh_unicodesetitem(u, 0, 0x3b1);
        allocator.bh_unicodesetitem(u, 1, 0x1f600);
        unsafe {
            let s = s as usize;
            assert_eq!(((s + word) as *const usize).read_unaligned(), 3);
            let chars = std::slice::from_raw_parts((s + 2 * word) as *const u8, 3);
            assert_eq!(chars, b"abc");
            let u = u as usize;
            assert_eq!(((u + word) as *const usize).read_unaligned(), 2);
            assert_eq!(((u + 2 * word) as *const u32).read_unaligned(), 0x3b1);
            assert_eq!(((u + 2 * word + 4) as *const u32).read_unaligned(), 0x1f600);
        }
        // gc.py `malloc_array`: an overflowing total size is a null result.
        assert_eq!(allocator.bh_newunicode(usize::MAX / 2), 0);
        assert_eq!(allocator.bh_newstr(usize::MAX), 0);
    }

    /// `llmodel.py bh_raw_store_i` stores `itemsize` bytes and
    /// `bh_raw_store_f` a double, at `offset` into the raw buffer.
    #[test]
    fn llmodel_allocator_raw_store_writes_buffer() {
        let allocator = LlmodelBlackholeAllocator;
        let mut buffer = [0u8; 16];
        let base = buffer.as_mut_ptr() as i64;
        let i32_descr: majit_ir::DescrRef = Arc::new(majit_ir::descr::SimpleArrayDescr::new(
            0,
            0,
            4,
            0,
            majit_ir::Type::Int,
        ));
        let f64_descr: majit_ir::DescrRef = Arc::new(majit_ir::descr::SimpleArrayDescr::new(
            1,
            0,
            8,
            0,
            majit_ir::Type::Float,
        ));
        allocator.bh_raw_store_i(base, 2, 0x0102_0304, &i32_descr);
        allocator.bh_raw_store_f(base, 8, 2.5f64.to_bits() as i64, &f64_descr);
        assert_eq!(&buffer[2..6], &0x0102_0304i32.to_ne_bytes());
        assert_eq!(&buffer[..2], &[0, 0]);
        assert_eq!(&buffer[6..8], &[0, 0]);
        assert_eq!(&buffer[8..16], &2.5f64.to_ne_bytes());
    }
}

/// Metainterp-side extension methods on `VirtualInfo` (which lives in
/// majit-backend since the Phase C-1 cascade).  These methods depend
/// on `ResumeDataDirectReader` + `BlackholeAllocator` — both
/// metainterp-specific — so they stay here as a trait extension.
pub trait VirtualInfoBlackholeExt {
    fn is_about_raw(&self) -> bool;
    /// `resume.py if rd_virtual is not None`: detect the
    /// `RdVirtualInfo::Empty` placeholder propagated as a zero-shaped
    /// `VirtualObj` (the `rd_virtual_to_virtual_info` conversion). Used by
    /// `force_all_virtuals` to skip slots that PyPy keeps as `None`.
    fn is_empty_placeholder(&self) -> bool;
    fn allocate(&self, decoder: &mut ResumeDataDirectReader, index: usize) -> i64;
    fn allocate_int(&self, decoder: &mut ResumeDataDirectReader, index: usize) -> i64;
}

#[inline]
fn virtual_source_is_uninitialized(source: &VirtualFieldSource) -> bool {
    match source {
        ResumeValueSource::Uninitialized => true,
        ResumeValueSource::Tagged(tagged) => tagged_eq(*tagged, UNINITIALIZED_TAG),
        _ => false,
    }
}

/// `resume.py VStrPlainInfo.allocate` and `resume.py
/// VUniPlainInfo.allocate` share the same loop body — the only
/// difference is `decoder.allocate_string` vs `allocate_unicode` and
/// `string_setitem` vs `unicode_setitem`.  The pyre helper takes an
/// `is_unicode` flag to dispatch.  `chars` carries one
/// `VirtualFieldSource` per character (the pyre equivalent of RPython's
/// tagged `fieldnums`); `VirtualFieldSource::Uninitialized` matches
/// resume.py's `tagged_eq(charnum, UNINITIALIZED)` skip.
fn vstr_plain_info_allocate(
    decoder: &mut ResumeDataDirectReader,
    index: usize,
    chars: &[VirtualFieldSource],
    is_unicode: bool,
) -> i64 {
    let length = chars.len();
    // resume.py string = decoder.allocate_string(length)
    // resume.py string = decoder.allocate_unicode(length)
    let string = if is_unicode {
        decoder.allocate_unicode(length)
    } else {
        decoder.allocate_string(length)
    };
    // resume.py / 825 decoder.virtuals_cache.set_ptr(index, string)
    decoder.virtuals_cache.set_ptr(index, string);
    for (i, char_source) in chars.iter().enumerate() {
        // resume.py / 828 if not tagged_eq(charnum, UNINITIALIZED)
        if virtual_source_is_uninitialized(char_source) {
            continue;
        }
        // resume.py:774 / 829 decoder.{string,unicode}_setitem(string, i, charnum)
        if is_unicode {
            decoder.unicode_setitem(string, i, char_source);
        } else {
            decoder.string_setitem(string, i, char_source);
        }
    }
    string
}

/// Recover the live `FieldDescr` `AbstractResumeDataReader.setfield`
/// would receive. Snapshot `FieldDescrInfo` is the spec form; the parent
/// SizeDescr still owns the canonical descr (`is_pointer_field` /
/// `is_float_field`).
///
/// `index`+offset is unique for a FLAG_POINTER Int whose snapshot
/// `field_type` was stored as Int. Two flattened leaves can share that
/// pair (`stable_field_index`); then keep the snapshot bank
/// (`snapshot_field_descr_info`).
pub(crate) fn live_field_descr_for_resume(
    parent: Option<&majit_ir::DescrRef>,
    i: usize,
    info: &majit_ir::FieldDescrInfo,
) -> Option<majit_ir::DescrRef> {
    let sd = parent?.as_size_descr()?;
    let fields = sd.all_fielddescrs();
    // `AbstractVirtualStructInfo.setfields` reads `self.fielddescrs[i]`,
    // and the snapshot was written from `descr.get_all_fielddescrs()` in
    // order. Two fields that overlay one word share the offset, so only
    // the position names the row.
    if let Some(fd) = fields
        .get(i)
        .filter(|fd| fd.index() == info.index && fd.offset() == info.offset)
    {
        return Some(std::sync::Arc::clone(fd) as majit_ir::DescrRef);
    }
    let want_ptr = info.field_type == majit_ir::Type::Ref;
    let want_float = info.field_type == majit_ir::Type::Float;
    let same_index_offset: Vec<&std::sync::Arc<dyn majit_ir::FieldDescr>> = fields
        .iter()
        .filter(|fd| fd.index() == info.index && fd.offset() == info.offset)
        .collect();
    if same_index_offset.len() == 1 {
        return Some(std::sync::Arc::clone(same_index_offset[0]) as majit_ir::DescrRef);
    }
    if let Some(fd) = same_index_offset
        .iter()
        .find(|fd| fd.is_pointer_field() == want_ptr && fd.is_float_field() == want_float)
    {
        return Some(std::sync::Arc::clone(*fd) as majit_ir::DescrRef);
    }
    fields
        .iter()
        .find(|fd| {
            fd.offset() == info.offset
                && fd.is_pointer_field() == want_ptr
                && fd.is_float_field() == want_float
        })
        .map(|fd| std::sync::Arc::clone(fd) as majit_ir::DescrRef)
}

/// Field kinds aligned with `VirtualFieldsInfo.field_oprefs` when that
/// list is `SizeDescr.all_fielddescrs()` order (`get_virtual_fields` /
/// `virtual_field_oprefs_for_descrs`). Missing or length-mismatched
/// descrs leave `None` so `_gettagged` keeps the Const's own type.
fn field_kinds_for_virtual(vf: &majit_ir::VirtualFieldsInfo) -> Vec<Option<majit_ir::Type>> {
    let n = vf.field_boxes.len();
    let Some(sd) = vf.descr.as_ref().and_then(|d| d.as_size_descr()) else {
        return vec![None; n];
    };
    let fds = sd.all_fielddescrs();
    if fds.len() != n {
        return vec![None; n];
    }
    fds.iter()
        .map(|fd| {
            // Same split as `snapshot_field_descr_info`: pointer → Ref,
            // float → Float, else the descr's own `field_type`. A
            // `Type::Ref` leaf without FLAG_POINTER still encodes as Ref.
            Some(if fd.is_pointer_field() {
                majit_ir::Type::Ref
            } else if fd.is_float_field() {
                majit_ir::Type::Float
            } else {
                fd.field_type()
            })
        })
        .collect()
}

/// `resume.py AbstractResumeDataReader.setfield` kind:
/// `is_pointer_field` → REF, `is_float_field` → FLOAT, else INT.
/// Snapshot (`snapshot_field_descr_info`) writes the same split, so a
/// Ref/Float snapshot is the bank `fieldnums[i]` was tagged with — do
/// not decode_int it because a colliding live Int sibling won the
/// parent-list lookup. Live flags only *upgrade* an Int snapshot
/// (FLAG_POINTER, or `field_type` Ref without FLAG_POINTER).
fn resume_setfield_kind(
    live: Option<&majit_ir::DescrRef>,
    info: &majit_ir::FieldDescrInfo,
) -> majit_ir::Type {
    if info.field_type == majit_ir::Type::Ref || info.field_type == majit_ir::Type::Float {
        return info.field_type;
    }
    if let Some(fd) = live.and_then(|d| d.as_field_descr()) {
        if fd.is_pointer_field() {
            majit_ir::Type::Ref
        } else if fd.is_float_field() {
            majit_ir::Type::Float
        } else {
            fd.field_type()
        }
    } else {
        info.field_type
    }
}

/// `AbstractVirtualStructInfo.setfields` is
/// `self.fieldnums[i]` with `self.fielddescrs[i]`. Encode
/// (`get_virtual_fields` / `parent_list_slot_in`) already lined those
/// two snapshot lists up; rematching by `FieldDescrInfo.index` or the
/// live parent list would re-cross a 1:1 zip when two leaves share a
/// hash. `VArrayStructInfo.allocate` already walks `fielddescrs[j]`
/// with `element_fields[j]` the same way.
fn virtual_struct_field_source(
    fields: &[(u32, VirtualFieldSource)],
    enumerate_i: usize,
) -> Option<&VirtualFieldSource> {
    fields.get(enumerate_i).map(|(_, src)| src)
}

/// `resume.py AbstractVirtualStructInfo.setfields(decoder, struct)`
/// — iterate fielddescrs/fieldnums and call decoder.setfield per
/// non-UNINITIALIZED entry.  pyre threads the spec-form `FieldDescrInfo`
/// through `bh_setfield_gc_{i,r,f}` because the descr Arc is not interned
/// alongside the spec on `VirtualInfo::{VirtualObj, VStruct}.fielddescrs`.
/// Decode kind follows `AbstractResumeDataReader.setfield` on the live
/// FieldDescr recovered from the parent SizeDescr, not the snapshot
/// `field_type` alone (a FLAG_POINTER Int field, or a snapshot fallback
/// that stored `Type::Int`, still decodes as Ref).
fn abstract_virtual_struct_info_setfields(
    decoder: &mut ResumeDataDirectReader,
    index: usize,
    parent: Option<&majit_ir::DescrRef>,
    fielddescrs: &[majit_ir::FieldDescrInfo],
    fields: &[(u32, VirtualFieldSource)],
) {
    // resume.py AbstractVirtualStructInfo.setfields:
    // for i in range(len(self.fielddescrs)):
    //     decoder.setfield(struct, self.fieldnums[i], self.fielddescrs[i])
    for (i, descr_info) in fielddescrs.iter().enumerate() {
        let live = live_field_descr_for_resume(parent, i, descr_info);
        let Some(source) = virtual_struct_field_source(fields, i) else {
            continue;
        };
        // resume.py if not tagged_eq(num, UNINITIALIZED)
        if virtual_source_is_uninitialized(source) {
            continue;
        }
        // resume.py decoder.setfield(struct, num, descr)
        // AbstractResumeDataReader.setfield: is_pointer_field / is_float_field / else.
        //
        // decode_field_source* may materialize a nested virtual, whose
        // allocation can trigger a minor collection that relocates this
        // struct.  RPython's `struct` local is GC-traced and forwarded in
        // place; pyre's is a raw i64, so re-read the forwarded pointer from
        // the rooted virtuals_ptr_cache[index] slot after each decode and
        // before the write (see getvirtual_ptr at the `bad cache` comment).
        match resume_setfield_kind(live.as_ref(), descr_info) {
            majit_ir::Type::Ref => {
                let value = decoder.decode_field_source(source);
                let struct_ptr = decoder.virtuals_cache.get_ptr(index);
                decoder
                    .allocator
                    .bh_setfield_gc_r(struct_ptr, value, descr_info);
            }
            majit_ir::Type::Float => {
                let value = decoder.decode_field_source_float(source);
                let struct_ptr = decoder.virtuals_cache.get_ptr(index);
                decoder
                    .allocator
                    .bh_setfield_gc_f(struct_ptr, value, descr_info);
            }
            _ => {
                let value = decoder.decode_field_source_int(source);
                let struct_ptr = decoder.virtuals_cache.get_ptr(index);
                decoder
                    .allocator
                    .bh_setfield_gc_i(struct_ptr, value, descr_info);
            }
        }
    }
}

impl VirtualInfoBlackholeExt for VirtualInfo {
    /// resume.py AbstractVirtualInfo kind attribute — REF for object/struct/array/string,
    /// INT for raw buffers.
    fn is_about_raw(&self) -> bool {
        matches!(
            self,
            VirtualInfo::VRawBuffer { .. } | VirtualInfo::VRawSlice { .. }
        )
    }

    fn is_empty_placeholder(&self) -> bool {
        // resume.py `if rd_virtual is not None`
        matches!(self, VirtualInfo::Empty)
    }

    /// resume.py/634/650 allocate(decoder, index)
    ///
    /// Allocate a virtual object and fill in its fields from the decoder.
    /// Sets `virtuals_cache_ptr[index]` before filling fields (for recursive refs).
    fn allocate(&self, decoder: &mut ResumeDataDirectReader, index: usize) -> i64 {
        match self {
            VirtualInfo::VirtualObj {
                fields,
                fielddescrs,
                descr,
                known_class,
                ..
            } => {
                // resume.py struct = decoder.allocate_with_vtable(descr=self.descr)
                let vtable = known_class.unwrap_or(0) as usize;
                let obj = descr
                    .as_ref()
                    .map(|d| decoder.allocate_with_vtable(d, vtable))
                    .unwrap_or(0);
                decoder.virtuals_cache.set_ptr(index, obj);
                // resume.py return self.setfields(decoder, struct)
                abstract_virtual_struct_info_setfields(
                    decoder,
                    index,
                    descr.as_ref(),
                    fielddescrs,
                    fields,
                );
                // re-read the forwarded pointer (setfields may have triggered
                // a relocating minor collection); return the live cache slot.
                decoder.virtuals_cache.get_ptr(index)
            }
            VirtualInfo::VStruct {
                typedescr,
                fields,
                fielddescrs,
                ..
            } => {
                // resume.py struct = decoder.allocate_struct(self.typedescr)
                let obj = typedescr
                    .as_ref()
                    .map(|d| decoder.allocate_struct(d))
                    .unwrap_or(0);
                decoder.virtuals_cache.set_ptr(index, obj);
                // resume.py return self.setfields(decoder, struct)
                abstract_virtual_struct_info_setfields(
                    decoder,
                    index,
                    typedescr.as_ref(),
                    fielddescrs,
                    fields,
                );
                // re-read the forwarded pointer (setfields may have triggered
                // a relocating minor collection); return the live cache slot.
                decoder.virtuals_cache.get_ptr(index)
            }
            VirtualInfo::VArray {
                arraydescr,
                clear,
                items,
                ..
            } => {
                let length = items.len();
                // resume.py: array = decoder.allocate_array(length, arraydescr, self.clear)
                let array = arraydescr
                    .as_ref()
                    .map(|d| decoder.allocate_array(length, d, *clear))
                    .unwrap_or(0);
                decoder.virtuals_cache.set_ptr(index, array);
                // resume.py:656-670: dispatch by arraydescr element type
                let is_pointers = arraydescr
                    .as_ref()
                    .and_then(|d| d.as_array_descr())
                    .is_some_and(|ad| ad.is_array_of_pointers());
                let is_floats = arraydescr
                    .as_ref()
                    .and_then(|d| d.as_array_descr())
                    .is_some_and(|ad| ad.is_array_of_floats());
                if let Some(ad) = arraydescr.as_ref() {
                    // resume.py: NB. the check for the kind of array elements
                    // is moved out of the loop
                    if is_pointers {
                        for (i, num) in items.iter().enumerate() {
                            if !virtual_source_is_uninitialized(num) {
                                decoder.setarrayitem_ref(index, i, num, ad);
                            }
                        }
                    } else if is_floats {
                        for (i, num) in items.iter().enumerate() {
                            if !virtual_source_is_uninitialized(num) {
                                decoder.setarrayitem_float(index, i, num, ad);
                            }
                        }
                    } else {
                        for (i, num) in items.iter().enumerate() {
                            if !virtual_source_is_uninitialized(num) {
                                decoder.setarrayitem_int(index, i, num, ad);
                            }
                        }
                    }
                }
                decoder.virtuals_cache.get_ptr(index)
            }
            // resume.py: VArrayStructInfo.allocate
            VirtualInfo::VArrayStruct {
                arraydescr,
                fielddescrs,
                element_fields,
                ..
            } => {
                let size = element_fields.len();
                // resume.py: array = decoder.allocate_array(self.size, self.arraydescr, clear=True)
                let array = arraydescr
                    .as_ref()
                    .map(|d| decoder.allocate_array(size, d, /* clear */ true))
                    .unwrap_or(0);
                decoder.virtuals_cache.set_ptr(index, array);
                // resume.py:752-759:
                //   for i in range(self.size):
                //       for j in range(len(self.fielddescrs)):
                //           num = self.fieldnums[p]
                //           if not tagged_eq(num, UNINITIALIZED):
                //               decoder.setinteriorfield(i, array, num, self.fielddescrs[j])
                //           p += 1
                for (i, fields) in element_fields.iter().enumerate() {
                    debug_assert_eq!(
                        fields.len(),
                        fielddescrs.len(),
                        "VArrayStruct element_fields[{i}] has {} fields but {} fielddescrs",
                        fields.len(),
                        fielddescrs.len()
                    );
                    for (j, (_, source)) in fields.iter().enumerate() {
                        if virtual_source_is_uninitialized(source) {
                            continue;
                        }
                        // resume.py: decoder.setinteriorfield(i, array, num, self.fielddescrs[j])
                        decoder.setinteriorfield(i, index, source, &fielddescrs[j]);
                    }
                }
                decoder.virtuals_cache.get_ptr(index)
            }
            // resume.py VStrPlainInfo.allocate
            VirtualInfo::VStrPlain { chars } => {
                vstr_plain_info_allocate(decoder, index, chars, /* is_unicode */ false)
            }
            // resume.py VUniPlainInfo.allocate
            VirtualInfo::VUniPlain { chars } => {
                vstr_plain_info_allocate(decoder, index, chars, /* is_unicode */ true)
            }
            // resume.py VStrConcatInfo.allocate
            VirtualInfo::VStrConcat { left, right } => {
                let string = decoder.concat_strings(left, right);
                decoder.virtuals_cache.set_ptr(index, string);
                string
            }
            // resume.py VStrSliceInfo.allocate
            VirtualInfo::VStrSlice {
                source,
                start,
                length,
            } => {
                let string = decoder.slice_string(source, start, length);
                decoder.virtuals_cache.set_ptr(index, string);
                string
            }
            // resume.py VUniConcatInfo.allocate
            VirtualInfo::VUniConcat { left, right } => {
                let string = decoder.concat_unicodes(left, right);
                decoder.virtuals_cache.set_ptr(index, string);
                string
            }
            // resume.py VUniSliceInfo.allocate
            VirtualInfo::VUniSlice {
                source,
                start,
                length,
            } => {
                let string = decoder.slice_unicode(source, start, length);
                decoder.virtuals_cache.set_ptr(index, string);
                string
            }
            VirtualInfo::Empty => panic!("resume.py: null rd_virtuals[index]"),
            // resume.py VAbstractRawInfo has no `allocate`; a raw virtual is
            // built only by `getvirtual_int` -> `allocate_int`.
            VirtualInfo::VRawBuffer { .. } | VirtualInfo::VRawSlice { .. } => {
                panic!("resume.py getvirtual_ptr: a raw virtual has no allocate")
            }
        }
    }

    /// resume.py VRawBufferInfo.allocate_int / VRawSliceInfo.allocate_int
    fn allocate_int(&self, decoder: &mut ResumeDataDirectReader, index: usize) -> i64 {
        match self {
            VirtualInfo::VRawBuffer {
                func,
                size,
                offsets,
                descrs,
                values,
            } => {
                // resume.py: buffer = decoder.allocate_raw_buffer(self.func, self.size)
                let buffer = decoder.allocate_raw_buffer(*func, *size);
                // resume.py: decoder.virtuals_cache.set_int(index, buffer)
                decoder.virtuals_cache.set_int(index, buffer);
                // resume.py: for i in range(len(self.offsets)):
                //     offset = self.offsets[i]; descr = self.descrs[i]
                //     decoder.setrawbuffer_item(buffer, self.fieldnums[i], offset, descr)
                // `values` is pyre's `fieldnums`. There is no UNINITIALIZED
                // skip: the encoder writes every raw-buffer entry.
                for i in 0..offsets.len() {
                    let offset = offsets[i];
                    let descr = &descrs[i];
                    decoder.setrawbuffer_item(buffer, &values[i], offset, descr);
                }
                buffer
            }
            VirtualInfo::VRawSlice { offset, parent } => {
                // resume.py VRawSliceInfo.allocate_int:
                // base_buffer = decoder.decode_int(self.fieldnums[0])
                let base_buffer = decoder.decode_field_source_int(parent);
                // resume.py: buffer = decoder.int_add_const(base_buffer, self.offset)
                let buffer = decoder.int_add_const(base_buffer, *offset);
                decoder.virtuals_cache.set_int(index, buffer);
                buffer
            }
            _ => panic!("allocate_int called on non-raw virtual"),
        }
    }
}

impl<'a> ResumeDataDirectReader<'a> {
    /// resume.py __init__
    #[inline]
    pub fn new(
        rd_numb: &'a [u8],
        rd_consts: &'a [majit_ir::Const],
        all_liveness: &'a [u8],
        callinfocollection: Option<&'a majit_ir::CallInfoCollection>,
        deadframe: FailArgSource<'a>,
        all_virtuals: Option<(Vec<i64>, Vec<i64>)>,
        allocator: &'a dyn BlackholeAllocator,
    ) -> Self {
        Self::new_with_reader(
            Reader::new(rd_numb),
            rd_consts,
            all_liveness,
            callinfocollection,
            deadframe,
            all_virtuals,
            allocator,
        )
    }

    /// `resume.py __init__` directly over a bound [`majit_ir::NumberingRef`],
    /// skipping the intermediate slice + post-hoc `bind_numbering` step.
    #[inline]
    pub fn new_bound(
        numb_root: &'a majit_ir::NumberingRef,
        rd_consts: &'a [majit_ir::Const],
        all_liveness: &'a [u8],
        callinfocollection: Option<&'a majit_ir::CallInfoCollection>,
        deadframe: FailArgSource<'a>,
        all_virtuals: Option<(Vec<i64>, Vec<i64>)>,
        allocator: &'a dyn BlackholeAllocator,
    ) -> Self {
        Self::new_with_reader(
            Reader::from_numbering(numb_root),
            rd_consts,
            all_liveness,
            callinfocollection,
            deadframe,
            all_virtuals,
            allocator,
        )
    }

    #[inline(always)]
    fn new_with_reader(
        mut resumecodereader: Reader<'a>,
        rd_consts: &'a [majit_ir::Const],
        all_liveness: &'a [u8],
        callinfocollection: Option<&'a majit_ir::CallInfoCollection>,
        deadframe: FailArgSource<'a>,
        all_virtuals: Option<(Vec<i64>, Vec<i64>)>,
        allocator: &'a dyn BlackholeAllocator,
    ) -> Self {
        // resume.py _init
        let items_resume_section = resumecodereader.next_item();
        let count = resumecodereader.next_item();

        // resume.py:1368-1376
        let (resume_after_guard_not_forced, virtuals_cache) =
            if let Some((ptrs, ints)) = all_virtuals {
                // resume.py:1373-1374: special case for GUARD_NOT_FORCED
                (2, VirtualCache::from_caches(ptrs, ints))
            } else {
                (0, VirtualCache::new())
            };

        // `resume.py __init__`: `self.deadframe = deadframe`. TAGBOX decode
        // then calls `cpu.get_int_value(self.deadframe, num)` on that GCREF
        // (`llmodel.py get_int_value` / `get_ref_value`). Unpack the
        // FailArgSource once here so each slot does not match Slice /
        // JitFrame / LibcJitFrame. The JitFrame arm keeps the owner
        // `ShadowRoot` so every later load rereads `root.get()`.
        let (
            deadframe_gcref,
            deadframe_rd_locs,
            deadframe_slice,
            deadframe_on_heap,
            deadframe_owner,
        ) = match deadframe {
            FailArgSource::Slice(s) => (0, &[][..], s, false, None),
            FailArgSource::JitFrame { root, rd_locs, .. } => {
                (root.get().0 as i64, rd_locs, &[][..], true, Some(root))
            }
            FailArgSource::LibcJitFrame { ptr, rd_locs, .. } => {
                (ptr as i64, rd_locs, &[][..], false, None)
            }
        };

        ResumeDataDirectReader {
            resumecodereader,
            items_resume_section,
            count,
            consts: rd_consts,
            deadframe: deadframe_gcref,
            deadframe_owner,
            deadframe_rd_locs,
            deadframe_slice,
            deadframe_on_heap,
            deadframe_roots: None,
            resume_after_guard_not_forced,
            rd_virtuals: None,
            virtuals_cache,
            virtualizable_root_base_depth: None,
            allocator,
            callinfocollection,
            all_liveness,
            virtualizable_ptr: 0,
            #[cfg(test)]
            decode_calls: Vec::new(),
        }
    }

    /// Root `Reader.code` after the reader sits in its final stack slot
    /// when that numbering is a MiniMark GCREF. `resume.py`
    /// `ResumeDataDirectReader.__init__` traces `self.deadframe` and
    /// `Reader.code`; MiniMark already traces those fields on the GC
    /// reader, so there is no second jitframe copy. The jitframe here is
    /// the `DeadFrame` owner `ShadowRoot`
    /// (`FailArgSource::from_held_root`); bind does not push that GCREF
    /// again. Off-heap and Slice arms skip the deadframe push; a MiniMark
    /// numbering is still pushed. Host blocks are not GCREFs.
    #[must_use]
    pub fn bind_deadframe_root(&mut self) -> DeadframeRootGuard<'_, 'a> {
        if self.deadframe_roots.is_none() {
            let root_deadframe =
                self.deadframe_owner.is_none() && self.deadframe_on_heap && self.deadframe != 0;
            let root_numbering = self.resumecodereader.has_gc_code();
            if root_deadframe || root_numbering {
                // SAFETY: the reader is a stack value; the guard drops before
                // this thread's TLS destructors (`ResumeRefRootsDepthGuard::enter`).
                let g = unsafe { majit_gc::shadow_stack::ResumeRefRootsDepthGuard::enter() };
                if root_deadframe {
                    unsafe {
                        g.push_roots(std::slice::from_mut(&mut self.deadframe));
                    }
                }
                if let Some(code) = self.resumecodereader.gc_code_mut() {
                    unsafe {
                        g.push_root(code);
                    }
                }
                self.deadframe_roots = Some(g);
            }
        }
        DeadframeRootGuard { reader: self }
    }

    /// `resume.py` `cpu.get_int_value(self.deadframe, num)` reads the
    /// GCREF field MiniMark traces. The owner `ShadowRoot` is that field.
    #[inline(always)]
    fn live_deadframe(&self) -> i64 {
        self.deadframe_owner
            .map(|root| root.get().0 as i64)
            .unwrap_or(self.deadframe)
    }

    /// `llmodel.py get_int_value` / `get_ref_value`: `_decode_pos` then
    /// `get_*_value_direct` on `self.deadframe`.
    #[inline(always)]
    fn cpu_get_value(&self, index: usize) -> i64 {
        let locs = self.deadframe_rd_locs;
        self.cpu_get_value_at(self.live_deadframe(), locs, locs.is_empty(), index)
    }

    #[inline(always)]
    fn cpu_get_value_at(
        &self,
        deadframe: i64,
        locs: &[u16],
        locs_empty: bool,
        index: usize,
    ) -> i64 {
        if deadframe != 0 {
            return unsafe { majit_backend::get_int_value_at(deadframe, locs, index, locs_empty) };
        }
        self.cpu_get_value_slice(index)
    }

    #[cold]
    #[inline(never)]
    fn cpu_get_value_slice(&self, index: usize) -> i64 {
        *self.deadframe_slice.get(index).unwrap_or_else(|| {
            panic!(
                "resume.py cpu.get_value: deadframe slot {index} is past the deadframe (len {})",
                self.deadframe_slice.len()
            )
        })
    }

    /// resume.py _prepare — init virtuals and pending fields.
    pub fn _prepare(
        &mut self,
        rd_virtuals: Option<&'a [VirtualInfo]>,
        rd_guard_pendingfields: Option<&[majit_ir::GuardPendingFieldEntry]>,
    ) {
        // resume.py:925
        self._prepare_virtuals(rd_virtuals);
        // resume.py:926
        if let Some(guard_pf) = rd_guard_pendingfields {
            self._prepare_pendingfields(guard_pf);
        }
    }

    /// resume.py _prepare_pendingfields — variant for GuardPendingFieldEntry.
    ///
    /// RPython encodes pendingfield target/value as tagged values (TAGBOX/
    /// TAGCONST/TAGVIRTUAL) via _gettagged in _add_pending_fields
    /// (resume.py). At restore time, decode_ref(num) resolves
    /// the tagged value to a concrete pointer.
    ///
    /// `target_tagged` / `value_tagged` are always populated by the
    /// time pendingfields reach this method:
    ///
    ///   * The single production constructor at
    ///     `optimizeopt/optimizer.rs`'s `emit_guard_operation` initializes both to
    ///     `UNASSIGNED`, but the entries are immediately fed through
    ///     `memo.finish()` (`optimizeopt/mod.rs`'s `store_final_boxes_in_guard`) →
    ///     `_add_pending_fields` (this file), which writes
    ///     the tags from `_gettagged`.
    ///   * The sharing path (`_copy_resume_data_from`) routes resume
    ///     reads through `ResumeGuardCopiedDescr.prev` (compile.py
    ///     `get_resumestorage(): return prev`); readers reach the
    ///     donor's already-tagged entries via the descr's `prev`
    ///     pointer rather than touching the shared op directly.
    ///
    /// Hence the only branch is the RPython tagged path; an
    /// `UNASSIGNED` entry escaping into restore-time would be a
    /// soundness bug, so this method panics matching RPython's
    /// implicit invariant (`resume.py` indexes the tagged
    /// number with `decode_ref`).
    fn _prepare_pendingfields(&mut self, pendingfields: &[majit_ir::GuardPendingFieldEntry]) {
        for pf in pendingfields {
            // resume.py PENDINGFIELDSTRUCT.lldescr parity:
            // derive (offset, size, type) from the descr (FieldDescr or
            // ArrayDescr) at consume time. RPython always carries
            // lldescr — pyre's producer in `optimizer.rs`'s
            // `emit_guard_operation` mirrors
            // this by setting `pf.descr = pf_op.getdescr()` for
            // every pending field (pf_op is always a Setfield_gc /
            // Setarrayitem_gc op with a descr).
            let descr = &pf.descr;
            let field_info = if let Some(fd) = descr.as_field_descr() {
                Some((fd.offset(), fd.field_size(), fd.field_type()))
            } else if descr.as_array_descr().is_some() {
                None
            } else {
                panic!(
                    "pending field descr must be FieldDescr or ArrayDescr (descr={:?})",
                    descr,
                );
            };
            // resume.py tagged path. UNASSIGNED tags must
            // never reach this method: `_add_pending_fields` writes the
            // `_gettagged` tags before restore time.
            assert!(
                pf.target_tagged != UNASSIGNED && pf.value_tagged != UNASSIGNED,
                "GuardPendingFieldEntry reached _prepare_pendingfields with \
                 UNASSIGNED tag (target_tagged={}, value_tagged={}, descr={:?}); \
                 _add_pending_fields must have run before restore time",
                pf.target_tagged,
                pf.value_tagged,
                descr,
            );
            // resume.py `_prepare_pendingfields`:
            //   struct = self.decode_ref(num)
            //   if itemindex < 0: self.setfield(struct, fieldnum, descr)
            //   else: self.setarrayitem(struct, itemindex, fieldnum, descr)
            // `setfield`/`setarrayitem` decode the value. The `struct` local
            // is a GC ref; RPython's transformer keeps it rooted across that
            // decode. pyre's setfield/setarrayitem re-read via
            // `decode_ref(target_tagged)` after the value decode (the same
            // re-read `abstract_virtual_struct_info_setfields` does after
            // `decode_field_source`).
            let _ = field_info; // setfield dispatcher reads descr directly.
            let _struct = self.decode_ref(pf.target_tagged);
            if pf.item_index < 0 {
                let _ = descr.as_field_descr().expect(
                    "resume.py `_prepare_pendingfields`: setfield pending field \
                     must carry a FieldDescr",
                );
                self.setfield(pf.target_tagged, pf.value_tagged, descr);
            } else {
                let _ = descr.as_array_descr().expect(
                    "resume.py `_prepare_pendingfields`: setarrayitem pending \
                     field must carry an ArrayDescr",
                );
                let index = pf.item_index as usize;
                self.setarrayitem(pf.target_tagged, index, pf.value_tagged, descr);
            }
        }
    }

    /// `resume.py setfield(struct, fieldnum, descr)` dispatcher:
    /// forwards to `bh_setfield_gc_r` / `bh_setfield_gc_f` /
    /// `bh_setfield_gc_i` based on the field's value kind.  `fieldnum` is
    /// the resume.py-tagged value to decode (decode_ref / decode_float /
    /// decode_int per kind).  `struct_tagged` is the tagged `num`
    /// `_prepare_pendingfields` already decoded into `struct`.
    ///
    /// Routes on `field_type()` (the value kind the optimizer numbered the
    /// stored box as) rather than `is_pointer_field()`.  In RPython these
    /// coincide — `FLAG_POINTER` is set iff the field is a GC `Ptr`, so
    /// `is_pointer_field()` ⟺ `field_type == Ref`.  Pyre overloads the
    /// flag for the write barrier: `ExecutionContext.sys_exc_value`
    /// (`pyre-jit-trace/src/descr.rs`) carries `field_type = Ref` (so the
    /// optimizer tracks and numbers the value as a GC ref) but a
    /// non-pointer flag (so `rewrite.rs handle_write_barrier_setfield`
    /// emits no barrier into the non-GC EC root).  The resume decode must
    /// match how the value was numbered — by `field_type` — or a Ref value
    /// (here a virtual exception object) is mis-decoded via `decode_int`
    /// → `getvirtual_int` on a non-raw virtual.
    ///
    /// After decoding the value, re-read `struct` via
    /// `decode_ref(struct_tagged)`. resume.py `_prepare_pendingfields`
    /// keeps the `struct` local rooted across that decode; pyre's i64 is
    /// not a GC root, so this is the same re-read
    /// `abstract_virtual_struct_info_setfields` does after
    /// `decode_field_source` (`virtuals_cache.get_ptr` / TAGBOX deadframe /
    /// TAGCONST `rd_consts`).
    pub fn setfield(&mut self, struct_tagged: i16, fieldnum: i16, descr: &majit_ir::DescrRef) {
        let fd = descr
            .as_field_descr()
            .expect("resume.py:1509 setfield requires FieldDescr");
        let descr_info = majit_ir::FieldDescrInfo {
            index: descr.index(),
            offset: fd.offset(),
            field_type: fd.field_type(),
            field_size: fd.field_size(),
        };
        if fd.field_type() == majit_ir::Type::Ref {
            // resume.py newvalue = self.decode_ref(fieldnum)
            let value = self.decode_ref(fieldnum);
            let struct_ptr = self.decode_ref(struct_tagged);
            // resume.py self.cpu.bh_setfield_gc_r(struct, newvalue, descr)
            self.allocator
                .bh_setfield_gc_r(struct_ptr, value, &descr_info);
        } else if fd.is_float_field() {
            // resume.py newvalue = self.decode_float(fieldnum)
            let value = self.decode_float(fieldnum);
            let struct_ptr = self.decode_ref(struct_tagged);
            // resume.py self.cpu.bh_setfield_gc_f(struct, newvalue, descr)
            self.allocator
                .bh_setfield_gc_f(struct_ptr, value, &descr_info);
        } else {
            // resume.py newvalue = self.decode_int(fieldnum)
            let value = self.decode_int(fieldnum);
            let struct_ptr = self.decode_ref(struct_tagged);
            // resume.py self.cpu.bh_setfield_gc_i(struct, newvalue, descr)
            self.allocator
                .bh_setfield_gc_i(struct_ptr, value, &descr_info);
        }
    }

    /// resume.py allocate_with_vtable(descr) →
    /// `executor.exec_new_with_vtable(self.cpu, descr)` — pyre's
    /// `vtable` argument is the resolved class pointer carried on the
    /// virtual layout (info.py:318 _known_class).
    pub fn allocate_with_vtable(&self, descr: &majit_ir::DescrRef, vtable: usize) -> i64 {
        self.allocator.allocate_with_vtable(descr, vtable)
    }

    /// resume.py allocate_struct(typedescr) → cpu.bh_new(typedescr).
    pub fn allocate_struct(&self, typedescr: &majit_ir::DescrRef) -> i64 {
        self.allocator.bh_new(typedescr)
    }

    /// resume.py allocate_array(length, arraydescr, clear) →
    /// `cpu.bh_new_array_clear` (clear=True) or `cpu.bh_new_array`.
    pub fn allocate_array(
        &self,
        length: usize,
        arraydescr: &majit_ir::DescrRef,
        clear: bool,
    ) -> i64 {
        if clear {
            self.allocator.bh_new_array_clear(length, arraydescr)
        } else {
            self.allocator.bh_new_array(length, arraydescr)
        }
    }

    /// resume.py allocate_raw_buffer(func, size): `calldescr, _ =
    /// cic.callinfo_for_oopspec(OS_RAW_MALLOC_VARSIZE_CHAR)`, then
    /// `cpu.bh_call_i(func, [size], None, None, calldescr)`.
    pub fn allocate_raw_buffer(&self, func: i64, size: usize) -> i64 {
        let (calldescr, _) = self
            .callinfocollection()
            .callinfo_for_oopspec(majit_ir::OopSpecIndex::RawMallocVarsizeChar);
        let calldescr =
            calldescr.expect("callinfocollection has no OS_RAW_MALLOC_VARSIZE_CHAR row");
        self.allocator.bh_call_i(func, &[size as i64], calldescr)
    }

    /// resume.py `self.callinfocollection`.
    fn callinfocollection(&self) -> &'a majit_ir::CallInfoCollection {
        self.callinfocollection
            .expect("resume.py ResumeDataDirectReader: callinfocollection required")
    }

    /// resume.py `cic.funcptr_for_oopspec(oopspec)(*args)`: call the helper
    /// the codewriter registered for `oopspec` directly, with the ABI of its
    /// calldescr.
    fn call_oopspec_helper(&self, oopspec: majit_ir::OopSpecIndex, args: &[i64]) -> i64 {
        let (calldescr, func) = self.callinfocollection().callinfo_for_oopspec(oopspec);
        let cd = calldescr
            .and_then(|d| d.as_call_descr())
            .unwrap_or_else(|| panic!("callinfocollection has no {oopspec:?} row"));
        assert_ne!(
            func, 0,
            "callinfocollection {oopspec:?} row has no function"
        );
        crate::executor::do_call_positional(cd, func as i64, args)
    }

    /// resume.py allocate_string(length) — forward to allocator.
    pub fn allocate_string(&self, length: usize) -> i64 {
        self.allocator.bh_newstr(length)
    }

    /// resume.py string_setitem(str, index, charnum) — decode
    /// the per-character source and forward to the allocator.  Pyre
    /// threads a `VirtualFieldSource` where resume.py threads a tagged
    /// i16 charnum; the structural shape matches because both decoders
    /// resolve to an integer character value before calling
    /// bh_strsetitem.
    pub fn string_setitem(&mut self, string: i64, index: usize, source: &VirtualFieldSource) {
        let char = self.decode_field_source_int(source);
        self.allocator.bh_strsetitem(string, index, char);
    }

    /// resume.py concat_strings(str1num, str2num) — decode the two ref
    /// sources and call `cic.funcptr_for_oopspec(OS_STR_CONCAT)`.
    pub fn concat_strings(
        &mut self,
        str1_source: &VirtualFieldSource,
        str2_source: &VirtualFieldSource,
    ) -> i64 {
        let (str1, str2) = self.decode_concat_operands(str1_source, str2_source);
        self.call_oopspec_helper(majit_ir::OopSpecIndex::StrConcat, &[str1, str2])
    }

    /// resume.py `concat_strings` / `concat_unicodes` hold `str1` in a
    /// GC-traced local across `str2 = self.decode_ref(str2num)`, which can
    /// materialize a virtual and so run a minor collection. A raw i64 is
    /// not that local: root it and read the forwarded address back.
    fn decode_concat_operands(
        &mut self,
        str1_source: &VirtualFieldSource,
        str2_source: &VirtualFieldSource,
    ) -> (i64, i64) {
        let mut str1 = self.decode_field_source(str1_source);
        let str2 = {
            // SAFETY: the guard and the rooted local both live in this
            // stack frame and drop before this thread's TLS destructors.
            let roots = unsafe { majit_gc::shadow_stack::ResumeRefRootsDepthGuard::enter() };
            unsafe { roots.push_roots(std::slice::from_mut(&mut str1)) };
            self.decode_field_source(str2_source)
        };
        (str1, str2)
    }

    /// resume.py slice_string(strnum, startnum, lengthnum) →
    /// `cic.funcptr_for_oopspec(OS_STR_SLICE)(str, start, start + length)`.
    pub fn slice_string(
        &mut self,
        str_source: &VirtualFieldSource,
        start_source: &VirtualFieldSource,
        length_source: &VirtualFieldSource,
    ) -> i64 {
        let str = self.decode_field_source(str_source);
        let start = self.decode_field_source_int(start_source);
        let length = self.decode_field_source_int(length_source);
        let stop = start.wrapping_add(length);
        self.call_oopspec_helper(majit_ir::OopSpecIndex::StrSlice, &[str, start, stop])
    }

    /// resume.py allocate_unicode(length) → cpu.bh_newunicode.
    pub fn allocate_unicode(&self, length: usize) -> i64 {
        self.allocator.bh_newunicode(length)
    }

    /// resume.py unicode_setitem(str, index, charnum) — same
    /// shape as string_setitem.
    pub fn unicode_setitem(&mut self, string: i64, index: usize, source: &VirtualFieldSource) {
        let char = self.decode_field_source_int(source);
        self.allocator.bh_unicodesetitem(string, index, char);
    }

    /// resume.py concat_unicodes(str1num, str2num) →
    /// `cic.funcptr_for_oopspec(OS_UNI_CONCAT)(str1, str2)`.
    pub fn concat_unicodes(
        &mut self,
        str1_source: &VirtualFieldSource,
        str2_source: &VirtualFieldSource,
    ) -> i64 {
        let (str1, str2) = self.decode_concat_operands(str1_source, str2_source);
        self.call_oopspec_helper(majit_ir::OopSpecIndex::UniConcat, &[str1, str2])
    }

    /// resume.py setrawbuffer_item(buffer, fieldnum, offset,
    /// descr) dispatcher: `assert not descr.is_array_of_pointers()`,
    /// then dispatch to `bh_raw_store_f` (float) or `bh_raw_store_i`
    /// (default). `fieldnum` is the virtual's `VirtualFieldSource`, the
    /// form pyre keeps `VRawBufferInfo.fieldnums[i]` in.
    pub fn setrawbuffer_item(
        &mut self,
        buffer: i64,
        fieldnum: &VirtualFieldSource,
        offset: i64,
        descr: &majit_ir::DescrRef,
    ) {
        let ad = descr
            .as_array_descr()
            .unwrap_or_else(|| panic!("resume.py VRawBufferInfo.allocate"));
        // resume.py:1544 assert not descr.is_array_of_pointers()
        assert!(
            !ad.is_array_of_pointers(),
            "setrawbuffer_item: descr must not be array_of_pointers"
        );
        if ad.is_array_of_floats() {
            // resume.py newvalue = self.decode_float(fieldnum)
            //                    self.cpu.bh_raw_store_f(...)
            let value = self.decode_field_source_float(fieldnum);
            self.allocator.bh_raw_store_f(buffer, offset, value, descr);
        } else {
            // resume.py newvalue = self.decode_int(fieldnum)
            //                    self.cpu.bh_raw_store_i(...)
            let value = self.decode_field_source_int(fieldnum);
            self.allocator.bh_raw_store_i(buffer, offset, value, descr);
        }
    }

    /// resume.py slice_unicode(strnum, startnum, lengthnum) →
    /// `cic.funcptr_for_oopspec(OS_UNI_SLICE)(str, start, start + length)`.
    pub fn slice_unicode(
        &mut self,
        str_source: &VirtualFieldSource,
        start_source: &VirtualFieldSource,
        length_source: &VirtualFieldSource,
    ) -> i64 {
        let str = self.decode_field_source(str_source);
        let start = self.decode_field_source_int(start_source);
        let length = self.decode_field_source_int(length_source);
        let stop = start.wrapping_add(length);
        self.call_oopspec_helper(majit_ir::OopSpecIndex::UniSlice, &[str, start, stop])
    }

    /// `resume.py setarrayitem(array, index, fieldnum, descr)`
    /// dispatcher: forwards to `setarrayitem_ref` /
    /// `setarrayitem_float` / `setarrayitem_int` based on the live
    /// `arraydescr.is_array_of_pointers()` / `is_array_of_floats()`
    /// methods.  `fieldnum` is the resume.py-tagged value to decode.
    /// `array_tagged` is the tagged `num` `_prepare_pendingfields`
    /// already decoded into `array`; re-read after the value decode as
    /// `setfield` does for `struct`.
    pub fn setarrayitem(
        &mut self,
        array_tagged: i16,
        index: usize,
        fieldnum: i16,
        arraydescr: &majit_ir::DescrRef,
    ) {
        let ad = arraydescr
            .as_array_descr()
            .expect("resume.py `setarrayitem` requires ArrayDescr");
        if ad.is_array_of_pointers() {
            // resume.py setarrayitem_ref: newvalue = self.decode_ref(fieldnum)
            let value = self.decode_ref(fieldnum);
            let array = self.decode_ref(array_tagged);
            self.allocator
                .bh_setarrayitem_gc_r(array, index, value, arraydescr);
        } else if ad.is_array_of_floats() {
            // resume.py setarrayitem_float: newvalue = self.decode_float(fieldnum)
            let value = self.decode_float(fieldnum);
            let array = self.decode_ref(array_tagged);
            self.allocator
                .bh_setarrayitem_gc_f(array, index, value, arraydescr);
        } else {
            // resume.py setarrayitem_int: newvalue = self.decode_int(fieldnum)
            let value = self.decode_int(fieldnum);
            let array = self.decode_ref(array_tagged);
            self.allocator
                .bh_setarrayitem_gc_i(array, index, value, arraydescr);
        }
    }

    /// resume.py handling_async_forcing
    pub fn handling_async_forcing(&mut self) {
        self.resume_after_guard_not_forced = 1;
    }

    // AbstractResumeDataReader methods (resume.py)

    /// resume.py `read_jitcode_pos_pc`.
    #[inline]
    pub fn read_jitcode_pos_pc(&mut self) -> (i32, i32) {
        let mut cur_pos = self.resumecodereader.cur_pos;
        let mut items_read = self.resumecodereader.items_read;
        let (ptr, len) = Reader::bound_payload(self.resumecodereader.code_addr());
        // SAFETY: `bound_payload(self.resumecodereader.code_addr())` returns the
        // live bound `NUMBERING.code` payload holding the next two header varints.
        let jitcode_pos =
            unsafe { Reader::take_item_from(ptr, len, &mut cur_pos, &mut items_read) };
        // SAFETY: no allocation or collection occurs between the two header
        // reads, so `ptr` remains valid at `cur_pos`.
        let pc = unsafe { Reader::take_item_from(ptr, len, &mut cur_pos, &mut items_read) };
        self.resumecodereader.cur_pos = cur_pos;
        self.resumecodereader.items_read = items_read;
        (jitcode_pos, pc)
    }

    /// resume.py `AbstractResumeDataReader.next_int` —
    /// `decode_int(self.resumecodereader.next_item())`.
    #[inline(always)]
    pub fn next_int(&mut self) -> i64 {
        let tagged = self.resumecodereader.next_item_bound() as i16;
        self.decode_int(tagged)
    }

    /// resume.py `AbstractResumeDataReader.next_ref` —
    /// `decode_ref(self.resumecodereader.next_item())`.
    #[inline(always)]
    pub fn next_ref(&mut self) -> i64 {
        let tagged = self.resumecodereader.next_item_bound() as i16;
        self.decode_ref(tagged)
    }

    /// resume.py next_float
    #[inline]
    pub fn next_float(&mut self) -> i64 {
        let tagged = self.resumecodereader.next_item_bound() as i16;
        self.decode_float(tagged)
    }

    /// resume.py load_next_value_of_type
    pub fn load_next_value_of_type(&mut self, tp: majit_ir::Type) -> i64 {
        match tp {
            majit_ir::Type::Int => self.next_int(),
            majit_ir::Type::Ref => self.next_ref(),
            majit_ir::Type::Float => self.next_float(),
            other => panic!("load_next_value_of_type: unexpected type {other:?}"),
        }
    }

    /// resume.py done_reading
    #[inline(always)]
    pub fn done_reading(&self) -> bool {
        self.resumecodereader.items_read >= self.items_resume_section as usize
    }

    /// resume.py getvirtual_ptr
    ///
    /// Returns the index'th virtual, building it lazily if needed.
    /// Note that this may be called recursively; that's why the
    /// allocate() methods must fill in the cache as soon as they
    /// have the object, before they fill its fields.
    pub fn getvirtual_ptr(&mut self, index: usize) -> i64 {
        // resume.py:950: assert self.virtuals_cache is not None
        assert!(
            !self.virtuals_cache.is_empty(),
            "getvirtual_ptr: virtuals_cache is empty (rd_virtuals not prepared)"
        );
        // resume.py:951-952
        let v = self.virtuals_cache.get_ptr(index);
        if v != 0 {
            return v;
        }
        // resume.py:953-955: lazy allocation
        assert!(self.rd_virtuals.is_some(), "rd_virtuals is None");
        // Safety: rd_virtuals is an immutable slice reference that we need to
        // read while mutating virtuals_cache through self. The slice data is
        // never modified by allocate(), only the cache vectors are written.
        let rd_virtuals_ptr = self.rd_virtuals.unwrap().as_ptr();
        let rd_virtuals_len = self.rd_virtuals.unwrap().len();
        let vinfo = unsafe { &*rd_virtuals_ptr.add(index) };
        debug_assert!(index < rd_virtuals_len);
        // resume.py `v = self.rd_virtuals[index].allocate(self, index)`.
        // RPython returns `allocate`'s result and asserts `v == cache`,
        // relying on `v` being a GC-traced stack local that a minor
        // collection triggered while `allocate` fills the virtual's fields
        // keeps equal to the (also-rooted) cache slot.  Pyre's `v` is a raw
        // i64 — not a GC root — so such a collection forwards the rooted
        // `virtuals_ptr_cache` slot in place (rooted by
        // `blackhole_from_resumedata`) but leaves `v` pointing into
        // from-space.  Return the live cache slot so callers (e.g. the
        // pending-field `setfield` that publishes the exception into
        // `EC.sys_exc_value`) store the forwarded pointer, not a dangling
        // from-space one.
        vinfo.allocate(self, index);
        self.virtuals_cache.get_ptr(index)
    }

    /// resume.py getvirtual_int
    pub fn getvirtual_int(&mut self, index: usize) -> i64 {
        // resume.py:959: assert self.virtuals_cache is not None
        assert!(
            !self.virtuals_cache.is_empty(),
            "getvirtual_int: virtuals_cache is empty (rd_virtuals not prepared)"
        );
        // resume.py:960-961
        let v = self.virtuals_cache.get_int(index);
        if v != 0 {
            return v;
        }
        // resume.py:962-966
        assert!(self.rd_virtuals.is_some(), "rd_virtuals is None");
        let rd_virtuals_ptr = self.rd_virtuals.unwrap().as_ptr();
        let vinfo = unsafe { &*rd_virtuals_ptr.add(index) };
        assert!(vinfo.is_about_raw(), "getvirtual_int: not a raw virtual");
        let v = vinfo.allocate_int(self, index);
        debug_assert_eq!(
            v,
            self.virtuals_cache.get_int(index),
            "resume.py: bad cache"
        );
        v
    }

    /// resume.py force_all_virtuals
    pub fn force_all_virtuals(&mut self) -> (&[i64], &[i64]) {
        // Materializing one virtual allocates, so it can trigger a collection
        // that relocates the virtuals materialized before it. `getvirtual_ptr`
        // answers with the cache slot rather than `allocate`'s raw result on
        // the premise that the slot is a registered root the collection
        // forwards in place; check the premise here, once per force.
        debug_assert!(
            self.virtuals_cache.virtuals_ptr_cache.is_empty()
                || majit_gc::shadow_stack::resume_ref_slice_registered(
                    self.virtuals_cache.virtuals_ptr_cache.as_ptr()
                ),
            "force_all_virtuals: virtuals_ptr_cache is not a registered resume root"
        );
        if let Some(rd_virtuals) = self.rd_virtuals {
            for (i, rd_virtual) in rd_virtuals.iter().enumerate() {
                // resume.py `if rd_virtual is not None`: skip empty
                // slots (Pyre carries them as the `Empty`-derived
                // placeholder shape).
                if rd_virtual.is_empty_placeholder() {
                    continue;
                }
                if rd_virtual.is_about_raw() {
                    // resume.py:977: kind == INT
                    self.getvirtual_int(i);
                } else {
                    // resume.py:976: kind == REF
                    self.getvirtual_ptr(i);
                }
            }
        }
        (
            &self.virtuals_cache.virtuals_ptr_cache,
            &self.virtuals_cache.virtuals_int_cache,
        )
    }

    /// resume.py _prepare_virtuals
    fn _prepare_virtuals(&mut self, virtuals: Option<&'a [VirtualInfo]>) {
        if let Some(v) = virtuals {
            if v.is_empty() {
                return;
            }
            self.rd_virtuals = Some(v);
            // resume.py:990-991
            self.virtuals_cache = VirtualCache::from_caches(vec![0; v.len()], vec![0; v.len()]);
        }
    }

    // ResumeDataDirectReader methods (resume.py)

    /// resume.py `consume_one_section(self, blackholeinterp)`.
    ///
    /// ```python
    /// def consume_one_section(self, blackholeinterp):
    ///     self.blackholeinterp = blackholeinterp
    ///     info = blackholeinterp.get_current_position_info()
    ///     self._prepare_next_section(info)
    /// ```
    #[inline(always)]
    pub fn consume_one_section(
        &mut self,
        bh: &mut BlackholeInterpreter,
        vinfo: Option<&dyn VirtualizableInfo>,
    ) {
        // resume.py consume_one_section
        let info = bh.get_current_position_info();
        self._prepare_next_section(info, bh, vinfo);
    }

    /// resume.py `_prepare_next_section(self, info)`.
    ///
    /// ```python
    /// def _prepare_next_section(self, info):
    ///     from rpython.jit.codewriter.jitcode import enumerate_vars
    ///     enumerate_vars(info,
    ///             self.metainterp_sd.liveness_info,
    ///             self._callback_i,
    ///             self._callback_r,
    ///             self._callback_f,
    ///             self.unique_id)
    /// ```
    ///
    /// `self.all_liveness` shadows `self.metainterp_sd.liveness_info` —
    /// the shared packed buffer that `enumerate_vars` indexes with
    /// `info`. The three callbacks still call `next_int`/`next_ref`/
    /// `next_float` on this reader (resume.py), matching
    /// `_callback_i/_callback_r/_callback_f` plus `write_an_int/write_a_ref/
    /// write_a_float` (resume.py).
    #[inline(always)]
    fn _prepare_next_section(
        &mut self,
        info: usize,
        bh: &mut BlackholeInterpreter,
        vinfo: Option<&dyn VirtualizableInfo>,
    ) {
        use majit_jitcode::liveness::LivenessIterator;

        let all_liveness: &[u8] = self.all_liveness;

        // jitcode.py `enumerate_vars` — three length bytes.
        // `ord(all_liveness[offset])` after translation is an `rffi` load.
        debug_assert!(
            info + 2 < all_liveness.len(),
            "enumerate_vars header past all_liveness"
        );
        // SAFETY: `get_live_vars_info` returns an offset of a complete
        // `encode_liveness` record (3 length bytes + banks). A short
        // buffer is a producer bug (`liveness.py` `encode_liveness`).
        let length_i = unsafe { *all_liveness.get_unchecked(info) } as u32;
        let length_r = unsafe { *all_liveness.get_unchecked(info + 1) } as u32;
        let length_f = unsafe { *all_liveness.get_unchecked(info + 2) } as u32;
        // jitcode.py enumerate_vars
        let mut offset = info + 3;

        // resume.py `write_an_int` / `write_a_ref` / `write_a_float`
        // assign the register file directly. `setarg_*` is the same
        // store plus a `jit_strict_mode` bound check; the regex leaf
        // pays that call once per live slot per frame per character.
        let vinfo_heap = vinfo.filter(|v| v.has_vable_token());
        let consts = self.consts;
        let code = self.resumecodereader.code_addr();
        let (mut numb_ptr, mut numb_len) = if code != 0 {
            Reader::bound_payload(code)
        } else {
            (std::ptr::null(), 0)
        };
        let mut cur_pos = self.resumecodereader.cur_pos;
        let mut items_read = self.resumecodereader.items_read;
        let mut deadframe = self.live_deadframe();
        let locs = self.deadframe_rd_locs;
        let locs_empty = locs.is_empty();
        let count = self.count;

        // `resume.py` `_callback_i` / `jitcode.py` `enumerate_vars`.
        if length_i != 0 {
            // SAFETY: `all_liveness` bank at `offset` is a complete
            // `encode_liveness` record (`liveness.py` `LivenessIterator.__init__`).
            let mut it = unsafe { LivenessIterator::new(offset, length_i, all_liveness) };
            let regs_i = bh.registers_i.as_mut_ptr();
            // jitcode.py `enumerate_vars`: `for index in it: callback_i(index)`.
            while it.remaining() != 0 {
                // SAFETY: `it` walks a complete `all_liveness` bank
                // (`liveness.py` `LivenessIterator.next`).
                let reg_idx = unsafe { it.next_index() } as usize;
                // resume.py `_callback_i`: `write_an_int(index, next_int())`.
                // SAFETY: `numb_ptr` points into this rooted `NUMBERING.code`
                // payload (refreshed by `decode_int_item` after any `TAGVIRTUAL`
                // allocation) and holds at least `it.remaining()` encoded items.
                let tagged =
                    unsafe { Reader::take_item_pos_from(numb_ptr, numb_len, &mut cur_pos) } as i16;
                let consumed = (length_i - it.remaining()) as usize;
                let value = self.decode_int_item(
                    tagged,
                    consts,
                    locs,
                    locs_empty,
                    count,
                    &mut deadframe,
                    &mut numb_ptr,
                    &mut numb_len,
                    &mut cur_pos,
                    &mut items_read,
                    consumed,
                );
                debug_assert!(reg_idx < bh.registers_i.len());
                // SAFETY: `LivenessIterator` indexes this jitcode's assembled
                // integer bank; `setposition_ref` sized it to
                // `num_regs_i + constants_i` before consumption
                // (`resume.py write_an_int`).
                unsafe {
                    *regs_i.add(reg_idx) = value;
                }
            }
            offset = it.offset();
            items_read += length_i as usize;
        }
        // `resume.py` `_callback_r` / `jitcode.py` `enumerate_vars`.
        if length_r != 0 {
            // SAFETY: complete `all_liveness` bank (`LivenessIterator.__init__`).
            let mut it = unsafe { LivenessIterator::new(offset, length_r, all_liveness) };
            let regs_r = bh.registers_r.as_mut_ptr();
            while it.remaining() != 0 {
                // SAFETY: complete `all_liveness` bank (`LivenessIterator.next`).
                let reg_idx = unsafe { it.next_index() } as usize;
                // resume.py `_callback_r`: `write_a_ref(index, next_ref())`.
                // SAFETY: `numb_ptr` points into this rooted `NUMBERING.code`
                // payload (refreshed by `decode_ref_item` after any `TAGVIRTUAL`
                // allocation) and holds at least `it.remaining()` encoded items.
                let tagged =
                    unsafe { Reader::take_item_pos_from(numb_ptr, numb_len, &mut cur_pos) } as i16;
                let consumed = (length_r - it.remaining()) as usize;
                let value = self.decode_ref_item(
                    tagged,
                    consts,
                    locs,
                    locs_empty,
                    count,
                    &mut deadframe,
                    &mut numb_ptr,
                    &mut numb_len,
                    &mut cur_pos,
                    &mut items_read,
                    consumed,
                );
                debug_assert!(reg_idx < bh.registers_r.len());
                // SAFETY: `LivenessIterator` indexes this jitcode's assembled
                // ref bank; `setposition_ref` sized it to
                // `num_regs_r + constants_r` before consumption
                // (`resume.py write_a_ref`).
                unsafe {
                    *regs_r.add(reg_idx) = value;
                }
                if let Some(vinfo) = vinfo_heap {
                    vinfo.push_resume_ref_roots_for_value(value);
                }
            }
            offset = it.offset();
            items_read += length_r as usize;
        }
        // `resume.py` `_callback_f` / `jitcode.py` `enumerate_vars`.
        if length_f != 0 {
            // SAFETY: complete `all_liveness` bank (`LivenessIterator.__init__`).
            let mut it = unsafe { LivenessIterator::new(offset, length_f, all_liveness) };
            let regs_f = bh.registers_f.as_mut_ptr();
            while it.remaining() != 0 {
                // SAFETY: complete `all_liveness` bank (`LivenessIterator.next`).
                let reg_idx = unsafe { it.next_index() } as usize;
                // resume.py `_callback_f`: `write_a_float(index, next_float())`.
                // SAFETY: `numb_ptr` points into this rooted `NUMBERING.code`
                // payload and `decode_float_item` does not allocate on GC paths.
                let tagged =
                    unsafe { Reader::take_item_pos_from(numb_ptr, numb_len, &mut cur_pos) } as i16;
                let value =
                    self.decode_float_item(tagged, consts, locs, locs_empty, count, deadframe);
                debug_assert!(reg_idx < bh.registers_f.len());
                // SAFETY: `LivenessIterator` indexes this jitcode's assembled
                // float bank; `setposition_ref` sized it to
                // `num_regs_f + constants_f` before consumption
                // (`resume.py write_a_float`).
                unsafe {
                    *regs_f.add(reg_idx) = value;
                }
            }
            // `offset` is the end of the float section; no further use.
            let _ = offset;
            items_read += length_f as usize;
        }
        self.resumecodereader.cur_pos = cur_pos;
        self.resumecodereader.items_read = items_read;
    }

    /// Callback-driven sibling of `_prepare_next_section` — drives the
    /// same `enumerate_vars(info, all_liveness, _callback_i/r/f)`
    /// walk (`resume.py`) but lets the caller decide what to
    /// do with each `(kind, reg_idx, value)` triple.  Three Rust
    /// FnMut closures cannot share `&mut bh` simultaneously (E0524),
    /// so the kind dispatch happens INSIDE the single closure rather
    /// than across three separate ones.  The on-demand cranelift
    /// deopt callback uses a closure that appends each
    /// value to a flat `Vec<i64>` mirroring the recovery_layout
    /// walker's `rebuilt` output.
    pub fn _prepare_next_section_with(
        &mut self,
        info: usize,
        mut cb: impl FnMut(majit_ir::Type, u32, i64),
    ) {
        use majit_jitcode::liveness::LivenessIterator;

        // `self.all_liveness` is `&'a [u8]` — copying the reference does
        // not borrow `self`, so the inner `self.next_*` calls below are
        // free to take `&mut self`.
        let all_liveness: &[u8] = self.all_liveness;

        // jitcode.py `enumerate_vars` — three length bytes.
        // `ord(all_liveness[offset])` after translation is an `rffi` load.
        // Validate the header once at section start; bank walks are then
        // unchecked under `LivenessIterator::new`.
        let length_i = all_liveness[info] as u32;
        let length_r = all_liveness[info + 1] as u32;
        let length_f = all_liveness[info + 2] as u32;
        // jitcode.py:152
        let mut offset = info + 3;

        // resume.py `_callback_i` / jitcode.py:153-157.
        if length_i != 0 {
            // SAFETY: `all_liveness` bank at `offset` is a complete
            // `encode_liveness` record (`liveness.py` `LivenessIterator.__init__`).
            let mut it = unsafe { LivenessIterator::new(offset, length_i, all_liveness) };
            while it.remaining() != 0 {
                // SAFETY: `it` walks a complete `all_liveness` bank
                // (`liveness.py` `LivenessIterator.next`).
                let reg_idx = unsafe { it.next_index() };
                cb(majit_ir::Type::Int, reg_idx, self.next_int());
            }
            offset = it.offset();
        }
        // resume.py `_callback_r` / jitcode.py:158-162.
        if length_r != 0 {
            // SAFETY: complete `all_liveness` bank (`LivenessIterator.__init__`).
            let mut it = unsafe { LivenessIterator::new(offset, length_r, all_liveness) };
            while it.remaining() != 0 {
                // SAFETY: complete `all_liveness` bank (`LivenessIterator.next`).
                let reg_idx = unsafe { it.next_index() };
                cb(majit_ir::Type::Ref, reg_idx, self.next_ref());
            }
            offset = it.offset();
        }
        // resume.py `_callback_f` / jitcode.py:163-166.
        if length_f != 0 {
            // SAFETY: complete `all_liveness` bank (`LivenessIterator.__init__`).
            let mut it = unsafe { LivenessIterator::new(offset, length_f, all_liveness) };
            while it.remaining() != 0 {
                // SAFETY: complete `all_liveness` bank (`LivenessIterator.next`).
                let reg_idx = unsafe { it.next_index() };
                cb(majit_ir::Type::Float, reg_idx, self.next_float());
            }
            // `offset` is the end of the float section; no further use.
            let _ = offset;
        }
    }

    /// On-demand variant for cranelift's deopt path: walk the resume
    /// tape section-by-section, append each decoded `(int|ref|float)`
    /// value into a flat `Vec<i64>` (innermost-first concatenation,
    /// matching the existing recovery_layout walker's `rebuilt`
    /// output).  `resolve_jitcode` mirrors `resume.py:1339
    /// jitcode = jitcodes[jitcode_pos]` and returns the per-PC
    /// `op_live` byte that `BlackholeInterpreter::get_current_position_info`
    /// uses to index `all_liveness`.
    ///
    /// Caller is expected to drive `_prepare(rd_virtuals,
    /// rd_guard_pendingfields)` + `consume_vref_and_vable` first per
    /// `resume.py blackhole_from_resumedata`.
    pub fn consume_all_sections_into_vec(
        &mut self,
        resolve_jitcode: &dyn Fn(
            i32,
            i32,
        )
            -> Option<(std::sync::Arc<crate::jitcode::JitCode>, usize, u8)>,
        outputs: &mut Vec<i64>,
    ) -> bool {
        while !self.done_reading() {
            // resume.py read_jitcode_pos_pc.
            let (jitcode_pos, pc) = self.read_jitcode_pos_pc();
            let Some((jitcode, resolved_pc, op_live)) = resolve_jitcode(jitcode_pos, pc) else {
                return false;
            };
            // `blackhole.rs`'s `get_current_position_info` parity —
            // `jitcode.get_live_vars_info(position, op_live)` is the
            // section info offset for the current PC.
            let info = jitcode.get_live_vars_info(resolved_pc, op_live);
            self._prepare_next_section_with(info, |_kind, _reg_idx, value| {
                outputs.push(value);
            });
        }
        true
    }

    /// resume.py consume_virtualref_info
    #[inline]
    pub fn consume_virtualref_info(&mut self, vrefinfo: Option<&dyn VRefInfo>) {
        let size = self.resumecodereader.next_item_bound();
        if size == 0 {
            return;
        }
        self.consume_virtualref_pairs(vrefinfo, size);
    }

    #[cold]
    #[inline(never)]
    fn consume_virtualref_pairs(&mut self, vrefinfo: Option<&dyn VRefInfo>, size: i32) {
        let Some(vrefinfo) = vrefinfo else {
            panic!("consume_virtualref_info: vrefinfo is None but size={size} != 0");
        };
        for _i in 0..size {
            // resume.py `consume_virtualref_info` holds `virtual` in a
            // GC-traced local across `vref = self.next_ref()`, which can
            // materialize the vref and so run a minor collection. A raw i64
            // is not that local: root it and read the forwarded address back.
            let mut virtual_val = self.next_ref();
            let vref = {
                // SAFETY: the guard and the rooted local both live in this
                // stack frame and drop before this thread's TLS destructors.
                let roots = unsafe { majit_gc::shadow_stack::ResumeRefRootsDepthGuard::enter() };
                unsafe { roots.push_roots(std::slice::from_mut(&mut virtual_val)) };
                self.next_ref()
            };
            vrefinfo.continue_tracing(vref, virtual_val);
        }
    }

    /// resume.py `consume_vable_info`
    pub fn consume_vable_info(&mut self, vinfo: &dyn VirtualizableInfo, vable_size: i32) {
        // resume.py consume_vable_info: virtualizable = self.next_ref()
        assert!(vable_size > 0);
        let virtualizable = self.next_ref();
        self.virtualizable_ptr = if virtualizable == 0 {
            0
        } else {
            majit_gc::gc_current_object_address(virtualizable as usize) as i64
        };
        if self.virtualizable_root_base_depth.is_none() {
            self.virtualizable_root_base_depth =
                Some(majit_gc::shadow_stack::resume_ref_roots_depth());
            // RPython's ResumeDataDirectReader holds the virtualizable as a
            // GC-traced reference while consume_vable_info restores its
            // fields.  Root that owner before exposing any of its fields or
            // running write_from_resume_data_partial: both operations may
            // allocate, and a nursery PyFrame can move during either one.
            // Registering a field inside the frame is not a substitute — its
            // address moves with the owner.
            unsafe {
                majit_gc::shadow_stack::push_resume_ref_roots(std::slice::from_mut(
                    &mut self.virtualizable_ptr,
                ));
            }
        }
        vinfo.push_resume_ref_roots(self.virtualizable_ptr);
        // resume.py: assert vinfo.get_total_size(virtualizable) == vable_size - 1
        let expected = vinfo.get_total_size(self.virtualizable_ptr) as i32;
        assert!(
            expected == vable_size - 1,
            "consume_vable_info: vinfo.get_total_size(0x{:x}) = {} != vable_size - 1 = {}",
            self.virtualizable_ptr,
            expected,
            vable_size - 1
        );
        vinfo.reset_token_gcref(self.virtualizable_ptr);
        vinfo.write_from_resume_data_partial(self.virtualizable_ptr, self);
    }

    /// resume.py consume_vref_and_vable
    #[inline]
    pub fn consume_vref_and_vable(
        &mut self,
        vrefinfo: Option<&dyn VRefInfo>,
        vinfo: Option<&dyn VirtualizableInfo>,
        ginfo: Option<&dyn GreenfieldInfo>,
    ) {
        // resume.py:1425
        let vable_size = self.resumecodereader.next_item_bound();

        if self.resume_after_guard_not_forced != 2 {
            // resume.py:1427-1428
            if let Some(vi) = vinfo {
                self.consume_vable_info(vi, vable_size);
            }
            // resume.py:1429-1430
            if ginfo.is_some() {
                let _ginfo_item = self.resumecodereader.next_item_bound();
            }
            // resume.py:1431
            self.consume_virtualref_info(vrefinfo);
        } else {
            // resume.py:1433-1435
            self.resumecodereader.jump(vable_size as usize);
            let vref_size = self.resumecodereader.next_item_bound();
            self.resumecodereader.jump(vref_size as usize * 2);
        }
    }

    /// resume.py: TAGVIRTUAL num → rd_virtuals/virtuals_cache index.
    ///
    /// RPython indexes `self.rd_virtuals[num]` / `virtuals_cache.get_*(num)`
    /// directly with a possibly-negative `num` and relies on Python list
    /// negative indexing (cached/nested virtuals get negative nums from
    /// `assign_number_to_virtual`). Rust's getvirtual_* take a `usize`, so
    /// remap here, mirroring `_number_virtuals` (`rd_virtuals.len() + num`).
    fn virtual_index(&self, num: i32) -> usize {
        if num >= 0 {
            num as usize
        } else {
            // On the GUARD_NOT_FORCED path (resume.py:1373-1374) the
            // virtuals arrive preloaded in `virtuals_cache` while
            // `rd_virtuals` stays None; the cache has one slot per
            // virtual, so its length is the same wrap base.
            let len =
                self.rd_virtuals
                    .map_or_else(|| self.virtuals_cache.len(), |v| v.len()) as i32;
            (len + num) as usize
        }
    }

    #[cold]
    #[inline(never)]
    fn decode_virtual_int_val(
        &mut self,
        num: i32,
        cur_pos: usize,
        items_read: usize,
    ) -> (i64, usize, usize, i64, *const u8, usize) {
        self.resumecodereader.cur_pos = cur_pos;
        self.resumecodereader.items_read = items_read;
        let idx = self.virtual_index(num);
        let value = self.getvirtual_int(idx);
        let code = self.resumecodereader.code_addr();
        let (ptr, len) = if code != 0 {
            Reader::bound_payload(code)
        } else {
            (std::ptr::null(), 0)
        };
        (
            value,
            self.resumecodereader.cur_pos,
            self.resumecodereader.items_read,
            self.live_deadframe(),
            ptr,
            len,
        )
    }

    #[cold]
    #[inline(never)]
    fn decode_virtual_ref_val(
        &mut self,
        num: i32,
        cur_pos: usize,
        items_read: usize,
    ) -> (i64, usize, usize, i64, *const u8, usize) {
        self.resumecodereader.cur_pos = cur_pos;
        self.resumecodereader.items_read = items_read;
        let idx = self.virtual_index(num);
        let value = self.getvirtual_ptr(idx);
        let code = self.resumecodereader.code_addr();
        let (ptr, len) = if code != 0 {
            Reader::bound_payload(code)
        } else {
            (std::ptr::null(), 0)
        };
        (
            value,
            self.resumecodereader.cur_pos,
            self.resumecodereader.items_read,
            self.live_deadframe(),
            ptr,
            len,
        )
    }

    #[cold]
    #[inline(never)]
    fn decode_ref_unexpected_tag(tag: u8) -> ! {
        panic!("decode_ref: unexpected tag {tag}")
    }

    #[cold]
    #[inline(never)]
    fn decode_float_unexpected_tag(tag: u8) -> ! {
        panic!("decode_float: unexpected tag {tag}")
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn decode_int_item(
        &mut self,
        tagged: i16,
        consts: &[majit_ir::Const],
        locs: &[u16],
        locs_empty: bool,
        count: i32,
        deadframe: &mut i64,
        numb_ptr: &mut *const u8,
        numb_len: &mut usize,
        cur_pos: &mut usize,
        items_read: &mut usize,
        consumed_in_bank: usize,
    ) -> i64 {
        let (num, tag) = untag(tagged);
        if tag == TAGCONST {
            let idx = (num - TAG_CONST_OFFSET) as usize;
            let c = &consts[idx];
            debug_assert!(matches!(c, Const::Int(_)));
            c.payload_word()
        } else if tag == TAGINT {
            num as i64
        } else if tag == TAGVIRTUAL {
            let (v, new_pos, new_items, new_df, new_ptr, new_len) =
                self.decode_virtual_int_val(num, *cur_pos, *items_read + consumed_in_bank);
            *cur_pos = new_pos;
            *items_read = new_items - consumed_in_bank;
            *deadframe = new_df;
            *numb_ptr = new_ptr;
            *numb_len = new_len;
            v
        } else {
            debug_assert_eq!(tag, TAGBOX);
            let mut idx = num;
            if idx < 0 {
                idx += count;
            }
            self.cpu_get_value_at(*deadframe, locs, locs_empty, idx as usize)
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn decode_ref_item(
        &mut self,
        tagged: i16,
        consts: &[majit_ir::Const],
        locs: &[u16],
        locs_empty: bool,
        count: i32,
        deadframe: &mut i64,
        numb_ptr: &mut *const u8,
        numb_len: &mut usize,
        cur_pos: &mut usize,
        items_read: &mut usize,
        consumed_in_bank: usize,
    ) -> i64 {
        let (num, tag) = untag(tagged);
        if tag == TAGCONST {
            if tagged_eq(tagged, NULLREF) {
                return 0;
            }
            let idx = (num - TAG_CONST_OFFSET) as usize;
            let c = &consts[idx];
            debug_assert!(matches!(c, Const::Ref(_)));
            c.payload_word()
        } else if tag == TAGVIRTUAL {
            let (v, new_pos, new_items, new_df, new_ptr, new_len) =
                self.decode_virtual_ref_val(num, *cur_pos, *items_read + consumed_in_bank);
            *cur_pos = new_pos;
            *items_read = new_items - consumed_in_bank;
            *deadframe = new_df;
            *numb_ptr = new_ptr;
            *numb_len = new_len;
            v
        } else {
            if tag != TAGBOX {
                Self::decode_ref_unexpected_tag(tag);
            }
            let mut idx = num;
            if idx < 0 {
                idx += count;
            }
            self.cpu_get_value_at(*deadframe, locs, locs_empty, idx as usize)
        }
    }

    #[inline(always)]
    fn decode_float_item(
        &self,
        tagged: i16,
        consts: &[majit_ir::Const],
        locs: &[u16],
        locs_empty: bool,
        count: i32,
        deadframe: i64,
    ) -> i64 {
        let (num, tag) = untag(tagged);
        match tag {
            TAGCONST => {
                let idx = (num - TAG_CONST_OFFSET) as usize;
                consts[idx].getfloatstorage()
            }
            TAGBOX => {
                let mut idx = num;
                if idx < 0 {
                    idx += count;
                }
                self.cpu_get_value_at(deadframe, locs, locs_empty, idx as usize)
            }
            _ => Self::decode_float_unexpected_tag(tag),
        }
    }

    /// resume.py `ResumeDataDirectReader.decode_int`
    #[inline(always)]
    pub fn decode_int(&mut self, tagged: i16) -> i64 {
        #[cfg(test)]
        self.decode_calls.push(ResumeDecodeCall::Int(tagged));
        let code = self.resumecodereader.code_addr();
        let (mut numb_ptr, mut numb_len) = if code != 0 {
            Reader::bound_payload(code)
        } else {
            (std::ptr::null(), 0)
        };
        let mut cur_pos = self.resumecodereader.cur_pos;
        let mut items_read = self.resumecodereader.items_read;
        let mut deadframe = self.live_deadframe();
        let value = self.decode_int_item(
            tagged,
            self.consts,
            self.deadframe_rd_locs,
            self.deadframe_rd_locs.is_empty(),
            self.count,
            &mut deadframe,
            &mut numb_ptr,
            &mut numb_len,
            &mut cur_pos,
            &mut items_read,
            0,
        );
        self.resumecodereader.cur_pos = cur_pos;
        self.resumecodereader.items_read = items_read;
        value
    }

    /// resume.py `ResumeDataDirectReader.decode_ref`
    #[inline(always)]
    pub fn decode_ref(&mut self, tagged: i16) -> i64 {
        #[cfg(test)]
        self.decode_calls.push(ResumeDecodeCall::Ref(tagged));
        let code = self.resumecodereader.code_addr();
        let (mut numb_ptr, mut numb_len) = if code != 0 {
            Reader::bound_payload(code)
        } else {
            (std::ptr::null(), 0)
        };
        let mut cur_pos = self.resumecodereader.cur_pos;
        let mut items_read = self.resumecodereader.items_read;
        let mut deadframe = self.live_deadframe();
        let value = self.decode_ref_item(
            tagged,
            self.consts,
            self.deadframe_rd_locs,
            self.deadframe_rd_locs.is_empty(),
            self.count,
            &mut deadframe,
            &mut numb_ptr,
            &mut numb_len,
            &mut cur_pos,
            &mut items_read,
            0,
        );
        self.resumecodereader.cur_pos = cur_pos;
        self.resumecodereader.items_read = items_read;
        value
    }

    /// resume.py decode_float
    pub fn decode_float(&mut self, tagged: i16) -> i64 {
        #[cfg(test)]
        self.decode_calls.push(ResumeDecodeCall::Float(tagged));
        self.decode_float_item(
            tagged,
            self.consts,
            self.deadframe_rd_locs,
            self.deadframe_rd_locs.is_empty(),
            self.count,
            self.live_deadframe(),
        )
    }

    /// Decode a VirtualFieldSource as a REF value (resume.py decode_ref).
    ///
    /// Virtual sources go through getvirtual_ptr (REF virtuals).
    pub fn decode_field_source(&mut self, source: &VirtualFieldSource) -> i64 {
        match source {
            ResumeValueSource::FailArg(index) => self.cpu_get_value(*index),
            // resume.py:1568 ConstPtr.getref_base() — the Const carries its type.
            ResumeValueSource::Constant(c) => c.getref_base().as_usize() as i64,
            ResumeValueSource::Virtual(index) => self.getvirtual_ptr(*index),
            ResumeValueSource::Tagged(tagged) => self.decode_ref(*tagged),
            ResumeValueSource::Uninitialized => 0,
            ResumeValueSource::Unavailable => 0,
        }
    }

    /// Decode a VirtualFieldSource as an INT value (resume.py decode_int).
    ///
    /// Virtual sources go through getvirtual_int (INT/raw virtuals).
    pub fn decode_field_source_int(&mut self, source: &VirtualFieldSource) -> i64 {
        match source {
            ResumeValueSource::FailArg(index) => self.cpu_get_value(*index),
            // resume.py:1555 ConstInt.getint().
            ResumeValueSource::Constant(c) => c.getint(),
            ResumeValueSource::Virtual(index) => self.getvirtual_int(*index),
            ResumeValueSource::Tagged(tagged) => self.decode_int(*tagged),
            ResumeValueSource::Uninitialized => 0,
            ResumeValueSource::Unavailable => 0,
        }
    }

    /// Decode a VirtualFieldSource as a FLOAT value (resume.py decode_float).
    ///
    /// Floats are stored as raw i64 bits. TAGVIRTUAL is invalid for
    /// float fields — virtual floats would route through a different
    /// VirtualInfo variant.
    pub fn decode_field_source_float(&mut self, source: &VirtualFieldSource) -> i64 {
        match source {
            ResumeValueSource::FailArg(index) => self.cpu_get_value(*index),
            // resume.py:1583 ConstFloat.getfloatstorage().
            ResumeValueSource::Constant(c) => c.getfloatstorage(),
            ResumeValueSource::Virtual(_) => {
                panic!("decode_field_source_float: TAGVIRTUAL not valid for float field")
            }
            ResumeValueSource::Tagged(tagged) => self.decode_float(*tagged),
            ResumeValueSource::Uninitialized => 0,
            ResumeValueSource::Unavailable => 0,
        }
    }

    /// resume.py setinteriorfield(index, array, fieldnum, descr)
    ///
    /// Dispatches by descr.is_pointer_field() / is_float_field() / else.
    pub fn setinteriorfield(
        &mut self,
        index: usize,
        virtual_index: usize,
        source: &VirtualFieldSource,
        descr: &majit_ir::DescrRef,
    ) {
        let is_pointer = descr
            .as_interior_field_descr()
            .is_some_and(|ifd| ifd.field_descr().is_pointer_field());
        let is_float = descr
            .as_interior_field_descr()
            .is_some_and(|ifd| ifd.field_descr().is_float_field());
        // decode_field_source* may materialize a nested virtual and relocate
        // the array; re-read the forwarded pointer from the rooted cache slot
        // before the write (same hazard as abstract_virtual_struct_info_setfields).
        if is_pointer {
            let value = self.decode_field_source(source);
            let array = self.virtuals_cache.get_ptr(virtual_index);
            self.allocator
                .bh_setinteriorfield_gc_r(array, index, value, descr);
        } else if is_float {
            let value = self.decode_field_source_float(source);
            let array = self.virtuals_cache.get_ptr(virtual_index);
            self.allocator
                .bh_setinteriorfield_gc_f(array, index, value, descr);
        } else {
            let value = self.decode_field_source_int(source);
            let array = self.virtuals_cache.get_ptr(virtual_index);
            self.allocator
                .bh_setinteriorfield_gc_i(array, index, value, descr);
        }
    }

    /// resume.py ResumeDataDirectReader.setarrayitem_int(array, index,
    /// fieldnum, arraydescr).
    ///
    /// `array` is the virtual's `virtuals_cache` index: decoding the item
    /// may materialize a nested virtual and relocate the array, so the
    /// forwarded pointer is re-read from the rooted cache slot after the
    /// decode (same hazard as `abstract_virtual_struct_info_setfields`).
    pub fn setarrayitem_int(
        &mut self,
        array: usize,
        index: usize,
        fieldnum: &VirtualFieldSource,
        arraydescr: &majit_ir::DescrRef,
    ) {
        let newvalue = self.decode_field_source_int(fieldnum);
        let array = self.virtuals_cache.get_ptr(array);
        self.allocator
            .bh_setarrayitem_gc_i(array, index, newvalue, arraydescr);
    }

    /// resume.py ResumeDataDirectReader.setarrayitem_ref; see
    /// `setarrayitem_int` for `array`.
    pub fn setarrayitem_ref(
        &mut self,
        array: usize,
        index: usize,
        fieldnum: &VirtualFieldSource,
        arraydescr: &majit_ir::DescrRef,
    ) {
        let newvalue = self.decode_field_source(fieldnum);
        let array = self.virtuals_cache.get_ptr(array);
        self.allocator
            .bh_setarrayitem_gc_r(array, index, newvalue, arraydescr);
    }

    /// resume.py ResumeDataDirectReader.setarrayitem_float; see
    /// `setarrayitem_int` for `array`.
    pub fn setarrayitem_float(
        &mut self,
        array: usize,
        index: usize,
        fieldnum: &VirtualFieldSource,
        arraydescr: &majit_ir::DescrRef,
    ) {
        let newvalue = self.decode_field_source_float(fieldnum);
        let array = self.virtuals_cache.get_ptr(array);
        self.allocator
            .bh_setarrayitem_gc_f(array, index, newvalue, arraydescr);
    }

    /// resume.py int_add_const
    pub fn int_add_const(&self, base: i64, offset: i64) -> i64 {
        base + offset
    }
}

impl Drop for ResumeDataDirectReader<'_> {
    fn drop(&mut self) {
        if let Some(depth) = self.virtualizable_root_base_depth {
            majit_gc::shadow_stack::pop_resume_ref_roots_to(depth);
        }
        self.deadframe_roots.take();
    }
}

#[cfg(test)]
mod setfields_tests {
    use super::*;
    use majit_backend::FailArgSource;
    use majit_ir::descr::SimpleSizeDescr;
    use majit_ir::{
        ArrayFlag, Const, Descr, FieldDescr, FieldDescrInfo, GcRef, SimpleFieldDescr, Type,
    };
    use std::cell::RefCell;
    use std::sync::Arc;

    #[derive(Default)]
    struct RecAllocator {
        refs: RefCell<Vec<i64>>,
        ints: RefCell<Vec<i64>>,
    }

    impl BlackholeAllocator for RecAllocator {
        fn allocate_with_vtable(&self, _descr: &majit_ir::DescrRef, _vtable: usize) -> i64 {
            0xBEEF
        }
        fn bh_new(&self, _typedescr: &majit_ir::DescrRef) -> i64 {
            0xBEEF
        }
        fn bh_setfield_gc_r(&self, _struct_ptr: i64, value: i64, _descr_info: &FieldDescrInfo) {
            self.refs.borrow_mut().push(value);
        }
        fn bh_setfield_gc_i(&self, _struct_ptr: i64, value: i64, _descr_info: &FieldDescrInfo) {
            self.ints.borrow_mut().push(value);
        }
    }

    fn pointer_as_int_parent() -> (
        majit_ir::DescrRef,
        Arc<SimpleFieldDescr>,
        Arc<SimpleFieldDescr>,
    ) {
        let ptr_fd = Arc::new(
            SimpleFieldDescr::new(0x1000_0abc, 16, 8, Type::Int, false)
                .with_flag(ArrayFlag::Pointer)
                .with_index_in_parent(0),
        );
        let int_fd = Arc::new(
            SimpleFieldDescr::new(0x1000_0def, 24, 8, Type::Int, false).with_index_in_parent(1),
        );
        let parent: majit_ir::DescrRef = Arc::new(
            SimpleSizeDescr::new(0x3000_0001, 32, 1).with_all_fielddescrs(vec![
                ptr_fd.clone() as Arc<dyn FieldDescr>,
                int_fd.clone() as Arc<dyn FieldDescr>,
            ]),
        );
        ptr_fd.set_parent_descr(&parent);
        int_fd.set_parent_descr(&parent);
        (parent, ptr_fd, int_fd)
    }

    fn info_for(fd: &SimpleFieldDescr, field_type: Type) -> FieldDescrInfo {
        FieldDescrInfo {
            index: fd.index(),
            offset: fd.offset(),
            field_type,
            field_size: fd.field_size(),
        }
    }

    fn allocate_virtual_obj(
        parent: majit_ir::DescrRef,
        fielddescrs: Vec<FieldDescrInfo>,
        fields: Vec<(u32, VirtualFieldSource)>,
        consts: &[Const],
        alloc: &RecAllocator,
    ) {
        let vinfo = VirtualInfo::VirtualObj {
            descr: Some(parent),
            type_id: 1,
            known_class: None,
            fields,
            fielddescrs,
            descr_size: 32,
        };
        let mut reader = ResumeDataDirectReader::new(
            &[0, 0],
            consts,
            &[],
            None,
            FailArgSource::Slice(&[]),
            None,
            alloc,
        );
        reader.virtuals_cache = VirtualCache::from_caches(vec![0], vec![0]);
        vinfo.allocate(&mut reader, 0);
    }

    #[test]
    fn setfields_decodes_pointer_field_by_is_pointer_field_not_field_type() {
        let _test_gil = crate::test_gil();
        // AbstractResumeDataReader.setfield uses is_pointer_field, not
        // field_type(). A FLAG_POINTER field whose snapshot FieldDescrInfo
        // still says Int must decode_ref.
        let (parent, ptr_fd, _int_fd) = pointer_as_int_parent();
        assert!(ptr_fd.is_pointer_field());
        assert_eq!(ptr_fd.field_type(), Type::Int);
        let tagged = tag(TAG_CONST_OFFSET, TAGCONST).unwrap();
        let consts = [Const::from_gcref(GcRef(0x1111))];
        let alloc = RecAllocator::default();
        allocate_virtual_obj(
            parent,
            vec![info_for(&ptr_fd, Type::Int)],
            vec![(ptr_fd.index(), ResumeValueSource::Tagged(tagged))],
            &consts,
            &alloc,
        );
        assert_eq!(*alloc.refs.borrow(), vec![0x1111]);
        assert!(alloc.ints.borrow().is_empty());
    }

    #[test]
    fn setfields_pairs_fieldnums_by_parent_list_slot_not_enumerate() {
        let _test_gil = crate::test_gil();
        // Parent list [ref, int]; visitor/snapshot fielddescrs [int, ref].
        // get_virtual_fields already lined fieldnums up with that visitor
        // list (parent_list_slot_in). AbstractVirtualStructInfo.setfields
        // is fielddescrs[i] / fieldnums[i] — rematching through the live
        // parent list would feed the Ref TAGCONST to the Int descr.
        let (parent, ptr_fd, int_fd) = pointer_as_int_parent();
        let tagged_ref = tag(TAG_CONST_OFFSET, TAGCONST).unwrap();
        let tagged_int = tag(7, TAGINT).unwrap();
        let consts = [Const::from_gcref(GcRef(0x2222))];
        let alloc = RecAllocator::default();
        allocate_virtual_obj(
            parent,
            vec![info_for(&int_fd, Type::Int), info_for(&ptr_fd, Type::Int)],
            vec![
                (0, ResumeValueSource::Tagged(tagged_int)),
                (1, ResumeValueSource::Tagged(tagged_ref)),
            ],
            &consts,
            &alloc,
        );
        assert_eq!(*alloc.refs.borrow(), vec![0x2222]);
        assert_eq!(*alloc.ints.borrow(), vec![7]);
    }

    #[test]
    fn setfields_decodes_ref_field_type_without_pointer_flag() {
        let _test_gil = crate::test_gil();
        // field_type=Ref, is_pointer_field=false. Snapshot stores else
        // field_type(); setfields must still decode_ref.
        let fd = Arc::new(
            SimpleFieldDescr::new(0x1000_0eee, 8, 8, Type::Ref, false)
                .with_flag(ArrayFlag::Signed)
                .with_index_in_parent(0),
        );
        assert!(!fd.is_pointer_field());
        assert_eq!(fd.field_type(), Type::Ref);
        let parent: majit_ir::DescrRef = Arc::new(
            SimpleSizeDescr::new(0x3000_0002, 16, 2)
                .with_all_fielddescrs(vec![fd.clone() as Arc<dyn FieldDescr>]),
        );
        fd.set_parent_descr(&parent);
        let tagged = tag(TAG_CONST_OFFSET, TAGCONST).unwrap();
        let consts = [Const::from_gcref(GcRef(0x3333))];
        let alloc = RecAllocator::default();
        allocate_virtual_obj(
            parent,
            vec![info_for(&fd, Type::Int)],
            vec![(fd.index(), ResumeValueSource::Tagged(tagged))],
            &consts,
            &alloc,
        );
        assert_eq!(*alloc.refs.borrow(), vec![0x3333]);
        assert!(alloc.ints.borrow().is_empty());
    }

    #[test]
    fn virtual_info_from_rd_setfields_uses_live_pointer_flag() {
        let _test_gil = crate::test_gil();
        let (parent, ptr_fd, _int_fd) = pointer_as_int_parent();
        let tagged = tag(TAG_CONST_OFFSET, TAGCONST).unwrap();
        let rd = majit_ir::RdVirtualInfo::VirtualInfo {
            descr: Some(parent),
            type_id: 1,
            known_class: None,
            fielddescrs: vec![info_for(&ptr_fd, Type::Int)],
            fieldnums: vec![tagged],
            descr_size: 32,
        };
        let vinfo = virtual_info_from_rd(&rd);
        let consts = [Const::from_gcref(GcRef(0x4444))];
        let alloc = RecAllocator::default();
        let mut reader = ResumeDataDirectReader::new(
            &[0, 0],
            &consts,
            &[],
            None,
            FailArgSource::Slice(&[]),
            None,
            &alloc,
        );
        reader.virtuals_cache = VirtualCache::from_caches(vec![0], vec![0]);
        vinfo.allocate(&mut reader, 0);
        assert_eq!(*alloc.refs.borrow(), vec![0x4444]);
        assert!(alloc.ints.borrow().is_empty());
    }

    #[test]
    fn setfields_same_offset_uses_snapshot_kind_not_first_sibling() {
        let _test_gil = crate::test_gil();
        // Flattened leaves share offset 16. Snapshot Int must pair with
        // slot 1 (AbstractResumeDataReader.setfield kind), not the first
        // same-offset Ref sibling at slot 0.
        let ptr_fd = Arc::new(
            SimpleFieldDescr::new(0x1000_3002, 16, 8, Type::Ref, false).with_index_in_parent(0),
        );
        let int_fd = Arc::new(
            SimpleFieldDescr::new(0x1000_3001, 16, 8, Type::Int, false).with_index_in_parent(1),
        );
        let parent: majit_ir::DescrRef = Arc::new(
            SimpleSizeDescr::new(0x3000_0003, 32, 1).with_all_fielddescrs(vec![
                ptr_fd.clone() as Arc<dyn FieldDescr>,
                int_fd.clone() as Arc<dyn FieldDescr>,
            ]),
        );
        ptr_fd.set_parent_descr(&parent);
        int_fd.set_parent_descr(&parent);
        let int_info = FieldDescrInfo {
            index: 0xDEAD_0001,
            offset: 16,
            field_type: Type::Int,
            field_size: 8,
        };
        let ref_info = FieldDescrInfo {
            index: 0xDEAD_0002,
            offset: 16,
            field_type: Type::Ref,
            field_size: 8,
        };
        let tagged_ref = tag(TAG_CONST_OFFSET, TAGCONST).unwrap();
        let tagged_int = tag(9, TAGINT).unwrap();
        let consts = [Const::from_gcref(GcRef(0x5555))];
        let alloc = RecAllocator::default();
        allocate_virtual_obj(
            parent,
            vec![int_info, ref_info],
            vec![
                (0, ResumeValueSource::Tagged(tagged_int)),
                (1, ResumeValueSource::Tagged(tagged_ref)),
            ],
            &consts,
            &alloc,
        );
        assert_eq!(*alloc.refs.borrow(), vec![0x5555]);
        assert_eq!(*alloc.ints.borrow(), vec![9]);
    }

    #[test]
    fn setfields_snapshot_ref_does_not_decode_int_colliding_live_int() {
        let _test_gil = crate::test_gil();
        // stable_field_index can make the live Int sibling share
        // index+offset with the snapshot Ref leaf. Live-first
        // AbstractResumeDataReader.setfield dispatch would then
        // decode_int the TAGCONST. Snapshot field_type is the bank
        // snapshot_field_descr_info wrote.
        let collide = 0x1000_00aa;
        let int_fd = Arc::new(
            SimpleFieldDescr::new(collide, 16, 8, Type::Int, false).with_index_in_parent(0),
        );
        let parent: majit_ir::DescrRef = Arc::new(
            SimpleSizeDescr::new(0x3000_0006, 24, 1)
                .with_all_fielddescrs(vec![int_fd.clone() as Arc<dyn FieldDescr>]),
        );
        int_fd.set_parent_descr(&parent);
        let ref_info = FieldDescrInfo {
            index: collide,
            offset: 16,
            field_type: Type::Ref,
            field_size: 8,
        };
        let tagged_ref = tag(TAG_CONST_OFFSET, TAGCONST).unwrap();
        let consts = [Const::from_gcref(GcRef(0x8888))];
        let alloc = RecAllocator::default();
        allocate_virtual_obj(
            parent,
            vec![ref_info],
            vec![(0, ResumeValueSource::Tagged(tagged_ref))],
            &consts,
            &alloc,
        );
        assert_eq!(*alloc.refs.borrow(), vec![0x8888]);
        assert!(alloc.ints.borrow().is_empty());
    }

    #[test]
    fn setfields_duplicate_index_uses_positional_fieldnums() {
        let _test_gil = crate::test_gil();
        // stable_field_index can give two snapshot leaves the same
        // FieldDescrInfo.index. virtual_info_from_rd used to key fields
        // by that hash, so find fed the Ref TAGCONST to the Int descr
        // (Const::getint). AbstractVirtualStructInfo.setfields is
        // positional.
        let ptr_fd = Arc::new(
            SimpleFieldDescr::new(0x1000_4002, 8, 8, Type::Ref, false).with_index_in_parent(0),
        );
        let int_fd = Arc::new(
            SimpleFieldDescr::new(0x1000_4001, 16, 8, Type::Int, false).with_index_in_parent(1),
        );
        let parent: majit_ir::DescrRef = Arc::new(
            SimpleSizeDescr::new(0x3000_0004, 24, 1).with_all_fielddescrs(vec![
                ptr_fd.clone() as Arc<dyn FieldDescr>,
                int_fd.clone() as Arc<dyn FieldDescr>,
            ]),
        );
        ptr_fd.set_parent_descr(&parent);
        int_fd.set_parent_descr(&parent);
        let collide = 0x1000_00ff;
        let ref_info = FieldDescrInfo {
            index: collide,
            offset: 8,
            field_type: Type::Ref,
            field_size: 8,
        };
        let int_info = FieldDescrInfo {
            index: collide,
            offset: 16,
            field_type: Type::Int,
            field_size: 8,
        };
        let tagged_ref = tag(TAG_CONST_OFFSET, TAGCONST).unwrap();
        let tagged_int = tag(11, TAGINT).unwrap();
        let rd = majit_ir::RdVirtualInfo::VirtualInfo {
            descr: Some(parent),
            type_id: 1,
            known_class: None,
            fielddescrs: vec![ref_info, int_info],
            fieldnums: vec![tagged_ref, tagged_int],
            descr_size: 24,
        };
        let vinfo = virtual_info_from_rd(&rd);
        match &vinfo {
            VirtualInfo::VirtualObj { fields, .. } => {
                assert_eq!(fields[0].0, 0);
                assert_eq!(fields[1].0, 1);
            }
            other => panic!("expected VirtualObj, got {other:?}"),
        }
        let consts = [Const::from_gcref(GcRef(0x6666))];
        let alloc = RecAllocator::default();
        let mut reader = ResumeDataDirectReader::new(
            &[0, 0],
            &consts,
            &[],
            None,
            FailArgSource::Slice(&[]),
            None,
            &alloc,
        );
        reader.virtuals_cache = VirtualCache::from_caches(vec![0], vec![0]);
        vinfo.allocate(&mut reader, 0);
        assert_eq!(*alloc.refs.borrow(), vec![0x6666]);
        assert_eq!(*alloc.ints.borrow(), vec![11]);
    }

    #[test]
    fn setfields_duplicate_index_vstruct_uses_positional_fieldnums() {
        let _test_gil = crate::test_gil();
        let ptr_fd = Arc::new(
            SimpleFieldDescr::new(0x1000_4102, 8, 8, Type::Ref, false).with_index_in_parent(0),
        );
        let int_fd = Arc::new(
            SimpleFieldDescr::new(0x1000_4101, 16, 8, Type::Int, false).with_index_in_parent(1),
        );
        let parent: majit_ir::DescrRef = Arc::new(
            SimpleSizeDescr::new(0x3000_0005, 24, 2).with_all_fielddescrs(vec![
                ptr_fd.clone() as Arc<dyn FieldDescr>,
                int_fd.clone() as Arc<dyn FieldDescr>,
            ]),
        );
        ptr_fd.set_parent_descr(&parent);
        int_fd.set_parent_descr(&parent);
        let collide = 0x1000_00fe;
        let ref_info = FieldDescrInfo {
            index: collide,
            offset: 8,
            field_type: Type::Ref,
            field_size: 8,
        };
        let int_info = FieldDescrInfo {
            index: collide,
            offset: 16,
            field_type: Type::Int,
            field_size: 8,
        };
        let tagged_ref = tag(TAG_CONST_OFFSET, TAGCONST).unwrap();
        let tagged_int = tag(13, TAGINT).unwrap();
        let rd = majit_ir::RdVirtualInfo::VStructInfo {
            typedescr: Some(parent),
            type_id: 2,
            fielddescrs: vec![ref_info, int_info],
            fieldnums: vec![tagged_ref, tagged_int],
            descr_size: 24,
        };
        let vinfo = virtual_info_from_rd(&rd);
        let consts = [Const::from_gcref(GcRef(0x7777))];
        let alloc = RecAllocator::default();
        let mut reader = ResumeDataDirectReader::new(
            &[0, 0],
            &consts,
            &[],
            None,
            FailArgSource::Slice(&[]),
            None,
            &alloc,
        );
        reader.virtuals_cache = VirtualCache::from_caches(vec![0], vec![0]);
        vinfo.allocate(&mut reader, 0);
        assert_eq!(*alloc.refs.borrow(), vec![0x7777]);
        assert_eq!(*alloc.ints.borrow(), vec![13]);
    }
}

#[cfg(test)]
mod pendingfields_tests {
    use super::ResumeDecodeCall;
    use super::*;
    use majit_backend::FailArgSource;
    use majit_ir::descr::{SimpleFieldDescr, SimpleSizeDescr};
    use majit_ir::{FieldDescrInfo, Type};
    use std::cell::{Cell, RefCell};
    use std::sync::Arc;

    const FROM_SPACE: i64 = 0x1000;
    const TO_SPACE: i64 = 0x2000;
    const FIRST_ALLOC: i64 = 0x3000;

    /// Allocates a new object and simulates a minor collection that
    /// forwards `FROM_SPACE` to `TO_SPACE` on every resume ref root.
    struct MovingAllocator {
        next: Cell<i64>,
        stores: RefCell<Vec<(i64, i64)>>,
    }

    impl Default for MovingAllocator {
        fn default() -> Self {
            Self {
                next: Cell::new(FIRST_ALLOC),
                stores: RefCell::new(Vec::new()),
            }
        }
    }

    impl BlackholeAllocator for MovingAllocator {
        fn allocate_with_vtable(&self, _descr: &majit_ir::DescrRef, _vtable: usize) -> i64 {
            majit_gc::shadow_stack::walk_resume_ref_roots(|root| {
                if root.0 == FROM_SPACE as usize {
                    root.0 = TO_SPACE as usize;
                }
            });
            let ptr = self.next.get();
            self.next.set(ptr + 0x10);
            ptr
        }
        fn bh_new(&self, descr: &majit_ir::DescrRef) -> i64 {
            self.allocate_with_vtable(descr, 0)
        }
        fn bh_setfield_gc_r(&self, struct_ptr: i64, value: i64, _descr_info: &FieldDescrInfo) {
            self.stores.borrow_mut().push((struct_ptr, value));
        }
    }

    fn empty_virtual_obj(descr: majit_ir::DescrRef) -> VirtualInfo {
        VirtualInfo::VirtualObj {
            descr: Some(descr),
            type_id: 1,
            known_class: None,
            fields: Vec::new(),
            fielddescrs: Vec::new(),
            descr_size: 16,
        }
    }

    fn ref_field_descr() -> majit_ir::DescrRef {
        Arc::new(SimpleFieldDescr::new(1, 0, 8, Type::Ref, false))
    }

    fn pending_entry(target_tagged: i16, value_tagged: i16) -> majit_ir::GuardPendingFieldEntry {
        majit_ir::GuardPendingFieldEntry {
            descr: ref_field_descr(),
            item_index: -1,
            target: majit_ir::operand::Operand::None,
            value: majit_ir::operand::Operand::None,
            target_tagged,
            value_tagged,
        }
    }

    fn size_descr() -> majit_ir::DescrRef {
        Arc::new(SimpleSizeDescr::new(0x3000_00aa, 16, 1)) as majit_ir::DescrRef
    }

    /// `resume.py _prepare_pendingfields` decodes the target then the value;
    /// every ref is GC-tracked. A virtual value's allocate can collect and
    /// move a virtual target already in `virtuals_cache`. Re-read
    /// `virtuals_cache.get_ptr` after the value is resolved.
    #[test]
    fn prepare_guard_pendingfields_rereads_virtual_target_after_value_alloc() {
        let _test_gil = crate::test_gil();
        let alloc = MovingAllocator::default();
        let virtuals = [
            empty_virtual_obj(size_descr()),
            empty_virtual_obj(size_descr()),
        ];
        let pending = [pending_entry(
            tag(0, TAGVIRTUAL).unwrap(),
            tag(1, TAGVIRTUAL).unwrap(),
        )];
        let mut reader = ResumeDataDirectReader::new(
            &[0, 0],
            &[],
            &[],
            None,
            FailArgSource::Slice(&[]),
            None,
            &alloc,
        );
        reader._prepare_virtuals(Some(&virtuals));
        reader.virtuals_cache.set_ptr(0, FROM_SPACE);
        let roots_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
        unsafe {
            majit_gc::shadow_stack::push_resume_ref_roots(
                &mut reader.virtuals_cache.virtuals_ptr_cache,
            );
        }
        reader._prepare_pendingfields(&pending);
        majit_gc::shadow_stack::pop_resume_ref_roots_to(roots_depth);

        let live_target = reader.virtuals_cache.get_ptr(0);
        assert_eq!(
            *alloc.stores.borrow(),
            vec![(live_target, reader.virtuals_cache.get_ptr(1))],
            "store must use the forwarded virtual target, not the pre-value-alloc pointer"
        );
        assert_ne!(
            live_target, FROM_SPACE,
            "value materialization must have collected the pre-seeded target"
        );
    }

    /// TAGBOX pending-field targets live in the deadframe. Re-read that
    /// rooted slot after the value's allocate, matching
    /// `decode_ref` TAGBOX (`cpu.get_ref_value`).
    #[test]
    fn prepare_guard_pendingfields_rereads_tagbox_target_after_value_alloc() {
        let _test_gil = crate::test_gil();
        let alloc = MovingAllocator::default();
        let virtuals = [empty_virtual_obj(size_descr())];
        let pending = [pending_entry(
            tag(0, TAGBOX).unwrap(),
            tag(0, TAGVIRTUAL).unwrap(),
        )];
        let mut deadframe = [FROM_SPACE];
        let _dead = unsafe { DeadFrameRefRoots::enter(&mut deadframe, |_| true) };
        let mut reader = ResumeDataDirectReader::new(
            &[0, 0],
            &[],
            &[],
            None,
            FailArgSource::Slice(&deadframe),
            None,
            &alloc,
        );
        reader._prepare_virtuals(Some(&virtuals));
        let roots_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
        unsafe {
            majit_gc::shadow_stack::push_resume_ref_roots(
                &mut reader.virtuals_cache.virtuals_ptr_cache,
            );
        }
        reader._prepare_pendingfields(&pending);
        majit_gc::shadow_stack::pop_resume_ref_roots_to(roots_depth);

        assert_eq!(deadframe[0], TO_SPACE);
        assert_eq!(
            *alloc.stores.borrow(),
            vec![(TO_SPACE, reader.virtuals_cache.get_ptr(0))],
            "store must use the forwarded TAGBOX deadframe slot"
        );
    }

    /// resume.py `concat_strings` / `concat_unicodes` keep `str1` in a
    /// GC-traced local while `str2 = self.decode_ref(str2num)` materializes
    /// a virtual, and that allocation can collect. The concat gets the
    /// forwarded `str1`.
    #[test]
    fn concat_strings_rereads_str1_after_str2_alloc() {
        static CALLS: std::sync::Mutex<Vec<(i64, i64)>> = std::sync::Mutex::new(Vec::new());
        extern "C" fn record_concat(str1: i64, str2: i64) -> i64 {
            CALLS.lock().unwrap().push((str1, str2));
            0
        }
        let _test_gil = crate::test_gil();
        CALLS.lock().unwrap().clear();
        let mut cic = majit_ir::CallInfoCollection::new();
        for oopspec in [
            majit_ir::OopSpecIndex::StrConcat,
            majit_ir::OopSpecIndex::UniConcat,
        ] {
            let calldescr = crate::make_call_descr_with_effect(
                &[Type::Ref, Type::Ref],
                Type::Ref,
                majit_ir::EffectInfo::const_new(
                    majit_ir::ExtraEffect::ElidableOrMemoryError,
                    oopspec,
                ),
            );
            cic.add(
                oopspec,
                calldescr,
                record_concat as *const () as usize as u64,
            );
        }
        let alloc = MovingAllocator::default();
        let virtuals = [
            empty_virtual_obj(size_descr()),
            empty_virtual_obj(size_descr()),
        ];
        let deadframe = [FROM_SPACE];
        let mut reader = ResumeDataDirectReader::new(
            &[0, 0],
            &[],
            &[],
            Some(&cic),
            FailArgSource::Slice(&deadframe),
            None,
            &alloc,
        );
        reader._prepare_virtuals(Some(&virtuals));
        let roots_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
        unsafe {
            majit_gc::shadow_stack::push_resume_ref_roots(
                &mut reader.virtuals_cache.virtuals_ptr_cache,
            );
        }
        // Each call materializes a fresh virtual as `str2`, so each collects.
        let str1 = ResumeValueSource::FailArg(0);
        reader.concat_strings(&str1, &ResumeValueSource::Virtual(0));
        reader.concat_unicodes(&str1, &ResumeValueSource::Virtual(1));
        majit_gc::shadow_stack::pop_resume_ref_roots_to(roots_depth);

        assert_eq!(
            *CALLS.lock().unwrap(),
            vec![
                (TO_SPACE, reader.virtuals_cache.get_ptr(0)),
                (TO_SPACE, reader.virtuals_cache.get_ptr(1)),
            ],
            "the OS_STR_CONCAT / OS_UNI_CONCAT helper must get the forwarded str1"
        );
    }

    /// resume.py `allocate_raw_buffer` takes only the calldescr from
    /// `callinfo_for_oopspec(OS_RAW_MALLOC_VARSIZE_CHAR)` and calls the
    /// virtual's own `func` with `[size]` through `cpu.bh_call_i`.
    #[test]
    fn allocate_raw_buffer_calls_func_with_the_oopspec_calldescr() {
        extern "C" fn fake_malloc(size: i64) -> i64 {
            0x10_0000 + size
        }
        let _test_gil = crate::test_gil();
        let mut cic = majit_ir::CallInfoCollection::new();
        let calldescr = crate::make_call_descr_with_effect(
            &[Type::Int],
            Type::Int,
            majit_ir::EffectInfo::const_new(
                majit_ir::ExtraEffect::CanRaise,
                majit_ir::OopSpecIndex::RawMallocVarsizeChar,
            ),
        );
        cic.add(
            majit_ir::OopSpecIndex::RawMallocVarsizeChar,
            calldescr,
            0xdead,
        );
        let reader = ResumeDataDirectReader::new(
            &[0, 0],
            &[],
            &[],
            Some(&cic),
            FailArgSource::Slice(&[]),
            None,
            &NullAllocator,
        );
        let buffer = reader.allocate_raw_buffer(fake_malloc as *const () as usize as i64, 24);
        assert_eq!(buffer, 0x10_0000 + 24);
    }

    /// resume.py `consume_virtualref_info` keeps `virtual` in a GC-traced
    /// local while `vref = self.next_ref()` materializes the vref, and that
    /// allocation can collect. `continue_tracing` gets the forwarded virtual.
    #[test]
    fn consume_virtualref_info_rereads_virtual_after_vref_alloc() {
        struct RecordingVRefInfo(RefCell<Vec<(i64, i64)>>);
        impl VRefInfo for RecordingVRefInfo {
            fn continue_tracing(&self, vref: i64, virtual_ref: i64) {
                self.0.borrow_mut().push((vref, virtual_ref));
            }
        }
        let _test_gil = crate::test_gil();
        let alloc = MovingAllocator::default();
        let virtuals = [empty_virtual_obj(size_descr())];
        // Header (`items_resume_section`, `count`), then one [virtual, vref] pair.
        let numb = majit_ir::resumecode::create_numbering(&[
            0,
            0,
            1,
            i32::from(tag(0, TAGBOX).unwrap()),
            i32::from(tag(0, TAGVIRTUAL).unwrap()),
        ]);
        let deadframe = [FROM_SPACE];
        let mut reader = ResumeDataDirectReader::new_bound(
            &numb,
            &[],
            &[],
            None,
            FailArgSource::Slice(&deadframe),
            None,
            &alloc,
        );
        reader._prepare_virtuals(Some(&virtuals));
        let roots_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
        unsafe {
            majit_gc::shadow_stack::push_resume_ref_roots(
                &mut reader.virtuals_cache.virtuals_ptr_cache,
            );
        }
        let vrefinfo = RecordingVRefInfo(RefCell::new(Vec::new()));
        reader.consume_virtualref_info(Some(&vrefinfo));
        majit_gc::shadow_stack::pop_resume_ref_roots_to(roots_depth);

        assert_eq!(
            *vrefinfo.0.borrow(),
            vec![(reader.virtuals_cache.get_ptr(0), TO_SPACE)],
            "continue_tracing must get the virtual forwarded by the vref's allocation"
        );
    }

    /// resume.py `_prepare_pendingfields` decodes the target
    /// (`struct = decode_ref(num)`) before `setfield` decodes the value.
    #[test]
    fn prepare_guard_pendingfields_decodes_target_before_value() {
        let _test_gil = crate::test_gil();
        let alloc = MovingAllocator::default();
        let target_tagged = tag(0, TAGBOX).unwrap();
        let value_tagged = tag(1, TAGBOX).unwrap();
        let pending = [pending_entry(target_tagged, value_tagged)];
        let deadframe = [0x1110, 0x2220];
        let mut reader = ResumeDataDirectReader::new(
            &[0, 0],
            &[],
            &[],
            None,
            FailArgSource::Slice(&deadframe),
            None,
            &alloc,
        );
        reader._prepare_pendingfields(&pending);
        assert_eq!(
            reader.decode_calls.first().copied(),
            Some(ResumeDecodeCall::Ref(target_tagged)),
            "resume.py `_prepare_pendingfields`: struct = decode_ref(num) before the value"
        );
        let value_pos = reader
            .decode_calls
            .iter()
            .position(|&c| c == ResumeDecodeCall::Ref(value_tagged));
        let target_pos = reader
            .decode_calls
            .iter()
            .position(|&c| c == ResumeDecodeCall::Ref(target_tagged));
        assert!(
            target_pos.is_some() && value_pos.is_some() && target_pos < value_pos,
            "target decode must precede value decode, got {:?}",
            reader.decode_calls
        );
        assert_eq!(
            *alloc.stores.borrow(),
            vec![(0x1110, 0x2220)],
            "setfield must still store the TAGBOX target and value"
        );
    }
}

#[cfg(test)]
mod deadframe_owner_tests {
    use super::*;
    use majit_backend::FailArgSource;
    use majit_backend::deadframe::JitFrameDeadFrame;
    use majit_backend::jitframe::{JitFrame, alloc_off_gc_jitframe, free_off_gc_jitframe};
    use majit_ir::{SimpleFailDescr, Type};

    struct NoAlloc;

    impl BlackholeAllocator for NoAlloc {}

    fn walked_owner_count() -> usize {
        let mut n = 0;
        majit_gc::shadow_stack::walk_roots(|_| n += 1);
        n
    }

    /// `FailArgSource::from_held_root` reuses the `DeadFrame` word-stack slot.
    /// `bind_deadframe_root` must not register a second jitframe GCREF;
    /// TAGBOX `decode_int` / `cpu_get_value` reread `ShadowRoot::get`
    /// after a forwarding store.
    #[test]
    fn bind_deadframe_root_rereads_the_owner_slot_and_does_not_push_a_copy() {
        let _test_gil = crate::test_gil();
        let from = alloc_off_gc_jitframe(JitFrame::alloc_size(4));
        let to = alloc_off_gc_jitframe(JitFrame::alloc_size(4));
        assert!(!from.is_null() && !to.is_null());
        unsafe {
            JitFrame::init(from, std::ptr::null(), 4);
            JitFrame::init(to, std::ptr::null(), 4);
            majit_backend::llmodel::set_int_value(from, 0, 111);
            majit_backend::llmodel::set_int_value(to, 0, 222);
        }

        let baseline_owners = walked_owner_count();
        let depth0 = majit_gc::shadow_stack::depth();
        let baseline_resume = majit_gc::shadow_stack::resume_ref_roots_depth();
        let descr = SimpleFailDescr::new(0, vec![Type::Int]);
        let deadframe = majit_backend::DeadFrame::JitFrame(JitFrameDeadFrame::from_shadow_root(
            ShadowRoot::new(GcRef(from as usize)),
        ));
        assert_eq!(walked_owner_count(), baseline_owners + 1);
        assert_eq!(majit_gc::shadow_stack::depth(), depth0 + 1);

        {
            let root = deadframe
                .as_jitframe()
                .expect("JitFrame deadframe")
                .shadow_root();
            let source = FailArgSource::from_held_root(root, &descr, 1);
            let alloc = NoAlloc;
            let mut reader =
                ResumeDataDirectReader::new(&[0, 0], &[], &[], None, source, None, &alloc);
            let mut bound = reader.bind_deadframe_root();
            let mut saw_from = false;
            majit_gc::shadow_stack::walk_resume_ref_roots(|slot| {
                if slot.0 == from as usize {
                    saw_from = true;
                }
            });
            assert!(
                !saw_from,
                "the owner ShadowRoot already covers the jitframe"
            );
            assert_eq!(
                majit_gc::shadow_stack::resume_ref_roots_depth(),
                baseline_resume
            );

            majit_gc::shadow_stack::walk_roots(|slot| {
                if slot.0 == from as usize {
                    *slot = GcRef(to as usize);
                }
            });
            let tagged = tag(0, TAGBOX).unwrap();
            assert_eq!(
                bound.decode_int(tagged),
                222,
                "TAGBOX decode_int must load through the forwarded owner slot"
            );
            drop(bound);
            drop(reader);
        }

        assert_eq!(
            majit_gc::shadow_stack::resume_ref_roots_depth(),
            baseline_resume
        );
        assert_eq!(walked_owner_count(), baseline_owners + 1);
        assert_eq!(majit_gc::shadow_stack::depth(), depth0 + 1);
        drop(deadframe);
        assert_eq!(walked_owner_count(), baseline_owners);
        assert_eq!(majit_gc::shadow_stack::depth(), depth0);

        unsafe {
            free_off_gc_jitframe(from);
            free_off_gc_jitframe(to);
        }
    }
}

/// resume.py blackhole_from_resumedata
///
/// Build a chain of BlackholeInterpreters from encoded resume data.
/// Returns the topmost (innermost) interpreter.
///
/// `resolve_jitcode` corresponds to RPython's `jitcodes[jitcode_pos]` lookup
/// (`resume.py`). Matches upstream's `(jitcode, pc)` tuple result.
///
/// `Borrowed` is the list-index result (`jitcodes[jitcode_pos]`): the table
/// keeps the `Arc`, and `setposition` stores it on the interp. `Owned` is
/// only for a lookup whose `Arc` does not outlive the call (pyre-jit's
/// `pyjitcode_for_jitcode_index` temporary).
pub enum JitCodeHandle<'a> {
    Borrowed(&'a std::sync::Arc<crate::jitcode::JitCode>),
    Owned(std::sync::Arc<crate::jitcode::JitCode>),
}

impl JitCodeHandle<'_> {
    #[inline]
    pub fn as_arc(&self) -> &std::sync::Arc<crate::jitcode::JitCode> {
        match self {
            Self::Borrowed(jitcode) => jitcode,
            Self::Owned(jitcode) => jitcode,
        }
    }
}

pub struct ResolvedJitCode<'a> {
    pub jitcode: JitCodeHandle<'a>,
    pub pc: usize,
    pub virtualizable_stack_base: Option<usize>,
}

impl<'a> ResolvedJitCode<'a> {
    pub fn new(jitcode: std::sync::Arc<crate::jitcode::JitCode>, pc: usize) -> Self {
        Self {
            jitcode: JitCodeHandle::Owned(jitcode),
            pc,
            virtualizable_stack_base: None,
        }
    }

    pub fn borrowed(jitcode: &'a std::sync::Arc<crate::jitcode::JitCode>, pc: usize) -> Self {
        Self {
            jitcode: JitCodeHandle::Borrowed(jitcode),
            pc,
            virtualizable_stack_base: None,
        }
    }

    pub fn with_virtualizable_stack_base(mut self, stack_base: usize) -> Self {
        self.virtualizable_stack_base = Some(stack_base);
        self
    }
}

/// The live register indices of a guard's resume frame, split by the three
/// liveness banks (int / ref / float).  A frame decoded by
/// `rebuild_from_numbering` lays its `values` out in this same bank order
/// (all int-bank values, then all ref-bank, then float), so the i-th `int`
/// index here pairs with the i-th int-bank `RebuiltValue`.
#[derive(Default, Clone, Debug)]
pub struct FrameLivenessRegIndices {
    pub int: SmallVec<[u32; 16]>,
    pub ref_: SmallVec<[u32; 16]>,
    pub float: SmallVec<[u32; 16]>,
}

impl FrameLivenessRegIndices {
    pub fn total_len(&self) -> usize {
        self.int.len() + self.ref_.len() + self.float.len()
    }
}

/// `enumerate_vars` with each bank's indices collected into a vector, for a
/// reader that wants to look at the whole live set: the bridge debug log
/// (`MAJIT_BRIDGE_DEBUG`) and the tests.
///
/// The bridge entry does not go through this. `consume_portal_resume_section`
/// and `bridge_from_guard_resume_position` drive `enumerate_vars` directly and
/// pair each index with the next rebuilt value in the callback, as
/// `resume.py ResumeDataBoxReader.consume_boxes` does.
///
/// Returns empty banks when `pc` is not a decodable liveness startpoint
/// (`JitCode::can_decode_live_vars` is false, or the three length bytes do
/// not fit in `all_liveness`). `JitCode::get_live_vars_info` asserts on a
/// missing startpoint (`MissingLiveness`); a frame resuming through the
/// Python pc legitimately has no JitCode liveness at this coordinate, so
/// this declines instead of panicking. An empty return can mask a genuinely
/// bad resume coordinate, so each decline is logged under
/// `MAJIT_BRIDGE_DEBUG`.
pub fn read_frame_liveness_reg_indices(
    jitcode: &crate::jitcode::JitCode,
    pc: usize,
    op_live: u8,
    all_liveness: &[u8],
) -> FrameLivenessRegIndices {
    if !jitcode.can_decode_live_vars(pc, op_live) {
        if crate::bridge_debug_enabled() {
            eprintln!(
                "[bridgeB] read_frame_liveness_reg_indices: no liveness startpoint at pc={pc} op_live={op_live} — declining (empty banks)"
            );
        }
        return FrameLivenessRegIndices::default();
    }
    let info = jitcode.get_live_vars_info(pc, op_live);
    if !majit_jitcode::liveness::liveness_record_is_complete(all_liveness, info) {
        if crate::bridge_debug_enabled() {
            eprintln!(
                "[bridgeB] read_frame_liveness_reg_indices: liveness info {info} incomplete (len={}) at pc={pc} — declining (empty banks)",
                all_liveness.len()
            );
        }
        return FrameLivenessRegIndices::default();
    }
    // `enumerate_vars` yields exactly these many indices per bank.
    let mut int = SmallVec::<[u32; 16]>::with_capacity(all_liveness[info] as usize);
    let mut ref_ = SmallVec::<[u32; 16]>::with_capacity(all_liveness[info + 1] as usize);
    let mut float = SmallVec::<[u32; 16]>::with_capacity(all_liveness[info + 2] as usize);
    // SAFETY: `liveness_record_is_complete` proved the three count bytes
    // and the three `encode_liveness` banks of those lengths
    // (`jitcode.py` `enumerate_vars`).
    unsafe {
        majit_jitcode::codewriter::jitcode::enumerate_vars(
            info,
            all_liveness,
            |index| int.push(index),
            |index| ref_.push(index),
            |index| float.push(index),
        );
    }
    FrameLivenessRegIndices { int, ref_, float }
}

#[cfg(test)]
mod liveness_bank_tests {
    use super::{FrameLivenessRegIndices, read_frame_liveness_reg_indices};
    use crate::jitcode::JitCode;
    use crate::jitcode::insns::BC_LIVE;
    use majit_jitcode::codewriter::liveness::encode_liveness;
    use majit_jitcode::jitcode::JitCodeBody;

    fn live_jitcode() -> JitCode {
        let mut startpoints = indexmap::IndexSet::new();
        startpoints.insert(0);
        let jc = JitCode::new("liveness-banks");
        jc.set_body(JitCodeBody {
            code: vec![BC_LIVE, 0, 0],
            startpoints: Some(startpoints),
            ..JitCodeBody::default()
        });
        jc
    }

    fn record(int: &[u8], ref_: &[u8], float: &[u8]) -> Vec<u8> {
        let mut buf = vec![int.len() as u8, ref_.len() as u8, float.len() as u8];
        for live in [int, ref_, float] {
            buf.extend_from_slice(&encode_liveness(live));
        }
        buf
    }

    fn indices(int: &[u8], ref_: &[u8], float: &[u8]) -> FrameLivenessRegIndices {
        let jc = live_jitcode();
        let all = record(int, ref_, float);
        read_frame_liveness_reg_indices(&jc, 0, BC_LIVE, &all)
    }

    fn regs(n: u8) -> Vec<u8> {
        (0..n).collect()
    }

    fn as_u32(live: &[u8]) -> Vec<u32> {
        live.iter().map(|&i| i as u32).collect()
    }

    #[test]
    fn read_frame_liveness_reg_indices_covers_empty_inline_and_heap_banks() {
        let _test_gil = crate::test_gil();
        let empty = indices(&[], &[], &[]);
        assert_eq!(empty.int.as_slice(), &[] as &[u32]);
        assert_eq!(empty.ref_.as_slice(), &[] as &[u32]);
        assert_eq!(empty.float.as_slice(), &[] as &[u32]);

        for n in [16u8, 17] {
            let live = regs(n);
            let want = as_u32(&live);
            let int_only = indices(&live, &[], &[]);
            assert_eq!(int_only.int.as_slice(), want.as_slice());
            assert_eq!(int_only.ref_.as_slice(), &[] as &[u32]);
            assert_eq!(int_only.float.as_slice(), &[] as &[u32]);
            let ref_only = indices(&[], &live, &[]);
            assert_eq!(ref_only.int.as_slice(), &[] as &[u32]);
            assert_eq!(ref_only.ref_.as_slice(), want.as_slice());
            assert_eq!(ref_only.float.as_slice(), &[] as &[u32]);
            let float_only = indices(&[], &[], &live);
            assert_eq!(float_only.int.as_slice(), &[] as &[u32]);
            assert_eq!(float_only.ref_.as_slice(), &[] as &[u32]);
            assert_eq!(float_only.float.as_slice(), want.as_slice());
        }

        let mixed_int = regs(16);
        let mixed_ref = regs(17);
        let mixed_float = regs(0);
        let mixed = indices(&mixed_int, &mixed_ref, &mixed_float);
        assert_eq!(mixed.int.as_slice(), as_u32(&mixed_int).as_slice());
        assert_eq!(mixed.ref_.as_slice(), as_u32(&mixed_ref).as_slice());
        assert_eq!(mixed.float.as_slice(), &[] as &[u32]);
        let mut order = Vec::new();
        order.extend(mixed.int.iter().copied());
        order.extend(mixed.ref_.iter().copied());
        order.extend(mixed.float.iter().copied());
        let mut want_order = as_u32(&mixed_int);
        want_order.extend(as_u32(&mixed_ref));
        assert_eq!(order, want_order);
    }
}

#[cfg(test)]
mod numbering_encode_tests {
    use majit_ir::resumecode::Writer;

    #[test]
    fn encode_into_matches_encode_bytes_at_varint_boundaries() {
        let _test_gil = crate::test_gil();
        let values: &[i32] = &[
            0,
            63,
            64,
            -64,
            -65,
            8191,
            8192,
            -8192,
            -8193,
            (1 << 20) - 1,
            1 << 20,
            (1 << 24) - 1,
        ];
        let mut w = Writer::new(values.len());
        for &v in values {
            w.append_short(v);
        }
        let encoded = w.encode_bytes();
        assert_eq!(w.encoded_len(), encoded.len());
        let mut into = vec![0u8; w.encoded_len()];
        w.encode_into(&mut into);
        assert_eq!(into, encoded);
        assert_eq!(w.create_numbering().as_slice(), encoded.as_slice());
    }
}

/// One `resume.py` `ResumeDataBoxReader.decode_box` result: the box to
/// store in the live register, and the concrete bits
/// `_copy_data_from_miframe` reads back.
///
/// `decode_box` always returns a box and `assert box.type == kind`.
/// `ResumeDataLoopMemo._number_boxes` numbers a live slot as TAGBOX,
/// TAGCONST/TAGINT, or TAGVIRTUAL; `UNINITIALIZED` is `_gettagged` for a
/// missing virtual field, not a live register. `TAGVIRTUAL` is
/// `getvirtual_ptr` (`materialize_bridge_virtual`) before this helper
/// runs. A leftover `Virtual`, `Unassigned`, or a TAGBOX past the
/// deadframe is malformed resume data.
pub fn resume_register_box(
    value: &majit_ir::resumedata::RebuiltValue,
    fail_values: &[i64],
    rd_consts: &[majit_ir::Const],
) -> (majit_ir::OpRef, i64) {
    use majit_ir::resumedata::RebuiltValue;
    match value {
        RebuiltValue::Box(n, kind) => {
            let bits = *fail_values.get(*n).unwrap_or_else(|| {
                panic!(
                    "resume.py decode_box: liveboxes[{n}] is past the deadframe (len {})",
                    fail_values.len()
                )
            });
            (majit_ir::OpRef::input_arg_typed(*n as u32, *kind), bits)
        }
        RebuiltValue::Const(_) | RebuiltValue::ConstRef(_) => {
            let c = value.const_at_use(rd_consts);
            match c {
                majit_ir::Const::Int(v) => (majit_ir::OpRef::const_int(v), v),
                majit_ir::Const::Ref(g) => (majit_ir::OpRef::const_ptr(g), g.0 as i64),
                majit_ir::Const::Float(f) => (majit_ir::OpRef::const_float(f), f.to_bits() as i64),
            }
        }
        RebuiltValue::Virtual(_) => {
            panic!("resume.py decode_box: TAGVIRTUAL is getvirtual_ptr, not a skipped slot")
        }
        RebuiltValue::Unassigned => {
            panic!("resume.py decode_box: UNINITIALIZED is not a live-register box")
        }
    }
}

/// RAII guard that pops every resume-construction ref-slice root pushed
/// `warmstate.py:416-422 handle_fail(deadframe, ...)` reads a failing guard's
/// exit values out of the JITFRAME, and the JITFRAME stays a GC root — the
/// collector forwards its `jf_gcmap` slots in place — for the whole deopt.
/// That matters because both halves of the deopt allocate: bridge tracing
/// (`compile.py:701-717`) and blackhole reconstruction (`resume.py`), and  allow-line-citation
/// a minor collection in either moves exactly the objects those exit values
/// name. `decode_ref`'s `TAGBOX` arm then reads the moved-from address.
///
/// pyre has no host-visible JITFRAME: the backend copies the exit values into
/// a host `Vec<i64>` when `execute_token` returns and hands that buffer down
/// through `handle_fail`. This scope gives the copy the rooting the JITFRAME
/// provided — registering the `Ref`-typed slots only, matching the gcmap's
/// precision rather than scanning the whole array (an `Int` slot whose value
/// happened to equal a nursery object start would otherwise be "forwarded"
/// into a different integer).
pub struct DeadFrameRefRoots {
    base_depth: usize,
}

impl DeadFrameRefRoots {
    /// Root every `Ref`-typed slot of `values` until the returned scope drops.
    /// `is_ref` selects the slots, and each is pushed as its own one-element
    /// slice so the non-`Ref` slots in between stay untouched.
    ///
    /// # Safety
    /// `values` must stay alive and at a fixed address for the scope's whole
    /// lifetime; the collector writes forwarded addresses back through the
    /// registered pointers.
    pub unsafe fn enter(values: &mut [i64], is_ref: impl Fn(usize) -> bool) -> Self {
        let base_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
        let base = values.as_mut_ptr();
        for index in 0..values.len() {
            if is_ref(index) {
                // SAFETY: `index < values.len()`, and the caller pins the
                // buffer for the scope. The collector is the only writer.
                unsafe {
                    majit_gc::shadow_stack::push_resume_ref_roots(std::slice::from_raw_parts_mut(
                        base.add(index),
                        1,
                    ));
                }
            }
        }
        DeadFrameRefRoots { base_depth }
    }
}

impl Drop for DeadFrameRefRoots {
    fn drop(&mut self) {
        majit_gc::shadow_stack::pop_resume_ref_roots_to(self.base_depth);
    }
}

/// during `blackhole_from_resumedata` back to the depth captured at entry.
/// Drop runs on ordinary return, `?` propagation, and panic unwind, so the
/// `virtuals_cache` / `registers_r` slices never outlive the construction
/// window in the GC root set.
pub struct ResumeRefRootsScope {
    _guard: majit_gc::shadow_stack::ResumeRefRootsDepthGuard,
}

impl ResumeRefRootsScope {
    /// Enter a lexical resume-root scope; the captured depth is restored on drop.
    pub(crate) fn enter() -> Self {
        ResumeRefRootsScope {
            // SAFETY: `ResumeRefRootsScope` is a lexical scope value.
            _guard: unsafe { majit_gc::shadow_stack::ResumeRefRootsDepthGuard::enter() },
        }
    }
}

pub fn prepare_resume_heap_with_roots<'a>(
    resumereader: &mut ResumeDataDirectReader<'a>,
    rd_virtuals: Option<&'a [VirtualInfo]>,
    rd_guard_pendingfields: Option<&[majit_ir::GuardPendingFieldEntry]>,
) -> ResumeRefRootsScope {
    // resume.py _prepare = _prepare_virtuals + _prepare_pendingfields.
    //
    // Root the lazily-filled `virtuals_cache` for the whole construction
    // window: decoding a virtual target (`getvirtual_ptr` → allocator)
    // materializes a fresh boxed object, and a minor collection triggered by a
    // later materialization relocates the already-built ones. The cache must be
    // rooted BEFORE the first materialization, including materialization that
    // happens while applying pending fields.
    let resume_roots = ResumeRefRootsScope::enter();
    // resume.py _prepare_virtuals
    resumereader._prepare_virtuals(rd_virtuals);
    unsafe {
        majit_gc::shadow_stack::push_resume_ref_roots(
            &mut resumereader.virtuals_cache.virtuals_ptr_cache,
        );
    }
    // resume.py _prepare_pendingfields
    if let Some(guard_pf) = rd_guard_pendingfields {
        resumereader._prepare_pendingfields(guard_pf);
    }
    resume_roots
}

/// `resume.py` `blackhole_from_resumedata`: `jitcode = jitcodes[jitcode_pos]`
/// then `curbh.setposition(jitcode, pc)`.
#[inline(always)]
fn setposition_from_jitcodes<'a>(
    jitcodes: &'a [std::sync::Arc<crate::jitcode::JitCode>],
    jitcode_pos: i32,
    pc: i32,
) -> Option<ResolvedJitCode<'a>> {
    let index = usize::try_from(jitcode_pos).ok()?;
    let resolved_pc = usize::try_from(pc).ok()?;
    let jitcode = jitcodes.get(index)?;
    Some(ResolvedJitCode::borrowed(jitcode, resolved_pc))
}

#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython metainterpreter routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and frame ownership"
)]
pub fn blackhole_from_resumedata<'a, P: crate::blackhole::BlackholeInterpPool>(
    builder: &mut P,
    jitcodes: &[std::sync::Arc<crate::jitcode::JitCode>],
    rd_consts: &'a [majit_ir::Const],
    all_liveness: &'a [u8],
    callinfocollection: Option<&'a majit_ir::CallInfoCollection>,
    deadframe: FailArgSource<'a>,
    rd_virtuals: Option<&'a [VirtualInfo]>,
    rd_guard_pendingfields: Option<&[majit_ir::GuardPendingFieldEntry]>,
    vrefinfo: Option<&dyn VRefInfo>,
    vinfo: Option<&dyn VirtualizableInfo>,
    ginfo: Option<&dyn GreenfieldInfo>,
    all_virtuals: Option<(Vec<i64>, Vec<i64>)>,
    allocator: &'a dyn BlackholeAllocator,
    numb_root: &'a majit_ir::NumberingRef,
) -> (Box<BlackholeInterpreter>, i64) {
    blackhole_from_resumedata_with(
        builder,
        |jitcode_pos, pc| setposition_from_jitcodes(jitcodes, jitcode_pos, pc),
        rd_consts,
        all_liveness,
        callinfocollection,
        deadframe,
        rd_virtuals,
        rd_guard_pendingfields,
        vrefinfo,
        vinfo,
        ginfo,
        all_virtuals,
        allocator,
        numb_root,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython metainterpreter routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and frame ownership"
)]
pub fn blackhole_from_resumedata_with<'a, 'jc, P, F>(
    builder: &mut P,
    resolve_jitcode: F,
    rd_consts: &'a [majit_ir::Const],
    all_liveness: &'a [u8],
    callinfocollection: Option<&'a majit_ir::CallInfoCollection>,
    deadframe: FailArgSource<'a>,
    rd_virtuals: Option<&'a [VirtualInfo]>,
    rd_guard_pendingfields: Option<&[majit_ir::GuardPendingFieldEntry]>,
    vrefinfo: Option<&dyn VRefInfo>,
    vinfo: Option<&dyn VirtualizableInfo>,
    ginfo: Option<&dyn GreenfieldInfo>,
    // resume.py `blackhole_from_resumedata(..., all_virtuals=None)`.
    // `Some` only when resuming from a GUARD_NOT_FORCED whose
    // `handle_async_forcing` already materialized the virtuals
    // (compile.py:956-958): the reader then runs with
    // `resume_after_guard_not_forced == 2`, reuses this cache and leaves
    // the already-forced virtualizable alone.
    all_virtuals: Option<(Vec<i64>, Vec<i64>)>,
    allocator: &'a dyn BlackholeAllocator,
    numb_root: &'a majit_ir::NumberingRef,
) -> (Box<BlackholeInterpreter>, i64)
where
    P: crate::blackhole::BlackholeInterpPool,
    F: Fn(i32, i32) -> Option<ResolvedJitCode<'jc>>,
{
    // resume.py:1315-1327 The initialization is stack-critical code: it
    // must not be interrupted by StackOverflow, otherwise the
    // jit_virtual_refs are left in a dangling state.
    //
    // RPython wraps the body in try/finally so _stop() runs on every
    // exit path. The RAII CriticalCodeGuard gives us Drop-based
    // guarantee — ordinary returns, `?` propagation, AND panic unwind
    // all re-enable the report_error flag.
    let _cc_guard = crate::CriticalCodeGuard::enter();
    // resume.py:1317-1321
    let resuming_after_guard_not_forced = all_virtuals.is_some();
    // Slice the numbering here (`resume.py` `blackhole_from_resumedata`
    // reads `storage.rd_numb`). The caller may allocate before this call,
    // and a minor would then decode the header from a stale slice while
    // the bind below reloads the rest.
    // `resume.py ResumeDataDirectReader` and the `resumecode.Reader` it
    // owns are nursery instances; the reader here is a stack value.
    majit_gc::charge_translated_nursery(
        RESUME_DIRECT_READER_NURSERY_BYTES + RESUMECODE_READER_NURSERY_BYTES,
    );
    let mut resumereader = ResumeDataDirectReader::new_bound(
        numb_root,
        rd_consts,
        all_liveness,
        callinfocollection,
        deadframe,
        all_virtuals,
        allocator,
    );

    let empty_pending = rd_guard_pendingfields.is_none_or(|p| p.is_empty());
    let empty_virtuals = rd_virtuals.is_none_or(|v| v.is_empty());
    let skip_prepare = !resuming_after_guard_not_forced && empty_virtuals && empty_pending;

    // `resume.py` traces `self.deadframe` and `Reader.code`. The jitframe
    // is the `DeadFrame` owner slot; bind registers MiniMark numbering.
    // The guard keeps the reader from moving. `numb_next_item` indexes
    // `Reader.code` for the rest of this window (`ResumeGuardDescr.rd_numb`
    // holds the numbering). Frame reconstruction calls `resolve_jitcode`
    // and `handle_rvmprof_enter`, which may collect, so the root is held
    // across the frame loop too.
    let mut resumereader = resumereader.bind_deadframe_root();
    let _resume_roots = if resuming_after_guard_not_forced {
        Some(prepare_resume_heap_with_roots(
            &mut *resumereader,
            None,
            None,
        ))
    } else if skip_prepare {
        None
    } else {
        Some(prepare_resume_heap_with_roots(
            &mut *resumereader,
            rd_virtuals,
            rd_guard_pendingfields,
        ))
    };

    // resume.py blackhole_from_resumedata: consume_vref_and_vable
    resumereader.consume_vref_and_vable(vrefinfo, vinfo, ginfo);
    drop(_cc_guard);

    rebuild_bh_frames(
        &mut *resumereader,
        builder,
        &resolve_jitcode,
        vinfo,
        numb_root,
    )
}

#[inline(always)]
fn rebuild_bh_frames<'a, 'jc, P, F>(
    reader: &mut ResumeDataDirectReader<'a>,
    builder: &mut P,
    resolve_jitcode: &F,
    vinfo: Option<&dyn VirtualizableInfo>,
    numb_root: &'a majit_ir::NumberingRef,
) -> (Box<BlackholeInterpreter>, i64)
where
    P: crate::blackhole::BlackholeInterpPool,
    F: Fn(i32, i32) -> Option<ResolvedJitCode<'jc>>,
{
    // Build chain bottom-up: first frame acquired is the outermost.
    let mut curbh: Option<Box<BlackholeInterpreter>> = None;

    while !reader.done_reading() {
        let mut nextbh = if curbh.is_none() {
            builder.with_builder(|builder| {
                let mut nextbh = builder.acquire_interp();
                nextbh.state_field_layout = builder.state_field_layout.clone();
                nextbh
            })
        } else {
            builder.acquire_interp()
        };
        nextbh.nextblackholeinterp = curbh;

        let (jitcode_pos, pc) = reader.read_jitcode_pos_pc();
        let resolved = resolve_jitcode(jitcode_pos, pc).unwrap_or_else(|| {
            stale_numbering_panic(numb_root, reader, jitcode_pos, pc);
        });
        if crate::bh_debug_enabled() {
            log_bh_frame(jitcode_pos, pc, resolved.pc);
        }
        nextbh.setposition_ref(resolved.jitcode.as_arc(), resolved.pc);
        if let Some(stack_base) = resolved.virtualizable_stack_base {
            nextbh.virtualizable_stack_base = stack_base;
        }

        reader.consume_one_section(&mut nextbh, vinfo);
        nextbh.handle_rvmprof_enter();

        curbh = Some(nextbh);
    }

    let virtualizable_ptr = reader.virtualizable_ptr;
    let curbh = curbh.expect("blackhole_from_resumedata: resume data contains no frame");
    (curbh, virtualizable_ptr)
}

#[cold]
#[inline(never)]
fn log_bh_frame(jitcode_pos: i32, pc: i32, resolved_pc: usize) {
    eprintln!("[bh-frame] jitcode_pos={jitcode_pos} encoded_pc={pc} resolved_pc={resolved_pc}");
}

#[cold]
#[inline(never)]
fn stale_numbering_panic(
    numb_root: &majit_ir::NumberingRef,
    reader: &ResumeDataDirectReader<'_>,
    jitcode_pos: i32,
    pc: i32,
) -> ! {
    let live = numb_root.as_slice();
    let n = live.len().min(16);
    let unpacked = majit_ir::resumecode::unpack_all(live);
    eprintln!(
        "STALE_NUMBERING site=blackhole_from_resumedata payload={:#x} len={} first={:02x?} \
         jitcode_pos={jitcode_pos} pc={pc} cur_pos={} items_read={} \
         items_resume={} count={} live_ptr={:#x} unpacked={unpacked:?}",
        numb_root.payload_addr(),
        live.len(),
        &live[..n],
        reader.resumecodereader.cur_pos,
        reader.resumecodereader.items_read,
        reader.items_resume_section,
        reader.count,
        live.as_ptr() as usize,
    );
    panic!("blackhole_from_resumedata: invalid jitcode index {jitcode_pos} at pc {pc}")
}

/// resume.py force_from_resumedata
///
/// Force all virtuals from resume data without running a blackhole.
/// Used for GUARD_NOT_FORCED handling.
///
/// Returns (virtuals_cache_ptr, virtuals_cache_int) — RPython VirtualCache
/// parity — plus the virtualizable the vable section named, which the caller
/// writes onto the deadframe via `cpu.set_savedata_ref`.
#[allow(clippy::needless_lifetimes)]
#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython metainterpreter routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and frame ownership"
)]
pub fn force_from_resumedata<'a>(
    profiler: &crate::jitprof::JitProfiler,
    rd_consts: &'a [majit_ir::Const],
    all_liveness: &'a [u8],
    callinfocollection: Option<&'a majit_ir::CallInfoCollection>,
    deadframe: FailArgSource<'a>,
    rd_virtuals: Option<&'a [VirtualInfo]>,
    rd_guard_pendingfields: Option<&[majit_ir::GuardPendingFieldEntry]>,
    vrefinfo: Option<&dyn VRefInfo>,
    vinfo: Option<&dyn VirtualizableInfo>,
    ginfo: Option<&dyn GreenfieldInfo>,
    allocator: &'a dyn BlackholeAllocator,
    numb_root: &'a majit_ir::NumberingRef,
) -> (Vec<i64>, Vec<i64>, i64) {
    let _bh_phase = majit_gc::BhProbePhase::enter("resume");
    // resume.py:1346
    profiler.count(crate::pyjitpl::counters::FORCE_VIRTUALIZABLES, 1);
    // resume.py:1347-1348
    // Slice the numbering here, not at the caller. The caller may
    // allocate before this call, and a minor would then decode the
    // header from a stale slice while the bind below reloads the rest.
    let rd_numb = numb_root.as_slice();
    let mut resumereader = ResumeDataDirectReader::new(
        rd_numb,
        rd_consts,
        all_liveness,
        callinfocollection,
        deadframe,
        None,
        allocator,
    );
    resumereader.resumecodereader.bind_numbering(numb_root);
    let mut resumereader = resumereader.bind_deadframe_root();
    // resume.py common-case __init__ calls self._prepare(storage)
    // before handling_async_forcing() flips the GUARD_NOT_FORCED state.
    //
    // The scope must outlive `force_all_virtuals` below. `getvirtual_ptr`
    // returns the cache slot rather than `allocate`'s result precisely because
    // a materialization collection is expected to forward that slot in place;
    // with a bare `prepare` the slice is registered nowhere, so a minor
    // triggered while materializing virtual N leaves every virtual already
    // written for N-1 pointing into from-space, and a major sweeps them.
    let _resume_roots =
        prepare_resume_heap_with_roots(&mut *resumereader, rd_virtuals, rd_guard_pendingfields);
    resumereader.handling_async_forcing();
    // resume.py:1350
    resumereader.consume_vref_and_vable(vrefinfo, vinfo, ginfo);
    // resume.py:1404 the virtualizable the vable section just named. The scope
    // above roots `virtuals_ptr_cache` only, not this field, so nothing would
    // forward the reader's slot in place — read it before `force_all_virtuals`
    // allocates. The value stays valid across that window because a
    // virtualizable is an interpreter-created frame from `FrameBox::new` →
    // `try_gc_alloc_stable_raw`, which no collection moves.
    let virtualizable_ptr = resumereader.virtualizable_ptr;
    // resume.py: return resumereader.force_all_virtuals()
    let (ptrs, ints) = resumereader.force_all_virtuals();
    (ptrs.to_vec(), ints.to_vec(), virtualizable_ptr)
}
