//! Shared frame-owned state for the walker's remaining semantic mirrors.
//!
//! `pyjitpl.py MIFrame` owns its live values; `MetaInterp.replace_box` updates
//! every frame synchronously. Until the semantic/color mirrors disappear,
//! they must share that ownership and GC lifetime instead of being copied
//! between a suspended SubWalkFrame and its active WalkContext.

use super::{CalleeLocalsShadow, ConcreteValue};
use majit_ir::{GcRef, OpRef, Value};
use std::cell::{Cell, Ref, RefCell, RefMut};
use std::rc::Rc;

/// Shared immutable-length list of outer active boxes (`Option<Rc<[Cell<OpRef>]>>`),
/// mirroring [`super::RegisterBank`]. Cloning across nested helper sub-walks is
/// one `Rc::clone` with zero heap allocation or `memmove`; GC forwarding and
/// `replace_box` update each `Cell<OpRef>` in place.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct OuterActiveBoxes(Option<Rc<[Cell<OpRef>]>>);

impl OuterActiveBoxes {
    pub const EMPTY: Self = Self(None);

    #[inline]
    pub fn from_vec(values: Vec<OpRef>) -> Self {
        if values.is_empty() {
            Self::EMPTY
        } else {
            let slots: Vec<Cell<OpRef>> = values.into_iter().map(Cell::new).collect();
            Self(Some(Rc::from(slots)))
        }
    }

    #[inline]
    pub fn from_slice(values: &[OpRef]) -> Self {
        if values.is_empty() {
            Self::EMPTY
        } else {
            let slots: Vec<Cell<OpRef>> = values.iter().copied().map(Cell::new).collect();
            Self(Some(Rc::from(slots)))
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |slots| slots.len())
    }

    #[inline]
    pub fn to_vec(&self) -> Vec<OpRef> {
        match self.0.as_ref() {
            None => Vec::new(),
            Some(slots) => slots.iter().map(Cell::get).collect(),
        }
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = OpRef> + '_ {
        self.0.as_deref().unwrap_or(&[]).iter().map(Cell::get)
    }

    #[inline]
    pub fn replace_box(&self, oldbox: OpRef, newbox: OpRef) {
        if let Some(slots) = self.0.as_ref() {
            for slot in slots.iter() {
                if slot.get() == oldbox {
                    slot.set(newbox);
                }
            }
        }
    }

    pub(crate) fn walk_gc_roots(
        &self,
        owner: majit_metainterp::FrontendResrefOwner,
        visitor: &mut dyn FnMut(&mut GcRef),
    ) {
        let Some(slots) = self.0.as_ref() else {
            return;
        };
        for slot in slots.iter() {
            let mut op = slot.get();
            super::walk_frontend_box(&mut op, owner, visitor);
            slot.set(op);
        }
    }
}

impl From<Vec<OpRef>> for OuterActiveBoxes {
    #[inline]
    fn from(values: Vec<OpRef>) -> Self {
        Self::from_vec(values)
    }
}

impl std::fmt::Debug for OuterActiveBoxes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl PartialEq<[OpRef]> for OuterActiveBoxes {
    fn eq(&self, other: &[OpRef]) -> bool {
        self.len() == other.len() && self.iter().zip(other.iter().copied()).all(|(a, b)| a == b)
    }
}

impl<const N: usize> PartialEq<[OpRef; N]> for OuterActiveBoxes {
    fn eq(&self, other: &[OpRef; N]) -> bool {
        self == other.as_slice()
    }
}

impl PartialEq<Vec<OpRef>> for OuterActiveBoxes {
    fn eq(&self, other: &Vec<OpRef>) -> bool {
        self == other.as_slice()
    }
}

pub struct WalkFrameStateData {
    /// Present only for an inlined-callee sub-walk. Top-level and other walks
    /// have no callee shadow, preserving the former empty-stack no-op behavior.
    pub callee_shadow: Option<CalleeLocalsShadow>,
    /// Frozen `PyFrame` state at the outer Python opcode boundary —
    /// `sym.registers_r ∪ sym.registers_i.opref ∪ sym.registers_f.opref`
    /// captured at walk entry (the retired per-opcode arm entry did
    /// this; inline sub-walks seed it from the CALL-site capture; the
    /// full-body root leaves it empty and collects at guard capture),
    /// filtered by `OpRef::is_none()`.  This is what
    /// [`super::walker_capture_snapshot_for_last_guard`] passes as the
    /// snapshot frame's active boxes on the arm path.
    ///
    /// Shared via `Rc` across nested helper sub-walks so cloning is free.
    pub outer_active_boxes: OuterActiveBoxes,
    /// Walk-level operand-stack snapshot, indexed by absolute extra
    /// (`s` in `0..vstack_depth`). The Python operand stack is all-Ref.
    pub vstack_boxes: Vec<OpRef>,
    /// Last Ref written through `write_ref_reg` during the current Python
    /// opcode — the candidate TOS for a value-producing opcode.
    pub vstack_last_ref: OpRef,
    /// `(py_pc, depth, boxes, occupied)` saved when a reorder region is
    /// armed. Restored when the walk returns to that coordinate.
    pub vstack_reorder_saved: Option<(u32, usize, Vec<OpRef>, Vec<bool>)>,
    /// Operand-stack extra the mirror currently reflects — the extra on
    /// entry to the Python opcode at `vstack_cur_pypc`.
    pub vstack_depth: usize,
    /// Python pc of the opcode currently being walked.
    pub vstack_cur_pypc: u32,
    /// Whether `vstack_boxes` is a trustworthy mirror. False until seeded
    /// and latched false on the first unmodeled stack effect.
    pub vstack_valid: bool,
    /// py_pc the walk backed off from in an out-of-order FOR_ITER-entry
    /// permutation. `u32::MAX` outside such a region.
    pub vstack_reorder_ceiling: u32,
    /// py_pc reported while inside an out-of-line exception landing block.
    pub vstack_handler_landing_py: Option<u32>,
    /// The exception a bridge resumes with, and after a walked
    /// `set_current_exception` the value that store published.  Read by the
    /// nullary bare-reraise folds, and by the PUSH_EXC_INFO `prev` save only
    /// under [`super::FbwWalkMode::current_exception_seed_from_walk_store`].
    pub current_exception_seed: Option<OpRef>,
    /// Concrete shadow paired with [`WalkFrameStateData::current_exception_seed`].
    pub current_exception_seed_concrete: pyre_object::PyObjectRef,
    /// Concrete shadow mirror for `registers_r`.
    ///
    /// Semantic-slot indexed, length equals `registers_r.len()`. At
    /// `dispatch_via_miframe` entry, populated by concatenating
    /// `PyreSym.concrete_locals` + `PyreSym.concrete_stack`; sub-walks
    /// allocate a fresh `Vec<ConcreteValue>` sized to the callee's
    /// `num_regs_r` and fill arg slots from the parent's slice at the
    /// arg byte indices.
    ///
    /// **Mutable invariant**: every walker handler that
    /// writes `registers_r[dst]` MUST also write `concrete_registers_r
    /// [dst]` in lock-step.  Use the [`super::write_ref_reg`] helper which
    /// enforces this contract.  Sites that don't know the result's
    /// concrete pass `ConcreteValue::Null` — downstream consumers
    /// (e.g. `raise/r` GUARD_CLASS gate) treat `Null` as "no info,
    /// skip the guard", same as slots the snapshot never populated.
    /// Copy-style handlers (`ref_copy/r>r`,
    /// `last_exc_value/>r`) propagate the source's concrete.
    ///
    /// The slice is mutable so the concrete shadow tracks the symbolic
    /// register in lock-step. If it were immutable, sibling handlers
    /// like `last_exc_value/>r` could rewrite the symbolic register
    /// without touching the concrete snapshot, so a follow-on `raise/r`
    /// would read a stale concrete and silently skip the GUARD_CLASS
    /// gate; the lock-step contract keeps walker-side GUARD_CLASS sound.
    ///
    /// **Companion bank** `super::WalkContext::concrete_registers_i` carries the same
    /// contract for the Int bank.  Production entries size and seed it:
    /// `dispatch_via_miframe` from `top_constants_i` and `argboxes_i`,
    /// and both inline-callee entries; only the test fixtures pass
    /// `&mut []`.
    ///
    /// `goto_if_not/iL` and `switch/id` read neither bank: both resolve
    /// their branch value through `TraceCtx::concrete_of_opref` and
    /// surface `GotoIfNotValueNotConcrete` rather than guess a
    /// direction.
    pub concrete_registers_r: Vec<ConcreteValue>,
    /// Inlined callee's `Function.w_func_globals_obj`.  Zero outside an
    /// inline sub-walk.  `walk_frame_state_roots` forwards it.
    pub inline_w_globals: usize,
    /// This walk frame's `W_Code`. Zero outside an inline sub-walk (and
    /// outside a generator-resume body). Nested Python inlines store the
    /// callee's code here; `walk_generator_resume` stores the generator
    /// body's code so merge points read the current frame
    /// (`MIFrame.setup(jitcode)`). Nested helpers leave it zero. Same
    /// forwarding contract as [`Self::inline_w_globals`].
    pub inline_w_code: usize,
    /// pyjitpl.py `MIFrame.unroll_iterations = 1` at `setup`. One counter per
    /// inlined Python walk frame (`WalkFrameStateData` is created for each
    /// inlined callee and for generator resume in `run_sub_jitcode_walk_from`).
    pub unroll_iterations: usize,
    /// `_get_opimpl_method` (`pyjitpl.py`) sets `self.pc = position` after
    /// decoding dest and before the opimpl. Abort convert copies that pc
    /// (`blackhole.py` `_copy_data_from_miframe`). A residual that already
    /// wrote dest (dest may alias an operand colour, as `newlist_from_array`
    /// does) must resume here so the blackhole does not re-run the call.
    pub residual_call_next_pc: Option<usize>,
    /// `make_result_of_lastop` has populated dest. Together with
    /// [`Self::residual_call_next_pc`] this is the convert resume pc.
    pub residual_dest_written: bool,
    /// Start pc of the in-flight residual CALL (`current_op_pc` at
    /// `note_residual_pc_advanced`). Kept when dest has no reconstructable
    /// concrete (`ConcreteValue::Null`): convert would store an unknown as
    /// NULL and the blackhole re-runs this CALL. An executed NULL dest
    /// (`jit_next` StopIteration) is reconstructable and clears this.
    pub residual_call_pc: Option<usize>,
    /// Previous residual whose dest was not reconstructable. Survives one
    /// `clear_residual_pc_advanced` so the following opcode's missing-value
    /// abort can resume at that CALL. An executed residual, NULL dest
    /// included, does not land here.
    pub unpopulated_residual_call_pc: Option<usize>,
    /// The op this frame is dispatching. `pc` is the op START
    /// (`opcode_position`). `MIFrame._get_opimpl_method` (`pyjitpl.py`)
    /// decodes the args, then sets `self.pc = position` (the op END) before
    /// the opimpl. `blackhole.py _copy_data_from_miframe` copies that pc.
    /// Resume uses `helper_abort_resume_pc` to reproduce `MIFrame.pc`:
    /// completed (`live_after_jit_pc == next_pc`) → `next_pc`; nothing
    /// applied this step → `pc`; else no latch.
    /// `effects_at_step` is `fbw_executed_effect_count()` sampled when the
    /// walk loop stamps this op. `None` until that stamp.
    pub current_op_pc: Option<CurrentOpPc>,
}

/// Frame-owned stamp of the op `walk` is dispatching.
///
/// `pc` is the op START. `effects_at_step` is the executed-effect count at
/// that stamp. The resume pc is not this `pc`; `helper_abort_resume_pc`
/// decides it so the image matches `MIFrame.pc` after decode.
#[derive(Clone, Copy, Debug)]
pub struct CurrentOpPc {
    pub pc: usize,
    pub effects_at_step: usize,
}

impl Default for WalkFrameStateData {
    fn default() -> Self {
        Self {
            callee_shadow: None,
            outer_active_boxes: OuterActiveBoxes::EMPTY,
            vstack_boxes: Vec::new(),
            vstack_last_ref: OpRef::NONE,
            vstack_reorder_saved: None,
            vstack_depth: 0,
            vstack_cur_pypc: 0,
            vstack_valid: false,
            vstack_reorder_ceiling: u32::MAX,
            vstack_handler_landing_py: None,
            current_exception_seed: None,
            current_exception_seed_concrete: pyre_object::PY_NULL,
            concrete_registers_r: Vec::new(),
            inline_w_globals: 0,
            inline_w_code: 0,
            unroll_iterations: 1,
            residual_call_next_pc: None,
            residual_dest_written: false,
            residual_call_pc: None,
            unpopulated_residual_call_pc: None,
            current_op_pc: None,
        }
    }
}

#[derive(Clone, Default)]
pub struct WalkFrameState(Rc<RefCell<WalkFrameStateData>>);

/// Exhaustively reset every field of `WalkFrameStateData` to its default
/// value while preserving the capacity of `vstack_boxes` and
/// `concrete_registers_r`. Destructuring all fields ensures the compiler
/// catches any newly added field that would otherwise leak across reuse.
#[inline]
fn reset_frame_state_data(
    data: &mut WalkFrameStateData,
    total_r: usize,
    current_exception_seed: Option<OpRef>,
    current_exception_seed_concrete: pyre_object::PyObjectRef,
    outer_active_boxes: OuterActiveBoxes,
) {
    let WalkFrameStateData {
        callee_shadow,
        outer_active_boxes: active_boxes,
        vstack_boxes,
        vstack_last_ref,
        vstack_reorder_saved,
        vstack_depth,
        vstack_cur_pypc,
        vstack_valid,
        vstack_reorder_ceiling,
        vstack_handler_landing_py,
        current_exception_seed: exc_seed,
        current_exception_seed_concrete: exc_seed_concrete,
        concrete_registers_r,
        inline_w_globals,
        inline_w_code,
        unroll_iterations,
        residual_call_next_pc,
        residual_dest_written,
        residual_call_pc,
        unpopulated_residual_call_pc,
        current_op_pc,
    } = data;
    *callee_shadow = None;
    *active_boxes = outer_active_boxes;
    vstack_boxes.clear();
    *vstack_last_ref = OpRef::NONE;
    *vstack_reorder_saved = None;
    *vstack_depth = 0;
    *vstack_cur_pypc = 0;
    *vstack_valid = false;
    *vstack_reorder_ceiling = u32::MAX;
    *vstack_handler_landing_py = None;
    *exc_seed = current_exception_seed;
    *exc_seed_concrete = current_exception_seed_concrete;
    concrete_registers_r.clear();
    if total_r > 0 {
        concrete_registers_r.resize(total_r, ConcreteValue::Null);
    }
    *inline_w_globals = 0;
    *inline_w_code = 0;
    *unroll_iterations = 1;
    *residual_call_next_pc = None;
    *residual_dest_written = false;
    *residual_call_pc = None;
    *unpopulated_residual_call_pc = None;
    *current_op_pc = None;
}

impl WalkFrameState {
    pub fn new(data: WalkFrameStateData) -> Self {
        Self(Rc::new(RefCell::new(data)))
    }

    /// Reuse a pooled `WalkFrameState` when uniquely owned, preserving the
    /// `concrete_registers_r` allocation.
    #[inline]
    pub(crate) fn alloc_pooled(
        pool: &mut Vec<WalkFrameState>,
        total_r: usize,
        current_exception_seed: Option<OpRef>,
        current_exception_seed_concrete: pyre_object::PyObjectRef,
        outer_active_boxes: OuterActiveBoxes,
    ) -> Self {
        if let Some(state) = pool.pop()
            && Rc::strong_count(&state.0) == 1
        {
            reset_frame_state_data(
                &mut state.0.borrow_mut(),
                total_r,
                current_exception_seed,
                current_exception_seed_concrete,
                outer_active_boxes,
            );
            return state;
        }
        Self::new(WalkFrameStateData {
            callee_shadow: None,
            concrete_registers_r: vec![ConcreteValue::Null; total_r],
            current_exception_seed,
            current_exception_seed_concrete,
            outer_active_boxes,
            ..Default::default()
        })
    }

    /// Return this state to `pool` if uniquely owned.
    #[inline]
    pub(crate) fn recycle_into(self, pool: &mut Vec<WalkFrameState>, cap: usize) {
        if pool.len() >= cap || Rc::strong_count(&self.0) != 1 {
            return;
        }
        reset_frame_state_data(
            &mut self.0.borrow_mut(),
            0,
            None,
            pyre_object::PY_NULL,
            OuterActiveBoxes::EMPTY,
        );
        pool.push(self);
    }

    /// Reinitialize this state in place when uniquely owned (for recycled `SubWalkFrame`s).
    #[inline]
    pub(crate) fn try_reinit_unique(
        &self,
        total_r: usize,
        current_exception_seed: Option<OpRef>,
        current_exception_seed_concrete: pyre_object::PyObjectRef,
        outer_active_boxes: OuterActiveBoxes,
    ) -> bool {
        if Rc::strong_count(&self.0) != 1 {
            return false;
        }
        reset_frame_state_data(
            &mut self.0.borrow_mut(),
            total_r,
            current_exception_seed,
            current_exception_seed_concrete,
            outer_active_boxes,
        );
        true
    }

    /// Drop retained references on this state when uniquely owned so a cached
    /// `SubWalkFrame` does not pin old frame/GC state while sitting in `free_frames`.
    #[inline]
    pub(crate) fn clear_if_unique(&self) {
        if Rc::strong_count(&self.0) != 1 {
            return;
        }
        reset_frame_state_data(
            &mut self.0.borrow_mut(),
            0,
            None,
            pyre_object::PY_NULL,
            OuterActiveBoxes::EMPTY,
        );
    }

    /// A short field access only: release before executing/allocating guest
    /// objects. The collector's checked borrow detects violations.
    pub fn borrow(&self) -> Ref<'_, WalkFrameStateData> {
        self.0.borrow()
    }

    /// As with `borrow`, no borrow may span a collecting call.
    pub fn borrow_mut(&self) -> RefMut<'_, WalkFrameStateData> {
        self.0.borrow_mut()
    }

    /// Same `MIFrame` image. `InlineParentFrame` clones this `Rc` when the
    /// caller pauses, so an ancestor and the live walk can name one state.
    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    /// `virtualizable.py write_boxes`: validate the sparse native shadow, then
    /// read each live value. The callback must not allocate. A caller that
    /// boxes Int/Float slots has to pin every copied `Ref` first: the shadow
    /// is not a root, and a minor resets the from-space address.
    pub(crate) fn write_callee_locals(
        &self,
        nlocals: usize,
        frame: usize,
        mut write: impl FnMut(usize, Value),
    ) -> bool {
        {
            let data = self.borrow();
            let Some(shadow) = data.callee_shadow.as_ref() else {
                return false;
            };
            if !super::callee_locals_region_is_publishable(shadow, nlocals, frame) {
                return false;
            }
        }
        for slot in 0..nlocals {
            let value = {
                let data = self.borrow();
                data.callee_shadow
                    .as_ref()
                    .expect("callee shadow retired during writeback")
                    .concrete
                    .get(&(slot as i64))
                    .map(|entry| entry.value)
            };
            if let Some(value) = value {
                write(slot, value);
            }
        }
        true
    }

    pub(crate) fn replace_active_box(&self, oldbox: OpRef, newbox: OpRef) {
        let mut data = self.borrow_mut();
        let replace = |slot: &mut OpRef| {
            if *slot == oldbox {
                *slot = newbox;
            }
        };
        data.outer_active_boxes.replace_box(oldbox, newbox);
        for slot in &mut data.vstack_boxes {
            replace(slot);
        }
        replace(&mut data.vstack_last_ref);
        if let Some((_, _, boxes, _)) = &mut data.vstack_reorder_saved {
            for slot in boxes {
                replace(slot);
            }
        }
        if let Some(shadow) = &mut data.callee_shadow {
            replace(&mut shadow.frame_box);
            for slot in shadow.opref.values_mut() {
                replace(slot);
            }
        }
        if let Some(slot) = &mut data.current_exception_seed {
            replace(slot);
        }
    }

    #[cfg(test)]
    pub(crate) fn root(&self) -> WalkFrameStateRoot {
        self.root_with(majit_metainterp::FrontendResrefOwner::NONE)
    }

    /// Forward this frame's concrete GCREFs. `MIFrame` is itself a GC
    /// object (`pyjitpl.py` `framestack`); `WalkSession.helper_live` holds
    /// the same image for a transparent helper and `walk_session_roots`
    /// must visit it. `owner` forwards `RefFrontendOp._resref`; `NONE`
    /// still traces `ConstPtr` intern slots and the raw
    /// `concrete_registers_r` words.
    pub(crate) fn walk_gc_roots(
        &self,
        owner: majit_metainterp::FrontendResrefOwner,
        visitor: &mut dyn FnMut(&mut GcRef),
    ) {
        walk_frame_state_cell(&self.0, owner, visitor);
    }

    #[cfg(test)]
    pub(crate) fn root_with(
        &self,
        owner: majit_metainterp::FrontendResrefOwner,
    ) -> WalkFrameStateRoot {
        let payload = super::FrontendBoxArea::new(Rc::as_ptr(&self.0), owner);
        let area = unsafe {
            majit_gc::shadow_stack::MutatorExtraAreaGuard::new(
                walk_frame_state_roots,
                std::ptr::from_ref(payload.as_ref()).cast(),
                "miframe_state",
            )
        };
        WalkFrameStateRoot {
            _area: area,
            _payload: payload,
            _owner: self.clone(),
        }
    }
}

#[cfg(test)]
pub(crate) struct WalkFrameStateRoot {
    _area: majit_gc::shadow_stack::MutatorExtraAreaGuard,
    _payload: Box<super::FrontendBoxArea>,
    _owner: WalkFrameState,
}

#[cfg(test)]
unsafe fn walk_frame_state_roots(data: *const (), visitor: &mut dyn FnMut(&mut GcRef)) {
    let area = unsafe { &*(data as *const super::FrontendBoxArea) };
    let cell = unsafe { &*(area.storage as *const RefCell<WalkFrameStateData>) };
    walk_frame_state_cell(cell, area.owner, visitor);
}

fn walk_frame_state_cell(
    cell: &RefCell<WalkFrameStateData>,
    owner: majit_metainterp::FrontendResrefOwner,
    visitor: &mut dyn FnMut(&mut GcRef),
) {
    let mut data = cell
        .try_borrow_mut()
        .expect("walk frame state borrow held across collection");
    let walk_frame_box = |op: &mut OpRef, visitor: &mut dyn FnMut(&mut GcRef)| {
        super::walk_frontend_box(op, owner, visitor);
    };
    data.outer_active_boxes.walk_gc_roots(owner, visitor);
    for value in &mut data.vstack_boxes {
        walk_frame_box(value, visitor);
    }
    walk_frame_box(&mut data.vstack_last_ref, visitor);
    if let Some((_, _, boxes, _)) = &mut data.vstack_reorder_saved {
        for value in boxes {
            walk_frame_box(value, visitor);
        }
    }
    if let Some(shadow) = &mut data.callee_shadow {
        walk_frame_box(&mut shadow.frame_box, visitor);
        for value in shadow.opref.values_mut() {
            walk_frame_box(value, visitor);
        }
        for entry in shadow.concrete.values_mut() {
            if let Value::Ref(root) = &mut entry.value {
                visitor(root);
            }
            if entry.frame != 0 {
                let mut frame = GcRef(entry.frame);
                visitor(&mut frame);
                entry.frame = frame.0;
            }
        }
        // FrameBox frames are currently nonmoving, but the owning reference
        // is still a GC edge.
        let mut frame = GcRef(shadow.concrete_frame);
        visitor(&mut frame);
        shadow.concrete_frame = frame.0;
        // code_ptr is a Rust CodeObject address, not a PyObject GC pointer.
        // The JitCode code-root publication traces that code's GC fields.
    }
    if let Some(value) = &mut data.current_exception_seed {
        walk_frame_box(value, visitor);
    }
    let mut exception = GcRef(data.current_exception_seed_concrete as usize);
    visitor(&mut exception);
    data.current_exception_seed_concrete = exception.0 as pyre_object::PyObjectRef;
    if !data.current_exception_seed_concrete.is_null() {
        // Native exception carriers also need their young child slots walked.
        unsafe {
            pyre_interpreter::eval::walk_raw_exception_roots(
                data.current_exception_seed_concrete,
                visitor,
            )
        };
    }
    for value in &mut data.concrete_registers_r {
        if let ConcreteValue::Ref(ptr) = value {
            let mut root = GcRef(*ptr as usize);
            visitor(&mut root);
            *ptr = root.0 as pyre_object::PyObjectRef;
        }
    }
    if data.inline_w_globals != 0 {
        let mut root = GcRef(data.inline_w_globals);
        visitor(&mut root);
        data.inline_w_globals = root.0;
    }
    if data.inline_w_code != 0 && data.inline_w_code != usize::MAX {
        let mut root = GcRef(data.inline_w_code);
        visitor(&mut root);
        data.inline_w_code = root.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state_with_refs(word: usize) -> WalkFrameState {
        let op = OpRef::const_ptr(GcRef(word));
        let mut shadow = CalleeLocalsShadow {
            frame_box: op,
            concrete_frame: word,
            ..Default::default()
        };
        shadow.set_opref(0, op);
        shadow.set_concrete(word, 0, Value::Ref(GcRef(word)));
        WalkFrameState::new(WalkFrameStateData {
            callee_shadow: Some(shadow),
            outer_active_boxes: OuterActiveBoxes::from_vec(vec![op]),
            current_exception_seed: Some(op),
            // Only the symbolic seed may use a sentinel: concrete exceptions
            // have their real children traversed by the callback.
            current_exception_seed_concrete: pyre_object::PY_NULL,
            concrete_registers_r: vec![
                ConcreteValue::Ref(word as pyre_object::PyObjectRef),
                ConcreteValue::Int(word as i64),
            ],
            inline_w_globals: word,
            inline_w_code: word,
            ..Default::default()
        })
    }

    fn assert_refs(state: &WalkFrameState, mirror: usize, value: usize) {
        let state = state.borrow();
        let op_ok = |op: OpRef| op.as_const_ptr() == Some(GcRef(value));
        assert_eq!(state.outer_active_boxes.len(), 1);
        assert!(state.outer_active_boxes.iter().all(op_ok));
        assert!(op_ok(state.current_exception_seed.unwrap()));
        assert!(
            matches!(state.concrete_registers_r[0], ConcreteValue::Ref(p) if p as usize == mirror)
        );
        let shadow = state.callee_shadow.as_ref().unwrap();
        assert!(op_ok(shadow.frame_box));
        assert_eq!(shadow.concrete_frame, mirror);
        assert!(op_ok(*shadow.opref.get(&0).unwrap()));
        assert_eq!(
            shadow.concrete.get(&0).unwrap().value,
            Value::Ref(GcRef(mirror))
        );
        assert_eq!(shadow.concrete.get(&0).unwrap().frame, mirror);
        assert_eq!(state.inline_w_globals, mirror);
        assert_eq!(state.inline_w_code, mirror);
    }

    fn forward_pair(a: usize, b: usize) {
        let mut step = |root: &mut GcRef| {
            if root.0 == a || root.0 == b {
                root.0 += 0x80;
            }
        };
        // Live holders trace their indexes. The table walk still
        // forwards a slot whose holder was dropped. One wave, one write.
        let _wave = majit_ir::const_ptr_table::Wave::enter();
        majit_gc::shadow_stack::walk_my_extra_areas(&mut step);
        majit_ir::const_ptr_table::walk(&mut step);
    }

    #[test]
    fn nested_scoped_roots_forward_every_frame_mirror_and_retire_independently() {
        let _test_gil = crate::TestGilGuard::acquire();
        const BASE: usize = 0x98_0000_0000;
        let _restore = [
            crate::RestoreConstPtr::intern(BASE + 0x1000),
            crate::RestoreConstPtr::intern(BASE + 0x2000),
        ];
        let _runtime = crate::trace_ctx_for_test(0);
        let _stw = majit_gc::gc_sync::quiesce_mutators();
        let outer_addr = BASE + 0x1000;
        let inner_addr = BASE + 0x2000;
        let outer = state_with_refs(outer_addr);
        let inner = state_with_refs(inner_addr);
        let paused = outer.clone();
        let outer_root = outer.root();
        let inner_root = inner.root();
        drop(outer);
        forward_pair(outer_addr, inner_addr);
        assert_refs(&paused, outer_addr + 0x80, outer_addr + 0x80);
        assert_refs(&inner, inner_addr + 0x80, inner_addr + 0x80);
        assert!(matches!(
            paused.borrow().concrete_registers_r[1],
            ConcreteValue::Int(w) if w as usize == outer_addr
        ));
        drop(outer_root);
        forward_pair(outer_addr + 0x80, inner_addr + 0x80);
        // The dropped frame area stops moving. `ConstPtr.value` stays in
        // the table, so the index still resolves to the forwarded address.
        assert_refs(&paused, outer_addr + 0x80, outer_addr + 0x100);
        assert_refs(&inner, inner_addr + 0x100, inner_addr + 0x100);
        drop(inner_root);
    }

    #[test]
    fn callee_writeback_releases_borrows_and_reads_forwarded_later_slots() {
        let _test_gil = crate::TestGilGuard::acquire();
        const BASE: usize = 0x99_0000_0000;
        let _runtime = crate::trace_ctx_for_test(0);
        let _stw = majit_gc::gc_sync::quiesce_mutators();
        let mut shadow = CalleeLocalsShadow::default();
        shadow.set_concrete(1, 0, Value::Int(1000));
        shadow.set_concrete(1, 1, Value::Ref(GcRef(BASE + 0x1000)));
        shadow.set_concrete(1, 2, Value::Float(2.5));
        shadow.set_concrete(1, 3, Value::Ref(GcRef(BASE + 0x2000)));
        let state = WalkFrameState::new(WalkFrameStateData {
            callee_shadow: Some(shadow),
            ..WalkFrameStateData::default()
        });
        let _root = state.root();
        let published = state.clone();
        let mut written = Vec::new();
        assert!(published.write_callee_locals(5, 1, |slot, value| {
            // Boxing a scalar can collect before a later Ref is loaded. Walk
            // the real registered owner, so a retained borrow panics here and
            // an unrooted shadow copy returns a stale later value.
            if matches!(value, Value::Int(_) | Value::Float(_)) {
                majit_gc::shadow_stack::walk_my_extra_areas(|root| {
                    if (BASE + 0x1000..BASE + 0x3000).contains(&root.0) {
                        root.0 += 0x80;
                    }
                });
            }
            written.push((slot, value));
        }));
        assert_eq!(
            written,
            vec![
                (0, Value::Int(1000)),
                (1, Value::Ref(GcRef(BASE + 0x1080))),
                (2, Value::Float(2.5)),
                (3, Value::Ref(GcRef(BASE + 0x2100))),
            ]
        );
    }

    #[test]
    fn callee_writeback_validates_all_slots_before_writing() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut shadow = CalleeLocalsShadow::default();
        shadow.set_concrete(1, 0, Value::Int(1000));
        shadow.set_opref(1, OpRef::ref_op(7));
        let state = WalkFrameState::new(WalkFrameStateData {
            callee_shadow: Some(shadow),
            ..WalkFrameStateData::default()
        });
        assert!(!state.write_callee_locals(2, 1, |_, _| panic!("partial write")));
        assert!(!state.write_callee_locals(1, 2, |_, _| panic!("wrong frame")));
        assert!(!WalkFrameState::default().write_callee_locals(1, 1, |_, _| panic!("no shadow")));
    }

    #[test]
    fn replacement_is_immediate_before_a_collection_or_resume() {
        let _test_gil = crate::TestGilGuard::acquire();
        let state = state_with_refs(0x1000);
        let paused = state.clone();
        let old = OpRef::const_ptr(GcRef(0x1000));
        let new = OpRef::input_arg_ref(0);
        paused.replace_active_box(old, new);
        let state = state.borrow();
        assert_eq!(state.outer_active_boxes, [new]);
        assert_eq!(state.current_exception_seed, Some(new));
        let shadow = state.callee_shadow.as_ref().unwrap();
        assert_eq!(shadow.frame_box, new);
        assert_eq!(shadow.opref.get(&0), Some(&new));
    }

    #[test]
    #[should_panic(expected = "walk frame state borrow held across collection")]
    fn collecting_with_a_live_field_borrow_is_rejected() {
        let _test_gil = crate::TestGilGuard::acquire();
        let state = WalkFrameState::default();
        let _borrow = state.borrow();
        let payload = super::super::FrontendBoxArea::new(
            Rc::as_ptr(&state.0),
            majit_metainterp::FrontendResrefOwner::NONE,
        );
        // Direct invocation keeps the expected panic outside the global root
        // traversal; no registry borrow is poisoned by this diagnostic.
        unsafe { walk_frame_state_roots(std::ptr::from_ref(payload.as_ref()).cast(), &mut |_| {}) };
    }

    #[test]
    fn standing_exception_seed_keeps_its_young_children() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_object::interp_exceptions::{ExcKind, W_ExceptionExtended, w_exception_new_empty};
        pyre_interpreter::typedef::init_typeobjects();
        let _pins = pyre_object::gc_roots::push_roots();
        let exception =
            pyre_object::gc_roots::pin_root(w_exception_new_empty(ExcKind::UnicodeTranslateError));
        let child = pyre_object::gc_roots::pin_root(pyre_object::unicodeobject::w_str_new("child"));
        let replacement =
            pyre_object::gc_roots::pin_root(pyre_object::unicodeobject::w_str_new("forwarded"));
        let _stw = majit_gc::gc_sync::quiesce_mutators();
        unsafe {
            (*(exception as *mut W_ExceptionExtended)).w_object = child;
        }
        let state = WalkFrameState::new(WalkFrameStateData {
            current_exception_seed_concrete: exception,
            ..Default::default()
        });
        let _root = state.root();
        let mut seen = false;
        majit_gc::shadow_stack::walk_my_extra_areas(|root| {
            seen |= root.0 == exception as usize;
            if root.0 == child as usize {
                root.0 = replacement as usize;
            }
        });
        assert!(seen);
        assert_eq!(
            unsafe { (*(exception as *const W_ExceptionExtended)).w_object },
            replacement
        );
    }
}
