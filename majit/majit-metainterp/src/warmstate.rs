/// Warm state management — the lifecycle from interpreting to compiled code.
///
/// Manages the transition: Interpreting -> Tracing -> Compiled.
/// When the hot counter fires, we start tracing. When the trace is
/// complete, we compile it and cache the result.
///
/// Reference: rpython/jit/metainterp/warmstate.py WarmEnterState, BaseBaseJitCell
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, Ordering};

use majit_backend::JitCellToken;
use majit_ir::{
    GREEN_INLINE, GcRef, GreenKey, GreenType, PYPYJIT_GREEN_TYPES, RetainedGreens, Value,
};
use smallvec::SmallVec;
use std::sync::Arc;

use crate::counter::{DEFAULT_SIZE, JitCounter, Retired};
use majit_gc::hook_cell::FnPtrCell;

use crate::recorder::Trace;

bitflags::bitflags! {
    /// warmstate.py `JC_*` -- the flags a `BaseJitCell` carries.
    ///
    /// `every_jc_flag_is_the_bit_warmstate_gives_it` reads the values back out
    /// of `warmstate.py`, so a bit corrected there and not here cannot pass
    /// unnoticed.
    #[repr(transparent)]
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
    pub struct JcFlags: u8 {
        /// We are currently tracing from this green key.
        const JC_TRACING = 0x01;
        /// Don't trace here (e.g., trace was too long last time).
        const JC_DONT_TRACE_HERE = 0x02;
        /// Has a temporary procedure token (CALL_ASSEMBLER fallback).
        const JC_TEMPORARY = 0x04;
        /// Tracing has occurred at least once from this key.
        const JC_TRACING_OCCURRED = 0x08;
        /// When a trace from this cell grows too long, segment it: finish
        /// with a guard that always fails (`warmstate.py` `JC_FORCE_FINISH`).
        const JC_FORCE_FINISH = 0x10;
    }
}

/// The `flags` word of a [`BaseJitCell`]. Threads set and clear single flags
/// of one cell at the same time, so each change is one atomic operation.
#[derive(Default)]
pub struct AtomicJcFlags(AtomicU8);

impl AtomicJcFlags {
    #[inline(always)]
    pub fn get(&self) -> JcFlags {
        JcFlags::from_bits_retain(self.0.load(Ordering::Acquire))
    }

    /// `cell.flags |= flags`. Returns the flags before.
    pub fn insert(&self, flags: JcFlags) -> JcFlags {
        JcFlags::from_bits_retain(self.0.fetch_or(flags.bits(), Ordering::AcqRel))
    }

    /// `cell.flags &= ~flags`. Returns the flags before.
    pub fn remove(&self, flags: JcFlags) -> JcFlags {
        JcFlags::from_bits_retain(self.0.fetch_and(!flags.bits(), Ordering::AcqRel))
    }
}

/// A `celltable` slot or a `BaseJitCell.next`: the cell that follows, or none.
///
/// The link owns a reference to that cell. Only the holder of the counter's
/// lock changes a link.
#[derive(Default)]
pub struct CellLink(AtomicPtr<BaseJitCell>);

impl CellLink {
    /// The cell. A cell that was removed keeps its link, so a thread that
    /// stands on it can go on.
    ///
    /// # Safety
    ///
    /// The caller reaches no safepoint while it uses the reference: a removed
    /// cell is dropped after the next minor collection. For the same reason it
    /// reached none since it loaded the cell this link is in, even if it holds
    /// that cell by an `Arc`. [`BaseJitCell::to_arc`] keeps the cell longer.
    #[inline(always)]
    pub(crate) unsafe fn get(&self) -> Option<&BaseJitCell> {
        // SAFETY: a minor collection stops every thread that could have loaded
        // this pointer, and the caller lets none happen.
        unsafe { self.0.load(Ordering::Acquire).as_ref() }
    }

    /// Whether no cell follows.
    #[inline(always)]
    pub fn is_end(&self) -> bool {
        self.0.load(Ordering::Acquire).is_null()
    }

    /// Put `cell` at the end of the chain, which this link is.
    pub(crate) fn append(&self, cell: Arc<BaseJitCell>) {
        debug_assert!(self.is_end(), "not the end of the chain");
        self.0
            .store(Arc::into_raw(cell).cast_mut(), Ordering::Release);
    }

    /// Take the cell out of the chain and link to the one after it.
    pub(crate) fn unlink(&self) -> Option<Arc<BaseJitCell>> {
        let cell = self.0.load(Ordering::Relaxed);
        if cell.is_null() {
            return None;
        }
        // SAFETY: the link owns the reference `append` gave it.
        let cell = unsafe { Arc::from_raw(cell) };
        self.0
            .store(cell.next.0.load(Ordering::Relaxed), Ordering::Release);
        Some(cell)
    }

    /// Empty the link of a chain that nobody reads any more.
    pub(crate) fn take(&self) -> Option<Arc<BaseJitCell>> {
        let cell = self.0.swap(std::ptr::null_mut(), Ordering::Relaxed);
        // SAFETY: the link owns the reference `append` gave it.
        (!cell.is_null()).then(|| unsafe { Arc::from_raw(cell) })
    }
}

/// `BaseJitCell.wref_procedure_token` once a token was set.
struct ProcedureTokenRef {
    token: std::sync::Weak<JitCellToken>,
    /// `JitCellToken.invalidated`.
    ///
    /// `is_compiled` reads this flag and `Weak::strong_count` instead of
    /// `upgrade`: the upgrade bumps and drops the token's strong count on
    /// every entry, and `get_procedure_token` (`warmstate.py`) already does
    /// that once for the token the entry actually runs.
    invalidated: Arc<AtomicBool>,
}

/// An `f64` parameter. A new value takes effect in another thread at its next
/// read.
struct AtomicF64(AtomicU64);

impl AtomicF64 {
    fn new(value: f64) -> Self {
        Self(AtomicU64::new(value.to_bits()))
    }

    #[inline(always)]
    fn get(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Relaxed))
    }

    fn set(&self, value: f64) {
        self.0.store(value.to_bits(), Ordering::Relaxed);
    }
}

/// Derived reading of `flags` and the procedure token for tests and the
/// entry diagnostic. Not a field: `BaseJitCell` stores only `flags`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaseJitCellState {
    NotHot,
    Tracing,
    Compiled,
    Invalidated,
}

/// `warmstate.py bound_reached` holds the `cell` it marked across
/// `metainterp.compile_and_run_once(...)`; dropping the mark is its
/// `finally: cell.flags &= ~JC_TRACING`.
///
/// `TraceCtx` carries it, so every way an attempt's History ends (abort,
/// FINISH or loop compilation, decline) runs the `finally`. A caller with a
/// lexical `finally` of its own takes the cell out with [`Self::into_cell`].
pub struct TracingCellMark(Option<Arc<BaseJitCell>>);

impl TracingCellMark {
    pub(crate) fn new(cell: Arc<BaseJitCell>) -> Self {
        Self(Some(cell))
    }

    /// The marked cell.
    pub fn cell(&self) -> &Arc<BaseJitCell> {
        self.0
            .as_ref()
            .expect("a TracingCellMark holds its cell until dropped")
    }

    /// Hand the cell to an enclosing `finally` without clearing the flag.
    pub fn into_cell(mut self) -> Arc<BaseJitCell> {
        self.0
            .take()
            .expect("a TracingCellMark holds its cell until dropped")
    }
}

impl Drop for TracingCellMark {
    fn drop(&mut self) {
        if let Some(cell) = self.0.take() {
            cell.flags.remove(JcFlags::JC_TRACING);
        }
    }
}

/// Per-greenkey cell that tracks JIT state for a specific program location.
///
/// Mirrors rpython/jit/metainterp/warmstate.py BaseBaseJitCell.
pub struct BaseJitCell {
    /// The `JC_*` flags this cell carries. `warmstate.py` `BaseJitCell.flags`
    /// is the only per-cell state.
    pub flags: AtomicJcFlags,
    /// Generation at which tracing was last started.
    /// Used to detect stale tracing sessions.
    pub tracing_generation: AtomicU64,
    /// `warmstate.py` `wref_procedure_token = None` — a WEAK handle on the
    /// compiled loop token, written through
    /// [`BaseJitCell::_makeref`] (`warmstate.py`).
    ///
    /// `None` means "no procedure token was ever set" and is the only state
    /// [`Self::has_seen_a_procedure_token`] distinguishes; `Some` holding a
    /// weak that no longer upgrades is upstream's *dead weakref*, which is
    /// what makes `should_remove_jitcell`'s `JC_DONT_TRACE_HERE` arm
    /// (`warmstate.py`) able to expire a cell at all.
    ///
    /// `MemoryManager::alive_loops` is therefore the sole long-lived strong
    /// owner (`memmgr.py`), matching `memmgr.rs`'s own header. Every writer
    /// of this field must have registered its token with the memory manager
    /// first, or the token dies before first entry and this cell answers
    /// "never compiled" — see `compile.rs`'s `compile_tmp_callback`
    /// (`compile.py:1148-1149`) for the one place that had to be repaired
    /// before the downgrade was safe.
    ///
    /// Read without a lock, like the chain the cell is in.
    procedure_token: AtomicPtr<ProcedureTokenRef>,
    /// The values of [`Self::procedure_token`] that were replaced.
    #[expect(
        clippy::vec_box,
        reason = "a reader may hold the address of the old value"
    )]
    old_procedure_tokens: parking_lot::Mutex<Retired<Box<ProcedureTokenRef>>>,
    /// counter.py / warmstate.py BaseJitCell.next
    /// Linked list for per-bucket chain in the celltable.
    pub next: CellLink,
    /// Which driver's `WarmEnterState` filed this cell.
    ///
    /// `warmstate.py` `make_jitcell_getter_default` defines one `JitCell`
    /// class per driver and its chain walks test `isinstance(cell, JitCell)`,
    /// because every driver files into the one `jitcounter.celltable`. The
    /// class is fixed at construction, so this is a plain field.
    pub jitdriver_sd: usize,
    /// This cell's own u64 identity — what every hash-form entry point on
    /// [`WarmEnterState`] names it by, and what flows on through
    /// `JitCellToken::green_key` and `rd_loop_token`.
    ///
    /// Upstream needs no such field: `maybe_compile_and_run`
    /// (warmstate.py) resolves greens + `comparekey` + `get_uhash`
    /// *together* into a cell object and then carries **that object** to the
    /// executor (`raise EnterJitAssembler(procedure_token, ...)`,
    /// warmstate.py/:511), so nothing downstream re-derives which cell was
    /// meant. Pyre carries a `u64` instead, and a green-key hash does not name
    /// a cell when two cells answer to it — two cells, one number. The cell key
    /// restores the missing half of the identity: it is
    ///
    /// * this cell's own raw `JitCell.get_uhash` when no live cell already
    ///   holds that number, so the collision-free case is bit-for-bit what it
    ///   always was, and
    /// * a minted, live-set-unique u64 ([`WarmEnterState::mint_cell_key`])
    ///   when the raw hash was already taken by another cell.
    ///
    /// Either way [`WarmEnterState::bucket_of`] maps it back to the raw hash,
    /// which is what lets a reader holding only a number tell this cell from
    /// the neighbours the table's index truncation (counter.py _get_index) put in
    /// the same chain.
    ///
    /// `None` only between [`BaseJitCell::new_for_driver_with_greens`] and the
    /// [`WarmEnterState::install_new_cell`] that files the cell — an
    /// unassigned cell is in no chain and is reachable by nothing.
    cell_key: AtomicU64,
    /// Whether [`Self::cell_key`] is assigned.
    is_named: AtomicBool,
    /// The bucket [`Self::cell_key`] maps to, memoized at filing time.
    ///
    /// [`WarmEnterState::bucket_of`] answers the same question, but a minted
    /// key sends it through the `minted` map, so the walk that tells this
    /// cell's chain neighbours apart paid one hash probe PER CELL, on every
    /// walk. The number is fixed for the cell's whole life:
    /// [`WarmEnterState::install_new_cell`] files the cell into `hash`'s slot
    /// and, in the same step, gives it either `hash` itself or a minted key
    /// registered as belonging to `hash`. Nothing moves a filed cell between
    /// buckets afterwards — the prune walk relinks survivors inside their own
    /// slot — so the memo cannot go stale.
    ///
    /// Meaningless while `cell_key` is `None`, and read only beside it.
    pub cell_bucket: AtomicU64,
    /// The green values, `JitCell.__init__` `setattr(self, attrname, greenargs[i])`
    /// (`make_jitcell_subclass`). Immutable after construction.
    pub greens: Box<[i64]>,
    /// Owns the `Ref`-typed referents named by `comparekey`, for exactly this
    /// cell's lifetime — the `setattr` half of `JitCell.__init__`
    /// (warmstate.py), which pyre stored as a bare `i64` and so never
    /// owned. Without it a referent can be freed and its address reused by a
    /// different object, whose green key is then byte-identical to the dead
    /// one's; `comparekey_matches` returns `true` and the new object silently
    /// inherits this cell and its compiled loop token.
    ///
    /// Empty unless a frontend registered `majit_ir::set_ref_resolver`.
    pub retained_greens: RetainedGreens,
}

/// Pin `GreenType::Ref` greens across a collecting `hash_whatever(Ref)` /
/// `JitCell(*greenargs)` (`incminimark.py _find_shadow`) and reload them
/// from the shadow stack afterwards (`gctransform/shadowstack.py`).
///
/// A copied i64 is not a GCREF local. The pin slot is the walked location.
/// Always pushes every `GreenType::Ref`, including 0. Owned pins pop with
/// `pop_to`. Adopted pins name a caller's slots and do not pop.
pub struct GreenRefPin {
    save: usize,
    /// False when this pin names a caller's slots and must not pop them.
    owned: bool,
}

/// Portal Ref-green index: `PYPYJIT_GREEN_TYPES` slot 2, or the sole Ref.
pub(crate) fn code_ref_index(types: &[GreenType]) -> Option<usize> {
    if types == PYPYJIT_GREEN_TYPES.as_slice() {
        return Some(2);
    }
    let mut found = None;
    for (i, ty) in types.iter().enumerate() {
        if *ty == GreenType::Ref {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    found
}

/// Live portal `W_Code` from a `GreenRefPin` that outlived `green_uhash_step`.
///
/// The collector rewrites that slot in place (`gctransform/shadowstack.py`).
pub(crate) fn caller_pin_live_code(save: usize, types: &[GreenType]) -> i64 {
    let Some(idx) = code_ref_index(types) else {
        return 0;
    };
    let mut offset = 0;
    for ty in types.iter().take(idx) {
        if *ty == GreenType::Ref {
            offset += 1;
        }
    }
    majit_gc::shadow_stack::get(save + offset).0 as i64
}

impl GreenRefPin {
    /// Record the current depth. The caller then pushes every Ref green
    /// (`green_shadow_push_ref`). Drop pops back to this depth.
    #[inline]
    pub fn begin() -> Self {
        Self {
            save: majit_gc::shadow_stack::depth(),
            owned: true,
        }
    }

    #[inline]
    pub fn save(&self) -> usize {
        self.save
    }

    /// Live bits of the first slot. Single-Ref pins (`pin_one`) use this.
    #[inline]
    pub fn get(&self) -> usize {
        majit_gc::shadow_stack::get(self.save).0
    }

    #[inline]
    pub fn live(&self) -> i64 {
        self.get() as i64
    }

    pub fn pin(key: &GreenKey) -> Self {
        Self::pin_slices(&key.values, &key.types)
    }

    pub fn pin_slices(values: &[i64], types: &[GreenType]) -> Self {
        let save = majit_gc::shadow_stack::depth();
        for i in 0..values.len() {
            if types.get(i).copied() == Some(GreenType::Ref) {
                let _ = majit_gc::shadow_stack::push(GcRef(values[i] as usize));
            }
        }
        Self { save, owned: true }
    }

    /// Pin one GCREF, including 0 (`gctransform/shadowstack.py`).
    pub fn pin_one(code: usize) -> Self {
        let save = majit_gc::shadow_stack::depth();
        let _ = majit_gc::shadow_stack::push(GcRef(code));
        Self { save, owned: true }
    }

    /// Name the Ref greens a caller already pushed on
    /// `majit_gc::shadow_stack`. Drop does not pop; the caller owns that
    /// scope (`gctransform/shadowstack.py`).
    ///
    /// `save` is `GreenRefPin::save()` (a `majit_gc::shadow_stack` index).
    /// It is not a `pyre_object::gc_roots` index: that stack is a pyre
    /// extra-area, and adopting it here reads a different cell.
    pub fn adopt(save: usize) -> Self {
        Self { save, owned: false }
    }

    /// Pin `key`, reload, and run `f`. Tests use this instead of a
    /// copy-pinning WarmEnterState shim. Production pins at the load
    /// (`pin` / `pin_slices` / `pin_one` / `adopt`) so the pin, not a
    /// copied `GreenKey`, is the source (`gctransform/shadowstack.py`).
    #[cfg(test)]
    pub fn with<R>(key: &GreenKey, f: impl FnOnce(&Self, &mut GreenKey) -> R) -> R {
        let pin = Self::pin(key);
        let mut live = pin.live_clone(key);
        f(&pin, &mut live)
    }

    pub fn reload(&self, key: &mut GreenKey) {
        let mut slot = self.save;
        for i in 0..key.values.len() {
            if key.types.get(i).copied() == Some(GreenType::Ref) {
                key.values[i] = majit_gc::shadow_stack::get(slot).0 as i64;
                slot += 1;
            }
        }
    }

    pub fn live_clone(&self, key: &GreenKey) -> GreenKey {
        let mut live = key.clone();
        self.reload(&mut live);
        live
    }

    /// Reload, hash the reloaded bits, reload again. `get_uhash` may
    /// `id_or_identityhash` a nursery Ref (`incminimark.py _find_shadow`);
    /// hashing `key` itself would use a copy taken before that call
    /// (`gctransform/shadowstack.py`).
    fn live_after_hash(&self, key: &GreenKey) -> (u64, GreenKey) {
        let mut live = self.live_clone(key);
        let hash = live.get_uhash();
        self.reload(&mut live);
        (hash, live)
    }

    /// Retain Ref greens from the shadow-stack slots, not from a copied i64.
    ///
    /// `JitCell(*greenargs)` stores each Ref as a GC field. A `GreenKey`
    /// local can hold a pre-move address across `get_uhash` /
    /// `Box::from` (`gctransform/shadowstack.py`). The frontend retain
    /// hook (`set_ref_resolver` / production `acquire_owner_root`) sees
    /// the walked bits.
    fn retain(&self, live: &GreenKey) -> RetainedGreens {
        RetainedGreens::retain_greenargs(&self.snapshot_values(live), &live.types)
    }

    /// `JitCell` field bits: Int greens from `live`, Ref greens from this pin.
    fn snapshot_values(&self, live: &GreenKey) -> Box<[i64]> {
        let mut values = live.values.to_vec();
        let mut slot = self.save;
        for (i, ty) in live.types.iter().enumerate() {
            if *ty == GreenType::Ref {
                if i < values.len() {
                    values[i] = majit_gc::shadow_stack::get(slot).0 as i64;
                }
                slot += 1;
            }
        }
        values.into_boxed_slice()
    }
}

impl Drop for GreenRefPin {
    fn drop(&mut self) {
        if self.owned {
            majit_gc::shadow_stack::pop_to(self.save);
        }
    }
}

impl BaseJitCell {
    /// `JitCell(*greenargs)` of the driver `jitdriver_sd`'s class.
    ///
    /// Upstream `setattr`s each green onto the GC-managed cell, so a Ref
    /// green is a field the collector rewrites. `Box::from(greenargs)` is a
    /// collecting call; retain the Ref greens from `pin` first so that
    /// allocation forwards them (`gctransform/shadowstack.py`). `greens`
    /// keeps the install-time bits; `comparekey` reads
    /// `retained_greens.current_value`.
    pub fn new_for_driver_with_greens(
        jitdriver_sd: usize,
        pin: &GreenRefPin,
        live: &mut GreenKey,
    ) -> Self {
        let greens = pin.snapshot_values(live);
        let retained_greens = pin.retain(live);
        BaseJitCell {
            jitdriver_sd,
            flags: AtomicJcFlags::default(),
            tracing_generation: AtomicU64::new(0),
            procedure_token: AtomicPtr::default(),
            old_procedure_tokens: parking_lot::Mutex::default(),
            next: CellLink::default(),
            cell_key: AtomicU64::new(0),
            is_named: AtomicBool::new(false),
            cell_bucket: AtomicU64::new(0),
            greens,
            retained_greens,
        }
    }

    /// Live `JitCell.gN` values (`warmstate.py` `make_jitcell_subclass`).
    ///
    /// `greens` holds the addresses copied at install. Each `gN` is a
    /// GC-managed field upstream, so a retained Ref is read through
    /// `retained_greens.current_value`.
    pub fn current_greens(&self) -> SmallVec<[i64; GREEN_INLINE]> {
        (0..self.greens.len())
            .map(|i| self.retained_greens.current_value(i, self.greens[i]))
            .collect()
    }

    /// warmstate.py `JitCell.comparekey(*greenargs2)`:
    ///
    /// ```python
    /// def comparekey(self, *greenargs2):
    ///     i = 0
    ///     for attrname, TYPE in green_args_name_spec:
    ///         item1 = getattr(self, attrname)
    ///         if not equal_whatever(TYPE, item1, greenargs2[i]):
    ///             return False
    ///         i = i + 1
    ///     return True
    /// ```
    ///
    /// `types` is the driver's `GreenSpec::TYPES` on the door path
    /// (`jitdriver_sd._green_args_spec`), used only to pick
    /// `equal_whatever`'s TYPE. There is no types comparison: every
    /// caller has already checked `cell.jitdriver_sd`
    /// (`isinstance(cell, JitCell)`). With `types` constant at the
    /// inlined door, the loop and `equal_whatever` fold per slot
    /// (`unrolling_iterable(green_args_name_spec)`, `@specialize.arg(0)`).
    #[inline(always)]
    pub fn comparekey(&self, greenargs: &[i64], types: &[GreenType]) -> bool {
        debug_assert_eq!(types.len(), greenargs.len());
        if self.greens.len() != types.len() {
            return false;
        }
        let has_retained = !self.retained_greens.is_empty();
        for i in 0..types.len() {
            // Ref greens live in the frontend root slot, the others are the
            // cell field `getattr(self, attrname)` (`JitCell.comparekey`).
            let item1 = if has_retained && types[i] == GreenType::Ref {
                self.retained_greens.current_value(i, self.greens[i])
            } else {
                self.greens[i]
            };
            if !majit_ir::equal_whatever(types[i], item1, greenargs[i]) {
                return false;
            }
        }
        true
    }

    /// Thin wrapper around [`Self::comparekey`] for a stored [`GreenKey`].
    #[inline]
    pub fn comparekey_matches(&self, other: &GreenKey) -> bool {
        self.comparekey(&other.values, &other.types)
    }

    pub fn is_tracing(&self) -> bool {
        self.flags.get().contains(JcFlags::JC_TRACING)
    }

    pub(crate) fn derived_state(&self) -> BaseJitCellState {
        let invalidated = self
            .seen_procedure_token()
            .is_some_and(|token| token.is_invalidated());
        if invalidated {
            BaseJitCellState::Invalidated
        } else if self.is_compiled() {
            BaseJitCellState::Compiled
        } else if self.is_tracing() {
            BaseJitCellState::Tracing
        } else {
            BaseJitCellState::NotHot
        }
    }

    /// warmstate.py — get_procedure_token returns None for
    /// invalidated tokens. is_compiled additionally excludes TEMPORARY.
    pub fn is_compiled(&self) -> bool {
        if self.flags.get().contains(JcFlags::JC_TEMPORARY) {
            return false;
        }
        self.has_valid_procedure_token()
    }

    /// `get_procedure_token() is not None`, without taking a reference to the
    /// token.
    fn has_valid_procedure_token(&self) -> bool {
        // `strong_count` is the weakref resolving; the flag is
        // `token.invalidated`. A dead weak answers false without `upgrade`.
        self.procedure_token_ref().is_some_and(|seen| {
            seen.token.strong_count() > 0 && !seen.invalidated.load(Ordering::Acquire)
        })
    }

    /// `self.wref_procedure_token`, good until the caller reaches a safepoint.
    #[inline(always)]
    fn procedure_token_ref(&self) -> Option<&ProcedureTokenRef> {
        // SAFETY: a replaced value is dropped only after a minor collection,
        // which stops every thread that could have loaded this pointer.
        unsafe { self.procedure_token.load(Ordering::Acquire).as_ref() }
    }

    /// `self.wref_procedure_token()`: the token if something still owns it,
    /// invalidated or not.
    #[inline(always)]
    pub(crate) fn seen_procedure_token(&self) -> Option<Arc<JitCellToken>> {
        self.procedure_token_ref()?.token.upgrade()
    }

    /// The cell's own identity, [`Self::cell_key`] once it is filed.
    #[inline(always)]
    pub fn cell_key(&self) -> Option<u64> {
        self.is_named
            .load(Ordering::Acquire)
            .then(|| self.cell_key.load(Ordering::Relaxed))
    }

    pub(crate) fn set_cell_key(&self, cell_key: u64) {
        self.cell_key.store(cell_key, Ordering::Relaxed);
        self.is_named.store(true, Ordering::Release);
    }

    /// A handle that keeps the cell past the next safepoint.
    ///
    /// # Safety
    ///
    /// The cell was loaded from a [`CellLink`] and the caller reached no
    /// safepoint since.
    #[inline]
    pub unsafe fn to_arc(&self) -> Arc<BaseJitCell> {
        // SAFETY: `CellLink::append` made every linked cell with
        // `Arc::into_raw`, and that reference is still there.
        unsafe {
            Arc::increment_strong_count(self);
            Arc::from_raw(self)
        }
    }

    /// warmstate.py `get_procedure_token`.
    ///
    /// ```python
    /// def get_procedure_token(self):
    ///     if self.wref_procedure_token is not None:
    ///         token = self.wref_procedure_token()
    ///         if token and not token.invalidated:
    ///             return token
    ///     return None
    /// ```
    ///
    /// The `token and ...` half is the weakref failing to resolve — pyre's
    /// `Weak::upgrade` returning `None`. It answers `None` for a token
    /// `MemoryManager` has already dropped, exactly as it does for an
    /// invalidated one, and returns an OWNED handle: a caller that got a token
    /// out of here keeps it alive for as long as it holds it, which is what
    /// upstream's Python reference does too.
    ///
    /// Outlined so `Weak::upgrade`'s `casa` stays in this body. Inlining it
    /// into `enter_compiled_function_entry` residualizes `upgrade` as a call.
    #[inline(never)]
    pub fn get_procedure_token(&self) -> Option<Arc<JitCellToken>> {
        // The three conditions above, in order: the slot is set, the weakref
        // still resolves, and the token it resolves to is not invalidated.
        self.seen_procedure_token()
            .filter(|token| !token.is_invalidated())
    }

    /// warmstate.py `_makeref`.
    ///
    /// ```python
    /// def _makeref(self, token):
    ///     assert token is not None
    ///     return weakref.ref(token)
    /// ```
    fn _makeref(token: &Arc<JitCellToken>) -> std::sync::Weak<JitCellToken> {
        Arc::downgrade(token)
    }

    /// Set the procedure token and update ownership state.
    /// If `tmp` is true, sets the TEMPORARY flag (CALL_ASSEMBLER fallback).
    ///
    /// **Precondition every caller owes**: `loop_token` is a WEAK handle
    /// (`warmstate.py:188`), so this method takes NO ownership of `loop_token`.
    /// The token must already be registered with `MemoryManager`
    /// (`memmgr.py`) — upstream's producers do it at
    /// `compile.py:566-567` and `compile.py:1148-1149`, and pyre's are
    /// `compile_loop_body` / `compile_retrace` / `finish_and_compile` /
    /// `compile_simple_loop` / `compile_entry_bridge` (each calls
    /// `keep_loop_alive` before its `attach_procedure_with_redirect`) plus
    /// `compile_tmp_callback`. A caller that skips it installs a token that is
    /// already unowned, and the cell answers `get_procedure_token() == None`
    /// — "never compiled" — rather than failing.
    ///
    /// Returns the previous procedure token (if any), so the caller can
    /// implement `warmstate.py`'s `redirect_call_assembler` +
    /// `old_token.record_jump_to(procedure_token)` chain.
    pub fn set_procedure_token(
        &self,
        loop_token: impl Into<Arc<JitCellToken>>,
        tmp: bool,
    ) -> Option<Arc<JitCellToken>> {
        let loop_token = loop_token.into();
        // `warmstate.py:202` `self.wref_procedure_token =
        // self._makeref(token)`. The returned `old` is the strong handle the
        // displaced weakref still resolves to, if anything still owns it —
        // `redirect_call_assembler` (warmstate.py) needs the object,
        // and a predecessor `alive_loops` has already dropped has no code left
        // to redirect.
        let new = Box::into_raw(Box::new(ProcedureTokenRef {
            token: Self::_makeref(&loop_token),
            invalidated: Arc::clone(&loop_token.invalidated),
        }));
        // A thread that finds a temporary token has to find the flag too, see
        // `maybe_compile_and_run_decision`.
        if tmp {
            self.flags.insert(JcFlags::JC_TEMPORARY);
        }
        let old = self.procedure_token.swap(new, Ordering::AcqRel);
        let old = (!old.is_null()).then(|| {
            // SAFETY: the cell owned the box, and the swap took it out.
            let old = unsafe { Box::from_raw(old) };
            let token = old.token.upgrade();
            let mut replaced = self.old_procedure_tokens.lock();
            drop(replaced.take_unread());
            replaced.push(old);
            token
        });
        if !tmp {
            self.flags.remove(JcFlags::JC_TEMPORARY);
        }
        old.flatten()
    }

    /// warmstate.py `has_seen_a_procedure_token`.
    ///
    /// ```python
    /// def has_seen_a_procedure_token(self):
    ///     return self.wref_procedure_token is not None
    /// ```
    ///
    /// Reads the weakref SLOT, which is what makes the reading
    /// `should_remove_jitcell` puts on it correct: at `warmstate.py`
    /// the `JC_DONT_TRACE_HERE` arm is only reached after
    /// `get_procedure_token()` already answered `None`, so a slot that is
    /// nonetheless `Some` means the weakref is dead (or the token
    /// invalidated) — upstream's own comment, "i.e. dead weakref".
    ///
    /// This previously read the `token: Option<u64>` mirror, which is set by
    /// `set_procedure_token` and never cleared. That agreed with the slot
    /// while the slot was a strong `Arc` that only `set_procedure_token`
    /// wrote, but it could not become false when a token died, so the arm
    /// above could never fire and every `JC_DONT_TRACE_HERE` cell was
    /// immortal.
    pub fn has_seen_a_procedure_token(&self) -> bool {
        !self.procedure_token.load(Ordering::Acquire).is_null()
    }

    /// Whether this cell should be removed (for GC of dead cells).
    /// Mirrors BaseBaseJitCell.should_remove_jitcell.
    pub fn should_remove_jitcell(&self) -> bool {
        if self.has_valid_procedure_token() {
            return false; // has a valid procedure token
        }
        if self.flags.get().contains(JcFlags::JC_TRACING) {
            return false; // currently tracing
        }
        if self.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE) {
            // Remove only if we had a token that is now dead.
            return self.has_seen_a_procedure_token();
        }
        // warmstate.py:222-225
        if self.flags.get().contains(JcFlags::JC_FORCE_FINISH) {
            return false;
        }
        true
    }
}

impl Drop for BaseJitCell {
    fn drop(&mut self) {
        let token = *self.procedure_token.get_mut();
        if !token.is_null() {
            // SAFETY: the cell owns the box, and nobody reads the cell.
            drop(unsafe { Box::from_raw(token) });
        }
    }
}

/// Per-green-key JIT cell state with associated data.
///
/// Richer variant of BaseJitCellState that carries trace/token payloads.
pub enum CellJitState {
    /// Normal interpretation; no tracing is active.
    Interpreting,
    /// Actively recording a trace.
    Tracing(Trace),
    /// A compiled loop exists for this green key.
    Compiled(Arc<JitCellToken>),
}

pub use crate::memmgr::MemoryManager;

// Warm state manager — the orchestrator of the JIT lifecycle. It keeps track
// of per-greenkey cells and the global hot counter.
// Defaults from `rpython.rlib.jit.PARAMETERS`.
// DEFAULT_ constants must match RPython exactly.

/// rlib/jit.py:588 threshold = 1039 (just above 1024, prime)
const DEFAULT_THRESHOLD: u32 = 1039;

/// rlib/jit.py:589 function_threshold = 1619
const DEFAULT_FUNCTION_THRESHOLD: u32 = 1619;

/// rlib/jit.py:590 trace_eagerness = 200
const DEFAULT_TRACE_EAGERNESS: u32 = 200;

/// rlib/jit.py:601 max_unroll_recursion = 7
const DEFAULT_MAX_UNROLL_RECURSION: u32 = 7;

/// rlib/jit.py:593 inlining = 1 (max_inline_depth derived)
const DEFAULT_MAX_INLINE_DEPTH: u32 = 7;

/// rlib/jit.py:592 trace_limit = 6000
const DEFAULT_TRACE_LIMIT: u32 = crate::trace_ctx::DEFAULT_TRACE_LIMIT as u32;

/// rlib/jit.py:595 retrace_limit = 0.
const DEFAULT_RETRACE_LIMIT: u32 = 0;

/// rlib/jit.py:598 max_unroll_loops = 0
const DEFAULT_MAX_UNROLL_LOOPS: u32 = 0;

/// rlib/jit.py:600 enable_opts = "all"
fn default_enable_opts() -> Arc<[String]> {
    Arc::from(vec![
        "intbounds".to_string(),
        "rewrite".to_string(),
        "virtualize".to_string(),
        "string".to_string(),
        "pure".to_string(),
        "earlyforce".to_string(),
        "heap".to_string(),
        "unroll".to_string(),
    ])
}

/// rlib/jit.py `PARAMETERS['disable_unrolling']`, stored by
/// `set_param_disable_unrolling` and read by nothing.
const DEFAULT_DISABLE_UNROLLING: u32 = 200;

/// warmspot.py `WarmRunnerDesc.__init__`: `self.jitcounter = JitCounter(...)`
/// with the `rlib/jit.py PARAMETERS` decay default.
pub fn new_runner_jitcounter() -> JitCounter {
    let counter = JitCounter::new(DEFAULT_SIZE);
    counter.set_decay(40);
    counter
}

/// warmspot.py `WarmRunnerDesc.__init__`: `self.memory_manager =
/// memmgr.MemoryManager()`, with the `rlib/jit.py PARAMETERS` defaults
/// `warmstate.py set_param_retrace_limit` / `set_param_max_unroll_loops`
/// write into it.
pub fn new_runner_memory_manager() -> crate::memmgr::MemoryManager {
    let memory_manager = crate::memmgr::MemoryManager::new(0);
    memory_manager.set_retrace_limit(DEFAULT_RETRACE_LIMIT);
    memory_manager.set_max_unroll_loops(DEFAULT_MAX_UNROLL_LOOPS);
    memory_manager
}

/// JIT statistics snapshot.
#[derive(Debug, Clone, Default)]
pub struct JitStats {
    /// Number of cells in Compiled state.
    pub num_compiled: usize,
    /// Number of cells in Tracing state.
    pub num_tracing: usize,
    /// Number of cells in Invalidated state.
    pub num_invalidated: usize,
    /// Number of cells carrying `JC_DONT_TRACE_HERE`, whatever lifecycle state
    /// they are in.
    pub num_disable_noninlinable_function: usize,
    /// Total number of BaseJitCells.
    pub num_cells: usize,
    /// Referents pinned alive by stored typed green keys, summed over every
    /// cell in every chain.
    ///
    /// This is the resource cost of the ownership invariant (`RetainedGreens`)
    /// against a `cells` map with no size bound: nothing caps how many cells
    /// accumulate, so the pinned set grows with them. Reported so the growth
    /// is a number somebody can read rather than latent RSS — the condition
    /// under which pinning is allowed to ship ahead of a bound.
    ///
    /// WHICH WINDOW THIS IS TAKEN IN. The number is a **running total at
    /// the moment of the call**, not a settled figure, and it is not
    /// monotonic. Cells *are* dropped in production — `install_new_cell`
    /// unlinks every chained cell whose `should_remove_jitcell()` holds
    /// (which is the default for a cold, tokenless cell), and `cleanup_chain`
    /// drops the whole chain — and each drop releases that cell's retains.
    /// So a cold tree, a tree mid-warmup and a settled tree give three
    /// different answers for the same program, and a reading is only
    /// comparable against another taken at the same point.
    ///
    /// Do not quote it as "how many cells pin a referent" without saying
    /// after how many portal entries it was read. `gc_cells` has no
    /// production caller, so the one eviction path that would make this fall
    /// sharply is currently unreachable.
    ///
    /// Zero unless a frontend registered `set_ref_resolver`.
    pub num_pinned_refs: usize,
}

/// # The `u64` this type is keyed by is a CELL key, not a bucket hash
///
/// Every `cell_key: u64` parameter below names one cell
/// ([`BaseJitCell::cell_key`]), not a celltable bucket. The two are the same
/// number whenever a bucket holds one cell — which is every collision-free
/// workload, so nothing observable changes there — and differ only for a cell
/// that had to be minted a key because a sibling already held the bucket's raw
/// hash.
///
/// The parameter name says which side of the resolve the value sits on, so the
/// two entry points that genuinely take a PRE-resolve raw green-key hash keep
/// the `green_key_hash` spelling: [`WarmEnterState::bucket_is_chained`] (the
/// test a caller asks before it decides whether a `GreenKey` has to be built at
/// all) and
/// [`WarmEnterState::trace_next_iteration`] (whose whole identity is the hash,
/// see its own doc).
///
/// The distinction exists because pyre carries a `u64` where upstream carries
/// the cell object. `maybe_compile_and_run` (warmstate.py) resolves
/// greens + `comparekey` + `get_uhash` together into a cell and then hands
/// *that cell's* procedure token to the executor (warmstate.py/:511:
/// `raise EnterJitAssembler(procedure_token, *execute_args)`) rather than
/// handing on a key for a second lookup — which is why upstream has no second
/// reader that can disagree with the first. Pyre restores that property by
/// resolving once, at the hash producer ([`WarmEnterState::cell_key_for`] /
/// [`WarmEnterState::ensure_cell_key`] / [`WarmEnterState::sole_cell_key`]),
/// and carrying the resolved cell key onward — through
/// `JitCellToken::green_key` and `rd_loop_token` alike.
///
/// The counter is the deliberate exception: `jitcounter.tick(hash, ...)`
/// (warmstate.py) is indexed by the raw hash upstream, so colliding keys
/// share one back-edge counter. Every counter call here therefore goes through
/// [`WarmEnterState::bucket_of`] first.
pub struct WarmEnterState {
    /// counter.py JitCounter parity: single timetable shared by loop
    /// entry, guard failure, and function entry — each caller passes
    /// a different pre-computed increment to tick(hash, increment).
    ///
    /// `warmspot.py` `WarmRunnerDesc.jitcounter` is one object on the
    /// runner; extra `jd.warmstate` slots clone this handle
    /// (`warmstate.py` `_compute_threshold`).
    pub counter: JitCounter,
    /// Compilation threshold (copied from counter for easy access).
    threshold: AtomicU32,
    /// warmstate.py:254: increment_threshold = compute_threshold(threshold).
    increment_threshold: AtomicF64,
    /// warmstate.py: trace_eagerness parameter (integer, default 200).
    trace_eagerness: AtomicU32,
    /// warmstate.py: increment_trace_eagerness = compute_threshold(trace_eagerness).
    /// Pre-computed f64 increment for guard failure counter ticking.
    increment_trace_eagerness: AtomicF64,
    /// Function call threshold for inlining during tracing.
    function_threshold: AtomicU32,
    /// warmstate.py:257: increment_function_threshold = compute_threshold(function_threshold).
    increment_function_threshold: AtomicF64,
    /// Maximum depth of inlined function calls during tracing.
    max_inline_depth: AtomicU32,
    /// Maximum number of operations per trace before aborting.
    trace_limit: AtomicU32,
    /// Global tracing generation counter.
    /// Incremented each time tracing starts; stored in BaseJitCell to
    /// detect stale tracing sessions.
    tracing_generation: AtomicU64,
    // Function-entry hotness rides on the shared `counter: JitCounter`
    // below (warmstate.py — maybe_compile_and_run's tick + reset
    // goes through the common timetable, not a separate HashMap).

    // warmstate.py set_param_retrace_limit — retrace_limit / max_retrace_guards /
    // max_unroll_loops / max_unroll_recursion live on
    // warmrunnerdesc.memory_manager, not on WarmEnterState itself. See
    // `MemoryManager` in memmgr.rs.
    /// jit.py:581,602: vec — enable vectorization optimization.
    vectorize: AtomicBool,
    /// jit.py:585,603: vec_all — vectorize loops outside numpypy library.
    vec_all: AtomicBool,
    /// jit.py:583,604: vec_cost — cost threshold for vectorization decisions.
    vec_cost: AtomicU32,
    /// warmstate.py: enable_opts — list of enabled optimization pass names.
    enable_opts: parking_lot::RwLock<Arc<[String]>>,
    /// warmstate.py: set_param_inlining — whether inlining is enabled.
    inlining: AtomicBool,
    /// warmstate.py: set_param_disable_unrolling — "after how many
    /// operations we should not unroll": a recording longer than this
    /// compiles as a simple loop.
    disable_unrolling_threshold: AtomicU32,
    /// warmstate.py: set_param_pureop_historylength — size of the
    /// pure operation history cache.
    pureop_historylength: AtomicU32,
    /// warmspot.py `WarmRunnerDesc.__init__` `self.memory_manager =
    /// memmgr.MemoryManager()`: one manager on the runner, which every
    /// `WarmEnterState` reads as `self.warmrunnerdesc.memory_manager`. The
    /// handle is `Clone`; `MetaInterp::make_enter_function` hands each
    /// extra slot the runner's.
    pub memory_manager: crate::memmgr::MemoryManager,
    /// `warmstate.py` `WarmEnterState.__init__` `self.jitdriver_sd` — the
    /// driver this state belongs to, as its `jd_no`. Cells it files carry it
    /// ([`BaseJitCell::jitdriver_sd`]) and its chain walks match on it.
    pub jitdriver_sd: usize,
    /// `warmstate.py` `self.jitdriver_sd._confirm_enter_jit_ptr` — the
    /// driver's `confirm_enter_jit` callback, or `None` when the declaration
    /// omitted the kwarg (`rlib/jit.py:626,688`).
    ///
    /// `warmstate.py` reads the pointer once and substitutes a
    /// `return True` closure when it is absent, which is what `None` means
    /// here; [`Self::confirm_enter_jit`] is that substitution.
    ///
    /// `warmstate.py make_entry_point` captures `confirm_enter_jit` as a
    /// closure constant. The shared cell is that capture: `JitDriver` holds
    /// another handle to the same cell so the compiled portal can read it
    /// without borrowing this state.
    ///
    /// `warmspot.py make_driverhook_graphs` builds this hook with
    /// `onlygreens=False`, so the pointer is `confirm_enter_jit(*args)` —
    /// greens then reds as one portal tuple (`_portal_args_s`). Callers
    /// thread the live portal reds into [`Self::confirm_enter_jit`].
    confirm_enter_jit_ptr: Arc<FnPtrCell<ConfirmEnterJitFn>>,
    /// warmspot.py `jd._should_unroll_one_iteration_ptr`.
    ///
    /// `warmstate.py WarmEnterState.__init__` wraps this as
    /// `self.should_unroll_one_iteration(greenkey)` (False when the ptr is
    /// None). Copied from `JitDriverStaticData` when the state is built
    /// (`make_enter_function`) and when a real descriptor lands on an
    /// existing shell state.
    should_unroll_one_iteration_ptr: FnPtrCell<fn(&[i64]) -> bool>,
    /// warmspot.py `jd._get_printable_location_ptr`.
    ///
    /// `warmstate.py WarmEnterState` wraps this as
    /// `self.get_location_str(greenkey)`. Copied from
    /// `JitDriverStaticData` with the driver name (`JitDriverStaticData.name`)
    /// when the state is built (`make_enter_function`) and when a real
    /// descriptor lands on an existing shell state.
    get_printable_location_ptr: FnPtrCell<fn(&[i64]) -> String>,
    /// `rlib/jit.py JitDriver.name`, stored for `get_location_str` when the
    /// ptr is None: `(name: no get_printable_location)`.
    driver_name: parking_lot::RwLock<String>,
}

/// Result of checking whether a green key is hot.
pub enum HotResult {
    /// Not yet hot; keep interpreting.
    NotHot,
    /// Threshold reached; start tracing. The caller (MetaInterp) builds
    /// the Trace itself — RPython parity: `MetaInterp.create_empty_history`
    /// / `MetaInterp.create_history` live on `MetaInterp`, not on the
    /// warmstate (pyjitpl.py). Pyre's prior signal-and-factory
    /// pattern (`HotResult::StartTracing(Trace::new())`) forced warmstate
    /// to depend on the `recorder::Trace` type; the `TraceRecordBuffer`
    /// migration removes
    /// that coupling so the `Trace` factory moves to MetaInterp where
    /// `metainterp_sd` is available for `TraceRecordBuffer::new`.
    StartTracing,
    /// Already tracing (caller should keep feeding ops to the active recorder).
    AlreadyTracing,
    /// Compiled code exists; run it.
    RunCompiled,
}

/// What the function-entry door should do, from one walk of the cell chain.
///
/// [`WarmEnterState::function_entry_step`] answers all three of the door's
/// questions at once; the variants are the three answers `maybe_compile_and_run`
/// arrives at.
pub enum FunctionEntryStep {
    /// A runnable procedure token was on the cell. Handed back so the door can
    /// enter it without resolving the cell a second time.
    RunCompiled(Arc<JitCellToken>),
    /// The gate did not decline: start tracing. Either the counter fired or a
    /// `DONT_TRACE_HERE` cell that has never seen a token is due its immediate
    /// retry. A cell that already carries `JC_TRACING` answers [`NotHot`].
    Proceed,
    /// Keep interpreting.
    NotHot,
}

/// One `JitCell.get_jitcell` / `lookup_chain` walk for a
/// `maybe_compile_and_run` door.
///
/// `warmstate.py maybe_compile_and_run` keeps the matched `cell` (or `None`)
/// plus the bucket `hash` from `JitCell.get_uhash(*greenargs)`, and holds that
/// object across `confirm_enter_jit`. The `Arc` is the analog of holding the
/// cell; callers that still need a `u64` after the door read
/// [`Self::cell_key`] off it.
#[derive(Clone)]
pub struct ResolvedJitCell {
    /// The cell `comparekey` matched. `None` is the `cell is None` arm
    /// (`jitcounter.tick(hash, increment_threshold)` /
    /// `increment_function_threshold`).
    pub cell: Option<Arc<BaseJitCell>>,
    /// `JitCell.get_uhash(*greenargs)`.
    pub hash: u64,
}

impl std::fmt::Debug for ResolvedJitCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolvedJitCell")
            .field("cell_key", &self.cell_key())
            .field("hash", &self.hash)
            .finish()
    }
}

impl ResolvedJitCell {
    /// The walk found this cell.
    #[inline]
    pub fn matched(cell: Arc<BaseJitCell>, hash: u64) -> Self {
        Self {
            cell: Some(cell),
            hash,
        }
    }

    /// The walk found no cell. Tick `hash`; never consult another cell.
    #[inline]
    pub fn miss(hash: u64) -> Self {
        Self { cell: None, hash }
    }

    /// `BaseJitCell.cell_key` on the matched cell. `None` on a miss.
    #[inline]
    pub fn cell_key(&self) -> Option<u64> {
        self.cell.as_ref().and_then(|c| c.cell_key())
    }
}

/// Which door is asking [`WarmEnterState::maybe_compile_and_run_decision`].
enum WarmEntryDoor {
    /// `increment_threshold`; no function-entry diag slots.
    BackEdge,
    /// `increment_function_threshold`; slots 23/24/25/64/65/66.
    FunctionEntry,
}

/// Who calls `confirm_enter_jit(*args)` once
/// [`WarmEnterState::maybe_compile_and_run_decision`] reaches
/// `EnterJitAssembler`.
#[derive(Clone, Copy)]
enum ConfirmAt {
    /// The decision calls it while `self` is borrowed. Only for a state the
    /// caller owns outright.
    Here,
    /// The decision returns `RunCompiled` unconfirmed and the caller runs
    /// the hook after its borrow of the shared `jitdriver_sd.warmstate`
    /// ends, so a hook that releases the GIL or re-enters the JIT does not
    /// find that state borrowed. Nothing in the decision follows the hook,
    /// so moving it out does not reorder any effect.
    Caller,
}

/// The `confirm_enter_jit` hook a portal declared
/// (`jd._confirm_enter_jit_ptr`).
pub type ConfirmEnterJitFn = fn(&[Value]) -> bool;

/// `confirm_enter_jit(*args)` for a hook copied out of the warm state.
///
/// Packs greens then reds into one portal tuple
/// (`warmspot.py` `_make_hook_graph(..., onlygreens=False)`).
pub fn call_confirm_enter_jit(
    hook: ConfirmEnterJitFn,
    greens: &[i64],
    green_types: &[GreenType],
    reds: &[Value],
) -> bool {
    assert_eq!(
        greens.len(),
        green_types.len(),
        "confirm_enter_jit(*args): one type per green (_green_args_spec)"
    );
    let mut args = SmallVec::<[Value; 8]>::new();
    for (&word, &tp) in greens.iter().zip(green_types.iter()) {
        args.push(value_from_green_word(word, tp));
    }
    args.extend_from_slice(reds);
    // Packed `args` is dead after `hook(&args)` (`get_livevars_for_roots`).
    // The hook is the callee and roots its own locals.
    hook(&args)
}

/// [`call_confirm_enter_jit`] when this invocation's greens may be absent.
///
/// `green_types` is the driver's `_green_args_spec`. `None` greens with
/// an empty spec is a zero-green portal: `confirm_enter_jit(*args)` is
/// just the reds. A driver with greens whose tuple is unavailable
/// refuses (`mc_diag` 95) rather than packing the wrong arity.
pub fn call_confirm_enter_jit_with(
    hook: ConfirmEnterJitFn,
    greens: Option<&[i64]>,
    green_types: &[GreenType],
    reds: &[Value],
) -> bool {
    match greens {
        Some(values) if values.len() == green_types.len() => {
            call_confirm_enter_jit(hook, values, green_types, reds)
        }
        None if green_types.is_empty() => call_confirm_enter_jit(hook, &[], &[], reds),
        _ => {
            crate::mc_diag_bump(95); // confirm_enter_jit_missing_key
            false
        }
    }
}

impl std::fmt::Debug for WarmEnterState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WarmEnterState")
            .field("jitdriver_sd", &self.jitdriver_sd)
            .field("threshold", &self.threshold.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl crate::jit::JitParameterTarget for WarmEnterState {
    fn set_param(&mut self, name: &str, value: i64) -> Result<(), crate::jit::JitHintError> {
        WarmEnterState::set_param(self, name, value);
        Ok(())
    }

    fn set_param_enable_opts(&mut self, value: &str) {
        WarmEnterState::set_param_enable_opts(self, value);
    }
}

/// One green word as a portal `Value` (`warmspot.py` `_make_hook_graph`
/// TYPE). Void greens are packed as `Int`, matching the specialized
/// portal tuple `confirm_enter_jit(*args)` receives.
fn value_from_green_word(word: i64, tp: GreenType) -> Value {
    match tp {
        GreenType::Int | GreenType::Void => Value::Int(word),
        GreenType::Float => Value::Float(f64::from_bits(word as u64)),
        GreenType::Ref | GreenType::Str | GreenType::Unicode => Value::Ref(GcRef(word as usize)),
    }
}

/// Slice identity for a `Value` extra-area walk. The collector updates
/// `Value::Ref` payloads in place so a slice live across a collecting call
/// keeps forwarded addresses (`get_livevars_for_roots` / `push_roots`).
/// LABEL `direct_live_values` are not green Str/Unicode slots: every
/// `Value::Ref` is a GC ref.
struct ConfirmValueSlice {
    ptr: *mut Value,
    len: usize,
}

unsafe fn walk_confirm_value_refs(data: *const (), visitor: &mut dyn FnMut(&mut GcRef)) {
    let slice = unsafe { &*data.cast::<ConfirmValueSlice>() };
    let values = unsafe { std::slice::from_raw_parts_mut(slice.ptr, slice.len) };
    for value in values {
        if let Value::Ref(r) = value
            && !r.is_null()
            && *r != GcRef::NO_CONCRETE
        {
            visitor(r);
        }
    }
}

/// Extra-area roots for a `Value` slice live across a collecting call.
/// `_area` is declared first so it drops before `_walk` (`root_with`).
/// The guard holds the exclusive borrow of `values`, so the slice cannot
/// be moved, reallocated, or read elsewhere while the collector may rewrite it.
pub(crate) struct ConfirmRefRoots<'a> {
    _area: Option<majit_gc::shadow_stack::MutatorExtraAreaGuard>,
    _walk: Option<Box<ConfirmValueSlice>>,
    ptr: *mut Value,
    len: usize,
    _values: std::marker::PhantomData<&'a mut [Value]>,
}

impl ConfirmRefRoots<'_> {
    /// Read the slot the collector rewrites.
    pub(crate) fn value(&self, index: usize) -> Value {
        assert!(
            index < self.len,
            "ConfirmRefRoots::value index {index} >= len {}",
            self.len
        );
        // SAFETY: `ptr`/`len` came from the exclusive `&mut [Value]` this
        // guard holds; `index` is in range.
        unsafe { *self.ptr.add(index) }
    }
}

/// Root `values` for the duration of the returned guard (`push_roots` /
/// `pop_roots`). The guard holds the exclusive borrow of `values`, so the
/// slice cannot be moved, reallocated, or read elsewhere while the
/// collector may rewrite it.
pub(crate) fn root_ref_values<'a>(
    values: &'a mut [Value],
    area: &'static str,
) -> ConfirmRefRoots<'a> {
    let ptr = values.as_mut_ptr();
    let len = values.len();
    if values.is_empty() || !majit_gc::shadow_stack::mutator_is_registered() {
        return ConfirmRefRoots {
            _area: None,
            _walk: None,
            ptr,
            len,
            _values: std::marker::PhantomData,
        };
    }
    let walk = Box::new(ConfirmValueSlice { ptr, len });
    let guard = unsafe {
        majit_gc::shadow_stack::MutatorExtraAreaGuard::new(
            walk_confirm_value_refs,
            &*walk as *const ConfirmValueSlice as *const (),
            area,
        )
    };
    ConfirmRefRoots {
        _area: Some(guard),
        _walk: Some(walk),
        ptr,
        len,
        _values: std::marker::PhantomData,
    }
}

pub(crate) fn root_confirm_ref_values<'a>(values: &'a mut [Value]) -> ConfirmRefRoots<'a> {
    root_ref_values(values, "confirm_enter_jit")
}

/// What `maybe_compile_and_run`'s chain walk found for this hash on the
/// door, before any counter work.
pub(crate) enum DoorCell {
    /// No cell for this hash: the not-found arm (`jitcounter.tick`).
    Empty,
    /// The cell is being traced: `if cell.flags & JC_TRACING: return`.
    Tracing,
    /// The cell holds an enterable token. `cell_key` is the resolved key.
    Enter {
        cell_key: u64,
        token: Arc<JitCellToken>,
    },
    /// Anything else (chained bucket, comparekey miss, dead token,
    /// `JC_DONT_TRACE_HERE`, compiled-but-not-enterable): the occupied door.
    Occupied,
}

impl WarmEnterState {
    /// `warmstate.py maybe_compile_and_run`: a `JC_DONT_TRACE_HERE` cell that
    /// has never seen a procedure token is retried — immediately the first
    /// time (`tick = True` when `JC_TRACING_OCCURRED` is unset), then by
    /// `jitcounter.tick` on subsequent entries.
    ///
    /// Setting `JC_DONT_TRACE_HERE` on a never-traced cell means trace this
    /// function separately (`maybe_compile_and_run`, `dont_trace_here`); the
    /// retry is immediate when `JC_TRACING_OCCURRED` is unset, otherwise
    /// through `jitcounter.tick`.
    fn should_start_dont_trace_here_trace(
        &self,
        cell_key: u64,
        flags: JcFlags,
        has_seen_a_procedure_token: bool,
        increment: f64,
    ) -> bool {
        if !flags.contains(JcFlags::JC_DONT_TRACE_HERE) || has_seen_a_procedure_token {
            return false;
        }
        if flags.contains(JcFlags::JC_TRACING_OCCURRED) {
            let bucket = self.bucket_of(cell_key);
            self.counter.tick(bucket, increment)
        } else {
            true
        }
    }

    /// `warmstate.py maybe_compile_and_run` after the chain walk. Callers look
    /// up `cell`, choose `hash` / `increment` / the veto greens, and map the
    /// result; this body is the order.
    ///
    /// `cell.get_procedure_token()` is read once, after the
    /// `JC_TRACING | JC_TEMPORARY` gate (`maybe_compile_and_run`). That
    /// same owned handle is `EnterJitAssembler.procedure_token`.
    #[expect(
        clippy::too_many_arguments,
        reason = "greenargs/types/reds are the portal *args split make_entry_point passes as confirm_enter_jit(*args)"
    )]
    fn maybe_compile_and_run_decision(
        &self,
        cell: Option<&BaseJitCell>,
        hash: u64,
        increment: f64,
        greenargs: Option<&[i64]>,
        green_types: &[GreenType],
        reds: &[Value],
        door: WarmEntryDoor,
        confirm_at: ConfirmAt,
    ) -> (HotResult, Option<Arc<JitCellToken>>) {
        let function_entry = match door {
            WarmEntryDoor::BackEdge => false,
            WarmEntryDoor::FunctionEntry => true,
        };
        if increment == 0.0 {
            return (HotResult::NotHot, None);
        }

        fn tick_result(state: &WarmEnterState, hash: u64, increment: f64) -> HotResult {
            if state.counter.tick(hash, increment) {
                HotResult::StartTracing
            } else {
                HotResult::NotHot
            }
        }

        let Some(cell) = cell else {
            if function_entry {
                crate::mc_diag_bump(25);
            }
            return (tick_result(self, hash, increment), None);
        };

        let flags = cell.flags.get();
        if flags.contains(JcFlags::JC_TRACING) || flags.contains(JcFlags::JC_TEMPORARY) {
            if flags.contains(JcFlags::JC_TRACING) {
                // tracing already happening in some outer invocation of
                // this function. don't trace a second time.
                if function_entry {
                    crate::mc_diag_bump(23);
                    crate::mc_diag_bump(65);
                    // Production reaches this arm only with `!driver.is_tracing()`,
                    // so 65 is a cell holding JC_TRACING while no trace runs.
                    // 66 splits those leaks by age: a generation older than the
                    // warm state's means a later start superseded the session
                    // that set the flag. See MC_DIAG's legend.
                    if cell.tracing_generation.load(Ordering::Relaxed)
                        < self.tracing_generation.load(Ordering::Relaxed)
                    {
                        crate::mc_diag_bump(66);
                    }
                }
                return (HotResult::AlreadyTracing, None);
            }
            if function_entry {
                crate::mc_diag_bump(25);
            }
            return (tick_result(self, hash, increment), None);
        }

        // warmstate.py maybe_compile_and_run: after JC_TRACING | JC_TEMPORARY.
        let Some(procedure_token) = cell.get_procedure_token() else {
            let has_seen_a_procedure_token = cell.has_seen_a_procedure_token();
            if flags.contains(JcFlags::JC_DONT_TRACE_HERE) && !has_seen_a_procedure_token {
                if self.should_start_dont_trace_here_trace(
                    hash,
                    flags,
                    has_seen_a_procedure_token,
                    increment,
                ) {
                    if function_entry && flags.contains(JcFlags::JC_TRACING_OCCURRED) {
                        crate::mc_diag_bump(25);
                    }
                    return (HotResult::StartTracing, None);
                }
                return (HotResult::NotHot, None);
            }
            if function_entry {
                crate::mc_diag_bump(24);
            }
            self.cleanup_chain(hash);
            return (HotResult::NotHot, None);
        };

        // Another thread can have attached a `compile_tmp_callback` token since
        // the flags were read.
        if cell.flags.get().contains(JcFlags::JC_TEMPORARY) {
            return (tick_result(self, hash, increment), None);
        }

        // warmstate.py maybe_compile_and_run: confirm_enter_jit before EnterJitAssembler.
        if matches!(confirm_at, ConfirmAt::Here)
            && !self.confirm_enter_jit_if_available(greenargs, green_types, reds)
        {
            return (HotResult::NotHot, None);
        }
        (HotResult::RunCompiled, Some(procedure_token))
    }

    /// After `JC_TRACING | JC_TEMPORARY`, a live `get_procedure_token()` is
    /// `EnterJitAssembler`, not `bound_reached` (`maybe_compile_and_run`).
    fn cell_would_run_compiled(cell: Option<&BaseJitCell>) -> bool {
        cell.is_some_and(|cell| {
            let flags = cell.flags.get();
            !flags.contains(JcFlags::JC_TRACING)
                && !flags.contains(JcFlags::JC_TEMPORARY)
                && cell.get_procedure_token().is_some()
        })
    }

    /// `warmstate.py bound_reached` steps 1-3: `confirm_enter_jit(*args)`
    /// first (false has no side effect), then `jitcounter.decay_all_counters`,
    /// then `rstack.stack_almost_full`.
    ///
    /// A counter-fire door calls this once, then
    /// [`Self::force_start_tracing`] / [`Self::force_start_tracing_for_key`]
    /// for steps 4-5. Tests that call force-start to set up state may skip it.
    pub fn bound_reached_prelude(
        &self,
        greens: &[i64],
        green_types: &[GreenType],
        reds: &[Value],
    ) -> bool {
        if !self.confirm_enter_jit(greens, green_types, reds) {
            return false;
        }
        self.bound_reached_after_confirm()
    }

    /// `warmstate.py bound_reached` steps 2-3, for a caller that ran
    /// `confirm_enter_jit(*args)` itself outside its borrow of this state.
    pub fn bound_reached_after_confirm(&self) -> bool {
        self.decay_counters();
        if crate::stack_almost_full() {
            return false;
        }
        true
    }

    /// `warmstate.py bound_reached` `cell.flags |= JC_TRACING | JC_TRACING_OCCURRED`.
    /// The counter is reset by `JitCounter.tick` when it fires, not here.
    ///
    /// False when a thread is already tracing from this cell, or when another
    /// thread removed the cell from its chain.
    pub(crate) fn mark_cell_tracing(&self, cell: &BaseJitCell) -> bool {
        self.counter
            .update_filed_cell(cell, || self.claim_cell_for_tracing(cell))
            .unwrap_or(false)
    }

    /// Set `JC_TRACING`, for the one thread that finds it clear.
    ///
    /// As in `bound_reached`, the token is not looked at again. When another
    /// thread compiled the cell since the caller's decision, this one compiles
    /// a second loop, which replaces the first (`redirect_call_assembler`).
    fn claim_cell_for_tracing(&self, cell: &BaseJitCell) -> bool {
        let before = cell
            .flags
            .insert(JcFlags::JC_TRACING | JcFlags::JC_TRACING_OCCURRED);
        if before.contains(JcFlags::JC_TRACING) {
            return false;
        }
        let generation = self.tracing_generation.fetch_add(1, Ordering::Relaxed) + 1;
        cell.tracing_generation.store(generation, Ordering::Relaxed);
        true
    }

    /// `warmstate.py bound_reached` steps 4-5.
    ///
    /// `matched` is the cell `maybe_compile_and_run`'s one comparekey walk
    /// returned, plus that walk's `hash`. `Some(cell)` marks that object.
    /// `None` is `JitCell(*greenargs)` then
    /// `jitcounter.install_new_cell(hash, cell)` under the decision's `hash`
    /// (`warmstate.py bound_reached`); no second comparekey search. The
    /// counter is not reset here (`JitCounter.tick` resets when it fires).
    ///
    /// `None` when a thread is already tracing from that cell. Another thread
    /// can have removed the matched cell, or installed one after the miss, so
    /// the marking happens under the lock of the table.
    pub(crate) fn start_tracing_cell(
        &self,
        matched: &ResolvedJitCell,
        pin: &GreenRefPin,
        live: &mut GreenKey,
    ) -> Option<Arc<BaseJitCell>> {
        if let Some(cell) = &matched.cell
            && let Some(claimed) = self
                .counter
                .update_filed_cell(cell, || self.claim_cell_for_tracing(cell))
        {
            return claimed.then(|| Arc::clone(cell));
        }
        self.with_ensured_cell(matched.hash, pin, live, |cell| {
            self.claim_cell_for_tracing(cell).then(|| Arc::clone(cell))
        })
    }

    /// `JitCell._ensure_jit_cell_at_key(*greenargs)`, with `f` run on the cell
    /// before any other thread can remove it.
    fn with_ensured_cell<R>(
        &self,
        hash: u64,
        pin: &GreenRefPin,
        live: &mut GreenKey,
        f: impl FnOnce(&Arc<BaseJitCell>) -> R,
    ) -> R {
        let mut f = Some(f);
        let mut run = |cell: &Arc<BaseJitCell>| (f.take().expect("one cell is updated"))(cell);
        pin.reload(live);
        if let Some(result) =
            self.counter
                .update_cell(hash, self.jitdriver_sd, live, None, &mut run)
        {
            return result;
        }
        // `retain` can collect.
        let newcell = Arc::new(BaseJitCell::new_for_driver_with_greens(
            self.jitdriver_sd,
            pin,
            live,
        ));
        pin.reload(live);
        self.counter
            .update_cell(hash, self.jitdriver_sd, live, Some(newcell), &mut run)
            .expect("update_cell files the new cell")
    }

    /// `live.get_uhash()` with the Ref greens reloaded after it: hashing can
    /// collect.
    fn hash_live(pin: &GreenRefPin, live: &mut GreenKey) -> u64 {
        pin.reload(live);
        let hash = live.get_uhash();
        pin.reload(live);
        hash
    }

    /// Standalone state for tests: owns a fresh `JitCounter` and
    /// `MemoryManager` and sets the given threshold.
    pub fn new(threshold: u32) -> Self {
        let ws = Self::new_for_driver(new_runner_jitcounter(), new_runner_memory_manager(), 0);
        ws.set_threshold(threshold);
        ws
    }

    /// `WarmEnterState(warmrunnerdesc, jitdriver_sd)`: one state per
    /// `JitDriverStaticData`, reading the runner's one `jitcounter` and one
    /// `memory_manager` (`_compute_threshold`, `set_param_retrace_limit`)
    /// and starting from the `rlib/jit.py PARAMETERS` defaults.
    pub fn new_for_driver(
        counter: JitCounter,
        memory_manager: crate::memmgr::MemoryManager,
        jitdriver_sd: usize,
    ) -> Self {
        let threshold = crate::jit::PARAMETERS.threshold;
        let increment_threshold = counter.compute_threshold(threshold);
        let increment_trace_eagerness = counter.compute_threshold(DEFAULT_TRACE_EAGERNESS);
        let increment_function_threshold = counter.compute_threshold(DEFAULT_FUNCTION_THRESHOLD);
        WarmEnterState {
            counter,
            threshold: AtomicU32::new(threshold),
            increment_threshold: AtomicF64::new(increment_threshold),
            trace_eagerness: AtomicU32::new(DEFAULT_TRACE_EAGERNESS),
            increment_trace_eagerness: AtomicF64::new(increment_trace_eagerness),
            function_threshold: AtomicU32::new(DEFAULT_FUNCTION_THRESHOLD),
            increment_function_threshold: AtomicF64::new(increment_function_threshold),
            max_inline_depth: AtomicU32::new(DEFAULT_MAX_INLINE_DEPTH),
            trace_limit: AtomicU32::new(DEFAULT_TRACE_LIMIT),
            tracing_generation: AtomicU64::new(0),
            vectorize: AtomicBool::new(false),
            vec_all: AtomicBool::new(false),
            vec_cost: AtomicU32::new(0),
            enable_opts: parking_lot::RwLock::new(default_enable_opts()),
            inlining: AtomicBool::new(true),
            disable_unrolling_threshold: AtomicU32::new(DEFAULT_DISABLE_UNROLLING),
            pureop_historylength: AtomicU32::new(16),
            memory_manager,
            jitdriver_sd,
            confirm_enter_jit_ptr: Arc::new(FnPtrCell::new()),
            should_unroll_one_iteration_ptr: FnPtrCell::new(),
            get_printable_location_ptr: FnPtrCell::new(),
            driver_name: parking_lot::RwLock::new("jitdriver".into()),
        }
    }

    pub fn mark_dont_trace(&self, cell_key: u64) {
        self.disable_noninlinable_function(cell_key);
    }

    /// warmstate.py:467: jitcounter.tick(hash, increment_threshold).
    pub fn counter_tick(&self, cell_key: u64) {
        if let Some(cell) = self.cell_by_key(cell_key)
            && cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE)
        {
            return;
        }
        let bucket = self.bucket_of(cell_key);
        let _ = self.counter.tick(bucket, self.increment_threshold.get());
    }

    /// `warmstate.py maybe_compile_and_run` `:465-469`: the chain walk found
    /// no cell, so `jitcounter.tick(hash, increment_threshold)` and nothing
    /// else. The hash is the bucket itself — there is no minted cell key to
    /// map back — matching `tick(hash, …)` on the `else` of that walk.
    #[inline]
    pub fn tick_empty_chain(&self, hash: u64) -> bool {
        self.counter.tick(hash, self.increment_threshold.get())
    }

    /// `warmstate.py maybe_compile_and_run` with
    /// `increment_function_threshold`: the function-entry door's empty-chain
    /// (or unchained not-compiled cell) tick. Slot 25 is the same bump
    /// [`Self::function_entry_step`] makes before that tick.
    #[inline]
    pub fn tick_function_entry_empty_chain(&self, hash: u64) -> bool {
        crate::mc_diag_bump(25);
        self.counter
            .tick(hash, self.increment_function_threshold.get())
    }

    /// `warmstate.py maybe_compile_and_run`'s decision followed by the mark
    /// `warmstate.py bound_reached` makes once the decision is taken:
    /// `cell.flags |= JC_TRACING | JC_TRACING_OCCURRED`, immediately before
    /// the `try:` that runs the trace.
    ///
    /// Test-only hash commit: the decision's cell is the object marked.
    /// A miss needs greens (`JitCell(*greenargs)`).
    #[cfg(test)]
    pub fn maybe_compile(&self, cell_key: u64) -> HotResult {
        let cell = self.cell_by_key(cell_key);
        let hash = self.bucket_of(cell_key);
        match self
            .maybe_compile_and_run_decision(
                cell.as_deref(),
                hash,
                self.increment_threshold.get(),
                None,
                &[],
                &[],
                WarmEntryDoor::BackEdge,
                ConfirmAt::Here,
            )
            .0
        {
            HotResult::StartTracing => {
                let cell = cell.expect(
                    "the hash form names an installed cell; a tracing start without one needs greens, \
                     warmstate.py bound_reached JitCell(*greenargs)",
                );
                assert!(self.mark_cell_tracing(&cell));
                HotResult::StartTracing
            }
            other => other,
        }
    }

    /// warmstate.py `WarmEnterState.maybe_compile_and_run` —
    /// typed-greenkey form of the decision-then-mark.
    ///
    /// Walks the per-bucket chain by typed comparekey once and keeps that
    /// cell through the mark (`start_tracing_cell`), mirroring upstream's
    /// `JitCell.get_jitcell` followed by `bound_reached(hash, cell, *args)`.
    /// Hash collisions across distinct typed greens therefore do not
    /// cross-contaminate each other's `JC_TRACING` / compiled flags or
    /// counter-derived transitions.
    ///
    /// The bucket-shared counter ticks via `key.get_uhash()` — upstream
    /// counter is per-bucket too (`warmstate.py`), so colliding
    /// typed greens share the back-edge counter while keeping
    /// independent cell state.
    ///
    /// The typed path's full lifecycle stays self-consistent on its own
    /// buckets: `start_tracing_cell` marks the comparekey-matched cell.
    pub fn maybe_compile_with_key(&self, pin: &GreenRefPin, key: &mut GreenKey) -> HotResult {
        let (hash, mut live) = pin.live_after_hash(key);
        let (result, cell) = self.maybe_compile_decision_with_live(pin, hash, &mut live, &[]);
        match result {
            HotResult::StartTracing => {
                pin.reload(&mut live);
                if !self.bound_reached_prelude(&live.values, &live.types, &[]) {
                    return HotResult::NotHot;
                }
                pin.reload(&mut live);
                let matched = ResolvedJitCell { cell, hash };
                match self.start_tracing_cell(&matched, pin, &mut live) {
                    Some(_) => HotResult::StartTracing,
                    None => HotResult::AlreadyTracing,
                }
            }
            other => other,
        }
    }

    /// The typed cell-policy decision without marking a tracing start.
    /// `warmstate.py maybe_compile_and_run` after `comparekey` matched.
    pub fn maybe_compile_decision_with_key(
        &self,
        pin: &GreenRefPin,
        key: &GreenKey,
        reds: &[Value],
    ) -> HotResult {
        let (hash, mut live) = pin.live_after_hash(key);
        self.maybe_compile_decision_with_live(pin, hash, &mut live, reds)
            .0
    }

    fn maybe_compile_decision_with_live(
        &self,
        pin: &GreenRefPin,
        hash: u64,
        live: &mut GreenKey,
        reds: &[Value],
    ) -> (HotResult, Option<Arc<BaseJitCell>>) {
        pin.reload(live);
        let cell = self.lookup_chain_with_greenargs(hash, &live.values, &live.types);
        pin.reload(live);
        let result = self
            .maybe_compile_and_run_decision(
                cell.as_deref(),
                hash,
                self.increment_threshold.get(),
                Some(&live.values),
                &live.types,
                reds,
                WarmEntryDoor::BackEdge,
                ConfirmAt::Here,
            )
            .0;
        (result, cell)
    }

    /// Greens stored on the installed cell named by `cell_key`.
    ///
    /// `warmstate.py` `JitCell.__init__` (`make_jitcell_subclass`) keeps the
    /// greenargs on the cell (`setattr(self, attrname, greenargs[i])`).
    /// `types` is the driver's `_green_args_spec`. The JitCell class is per
    /// driver, so the stored greens always match that spec.
    pub fn installed_greenkey(&self, cell_key: u64, types: &[GreenType]) -> Option<GreenKey> {
        self.cell_by_key(cell_key).map(|c| {
            let greens = c.current_greens();
            assert_eq!(
                greens.len(),
                types.len(),
                "cell greens match the driver's _green_args_spec \
                 (warmstate.py make_jitcell_subclass)"
            );
            GreenKey::with_types(greens, types.to_vec())
        })
    }

    /// Typed-key variant of [`Self::disable_noninlinable_function`]:
    /// installs a cell for `key` if absent (`ensure_jit_cell_at_key`), then
    /// sets `DONT_TRACE_HERE` on the cell whose comparekey matches `key`.
    pub fn disable_noninlinable_function_for_key(&self, pin: &GreenRefPin, live: &mut GreenKey) {
        let hash = Self::hash_live(pin, live);
        self.with_ensured_cell(hash, pin, live, |cell| {
            cell.flags.insert(JcFlags::JC_DONT_TRACE_HERE);
        });
    }

    /// `warmstate.py bound_reached` steps 4-5: mark `JC_TRACING |
    /// JC_TRACING_OCCURRED` on the installed cell. Confirm, decay, and
    /// stack ran in [`Self::bound_reached_prelude`].
    ///
    /// The hash form names an installed cell (`matched` is `Some`). A miss
    /// needs greens (`JitCell(*greenargs)`); use
    /// [`Self::force_start_tracing_for_key`].
    pub fn force_start_tracing(&self, matched: Option<&Arc<BaseJitCell>>) -> HotResult {
        let cell = matched.expect(
            "the hash form names an installed cell; a tracing start without one needs greens, \
             warmstate.py bound_reached JitCell(*greenargs)",
        );
        if self.mark_cell_tracing(cell) {
            HotResult::StartTracing
        } else {
            HotResult::AlreadyTracing
        }
    }

    /// Typed-key variant of [`Self::force_start_tracing`].
    ///
    /// `matched` is the cell the one comparekey walk returned, plus that
    /// walk's `hash`. `Some(cell)` marks that object. `None` is
    /// `JitCell(*greenargs)` then `jitcounter.install_new_cell(hash, cell)`
    /// under the decision's `hash` (`warmstate.py bound_reached`); no second
    /// comparekey search. Compiled and `JC_DONT_TRACE_HERE` cells were the
    /// decision's job; `AlreadyTracing` means another thread marked the cell
    /// after that decision.
    pub fn force_start_tracing_for_key(
        &self,
        matched: &ResolvedJitCell,
        pin: &GreenRefPin,
        live: &mut GreenKey,
        reds: &[Value],
    ) -> HotResult {
        let _ = reds;
        match self.start_tracing_cell(matched, pin, live) {
            Some(_) => HotResult::StartTracing,
            None => HotResult::AlreadyTracing,
        }
    }

    /// Install a compiled loop token for a green key.
    ///
    /// The cell takes ownership of the procedure token.
    /// `warmstate.py attach_procedure_to_interp` does not touch `cell.flags`;
    /// `warmstate.py bound_reached` `finally: cell.flags &= ~JC_TRACING`
    /// is the attempt teardown.
    ///
    /// The hash form names an installed cell. Installing one needs the
    /// greenkey (`warmstate.py` `attach_procedure_to_interp`
    /// `ensure_jit_cell_at_key(greenkey)`), which the `_for_key` twin takes.
    pub fn attach_procedure_to_interp(
        &self,
        cell_key: u64,
        token: impl Into<Arc<JitCellToken>>,
    ) -> Option<Arc<JitCellToken>> {
        let token = token.into();
        self.counter
            .update_cell_by_key(self.jitdriver_sd, cell_key, |cell| {
                cell.set_procedure_token(token, false)
            })
            .expect(
            "attach_procedure_to_interp names an installed cell; installing one needs greens, \
             warmstate.py attach_procedure_to_interp ensure_jit_cell_at_key(greenkey) — use the `_for_key` twin",
        )
    }

    /// Typed form of [`Self::attach_procedure_to_interp`].
    ///
    /// `JitCell.__init__` (warmstate.py) always stores the green args
    /// on the cell (`ensure_jit_cell_at_key(greenkey)`).
    /// `warmstate.py attach_procedure_to_interp` does not touch `cell.flags`.
    pub fn attach_procedure_to_interp_for_key(
        &self,
        pin: &GreenRefPin,
        live: &mut GreenKey,
        token: impl Into<Arc<JitCellToken>>,
    ) -> Option<Arc<JitCellToken>> {
        let token = token.into();
        let hash = Self::hash_live(pin, live);
        self.with_ensured_cell(hash, pin, live, |cell| {
            cell.set_procedure_token(token, false)
        })
    }

    /// Get a reference to the compiled loop token for a green key.
    ///
    /// `warmstate.py get_procedure_token` parity: returns `None`
    /// when the cell has no procedure token AND when the token has been
    /// invalidated (`token and not token.invalidated`).  Pyre routes
    /// through `BaseJitCell::get_procedure_token` (which applies the
    /// `is_invalidated` filter) so every entry-path consumer of the
    /// "current compiled token at this key" sees the same filtered view
    /// PyPy provides — invalidated tokens never reach the warm-entry
    /// runner, the CALL_ASSEMBLER inline gate, or the bridge stitch
    /// surface.
    ///
    /// Returns an OWNED handle, not a borrow out of the celltable: the cell
    /// holds only a `Weak` now (`warmstate.py`), so there is no
    /// `Arc<JitCellToken>` inside the table to lend out. The `Arc` this hands
    /// back is what keeps the token alive for the caller's use of it.
    pub fn get_compiled(&self, cell_key: u64) -> Option<Arc<JitCellToken>> {
        self.cell_by_key(cell_key)
            .and_then(|cell| cell.get_procedure_token())
    }

    /// warmstate.py `get_procedure_token`.
    ///
    /// Reads the cell the CELL KEY names — one cell, whatever the bucket holds
    /// — so this and [`Self::get_procedure_token_for_key`] answer about the
    /// same object for any key that has been resolved
    /// ([`Self::cell_key_for`]). Handing this a raw bucket hash instead is a
    /// different question with a different answer: it names the bucket's first
    /// occupant.
    pub fn get_procedure_token(&self, cell_key: u64) -> Option<Arc<JitCellToken>> {
        self.cell_by_key(cell_key)
            .and_then(|cell| cell.get_procedure_token())
    }

    /// Whether the resolved cell's current procedure token is the temporary
    /// interpreter callback installed by `compile_tmp_callback`.
    ///
    /// `warmstate.py maybe_compile_and_run` reads `JC_TEMPORARY` before it
    /// considers the token executable at a warm entry. Keep this on the cell,
    /// where upstream owns it; a token body cannot answer the same question.
    pub(crate) fn procedure_token_is_temporary(&self, cell_key: u64) -> bool {
        self.cell_by_key(cell_key)
            .is_some_and(|cell| cell.flags.get().contains(JcFlags::JC_TEMPORARY))
    }

    /// [`Self::get_procedure_token`] with the two flag reads taken OUT: the
    /// cell lookup, the `Weak::upgrade`, and the drop of the `Arc` it
    /// produced, and nothing else.
    ///
    /// A measurement reader with no production caller and no upstream
    /// counterpart. It exists because the shipping predicate fuses two
    /// separable costs into one function -- `get_procedure_token` performs the
    /// refcount pair AND reads `invalidated` -- so no arm built from the public
    /// API can say which of them a sibling-door scan is paying for. Differenced
    /// against `has_compiled_loop`, this one leaves the flag reads.
    ///
    /// The answer is deliberately WEAKER than the shipping predicate's: an
    /// invalidated token still upgrades, so this returns `true` where the door
    /// would decide `false`. That is why it is a cost probe and never a
    /// decision -- nothing may route on it.
    #[cfg(feature = "__yield-stage-probe")]
    pub fn probe_cell_token_upgrades(&self, cell_key: u64) -> bool {
        self.cell_by_key(cell_key)
            .is_some_and(|cell| cell.seen_procedure_token().is_some())
    }

    /// `warmstate.py` — resolve the cell by `comparekey`, then read its
    /// procedure token.
    ///
    /// The typed twin of [`Self::get_procedure_token`]. Upstream reaches a
    /// token only through a cell it has already matched on the full green key;
    /// this is that discipline. A bucket the key does not match anywhere is
    /// upstream's `else:` arm — "not found" — and answers `None` rather than
    /// handing back the head cell's unrelated token.
    ///
    /// Equivalent to [`Self::cell_key_for`] followed by
    /// [`Self::get_procedure_token`], and callers that need the key as well as
    /// the token should spell it that way so the key they carry onward is the
    /// one this matched on.
    pub fn get_procedure_token_for_key(
        &self,
        pin: &GreenRefPin,
        live: &GreenKey,
    ) -> Option<Arc<JitCellToken>> {
        self.lookup_chain_with_key(pin, live)
            .and_then(|cell| cell.get_procedure_token())
    }

    /// Whether THIS HASH owns more than one cell, i.e. whether a raw hash
    /// leaves anything to choose between.
    ///
    /// A chain needs a hash collision: two green keys that share
    /// `get_uhash` produce two cells for one hash. A hash owning exactly
    /// one cell leaves one candidate, so
    /// [`Self::sole_cell_key`] is exact and a caller
    /// can skip building a `GreenKey` it would only use to confirm that — which
    /// is what keeps [`Self::resolve_cell_key`] allocation-free on the entry
    /// path.
    ///
    /// The question is about the hash, not about the table slot. Since
    /// `_get_index` (counter.py) drops all but eleven bits of the hash,
    /// a slot routinely chains cells belonging to OTHER hashes, and those
    /// leave this hash's reader nothing to choose between — it never had a
    /// candidate in them. [`Self::cell_keys_at`] counts the occupants that are
    /// this hash's, which is the same walk `maybe_compile_and_run` does with
    /// `comparekey` in hand (warmstate.py), spelled for a caller that
    /// holds only the number.
    ///
    /// Counting through [`Self::cell_keys_at`] also keeps this reader and
    /// [`Self::sole_cell_key`] on ONE route. Upstream cannot split them: every
    /// reader enters at `jitcounter.lookup_chain(hash)`
    /// (warmstate.py, :597-598, :632-633), and `lookup_chain`
    /// (counter.py) is a bare `celltable[self._get_index(hash)]`. See
    /// `a_raw_hash_equal_to_a_minted_key_resolves_through_one_bucket`.
    #[inline]
    pub fn bucket_is_chained(&self, green_key_hash: u64) -> bool {
        self.cell_keys_at(green_key_hash).0 > 1
    }

    /// Get the current threshold.
    pub fn threshold(&self) -> u32 {
        self.threshold.load(Ordering::Relaxed)
    }

    /// warmstate.py set_param_threshold.
    pub fn set_threshold(&self, threshold: u32) {
        self.threshold.store(threshold, Ordering::Relaxed);
        self.increment_threshold
            .set(self.counter.compute_threshold(threshold));
    }

    /// Decay all counters (e.g., periodically to avoid stale counts).
    pub fn decay_counters(&self) {
        self.counter.decay_all_counters();
    }

    /// Get a reference to the BaseJitCell for a green key, if it exists.
    pub fn get_cell(&self, cell_key: u64) -> Option<Arc<BaseJitCell>> {
        self.cell_by_key(cell_key)
    }

    /// Typed-key variant of [`Self::get_cell`]:
    /// `warmstate.py JitCell.get_jitcell(*greenargs)`.
    ///
    /// Walks the chain by `comparekey`, so it selects the cell belonging to
    /// this key rather than the cell that happens to hold the bucket's raw
    /// hash as its key. Those differ whenever a bucket chains two
    /// `JitCell(*greenargs)` occupants (`install_new_cell` links the
    /// survivor behind the newcomer).
    ///
    /// The reason to route through the key rather than the hash at all:
    /// every upstream cell lookup takes greenargs and compares them
    /// (`get_jitcell` :596, `_ensure_jit_cell_at_key` :631,
    /// `dont_trace_here` :644, `mark_as_being_traced` :649 — warmstate.py).
    /// Upstream has exactly one bare-hash entry point,
    /// `trace_next_iteration_hash` (warmstate.py), and it touches
    /// **the counter, not the cell**.
    /// That is the line: a hash is enough to find a bucket, never enough to
    /// pick a cell out of one.
    pub fn get_cell_for_key(&self, pin: &GreenRefPin, live: &GreenKey) -> Option<Arc<BaseJitCell>> {
        self.lookup_chain_with_key(pin, live)
    }

    /// `rpython/jit/metainterp/warmstate.py` `get_assembler_token`, after its
    /// `cell = JitCell.ensure_jit_cell_at_key(greenkey)` ([`Self::ensure_cell`]).
    ///
    /// Returns the cell's existing procedure token, or — if none exists —
    /// builds a temporary one via `make_token` (caller wires
    /// `compile_tmp_callback`) and installs it on the cell with
    /// `tmp=true`.  The closure-based signature is a Rust adaptation so
    /// the caller can provide the `&mut Backend` / `&JitDriverStaticData`
    /// / `greenboxes` bundle without threading them through WarmEnterState.
    ///
    /// The closure is handed the `MemoryManager` because upstream reads it
    /// off `self.warmrunnerdesc.memory_manager` at the same point
    /// (`warmstate.py`) and passes it into `compile_tmp_callback`,
    /// which registers the fresh token in `alive_loops` (`compile.py:1148`).
    /// Passing it in keeps the registration at the call `compile.py` makes it
    /// from.  Without it the token installed below has no strong owner at all
    /// (`BaseJitCell::procedure_token` is weak) and dies before first entry.
    pub fn get_assembler_token<E, F>(
        &self,
        cell: &BaseJitCell,
        make_token: F,
    ) -> Result<Arc<JitCellToken>, E>
    where
        F: FnOnce(&crate::memmgr::MemoryManager) -> Result<Arc<JitCellToken>, E>,
    {
        if let Some(token) = cell.get_procedure_token() {
            return Ok(token);
        }
        let token = make_token(&self.memory_manager)?;
        // Another thread can have given the cell a token meanwhile; that one
        // stays. If it removed the cell, only this caller uses the temporary
        // token.
        let installed = self.counter.update_filed_cell(cell, || {
            cell.get_procedure_token().unwrap_or_else(|| {
                cell.set_procedure_token(Arc::clone(&token), true);
                Arc::clone(&token)
            })
        });
        Ok(installed.unwrap_or(token))
    }

    /// `warmstate.py` `get_assembler_token` from the greens.
    #[cfg(test)]
    pub(crate) fn get_assembler_token_with_key<E, F>(
        &self,
        pin: &GreenRefPin,
        live: &mut GreenKey,
        make_token: F,
    ) -> Result<Arc<JitCellToken>, E>
    where
        F: FnOnce(&crate::memmgr::MemoryManager) -> Result<Arc<JitCellToken>, E>,
    {
        self.get_assembler_token(&self.ensure_cell(pin, live), make_token)
    }

    /// warmstate.py: trace_eagerness parameter (integer).
    pub fn trace_eagerness(&self) -> u32 {
        self.trace_eagerness.load(Ordering::Relaxed)
    }

    /// warmstate.py: set_param_trace_eagerness.
    pub fn set_param_trace_eagerness(&self, value: u32) {
        self.trace_eagerness.store(value, Ordering::Relaxed);
        self.increment_trace_eagerness
            .set(self.counter.compute_threshold(value));
    }

    /// warmstate.py: increment_trace_eagerness (pre-computed f64).
    pub fn increment_trace_eagerness(&self) -> f64 {
        self.increment_trace_eagerness.get()
    }

    /// `compile.py AbstractResumeGuardDescr.must_compile`:
    /// `jitcounter.tick(hash, increment_trace_eagerness)`.
    /// Increment the guard failure counter using the shared timetable.
    /// Returns true when counter reaches 1.0 (trace_eagerness ticks).
    #[inline]
    pub fn tick_guard_failure(&self, guard_hash: u64) -> bool {
        self.counter
            .tick(guard_hash, self.increment_trace_eagerness.get())
    }

    /// compile.py: store_hash — allocate a jitcounter hash for
    /// a new guard. Called at compile time (or lazily on first failure).
    pub fn fetch_next_hash(&self) -> u64 {
        self.counter.fetch_next_hash()
    }

    /// Get the function inlining threshold.
    pub fn function_threshold(&self) -> u32 {
        self.function_threshold.load(Ordering::Relaxed)
    }

    /// `maybe_compile_and_run(increment_function_threshold, *args)`:
    /// `if increment_threshold == 0: return # jit is off`.
    #[inline]
    pub fn function_entry_jit_is_off(&self) -> bool {
        self.increment_function_threshold.get() == 0.0
    }

    /// `maybe_compile_and_run(increment_threshold, *args)`:
    /// `if increment_threshold == 0: return # jit is off`.
    #[inline]
    pub fn back_edge_jit_is_off(&self) -> bool {
        self.increment_threshold.get() == 0.0
    }

    /// warmstate.py set_param_function_threshold.
    pub fn set_function_threshold(&self, threshold: u32) {
        self.function_threshold.store(threshold, Ordering::Relaxed);
        self.increment_function_threshold
            .set(self.counter.compute_threshold(threshold));
    }

    /// RPython-compatible wrapper: set_param_threshold.
    pub fn set_param_threshold(&self, threshold: u32) {
        self.set_threshold(threshold);
    }

    /// RPython-compatible wrapper: set_param_trace_limit.
    pub fn set_param_trace_limit(&self, value: u32) {
        self.set_trace_limit(value);
    }

    /// RPython-compatible wrapper: set_param_function_threshold.
    pub fn set_param_function_threshold(&self, value: u32) {
        self.set_function_threshold(value);
    }

    /// RPython-compatible wrapper: set_param_inlining.
    pub fn set_param_inlining(&self, value: bool) {
        self.inlining.store(value, Ordering::Relaxed);
    }

    /// RPython-compatible wrapper: set_param_disable_unrolling.
    pub fn set_param_disable_unrolling(&self, value: u32) {
        self.disable_unrolling_threshold
            .store(value, Ordering::Relaxed);
    }

    /// RPython-compatible wrapper: set_param_vec.
    pub fn set_param_vec(&self, enabled: bool) {
        self.vectorize.store(enabled, Ordering::Relaxed);
    }

    /// jit.py:585: set_param_vec_all.
    pub fn set_param_vec_all(&self, enabled: bool) {
        self.vec_all.store(enabled, Ordering::Relaxed);
    }

    /// RPython-compatible wrapper: set_param_vec_cost.
    pub fn set_param_vec_cost(&self, value: u32) {
        self.vec_cost.store(value, Ordering::Relaxed);
    }

    /// warmstate.py set_param_max_unroll_recursion — delegates
    /// to memory_manager.max_unroll_recursion.
    pub fn set_param_max_unroll_recursion(&self, value: u32) {
        self.memory_manager.set_max_unroll_recursion(value);
    }

    /// RPython-compatible wrapper: set_param_max_inline_depth.
    pub fn set_param_max_inline_depth(&self, value: u32) {
        self.set_max_inline_depth(value);
    }

    /// warmstate.py set_param_retrace_limit — delegates to
    /// memory_manager.retrace_limit.
    pub fn set_param_retrace_limit(&self, value: u32) {
        self.memory_manager.set_retrace_limit(value);
    }

    /// warmstate.py set_param_max_retrace_guards — delegates to
    /// memory_manager.max_retrace_guards.
    pub fn set_param_max_retrace_guards(&self, value: u32) {
        self.memory_manager.set_max_retrace_guards(value);
    }

    /// warmstate.py set_param_max_unroll_loops — delegates to
    /// memory_manager.max_unroll_loops.
    pub fn set_param_max_unroll_loops(&self, value: u32) {
        self.memory_manager.set_max_unroll_loops(value);
    }

    /// warmstate.py set_param_loop_longevity — delegates to the
    /// memory manager's max_age.
    pub fn set_param_loop_longevity(&self, value: u32) {
        // memmgr.py set_max_age default check_frequency=0 → derives sqrt(max_age).
        self.memory_manager.set_max_age(value as i64, 0);
    }

    /// RPython-compatible wrapper: set_param_pureop_historylength.
    pub fn set_param_pureop_historylength(&self, value: u32) {
        self.pureop_historylength.store(value, Ordering::Relaxed);
    }

    /// warmstate.py set_param_decay — delegates to the jit counter.
    pub fn set_param_decay(&self, value: u32) {
        self.counter.set_decay(value as i32);
    }

    /// Set the maximum inline depth.
    pub fn set_max_inline_depth(&self, depth: u32) {
        self.max_inline_depth.store(depth, Ordering::Relaxed);
    }

    /// Get the maximum inline depth.
    pub fn max_inline_depth(&self) -> u32 {
        self.max_inline_depth.load(Ordering::Relaxed)
    }

    /// Whether this callee is eligible for inlining at all.
    ///
    /// Mirrors PyPy's `can_inline_callable`: once a green key is marked
    /// `DONT_TRACE_HERE`, callers must stop inlining it and instead let it
    /// converge to a separate functrace / call_assembler path.
    pub fn can_inline_callable(&self, callee_key: u64) -> bool {
        self.cell_by_key(callee_key)
            .is_none_or(|cell| !cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE))
    }

    /// Typed-key variant of [`Self::can_inline_callable`].
    ///
    /// `warmstate.py` `can_inline_callable` receives the portal greens and
    /// reaches the `JitCell` through `get_jitcell_at_key`, whose chain walk
    /// calls `comparekey`.  A producer that still has those greens must use
    /// this door: reading the bucket's hash-form cell can miss the
    /// `DONT_TRACE_HERE` flag that `dont_trace_here(*greenargs)` set on the
    /// typed cell.
    pub fn can_inline_callable_for_key(&self, pin: &GreenRefPin, live: &GreenKey) -> bool {
        self.lookup_chain_with_key(pin, live)
            .is_none_or(|cell| !cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE))
    }

    /// Mark a callee as a location that should no longer be inlined into
    /// surrounding traces.
    ///
    /// The hash form names an installed cell; installing one needs the
    /// greenkey (`ensure_jit_cell_at_key(greenkey)`), which the `_for_key`
    /// twin takes.
    pub fn disable_noninlinable_function(&self, callee_key: u64) {
        let cell = self.cell_by_key(callee_key).expect(
            "disable_noninlinable_function names an installed cell; installing one needs greens, \
             warmstate.py dont_trace_here ensure_jit_cell_at_key(greenkey) — use the `_for_key` twin",
        );
        cell.flags.insert(JcFlags::JC_DONT_TRACE_HERE);
    }

    /// `warmstate.py mark_as_being_traced(*greenargs)`, which reaches
    /// its cell through `_ensure_jit_cell_at_key(*greenargs)` — i.e. by
    /// comparekey, never by hash alone.
    ///
    /// Installs through [`Self::ensure_cell_for_key`], so the cell it marks
    /// carries the greens (`JitCell(*greenargs)`) — the same shape
    /// [`Self::disable_noninlinable_function_for_key`] uses.
    pub fn mark_as_being_traced_for_key(&self, pin: &GreenRefPin, live: &mut GreenKey) {
        let hash = Self::hash_live(pin, live);
        self.with_ensured_cell(hash, pin, live, |cell| {
            let before = cell.flags.insert(JcFlags::JC_TRACING);
            if !before.contains(JcFlags::JC_TRACING_OCCURRED) {
                cell.tracing_generation.store(
                    self.tracing_generation.load(Ordering::Relaxed),
                    Ordering::Relaxed,
                );
            }
        });
    }

    /// Restore warm-state parameters to rlib/jit.py PARAMETERS defaults.
    pub fn set_default_params(&self) {
        self.set_threshold(DEFAULT_THRESHOLD); // 1039
        self.set_param_trace_eagerness(DEFAULT_TRACE_EAGERNESS); // 200
        self.set_trace_limit(DEFAULT_TRACE_LIMIT); // 6000
        self.set_function_threshold(DEFAULT_FUNCTION_THRESHOLD); // 1619
        self.set_max_inline_depth(DEFAULT_MAX_INLINE_DEPTH); // 7
        self.inlining.store(true, Ordering::Relaxed); // inlining = 1
        self.disable_unrolling_threshold
            .store(DEFAULT_DISABLE_UNROLLING, Ordering::Relaxed);
        self.pureop_historylength.store(16, Ordering::Relaxed);
        self.counter.set_decay(40);
        self.memory_manager.set_max_retrace_guards(15);
        self.memory_manager.set_max_unroll_loops(0);
        self.memory_manager.set_retrace_limit(DEFAULT_RETRACE_LIMIT);
        self.memory_manager
            .set_max_unroll_recursion(DEFAULT_MAX_UNROLL_RECURSION);
        self.memory_manager.set_max_age(1000, 0);
        self.vec_cost.store(0, Ordering::Relaxed);
        self.vectorize.store(false, Ordering::Relaxed);
        self.set_param_enable_opts("all");
    }

    /// Mirror RPython warmstate.py `mark_force_finish_tracing(greenkey)`.
    ///
    /// The next tracing run for this green key should segment instead of
    /// repeatedly aborting once it approaches the trace limit.
    ///
    /// The hash form names an installed cell; installing one needs the
    /// greenkey (`ensure_jit_cell_at_key(greenkey)`), which the `_for_key`
    /// twin takes.
    pub fn mark_force_finish_tracing(&self, cell_key: u64) {
        let cell = self.cell_by_key(cell_key).expect(
            "mark_force_finish_tracing names an installed cell; installing one needs greens, \
             warmstate.py mark_force_finish_tracing ensure_jit_cell_at_key(greenkey) — use the `_for_key` twin",
        );
        cell.flags.insert(JcFlags::JC_FORCE_FINISH);
    }

    /// Typed form of [`Self::mark_force_finish_tracing`].
    ///
    /// `FORCE_FINISH` is sticky and never cleared explicitly, so setting it
    /// on the wrong cell of a bucket is permanent: the key that needs
    /// segmenting keeps aborting while an unrelated key segments forever.
    pub fn mark_force_finish_tracing_for_key(&self, pin: &GreenRefPin, live: &mut GreenKey) {
        let hash = Self::hash_live(pin, live);
        self.with_ensured_cell(hash, pin, live, |cell| {
            cell.flags.insert(JcFlags::JC_FORCE_FINISH);
        });
    }

    /// warmstate.py `bool(cell.flags.get() & JC_FORCE_FINISH)` — read the sticky
    /// segmenting flag at loop entry.  RPython never clears this flag
    /// explicitly: `should_remove_jitcell` (warmstate.py) keeps the cell
    /// alive while it is set, and once set it persists until the cell itself
    /// is removed.
    pub fn should_force_finish_tracing(&self, cell_key: u64) -> bool {
        self.cell_by_key(cell_key)
            .is_some_and(|cell| cell.flags.get().contains(JcFlags::JC_FORCE_FINISH))
    }

    /// Boost the current loop/function green key so the next execution
    /// immediately retriggers tracing.
    ///
    /// Mirrors PyPy's `JitCell.trace_next_iteration()` in warmstate.py:
    /// it does not force tracing right now, it only raises the hot counter
    /// to ~threshold so the next hit converges quickly.
    ///
    /// Takes the bare hash on purpose, and it is the one shape allowed to:
    /// `_trace_next_iteration` (warmstate.py) hashes the greenargs and
    /// calls `jitcounter.change_current_fraction` — no cell is looked up, so
    /// the hash is the whole identity the operation needs. Upstream exposes
    /// exactly this as `trace_next_iteration_hash` (warmstate.py).
    /// The moment a cell read is added here, this needs a `&GreenKey` like
    /// [`Self::get_cell_for_key`]'s cohort.
    pub fn trace_next_iteration(&self, green_key_hash: u64) {
        self.counter
            .change_current_fraction(self.bucket_of(green_key_hash), 0.98);
    }

    /// Keep a just-fired overflow at `JitCell.trace_next_iteration`'s 0.98.
    ///
    /// `warmstate.py bound_reached` constructs a fresh MetaInterp for a nested
    /// overflow. pyre keeps that overflow here, where the construction would
    /// start, because a single MetaInterp cannot nest without NestedTraceGuard.
    pub(crate) fn preserve_nested_overflow(&self, hash: u64) {
        self.trace_next_iteration(hash);
    }

    /// warmstate.py:467 jitcounter.tick(hash, increment_threshold) parity.
    ///
    /// warmstate.py set_param_function_threshold: jitcounter.tick(hash, increment_function_threshold).
    ///
    /// The bool half of [`Self::function_entry_step`], kept as its own name
    /// because the mc_diag legend and the tests below are written about it.
    pub fn should_trace_function_entry(&self, cell_key: u64) -> bool {
        let hash = self.bucket_of(cell_key);
        let resolved = match self.cell_by_key(cell_key) {
            Some(cell) => ResolvedJitCell::matched(cell, hash),
            None => ResolvedJitCell::miss(hash),
        };
        // After `JC_TRACING | JC_TEMPORARY`, a live token is
        // `EnterJitAssembler`, not a trace start. This query must not run
        // `confirm_enter_jit` as a side effect (`maybe_compile_and_run`).
        if Self::cell_would_run_compiled(resolved.cell.as_deref()) {
            return false;
        }
        matches!(
            self.function_entry_step(resolved, None, &[]),
            FunctionEntryStep::Proceed
        )
    }

    /// The function-entry door's whole answer, from ONE walk of the cell chain.
    ///
    /// `warmstate.py maybe_compile_and_run` with `increment_function_threshold`.
    /// `resolved` is that walk: the matched cell, or `None`, plus the bucket
    /// hash. A miss ticks `hash` and never consults another cell. A hit reads
    /// `cell.get_procedure_token()` once and raises `EnterJitAssembler` with
    /// that same token.
    ///
    /// `warmstate.py maybe_compile_and_run`: only the cell whose own
    /// `JC_TRACING` is set returns early. A live session on another key
    /// ticks and may `bound_reached` a nested `MetaInterp`.
    pub fn function_entry_step(
        &self,
        resolved: ResolvedJitCell,
        pin_live: Option<(&GreenRefPin, &mut GreenKey)>,
        reds: &[Value],
    ) -> FunctionEntryStep {
        self.function_entry_step_confirming_at(resolved, pin_live, reds, ConfirmAt::Here)
    }

    /// [`Self::function_entry_step`] whose `RunCompiled` answer is not yet
    /// confirmed: the caller runs `confirm_enter_jit(*args)` with
    /// [`call_confirm_enter_jit_with`] after its borrow of this shared
    /// state ends, and treats a refusal as `NotHot`.
    pub fn function_entry_step_unconfirmed(
        &self,
        resolved: ResolvedJitCell,
        reds: &[Value],
    ) -> FunctionEntryStep {
        self.function_entry_step_confirming_at(resolved, None, reds, ConfirmAt::Caller)
    }

    fn function_entry_step_confirming_at(
        &self,
        resolved: ResolvedJitCell,
        pin_live: Option<(&GreenRefPin, &mut GreenKey)>,
        reds: &[Value],
        confirm_at: ConfirmAt,
    ) -> FunctionEntryStep {
        match self.maybe_compile_and_run_step(
            &resolved,
            pin_live,
            reds,
            WarmEntryDoor::FunctionEntry,
            confirm_at,
        ) {
            (HotResult::RunCompiled, procedure_token) => {
                FunctionEntryStep::RunCompiled(procedure_token.expect("runnable compiled token"))
            }
            (HotResult::StartTracing, _) => FunctionEntryStep::Proceed,
            (HotResult::NotHot | HotResult::AlreadyTracing, _) => FunctionEntryStep::NotHot,
        }
    }

    /// The back-edge door's whole answer, from ONE walk of the cell chain.
    ///
    /// `warmstate.py maybe_compile_and_run` with `increment_threshold`.
    /// Same body as [`Self::function_entry_step`]; only the increment
    /// differs. A miss ticks `hash`. A hit reads
    /// `cell.get_procedure_token()` once. `RunCompiled` returns the matched
    /// cell's key and that token, which `EnterJitAssembler(procedure_token)`
    /// carries to execution.
    pub fn back_edge_step(
        &self,
        resolved: ResolvedJitCell,
        pin_live: Option<(&GreenRefPin, &mut GreenKey)>,
        reds: &[Value],
    ) -> (HotResult, u64, Option<Arc<JitCellToken>>) {
        self.back_edge_step_confirming_at(resolved, pin_live, reds, ConfirmAt::Here)
    }

    /// [`Self::back_edge_step`] whose `RunCompiled` answer is not yet
    /// confirmed; see [`Self::function_entry_step_unconfirmed`]. A refusal
    /// is `(NotHot, key, None)` with the same `key`.
    pub fn back_edge_step_unconfirmed(
        &self,
        resolved: ResolvedJitCell,
        reds: &[Value],
    ) -> (HotResult, u64, Option<Arc<JitCellToken>>) {
        self.back_edge_step_confirming_at(resolved, None, reds, ConfirmAt::Caller)
    }

    fn back_edge_step_confirming_at(
        &self,
        resolved: ResolvedJitCell,
        pin_live: Option<(&GreenRefPin, &mut GreenKey)>,
        reds: &[Value],
        confirm_at: ConfirmAt,
    ) -> (HotResult, u64, Option<Arc<JitCellToken>>) {
        let (result, procedure_token) = self.maybe_compile_and_run_step(
            &resolved,
            pin_live,
            reds,
            WarmEntryDoor::BackEdge,
            confirm_at,
        );
        let key = match result {
            HotResult::RunCompiled => resolved
                .cell_key()
                .expect("RunCompiled names the matched cell"),
            _ => resolved.cell_key().unwrap_or(resolved.hash),
        };
        (result, key, procedure_token)
    }

    /// `warmstate.py maybe_compile_and_run(increment_threshold, *args)`.
    /// The two doors differ only by which increment they pass
    /// (`increment_function_threshold` vs `increment_threshold`).
    fn maybe_compile_and_run_step(
        &self,
        resolved: &ResolvedJitCell,
        pin_live: Option<(&GreenRefPin, &mut GreenKey)>,
        reds: &[Value],
        door: WarmEntryDoor,
        confirm_at: ConfirmAt,
    ) -> (HotResult, Option<Arc<JitCellToken>>) {
        let increment = match door {
            WarmEntryDoor::BackEdge => self.increment_threshold.get(),
            WarmEntryDoor::FunctionEntry => self.increment_function_threshold.get(),
        };
        // `warmstate.py maybe_compile_and_run` keeps the matched `cell` from
        // the one `lookup_chain` walk. Holding the `Arc` is the analog of
        // holding that object across `confirm_enter_jit`. The decision reads
        // `cell.get_procedure_token()` once after `JC_TRACING | JC_TEMPORARY`
        // and raises `EnterJitAssembler` with that same token.
        let cell = resolved.cell.as_deref();
        let (greenargs, green_types) = match pin_live {
            Some((pin, live)) => {
                pin.reload(live);
                (Some(live.values.as_slice()), live.types.as_slice())
            }
            None => (None, [].as_slice()),
        };
        self.maybe_compile_and_run_decision(
            cell,
            resolved.hash,
            increment,
            greenargs,
            green_types,
            reds,
            door,
            confirm_at,
        )
    }

    /// Typed-key form of [`Self::should_trace_function_entry`].
    ///
    /// `warmstate.py maybe_compile_and_run` walks the bucket chain
    /// with `comparekey` once and keeps that exact `JitCell` through the
    /// decision. A raw hash names only the bucket in pyre, so the commit
    /// takes that matched cell rather than walking again. Keep the whole
    /// function-entry decision on the matching typed cell instead.
    pub fn should_trace_function_entry_for_key(
        &self,
        pin: &GreenRefPin,
        live: &mut GreenKey,
    ) -> bool {
        let (hash, hashed) = pin.live_after_hash(live);
        *live = hashed;
        let cell = self.lookup_chain_with_greenargs(hash, &live.values, &live.types);
        pin.reload(live);
        // After `JC_TRACING | JC_TEMPORARY`, a live token is
        // `EnterJitAssembler`, not a trace start. This query must not run
        // `confirm_enter_jit` as a side effect (`maybe_compile_and_run`).
        if Self::cell_would_run_compiled(cell.as_deref()) {
            return false;
        }
        matches!(
            self.maybe_compile_and_run_decision(
                cell.as_deref(),
                hash,
                self.increment_function_threshold.get(),
                Some(&live.values),
                &live.types,
                &[],
                WarmEntryDoor::FunctionEntry,
                ConfirmAt::Here,
            )
            .0,
            HotResult::StartTracing
        )
    }

    /// Invalidate all compiled loops that contain a GUARD_NOT_INVALIDATED.
    ///
    /// Walks each chain, not just its head.
    /// This is the sweep where skipping a cell is a WRONG ANSWER rather than a
    /// leak: a cell whose token is not invalidated keeps running compiled code
    /// built under an assumption that has just been retracted.
    pub fn invalidate_all(&self) {
        let invalidate = |cell: &BaseJitCell| {
            if let Some(token) = cell.seen_procedure_token() {
                token.invalidate();
            }
        };
        // SAFETY: invalidating a token does not allocate in the GC.
        unsafe { self.counter.for_each_cell(invalidate) };
    }

    // ── BaseJitCell state machine API ──

    /// Derived view of `flags` plus the procedure token. Not stored:
    /// `warmstate.py` `BaseJitCell` has only `flags`.
    #[inline]
    pub fn get_cell_state(&self, cell_key: u64) -> BaseJitCellState {
        self.cell_by_key(cell_key)
            .map(|cell| cell.derived_state())
            .unwrap_or(BaseJitCellState::NotHot)
    }

    /// Explicitly transition a cell to a new state.
    ///
    /// This is the low-level state-machine driver. Most callers should use
    /// the higher-level methods (`maybe_compile_with_key`,
    /// `attach_procedure_to_interp`) which call this internally.
    ///
    /// No typed twin: every caller is in this file's own test module, so the
    /// comparator-less cells it installs exist only in fixtures. That also
    /// makes it a way for a test to build the split-cell state deliberately.
    /// A twin becomes necessary if production ever calls this.
    #[cfg(test)]
    pub fn transition_cell(&self, cell_key: u64, new_state: BaseJitCellState) {
        let cell = self.cell_by_key(cell_key).expect(
            "transition_cell names an installed cell; installing one needs greens, \
             warmstate.py ensure_jit_cell_at_key(greenkey) — use a `_for_key` twin",
        );

        match new_state {
            BaseJitCellState::NotHot => {
                cell.flags
                    .remove(JcFlags::JC_TRACING | JcFlags::JC_DONT_TRACE_HERE);
            }
            BaseJitCellState::Tracing => {
                cell.flags
                    .insert(JcFlags::JC_TRACING | JcFlags::JC_TRACING_OCCURRED);
            }
            BaseJitCellState::Compiled => {
                cell.flags.remove(JcFlags::JC_TRACING);
            }
            BaseJitCellState::Invalidated => {
                if let Some(token) = cell.seen_procedure_token() {
                    token.invalidate();
                }
            }
        }
    }

    // ── set_param / get_stats API ──

    /// Set a JIT parameter by its RPython name.
    ///
    /// Supported parameters:
    ///   - "threshold": compilation threshold
    ///   - "trace_limit": max ops per trace
    ///   - "trace_eagerness": guard fail count before bridge compilation
    ///   - "function_threshold": calls before inlining
    ///   - "max_inline_depth": maximum inlining depth
    ///
    /// `JitDriver.set_param` defines negative thresholds as disabled, and
    /// `JitCounter.compute_threshold` maps a disabled threshold to `0.0`.
    pub fn set_param(&self, name: &str, value: i64) {
        // Clamp disabled thresholds to zero instead of wrapping a negative
        // value to `u32::MAX`.
        let as_u32 = if value < 0 { 0u32 } else { value as u32 };
        match name {
            "threshold" => self.set_threshold(as_u32),
            "trace_limit" => self.trace_limit.store(as_u32, Ordering::Relaxed),
            "trace_eagerness" => self.set_param_trace_eagerness(as_u32),
            "function_threshold" => self.set_function_threshold(as_u32),
            "max_inline_depth" => self.max_inline_depth.store(as_u32, Ordering::Relaxed),
            "retrace_limit" => self.memory_manager.set_retrace_limit(as_u32),
            "max_retrace_guards" => self.memory_manager.set_max_retrace_guards(as_u32),
            "max_unroll_loops" => self.memory_manager.set_max_unroll_loops(as_u32),
            "max_unroll_recursion" => self.memory_manager.set_max_unroll_recursion(as_u32),
            "loop_longevity" => self.memory_manager.set_max_age(as_u32 as i64, 0),
            // warmstate.py set_param_vec — vec, vec_all, vec_cost are separate fields
            "vec" | "vectorize" => self.vectorize.store(value != 0, Ordering::Relaxed),
            "vec_all" => self.vec_all.store(value != 0, Ordering::Relaxed),
            "vec_cost" => self.vec_cost.store(as_u32, Ordering::Relaxed),
            "inlining" => self.inlining.store(value != 0, Ordering::Relaxed),
            "disable_unrolling" => self
                .disable_unrolling_threshold
                .store(as_u32, Ordering::Relaxed),
            "pureop_historylength" => self.pureop_historylength.store(as_u32, Ordering::Relaxed),
            "decay" => self.counter.set_decay(value as i32),
            "enable_opts" => {} // string param, handled by set_param_enable_opts
            _ => {}
        }
    }

    /// warmstate.py: set_param_enable_opts(value)
    /// Set which optimization passes are enabled.
    /// Value is a colon-separated string like "intbounds:rewrite:virtualize:string:pure:earlyforce:heap:unroll".
    /// "all" enables all passes.
    pub fn set_param_enable_opts(&self, value: &str) {
        // warmstate.py:284 substitutes the full list for `'all'` (and for
        // `None`, which this `&str` surface cannot express) and for nothing
        // else.  `''` therefore splits into no names and disables every pass;
        // treating it as `'all'` would silently keep unrolling on for a caller
        // that asked for the empty set.
        *self.enable_opts.write() = if value == "all" {
            default_enable_opts()
        } else {
            Arc::from(
                value
                    .split(':')
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect::<Vec<_>>(),
            )
        };
    }

    /// Get enabled optimization pass names.
    pub fn get_enable_opts(&self) -> Arc<[String]> {
        Arc::clone(&self.enable_opts.read())
    }

    /// Clone the `enable_opts` handle. Compile snapshots keep this `Arc`
    /// across later mutable uses of `WarmEnterState` (`compile.py`
    /// `CompileData.optimize_trace` reads `warmstate.enable_opts`).
    pub fn clone_enable_opts(&self) -> Arc<[String]> {
        Arc::clone(&self.enable_opts.read())
    }

    /// `warmstate.py` `make_jitdriver_callbacks` —
    /// `self.confirm_enter_jit`, the callable every veto position calls.
    ///
    /// The driver's own hook when one was declared, and upstream's
    /// `def confirm_enter_jit(*args): return True` substitution
    /// (`warmstate.py`) when it was not.
    ///
    /// Packs greens then reds into one portal tuple
    /// (`warmspot.py` `_make_hook_graph(..., onlygreens=False)`).
    #[inline]
    pub fn confirm_enter_jit(
        &self,
        greens: &[i64],
        green_types: &[GreenType],
        reds: &[Value],
    ) -> bool {
        match self.confirm_enter_jit_ptr.get() {
            Some(hook) => call_confirm_enter_jit(hook, greens, green_types, reds),
            None => true,
        }
    }

    /// Call the installed `confirm_enter_jit` hook with `greenargs` when
    /// present. `green_types` is `_green_args_spec`: missing greens with an
    /// empty spec pack just the reds; a non-empty spec without a tuple
    /// refuses (`mc_diag` 95). No hook installed is always allow
    /// (`warmstate.py` `def confirm_enter_jit(*args): return True`).
    #[inline]
    fn confirm_enter_jit_if_available(
        &self,
        greens: Option<&[i64]>,
        green_types: &[GreenType],
        reds: &[Value],
    ) -> bool {
        match self.confirm_enter_jit_ptr.get() {
            Some(hook) => call_confirm_enter_jit_with(hook, greens, green_types, reds),
            None => true,
        }
    }

    /// `warmspot.py` `make_driverhook_graphs` —
    /// `jd._confirm_enter_jit_ptr = self._make_hook_graph(...)`.
    ///
    /// Upstream builds the pointer from the `JitDriver` declaration; nothing
    /// below the declaration can know what it said, so an interpreter installs
    /// its own here. `None` restores the no-hook default.
    ///
    /// The doors reached through the shared `jitdriver_sd.warmstate` copy the
    /// hook out and call it after their borrow of this state ends, so the
    /// hook may release the GIL or re-enter the JIT.
    pub fn set_confirm_enter_jit(&self, hook: Option<ConfirmEnterJitFn>) {
        self.confirm_enter_jit_ptr.set(hook);
    }

    /// Whether an interpreter installed the optional entry veto. Entry doors
    /// use this to avoid constructing a structured key for the default
    /// always-allow case.
    #[inline]
    pub fn has_confirm_enter_jit(&self) -> bool {
        self.confirm_enter_jit_ptr.get().is_some()
    }

    /// The installed `confirm_enter_jit` hook, copied out so the caller can
    /// run it after its borrow of this state ends.
    pub fn confirm_enter_jit_hook(&self) -> Option<ConfirmEnterJitFn> {
        self.confirm_enter_jit_ptr.get()
    }

    /// The `make_entry_point` capture of `confirm_enter_jit`. `JitDriver`
    /// holds another handle to this same cell.
    pub(crate) fn confirm_enter_jit_handle(&self) -> Arc<FnPtrCell<ConfirmEnterJitFn>> {
        Arc::clone(&self.confirm_enter_jit_ptr)
    }

    /// warmstate.py `WarmEnterState.should_unroll_one_iteration(greenkey)`.
    ///
    /// False when `_should_unroll_one_iteration_ptr` is None.
    pub fn should_unroll_one_iteration(&self, greens: &[i64]) -> bool {
        match self.should_unroll_one_iteration_ptr.get() {
            Some(hook) => hook(greens),
            None => false,
        }
    }

    /// Bind `jd._should_unroll_one_iteration_ptr` (`warmspot.py
    /// make_driverhook_graphs`) onto this state.
    pub(crate) fn set_should_unroll_one_iteration_ptr(&self, ptr: Option<fn(&[i64]) -> bool>) {
        self.should_unroll_one_iteration_ptr.set(ptr);
    }

    /// Bind `jd._get_printable_location_ptr` (`warmspot.py
    /// make_driverhook_graphs`) and `JitDriverStaticData.name` onto this
    /// state.
    pub(crate) fn set_get_printable_location_ptr(
        &self,
        ptr: Option<fn(&[i64]) -> String>,
        name: String,
    ) {
        self.get_printable_location_ptr.set(ptr);
        *self.driver_name.write() = name;
    }

    /// warmstate.py `WarmEnterState.get_location_str(greenkey)`.
    ///
    /// Calls `_get_printable_location_ptr` with greens in declaration order.
    /// When the ptr is None, returns `(name: no get_printable_location)`.
    pub fn get_location_str(&self, greens: &[i64]) -> String {
        // The loop census is a debug output of this port, so it counts as enabled debug prints.
        self.location_str(
            greens,
            majit_ir::debug::have_debug_prints_for("jit-") || crate::loop_census::enabled(),
        )
    }

    /// warmstate.py `make_jitdriver_callbacks` `get_location_str`.
    fn location_str(&self, greens: &[i64], debug_prints: bool) -> String {
        match self.get_printable_location_ptr.get() {
            None => format!("({}: no get_printable_location)", self.driver_name.read()),
            Some(_) if !debug_prints => format!(
                "({}: get_printable_location disabled, no debug_print)",
                self.driver_name.read()
            ),
            Some(hook) => hook(greens),
        }
    }

    /// warmstate.py: get_location(greenkey)
    /// Convert a green key to a human-readable source location string.
    /// Used for JIT logging and debugging.
    ///
    /// In RPython this is a user-provided callback set via JitDriver.
    /// Here we return a default format.
    pub fn get_location(&self, green_key: u64) -> String {
        format!("<jit key 0x{:x}>", green_key)
    }

    /// warmstate.py: get_param(name) — read a JIT parameter value.
    pub fn get_param(&self, name: &str) -> Option<i64> {
        match name {
            "threshold" => Some(self.threshold.load(Ordering::Relaxed) as i64),
            "trace_limit" => Some(self.trace_limit.load(Ordering::Relaxed) as i64),
            "trace_eagerness" => Some(self.trace_eagerness.load(Ordering::Relaxed) as i64),
            "function_threshold" => Some(self.function_threshold.load(Ordering::Relaxed) as i64),
            "max_inline_depth" => Some(self.max_inline_depth.load(Ordering::Relaxed) as i64),
            "retrace_limit" => Some(self.memory_manager.retrace_limit() as i64),
            "max_retrace_guards" => Some(self.memory_manager.max_retrace_guards() as i64),
            "max_unroll_loops" => Some(self.memory_manager.max_unroll_loops() as i64),
            "max_unroll_recursion" => Some(self.memory_manager.max_unroll_recursion() as i64),
            "loop_longevity" => Some(self.memory_manager.loop_longevity_param()),
            "vectorize" => Some(if self.vectorize.load(Ordering::Relaxed) {
                1
            } else {
                0
            }),
            "vec_cost" => Some(self.vec_cost.load(Ordering::Relaxed) as i64),
            "inlining" => Some(if self.inlining.load(Ordering::Relaxed) {
                1
            } else {
                0
            }),
            "disable_unrolling" => {
                Some(self.disable_unrolling_threshold.load(Ordering::Relaxed) as i64)
            }
            "pureop_historylength" => {
                Some(self.pureop_historylength.load(Ordering::Relaxed) as i64)
            }
            // warmstate.py has no getter for "decay": set_param_decay delegates
            // into jitcounter.set_decay which stores decay_by_mult (the derived
            // multiplier), not the raw int. Read-back is not supported.
            "decay" => None,
            _ => None,
        }
    }

    /// warmstate.py: get_param_names()
    /// Return all known parameter names.
    pub fn param_names() -> &'static [&'static str] {
        &[
            "threshold",
            "trace_limit",
            "trace_eagerness",
            "function_threshold",
            "max_inline_depth",
            "retrace_limit",
            "max_retrace_guards",
            "max_unroll_loops",
            "max_unroll_recursion",
            "loop_longevity",
            "vectorize",
            "vec_cost",
            "inlining",
            "disable_unrolling",
            "pureop_historylength",
            "decay",
        ]
    }

    // ── RPython warmstate.py getter methods ──

    pub fn retrace_limit(&self) -> u32 {
        self.memory_manager.retrace_limit()
    }
    pub fn max_retrace_guards(&self) -> u32 {
        self.memory_manager.max_retrace_guards()
    }
    pub fn max_unroll_loops(&self) -> u32 {
        self.memory_manager.max_unroll_loops()
    }
    pub fn max_unroll_recursion(&self) -> u32 {
        self.memory_manager.max_unroll_recursion()
    }
    pub fn vectorize(&self) -> bool {
        self.vectorize.load(Ordering::Relaxed)
    }
    /// warmstate.py: vec_all — try to vectorize all trace loops.
    pub fn vec_all(&self) -> bool {
        self.vec_all.load(Ordering::Relaxed)
    }
    pub fn vec_cost(&self) -> u32 {
        self.vec_cost.load(Ordering::Relaxed)
    }
    /// warmstate.py: inlining
    pub fn inlining(&self) -> bool {
        self.inlining.load(Ordering::Relaxed)
    }
    /// warmstate.py: disable_unrolling
    pub fn disable_unrolling_threshold(&self) -> u32 {
        self.disable_unrolling_threshold.load(Ordering::Relaxed)
    }
    /// warmstate.py: pureop_historylength
    pub fn pureop_historylength(&self) -> u32 {
        self.pureop_historylength.load(Ordering::Relaxed)
    }

    /// Get a snapshot of current JIT statistics.
    ///
    /// Counts every cell in every chain, not just the bucket heads.
    ///
    /// A chain needs no hash collision: a `comparekey: None` cell — what every
    /// bare-hash writer installs — can never match a typed lookup, so
    /// `ensure_cell_for_key` misses on a key that already has a cell and
    /// chains past it. See
    /// `one_key_through_a_hash_and_a_typed_entry_point_uses_one_cell`.
    ///
    /// So `num_cells` and the occupied-slot count are **already** capable of
    /// disagreeing, and the difference is the count of keys that reached
    /// both an untyped and a typed writer. Counting the cells is the
    /// definition the field documents ("Total number of BaseJitCells");
    /// counting the map entries counts buckets, which is a different number.
    ///
    /// `num_pinned_refs` sums `retained_greens` per cell, and a
    /// chained cell pins referents just as a head does. So the "adds zero
    /// today" note above applies to the state counters only.
    pub fn get_stats(&self) -> JitStats {
        let mut stats = JitStats::default();
        let count = |cell: &BaseJitCell| {
            stats.num_cells += 1;
            stats.num_pinned_refs += cell.retained_greens.len();
            let invalidated = cell
                .seen_procedure_token()
                .is_some_and(|token| token.is_invalidated());
            if invalidated {
                stats.num_invalidated += 1;
            } else if cell.is_compiled() {
                stats.num_compiled += 1;
            } else if cell.is_tracing() {
                stats.num_tracing += 1;
            }
            // Counted off the flag, not the lifecycle state: a denial is
            // orthogonal to where the cell is in that lifecycle, and a cell
            // denied while it goes on to trace carries only the flag.
            if cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE) {
                stats.num_disable_noninlinable_function += 1;
            }
        };
        // SAFETY: counting reaches no safepoint.
        unsafe { self.counter.for_each_cell(count) };
        stats
    }

    /// Get the current trace limit.
    pub fn trace_limit(&self) -> u32 {
        self.trace_limit.load(Ordering::Relaxed)
    }

    /// Set the trace limit.
    pub fn set_trace_limit(&self, limit: u32) {
        self.trace_limit.store(limit, Ordering::Relaxed);
    }

    /// Get the current tracing generation.
    pub fn tracing_generation(&self) -> u64 {
        self.tracing_generation.load(Ordering::Relaxed)
    }

    /// Remove dead BaseJitCells from all chains.
    /// Returns the number of cells removed.
    pub fn gc_cells(&self) -> usize {
        self.counter.gc_cells()
    }

    /// The bucket a cell key lives in.
    ///
    /// An unminted cell key IS its bucket's raw hash (it is only ever handed
    /// out inside that bucket), so the common path costs one `is_empty()`
    /// test and no lookup at all.
    #[inline]
    pub(crate) fn bucket_of(&self, cell_key: u64) -> u64 {
        self.counter.bucket_of(cell_key)
    }

    /// The cell named by `cell_key`, or `None` if no cell holds that key.
    ///
    /// This is what every hash-form entry point resolves through. Upstream's
    /// equivalent is not a lookup at all: `maybe_compile_and_run` already
    /// holds the cell object it matched (warmstate.py). Pyre's u64 is
    /// carried across crate boundaries (
    /// `JitCellToken::green_key`, `rd_loop_token`), so it resolves back to the
    /// cell here — and it resolves to exactly one, which is the property that
    /// bucket-head reading did not have.
    #[inline]
    pub fn cell_by_key(&self, cell_key: u64) -> Option<Arc<BaseJitCell>> {
        self.counter.cell_by_key(self.jitdriver_sd, cell_key)
    }

    /// Resolve greens to the cell key their cell is named by, WITHOUT
    /// installing anything.
    ///
    /// This is the "resolve once" step. `warmstate.py get_jitcell
    /// JitCell.get_jitcell` takes greens + `comparekey` + `get_uhash`
    /// together and yields a cell; pyre yields that cell's key, and every
    /// consumer downstream carries the key instead of re-deriving it from the
    /// bucket hash (warmstate.py/:511 carries the resolved
    /// `procedure_token` for the same reason).
    ///
    /// `None` means this key owns no cell AND its bucket's raw hash is already
    /// taken by a different cell — the only state in which there is no u64
    /// that names this key's (absent) cell. Readers must treat it as a miss;
    /// writers call [`Self::ensure_cell_key`], which mints.
    pub fn cell_key_for(&self, pin: &GreenRefPin, live: &GreenKey) -> Option<u64> {
        let (hash, hashed) = pin.live_after_hash(live);
        self.cell_key_for_greenargs(hash, &hashed.values, &hashed.types)
    }

    /// Resolve greens to their cell key, installing the cell (with its
    /// `comparekey`) if the key owns none — `warmstate.py
    /// _ensure_jit_cell_at_key`, reporting the identity of the cell it
    /// ensured.
    pub fn ensure_cell_key(&self, pin: &GreenRefPin, live: &mut GreenKey) -> u64 {
        self.ensure_cell(pin, live)
            .cell_key()
            .expect("a filed cell has a key")
    }

    /// `warmstate.py JitCell.ensure_jit_cell_at_key(greenkey)`: the cell
    /// itself. It stays the same cell when another thread removes it from its
    /// chain and gives its key to a new one.
    pub(crate) fn ensure_cell(&self, pin: &GreenRefPin, live: &mut GreenKey) -> Arc<BaseJitCell> {
        let hash = Self::hash_live(pin, live);
        self.with_ensured_cell(hash, pin, live, Arc::clone)
    }

    /// **Resolve once**: the cell key the greens behind `hash` name.
    ///
    /// `warmstate.py` `JitCell.get_jitcell` walks `lookup_chain(hash)` and
    /// returns a cell only after `cell.comparekey(*greenargs)`, including
    /// when the chain holds one occupant. A 64-bit `get_uhash` collision
    /// with a different green key must miss.
    ///
    /// See [`WarmEnterState`]'s type doc for why the resolve happens at the
    /// producer and the result is carried, rather than each consumer
    /// re-deriving a cell from the slot.
    ///
    /// Production doors take [`Self::resolve_cell_key_with_greenargs`] or
    /// [`Self::cell_key_for`] on a pin loaded at the greens. This copy-taking
    /// form is the in-crate test helper.
    #[cfg(test)]
    #[inline]
    pub fn resolve_cell_key(&self, hash: u64, make_key: impl FnOnce() -> GreenKey) -> u64 {
        GreenRefPin::with(&make_key(), |pin, live| {
            self.lookup_chain_with_key(pin, live)
        })
        .and_then(|cell| cell.cell_key())
        .unwrap_or(hash)
    }

    /// [`Self::resolve_cell_key`] against greens already in hand:
    /// `JitCell.get_jitcell(*greenargs)` compares them in place, so a door
    /// that holds the greens builds no [`GreenKey`] to find its cell.
    /// `hash` must be `get_uhash(*greenargs)`.
    #[inline]
    pub fn resolve_cell_key_with_greenargs(
        &self,
        hash: u64,
        greenargs: &[i64],
        types: &[GreenType],
    ) -> u64 {
        debug_assert_eq!(hash, GreenKey::from_greenargs(greenargs, types).get_uhash());
        self.lookup_chain_with_greenargs(hash, greenargs, types)
            .and_then(|cell| cell.cell_key())
            .unwrap_or(hash)
    }

    /// `JitCell.get_jitcell(*greenargs)` for a `maybe_compile_and_run` door.
    ///
    /// `warmstate.py maybe_compile_and_run` walks `lookup_chain(hash)` with
    /// `comparekey` once and keeps that cell or `None`. A miss is not the
    /// raw hash standing in as a cell key: another cell of this driver may
    /// already own `key == hash`.
    #[inline]
    pub fn resolve_jit_cell(
        &self,
        hash: u64,
        greenargs: &[i64],
        types: &[GreenType],
    ) -> ResolvedJitCell {
        debug_assert_eq!(hash, GreenKey::from_greenargs(greenargs, types).get_uhash());
        let cell = self.lookup_chain_with_greenargs(hash, greenargs, types);
        ResolvedJitCell { cell, hash }
    }

    /// [`Self::cell_key_for`] against greens already in hand.
    ///
    /// `JitCell.get_jitcell(*greenargs)`: walk the chain with `comparekey`
    /// and report the matching cell's key. Builds no `GreenKey`.
    fn cell_key_for_greenargs(
        &self,
        hash: u64,
        greenargs: &[i64],
        types: &[GreenType],
    ) -> Option<u64> {
        if let Some(cell) = self.lookup_chain_with_greenargs(hash, greenargs, types) {
            return cell.cell_key();
        }
        self.cell_by_key(hash).is_none().then_some(hash)
    }

    /// [`Self::resolve_cell_key`] and the resolved cell's ENTRY TOKEN answered
    /// from ONE walk of the bucket.
    ///
    /// A door that resolves a hash and then reads the resolved key's token
    /// walked the same chain twice for the same cell: `cell_keys_at` finds the
    /// cell and returns only its key, and `cell_by_key` then walks back to it.
    /// The single-candidate case — the one a door is in whenever the bucket
    /// holds exactly this key's cell — has the cell in hand at the moment the
    /// count reaches one, so the token is read there.
    ///
    /// `JC_TEMPORARY` is read off that same borrow, and a cell carrying it
    /// reports no token: `warmstate.py maybe_compile_and_run` tests the flag
    /// before it considers a token executable, and a `compile_tmp_callback`
    /// token has a body like any other, so nothing about the token itself
    /// answers that question. Folding it in here is what lets the whole
    /// cell-owned half of an entry decision cost one walk — asked separately it
    /// was a third walk of the same chain for the same cell.
    ///
    /// The other two cases are the second walk, unchanged. On a miss the key a
    /// later install would take is `hash`, but `hash` may itself be a minted
    /// key filed under a different bucket, so the cell has to be looked up
    /// through [`Self::cell_by_key`], which maps it. On an ambiguous bucket the
    /// greens are what settle it — and a caller that holds none (`greenargs`
    /// is `None`) gets the raw hash back, naming that bucket's original
    /// occupant or nothing, which is the same answer [`Self::sole_cell_key`]
    /// gives such a caller.
    ///
    /// `greenargs` is `*greenargs` already in hand
    /// (`JitCell.comparekey(*greenargs2)`). Comparison never builds a
    /// `GreenKey`. A unique-hash occupant is still accepted only after
    /// `comparekey` matches (`JitCell.get_jitcell`).
    ///
    /// The resolve is unaffected by the token: the key comes back whether or
    /// not one is found, because every consumer downstream is keyed by it.
    pub fn resolved_cell_procedure_token(
        &self,
        hash: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
    ) -> (u64, Option<Arc<JitCellToken>>) {
        // `maybe_compile_and_run`: `cell = get_jitcell(*greenargs)`;
        // `if cell.flags & (JC_TRACING | JC_TEMPORARY)`; `procedure_token =
        // cell.get_procedure_token()`. The unchained bucket is that cell
        // only when it is this driver's JitCell (`isinstance(cell, JitCell)`
        // in `JitCell.get_jitcell`); every driver files into the one
        // `jitcounter.celltable`.
        //
        // `counter.py JitCounter.lookup_chain` is a table-slot load
        // (`return self.celltable[self._get_index(hash)]`).
        // `warmstate.py maybe_compile_and_run` keeps that pointer
        // (`cell = jitcounter.lookup_chain(hash)`). The owned `Arc`
        // that [`Self::lookup_chain`] clones is for callers that store
        // the cell; this arm only reads flags and upgrades the token.
        //
        // SAFETY: this arm reaches no safepoint.
        if let Some(cell) = unsafe { self.counter.lookup_chain(hash) }
            && cell.next.is_end()
            && cell.cell_bucket.load(Ordering::Relaxed) == hash
            && cell.jitdriver_sd == self.jitdriver_sd
        {
            // `JitCell.get_jitcell`: unique occupant still needs comparekey.
            // `greenargs` is None is an identity lookup by cell key
            // (already-resolved keys); greens-holding doors pass the
            // comparator `maybe_compile_and_run` already has.
            if let Some((values, types)) = greenargs
                && !cell.comparekey(values, types)
            {
                return (hash, None);
            }
            let cell_key = cell.cell_key().unwrap_or(hash);
            return (cell_key, Self::cell_entry_procedure_token(cell));
        }
        let (cell_key, cell) = self.resolved_cell(hash, greenargs);
        let token = cell.and_then(|cell| Self::cell_entry_procedure_token(&cell));
        (cell_key, token)
    }

    /// Token half of [`Self::resolved_cell_procedure_token`] when `cell_key`
    /// already names one cell.
    ///
    /// `warmstate.py maybe_compile_and_run` after `get_jitcell`: tests
    /// `JC_TRACING | JC_TEMPORARY` then `cell.get_procedure_token()` on
    /// that same cell. No second `comparekey` walk.
    #[inline]
    pub fn cell_procedure_token(&self, cell_key: u64) -> Option<Arc<JitCellToken>> {
        self.cell_by_key(cell_key)
            .and_then(|cell| Self::cell_entry_procedure_token(&cell))
    }

    /// `maybe_compile_and_run` flag-first then `cell.get_procedure_token()`.
    /// `EnterJitAssembler` holds that owned token for the run.
    #[inline(always)]
    pub(crate) fn cell_entry_procedure_token(cell: &BaseJitCell) -> Option<Arc<JitCellToken>> {
        if cell.flags.get().contains(JcFlags::JC_TRACING)
            || cell.flags.get().contains(JcFlags::JC_TEMPORARY)
        {
            return None;
        }
        let token = cell.get_procedure_token()?;
        // Another thread can have attached a `compile_tmp_callback` token since
        // the flags were read.
        (!cell.flags.get().contains(JcFlags::JC_TEMPORARY)).then_some(token)
    }

    /// The table-slot load `maybe_compile_and_run` keeps
    /// (`cell = jitcounter.lookup_chain(hash)`), without an `Arc` clone.
    #[inline(always)]
    pub(crate) fn door_cell(
        &self,
        hash: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
    ) -> DoorCell {
        // SAFETY: this function reaches no safepoint.
        let Some(cell) = (unsafe { self.counter.lookup_chain(hash) }) else {
            return DoorCell::Empty;
        };
        // A chained bucket needs comparekey and stays on `back_edge_internal`.
        // A lone cell is the tick arm only when this hash owns it.
        if !cell.next.is_end() {
            return DoorCell::Occupied;
        }
        // `lookup_chain` returns the table-slot head. `_get_index` keeps
        // only the high bits of the low 32, so that head can belong to a
        // different green key. `maybe_compile_and_run` walks with
        // `isinstance(cell, JitCell) and cell.comparekey(*greenargs)`
        // and only on a match reads `cell.flags`.
        if cell.cell_bucket.load(Ordering::Relaxed) != hash {
            return DoorCell::Empty;
        }
        if let Some((values, types)) = greenargs
            && !cell.comparekey(values, types)
        {
            return DoorCell::Occupied;
        }
        if cell.jitdriver_sd != self.jitdriver_sd {
            return DoorCell::Occupied;
        }
        if let Some(token) = Self::cell_entry_procedure_token(cell) {
            let cell_key = cell.cell_key().unwrap_or(hash);
            return DoorCell::Enter { cell_key, token };
        }
        if cell.is_tracing() {
            return DoorCell::Tracing;
        }
        // Dead-token and other tokenless cells take `cleanup_chain`
        // on the occupied door (`maybe_compile_and_run`).
        if cell.has_seen_a_procedure_token() && cell.get_procedure_token().is_none() {
            return DoorCell::Occupied;
        }
        if cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE) {
            // `should_start_dont_trace_here_trace`: never traced
            // starts immediately, `JC_TRACING_OCCURRED` ticks. Both
            // stay on the occupied door.
            return DoorCell::Occupied;
        }
        DoorCell::Empty
    }

    /// [`Self::resolve_cell_key`]'s answer together with the cell it names,
    /// from the one walk that produces both.
    ///
    /// The key alone is what `resolve_cell_key` reports, and every arm here
    /// hands back exactly the key that function would; a caller that needs
    /// anything OFF the cell would otherwise walk back to it.
    fn resolved_cell(
        &self,
        hash: u64,
        greenargs: Option<(&[i64], &[GreenType])>,
    ) -> (u64, Option<Arc<BaseJitCell>>) {
        // `JitCell.get_jitcell`: walk this hash's chain and accept only
        // after `comparekey`. A typed miss must not recover a minted
        // cell from another bucket via `cell_named_by_hash`.
        if let Some((values, types)) = greenargs {
            return match self.lookup_chain_with_greenargs(hash, values, types) {
                Some(cell) => (cell.cell_key().unwrap_or(hash), Some(cell)),
                None => (hash, None),
            };
        }
        let mut count = 0usize;
        let mut found: Option<(&BaseJitCell, u64)> = None;
        // The cell this slot holds under `hash` ITSELF, whatever bucket filed
        // it. A key naming no cell of this bucket still names one when `hash`
        // was minted for a cell of another bucket, and the miss arm below
        // would otherwise walk back for it; noting it here costs one compare
        // per chain node instead of a second traversal.
        let mut by_key: Option<&BaseJitCell> = None;
        // SAFETY: the walk reaches no safepoint.
        let mut cell = unsafe { self.counter.lookup_chain(hash) };
        while let Some(c) = cell {
            if c.jitdriver_sd != self.jitdriver_sd {
                cell = unsafe { c.next.get() };
                continue;
            }
            if let Some(cell_key) = c.cell_key() {
                if c.cell_bucket.load(Ordering::Relaxed) == hash {
                    count += 1;
                    if found.is_none() {
                        found = Some((c, cell_key));
                    }
                }
                if cell_key == hash {
                    by_key = Some(c);
                }
            }
            cell = unsafe { c.next.get() };
        }
        // `bucket_of(hash) == hash` says [`Self::cell_by_key`] would search
        // THIS slot for `hash`, so the walk above has already decided it: a key
        // is routed to another slot only when [`Self::mint_cell_key`] recorded
        // it for another bucket, and a cell key names at most one live cell
        // wherever that cell sits.
        let (cell_key, cell) = match (count, found) {
            (1, Some((cell, cell_key))) => (cell_key, Some(cell)),
            _ if self.bucket_of(hash) == hash => (hash, by_key),
            _ => return (hash, self.cell_by_key(hash)),
        };
        // SAFETY: the walk above reached no safepoint.
        (cell_key, cell.map(|cell| unsafe { cell.to_arc() }))
    }

    /// The key of the one cell `hash` owns, if it owns exactly one.
    ///
    /// The entry path's allocation-free half. One candidate means the walk
    /// `maybe_compile_and_run` would do can only find that cell, so no
    /// `GreenKey` has to be built to prove it. Normally the answer is `hash`
    /// itself; it differs only when the cell that held the raw hash has been
    /// evicted out from under a minted sibling.
    ///
    /// **Which comparator is consulted.** `warmstate.py` accepts a cell
    /// only after `comparekey` matches, because a slot is indexed by a
    /// truncation of the hash (`counter.py _get_index`, read by
    /// `counter.py lookup_chain`) and genuinely mixes unrelated green keys. A caller
    /// here holds no greens, so it cannot run that comparator — but it does not
    /// need the full one to exclude the neighbours: [`Self::cell_keys_at`]
    /// compares FULL hashes, which the cell key preserves, and two green keys
    /// with equal full hashes are exactly the case `comparekey` was added for.
    /// So this narrows the slot's occupants to the ones `comparekey` could
    /// still have accepted, and answers only when one is left.
    ///
    /// What remains unresolvable is a genuine 64-bit `get_uhash` collision
    /// between two distinct green keys, which this cannot tell from one key's
    /// two cells. That is the condition under which a comparator-less cell is
    /// unresolvable rather than resolvable-but-unsound (see
    /// [`BaseJitCell::comparekey`]) — no accept rule fixes it here.
    #[inline]
    pub fn sole_cell_key(&self, hash: u64) -> Option<u64> {
        match self.cell_keys_at(hash) {
            (1, cell_key) => cell_key,
            _ => None,
        }
    }

    /// How many live cells `hash` owns, and the key of the first one found.
    ///
    /// The `u64`-only stand-in for the `comparekey(*greenargs)` filter every
    /// upstream chain walk applies (warmstate.py, :599-603, :634-638).
    /// `_get_index` (counter.py) keeps eleven bits, so a slot's
    /// occupants are mostly other green keys' cells; a reader that took the
    /// slot's population for this hash's would count strangers.
    ///
    /// A cell's own hash is recoverable without its greens because
    /// [`Self::bucket_of`] maps a cell key back to the hash the cell was filed
    /// under — the cell key IS that hash whenever the cell could take it, and
    /// [`Self::mint_cell_key`] records the hash for the cells that could not.
    /// That is the full 64 bits, so this excludes every neighbour except one
    /// whose green key genuinely collides in all 64.
    fn cell_keys_at(&self, hash: u64) -> (usize, Option<u64>) {
        let mut count = 0;
        let mut first = None;
        // SAFETY: the walk reaches no safepoint.
        let mut cell = unsafe { self.counter.lookup_chain(hash) };
        while let Some(c) = cell {
            if c.jitdriver_sd == self.jitdriver_sd
                && let Some(cell_key) = c.cell_key()
                && c.cell_bucket.load(Ordering::Relaxed) == hash
            {
                count += 1;
                if first.is_none() {
                    first = Some(cell_key);
                }
            }
            cell = unsafe { c.next.get() };
        }
        (count, first)
    }

    /// counter.py lookup_chain(hash)
    ///
    /// ```text
    ///  def lookup_chain(self, hash):
    ///      return self.celltable[self._get_index(hash)]
    /// ```
    ///
    /// Returns the head of the chain at `hash`'s table slot. Walk `.next` to
    /// iterate the chain — which, because `_get_index` (counter.py)
    /// keeps only the top bits of the low 32, holds every green key that lands
    /// in this slot and not just the ones hashing to `hash`. Readers that must
    /// tell those apart go through [`Self::cell_keys_at`] or compare
    /// `comparekey`; this one hands back the slot as upstream does.
    #[inline]
    pub fn lookup_chain(&self, hash: u64) -> Option<Arc<BaseJitCell>> {
        // SAFETY: no safepoint is reached between the load and `to_arc`.
        unsafe { self.counter.lookup_chain(hash).map(|cell| cell.to_arc()) }
    }

    /// `jitcounter.install_new_cell(hash, newcell)` (counter.py), reached
    /// from this driver's `get_jitcell` / `_ensure_jit_cell_at_key`.
    pub fn install_new_cell(&self, hash: u64, newcell: Option<BaseJitCell>) {
        self.counter.install_new_cell(hash, newcell.map(Arc::new));
    }

    /// How many table slots hold a chain at all; see
    /// `JitCounter::occupied_buckets`.
    #[cfg(test)]
    fn occupied_buckets(&self) -> usize {
        self.counter.occupied_buckets()
    }

    /// `jitcounter.cleanup_chain(hash)` (counter.py).
    pub fn cleanup_chain(&self, hash: u64) {
        self.counter.cleanup_chain(hash);
    }

    /// warmstate.py `JitCell.get_jitcell(*greenargs)`.
    ///
    /// ```python
    /// hash = JitCell.get_uhash(*greenargs)
    /// cell = jitcounter.lookup_chain(hash)
    /// while cell is not None:
    ///     if isinstance(cell, JitCell) and cell.comparekey(*greenargs):
    ///         return cell
    ///     cell = cell.next
    /// return None
    /// ```
    ///
    /// Walks the per-bucket chain comparing each cell's stored
    /// comparekey with `key` until a match is found. Hash collisions
    /// across distinct typed greens are resolved by comparekey, so
    /// `(code_a, pc_a)` and `(code_b, pc_b)` with the same `get_uhash`
    /// no longer alias to the same cell.
    ///
    /// `JitCell.__init__` always stores the greens. Two distinct keys that
    /// share `get_uhash` each keep their own cell; the second is minted
    /// ([`Self::mint_cell_key`]).
    ///
    /// This is the resolve half of [`Self::cell_key_for`], which is how the
    /// `u64` API surface reaches the same cell without holding the greens: the
    /// walk happens ONCE, at the hash producer, and the cell key it yields is
    /// what `counter_tick`, `maybe_compile`, `get_cell` and the rest are handed —
    /// the same cell the token is filed on. That is the
    /// property the `u64` currency previously lacked: it named a bucket, and a
    /// bucket is not a cell.
    pub fn lookup_chain_with_key(
        &self,
        pin: &GreenRefPin,
        live: &GreenKey,
    ) -> Option<Arc<BaseJitCell>> {
        let (hash, hashed) = pin.live_after_hash(live);
        self.lookup_chain_with_greenargs(hash, &hashed.values, &hashed.types)
    }

    /// `JitCell.get_jitcell(*greenargs)`: walk `lookup_chain(hash)` and
    /// accept the first cell whose `comparekey(*greenargs)` matches.
    fn lookup_chain_with_greenargs(
        &self,
        hash: u64,
        greenargs: &[i64],
        types: &[GreenType],
    ) -> Option<Arc<BaseJitCell>> {
        // SAFETY: the walk reaches no safepoint.
        let mut cell = unsafe { self.counter.lookup_chain(hash) };
        while let Some(c) = cell {
            if c.jitdriver_sd == self.jitdriver_sd && c.comparekey(greenargs, types) {
                // SAFETY: the walk and `comparekey` reach no safepoint.
                return Some(unsafe { c.to_arc() });
            }
            cell = unsafe { c.next.get() };
        }
        None
    }

    /// warmstate.py `JitCell.ensure_jit_cell_at_key(greenkey)` /
    /// `_ensure_jit_cell_at_key(*greenargs)`.
    ///
    /// ```python
    /// def _ensure_jit_cell_at_key(*greenargs):
    ///     hash = JitCell.get_uhash(*greenargs)
    ///     cell = jitcounter.lookup_chain(hash)
    ///     while cell is not None:
    ///         if isinstance(cell, JitCell) and cell.comparekey(*greenargs):
    ///             return cell
    ///         cell = cell.next
    ///     newcell = JitCell(*greenargs)
    ///     jitcounter.install_new_cell(hash, newcell)
    ///     return newcell
    /// ```
    ///
    /// Returns nothing; the caller reads the ensured cell back through
    /// `lookup_chain_with_key`, or through [`Self::ensure_cell_key`] when what
    /// it needs is the cell's identity rather than the cell.
    ///
    /// On a miss a new cell carrying the greens is installed and, when the
    /// raw hash is already taken, [`Self::mint_cell_key`] names it.
    pub fn ensure_cell_for_key(&self, pin: &GreenRefPin, live: &mut GreenKey) {
        self.ensure_cell_key(pin, live);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_greens::{gk, gk_with_uhash};
    use majit_ir::Type;

    /// Tests that call force-start without their own decision resolve once,
    /// then pass that cell (`warmstate.py bound_reached(hash, cell, *args)`).
    fn force_start_for_key(
        ws: &WarmEnterState,
        pin: &GreenRefPin,
        live: &mut GreenKey,
    ) -> HotResult {
        pin.reload(live);
        let (hash, mut hashed) = pin.live_after_hash(live);
        let cell = ws.lookup_chain_with_greenargs(hash, &hashed.values, &hashed.types);
        pin.reload(&mut hashed);
        *live = hashed;
        ws.force_start_tracing_for_key(&ResolvedJitCell { cell, hash }, pin, live, &[])
    }

    /// Two threads can decide to trace the same greens at once. One starts,
    /// and both see the one cell that is filed for them.
    #[test]
    fn one_of_the_threads_that_want_to_trace_a_cell_starts() {
        const THREADS: usize = 4;
        let ws = WarmEnterState::new(1);
        let barrier = std::sync::Barrier::new(THREADS);
        for round in 0..200 {
            let key = GreenKey::new(vec![round, 1]);
            let started = std::thread::scope(|scope| {
                let start = || {
                    let mut live = key.clone();
                    let pin = GreenRefPin::pin(&live);
                    barrier.wait();
                    matches!(
                        force_start_for_key(&ws, &pin, &mut live),
                        HotResult::StartTracing
                    )
                };
                let threads: Vec<_> = (0..THREADS).map(|_| scope.spawn(start)).collect();
                threads
                    .into_iter()
                    .filter_map(|thread| thread.join().unwrap().then_some(()))
                    .count()
            });
            assert_eq!(started, 1, "round {round}");
            let mut filed = 0;
            let count = |cell: &BaseJitCell| filed += cell.comparekey_matches(&key) as usize;
            // SAFETY: counting reaches no safepoint.
            unsafe { ws.counter.for_each_cell(count) };
            assert_eq!(filed, 1, "round {round}: one green key is one cell");
        }
    }

    /// A thread that walks a chain finds every cell that stays filed, whatever
    /// other threads install or remove in it meanwhile.
    #[test]
    fn a_chain_walk_finds_the_kept_cells_while_others_change_the_chain() {
        let ws = WarmEnterState::new(100);
        let keys = keys_sharing_index(|hash| ws.counter._get_index(hash), 6);
        let (kept, churned) = keys.split_at(3);
        for key in kept {
            GreenRefPin::with(key, |pin, live| {
                ws.disable_noninlinable_function_for_key(pin, live)
            });
        }
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let writers: Vec<_> = churned
                .iter()
                .map(|key| {
                    let ws = &ws;
                    scope.spawn(move || {
                        for _ in 0..2000 {
                            // Each install drops the cells other writers filed.
                            GreenRefPin::with(key, |pin, live| ws.ensure_cell_for_key(pin, live));
                        }
                    })
                })
                .collect();
            for _ in 0..2 {
                scope.spawn(|| {
                    while !done.load(Ordering::Relaxed) {
                        for key in kept {
                            assert!(
                                GreenRefPin::with(key, |pin, live| ws
                                    .lookup_chain_with_key(pin, live))
                                .is_some(),
                                "a kept cell was missed"
                            );
                        }
                    }
                });
            }
            for writer in writers {
                writer.join().unwrap();
            }
            done.store(true, Ordering::Relaxed);
        });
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

    fn maybe_compile(ws: &WarmEnterState, raw: u64) -> HotResult {
        GreenRefPin::with(&gk(raw as i64), |__p, __l| {
            ws.maybe_compile_with_key(__p, __l)
        })
    }

    /// `warmstate.py bound_reached` `finally: cell.flags &= ~JC_TRACING`.
    fn bound_reached_finally(cell: &BaseJitCell) {
        cell.flags.remove(JcFlags::JC_TRACING);
    }

    fn end_tracing_key(ws: &WarmEnterState, cell_key: u64) {
        if let Some(cell) = ws.get_cell(cell_key) {
            bound_reached_finally(&cell);
        }
    }

    fn abort_too_long_raw(ws: &WarmEnterState, raw: i64) {
        let cell_key =
            GreenRefPin::with(&gk(raw), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell");
        ws.disable_noninlinable_function(cell_key);
        end_tracing_key(ws, cell_key);
    }

    /// `attach_procedure_to_interp` with the ownership every production attach
    /// path gives the token first.
    ///
    /// `BaseJitCell` keeps a WEAK handle (`warmstate.py`), so a token whose
    /// last strong reference is this call's argument dies as the call returns
    /// and the cell reads back as "never compiled" — silently, not as a crash.
    /// Upstream never has that shape: `send_loop_to_backend`
    /// (`compile.py`) and `compile_tmp_callback` (`compile.py`)
    /// both register with `MemoryManager` before any cell sees the token, and
    /// `alive_loops` is the sole long-lived strong owner (`memmgr.py`).
    ///
    /// Returns the strong handle so a caller that wants to keep asserting on
    /// the token object can.
    fn attach_alive(
        ws: &WarmEnterState,
        raw: u64,
        token: impl Into<Arc<JitCellToken>>,
    ) -> Arc<JitCellToken> {
        let token: Arc<JitCellToken> = token.into();
        ws.memory_manager.keep_loop_alive(&token);
        GreenRefPin::with(&gk(raw as i64), |__p, __l| {
            ws.attach_procedure_to_interp_for_key(__p, __l, Arc::clone(&token))
        });
        token
    }

    /// What a write to a quasi-immutable field does to a loop that depends on
    /// it (`quasiimmut.py invalidate`).
    fn invalidate_token_of(ws: &WarmEnterState, cell_key: u64) {
        resolved_token(&ws.get_cell(cell_key).expect("cell")).invalidate();
    }

    /// The token a cell's weak handle still resolves to, invalidated or not —
    /// `warmstate.py` `token = self.wref_procedure_token()` without the
    /// `:194 not token.invalidated` filter `get_procedure_token` puts on top,
    /// which is what an invalidation assertion has to look past.
    fn resolved_token(cell: &BaseJitCell) -> Arc<JitCellToken> {
        assert!(cell.has_seen_a_procedure_token());
        cell.seen_procedure_token()
            .expect("something still owns the token the cell names")
    }

    /// Typed-key twin of [`attach_alive`].
    fn attach_alive_for_key(
        ws: &WarmEnterState,
        key: &GreenKey,
        token: impl Into<Arc<JitCellToken>>,
    ) -> Arc<JitCellToken> {
        let token: Arc<JitCellToken> = token.into();
        ws.memory_manager.keep_loop_alive(&token);
        GreenRefPin::with(&key, |__p, __l| {
            ws.attach_procedure_to_interp_for_key(__p, __l, Arc::clone(&token))
        });
        token
    }

    /// `warmstate.py maybe_compile_and_run(increment_threshold, *args)` with
    /// `key` as `*greenargs`: one comparekey walk, then the back-edge step.
    fn back_edge_step_for_key(ws: &WarmEnterState, key: &GreenKey) -> HotResult {
        GreenRefPin::with(key, |pin, live| {
            let resolved = ResolvedJitCell {
                cell: ws.lookup_chain_with_key(pin, live),
                hash: key.get_uhash(),
            };
            ws.back_edge_step(resolved, Some((pin, live)), &[]).0
        })
    }

    fn fe_resolved(ws: &WarmEnterState, cell_key: u64) -> ResolvedJitCell {
        ResolvedJitCell::matched(
            ws.cell_by_key(cell_key).expect("cell"),
            ws.bucket_of(cell_key),
        )
    }

    /// `warmstate.py:188` + `:191-196` + `memmgr.py:9-14` — the cell holds a
    /// WEAK handle, so `alive_loops` dropping the token is what makes the cell
    /// answer "no procedure token". The entry decision then goes back to
    /// counting instead of dispatching into a body nothing owns.
    ///
    /// **Why this test cannot pass under the old shape.** With
    /// `loop_token: Option<Arc<JitCellToken>>` the cell is itself a strong
    /// owner, so the eviction below removes `alive_loops`' entry and the token
    /// survives on the cell: every assertion after the eviction reads exactly
    /// as it did before it, and `maybe_compile` keeps answering `RunCompiled`
    /// against a loop the memory manager believes it has freed. The `assert!`s
    /// after `drop(token)` are the ones that fail there.
    #[test]
    fn a_token_the_memory_manager_evicted_reads_back_as_never_compiled() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);
        let key = GreenKey::new(vec![0x11, 0x22]);
        let token = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
        // `compile.py:566-567` order: register the strong owner, then attach.
        let token = attach_alive_for_key(&ws, &key, token);
        GreenRefPin::with(&key, |__p, __l| ws.cell_key_for(__p, __l))
            .expect("the key now owns a cell");

        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.get_procedure_token_for_key(__p, __l)).is_some(),
            "fixture: a live token reads back through the weak handle",
        );
        assert!(
            matches!(
                GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
                HotResult::RunCompiled
            ),
            "fixture: and the entry decision dispatches to it \
             (warmstate.py:482-483)",
        );

        // `memmgr.py _kill_old_loops_now` — age it out. `max_age = 1` makes
        // `max_generation == current_generation`, so the token's generation
        // (stamped by `keep_loop_alive` one generation ago) is below it.
        ws.memory_manager.set_max_age(1, 1);
        let evicted = ws.memory_manager.next_generation();
        assert!(
            evicted.iter().any(|t| Arc::ptr_eq(t, &token)),
            "fixture: the sweep must actually evict this token, or the drop \
             below proves nothing",
        );
        drop(evicted);
        // Nothing owns the token now — which is the whole point of the weak
        // handle: this is reachable state, not a fixture trick.
        drop(token);

        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.get_procedure_token_for_key(__p, __l)).is_none(),
            "warmstate.py:192-195 `token = self.wref_procedure_token()` — a \
             weakref that no longer resolves is not a procedure token",
        );
        let cell = GreenRefPin::with(&key, |__p, __l| ws.get_cell_for_key(__p, __l))
            .expect("the cell outlives the token it pointed at");
        assert!(
            !cell.is_compiled(),
            "so the cell is not compiled, and the entry path must not enter it",
        );
        assert!(
            cell.has_seen_a_procedure_token(),
            "warmstate.py:198-199 — the SLOT is still set, which is how \
             `should_remove_jitcell` tells 'had one and lost it' from \
             'never had one'",
        );
        assert!(
            !matches!(
                GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
                HotResult::RunCompiled
            ),
            "and the entry decision falls back to counting (warmstate.py:483-500)",
        );
    }

    /// `compile.py:1148-1149` — the token `get_assembler_token`
    /// (`warmstate.py`) installs is minted by `compile_tmp_callback`,
    /// and `compile_tmp_callback`'s registration with `MemoryManager` is its
    /// ONLY strong owner: the cell takes a weak handle (`warmstate.py`)
    /// and the caller drops its own as soon as the CALL_ASSEMBLER descr is
    /// built.
    ///
    /// The two arms below differ in exactly that one call. The unregistered
    /// arm is the state `compile_tmp_callback` was in before the registration
    /// was added: token minted, installed, returned — and gone, leaving the
    /// cell answering "never compiled" rather than failing loudly. That is why
    /// the `&mut MemoryManager` reaches the maker at all.
    #[test]
    fn a_tmp_callback_token_survives_its_install_only_if_the_maker_registered_it() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);

        let unregistered_key = GreenKey::new(vec![0x55, 0x66]);
        let handed_back = GreenRefPin::with(&unregistered_key, |__p, __l| {
            ws.get_assembler_token_with_key::<(), _>(__p, __l, |_memmgr| {
                Ok(Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED)))
            })
        })
        .expect("the maker succeeded");
        assert!(
            GreenRefPin::with(&unregistered_key, |__p, __l| ws
                .get_procedure_token_for_key(__p, __l))
            .is_some(),
            "fixture: while the caller still holds it, the cell resolves it",
        );
        // The production caller keeps the token only long enough to put it in a
        // descr; `direct_assembler_call` then drops its handle.
        drop(handed_back);
        assert!(
            GreenRefPin::with(&unregistered_key, |__p, __l| ws
                .get_procedure_token_for_key(__p, __l))
            .is_none(),
            "a maker that skipped `keep_loop_alive` leaves NOTHING owning the \
             token, so the cell it was just installed on reads as never \
             compiled",
        );

        let registered_key = GreenKey::new(vec![0x77, 0x88]);
        let handed_back = GreenRefPin::with(&registered_key, |__p, __l| {
            ws.get_assembler_token_with_key::<(), _>(__p, __l, |memmgr| {
                let token = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
                // `compile.py:1148-1149`.
                memmgr.keep_loop_alive(&token);
                Ok(token)
            })
        })
        .expect("the maker succeeded");
        drop(handed_back);
        assert!(
            GreenRefPin::with(&registered_key, |__p, __l| ws
                .get_procedure_token_for_key(__p, __l))
            .is_some(),
            "with `alive_loops` owning it (`memmgr.py:9-14`), the installed \
             token outlives the call that made it",
        );
    }

    /// The other half of the same invariant: a token the memory manager still
    /// owns is entered, every time, for as long as `alive_loops` holds it.
    ///
    /// This is the regression the weak flip could have caused silently — a
    /// cell whose token died reads as "never compiled" rather than failing
    /// loudly, so a missing `keep_loop_alive` anywhere would show up as the
    /// JIT quietly never entering. Pinning repeated entry (not just one
    /// `is_some()` at mint time) is what makes that visible here.
    #[test]
    fn a_token_the_memory_manager_still_owns_is_entered_every_time() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);
        let key = GreenKey::new(vec![0x33, 0x44]);
        let token = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
        let token = attach_alive_for_key(&ws, &key, token);
        GreenRefPin::with(&key, |__p, __l| ws.cell_key_for(__p, __l))
            .expect("the key now owns a cell");
        // The fixture's own handle is gone; `alive_loops` is the only owner,
        // exactly as `memmgr.py:9-12` describes production.
        drop(token);

        for entry in 0..8 {
            assert!(
                matches!(
                    GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
                    HotResult::RunCompiled
                ),
                "entry #{entry} must still dispatch: `alive_loops` owns the \
                 token and no sweep has run",
            );
            assert!(
                GreenRefPin::with(&key, |__p, __l| ws.get_procedure_token_for_key(__p, __l))
                    .is_some(),
                "entry #{entry} must still resolve the token through the cell",
            );
        }
    }

    /// `warmstate.py:284` substitutes the full pass list for `'all'` alone.
    /// The empty string splits into no names, so it selects nothing — the one
    /// spelling a caller uses to turn every optimization off. Reading it as
    /// `'all'` inverts that request completely and silently, since the driver
    /// then keeps unrolling and every other pass.
    #[test]
    fn an_empty_enable_opts_selects_no_passes() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);
        let all = default_enable_opts();
        assert_eq!(*ws.get_enable_opts(), *all, "default is the full set");

        ws.set_param_enable_opts("");
        assert!(
            ws.get_enable_opts().is_empty(),
            "`\"\"` names no pass, so no pass is enabled; got {:?}",
            ws.get_enable_opts()
        );

        ws.set_param_enable_opts("all");
        assert_eq!(*ws.get_enable_opts(), *all, "`all` restores them");

        ws.set_param_enable_opts("intbounds:heap");
        assert_eq!(*ws.get_enable_opts(), ["intbounds", "heap"]);
    }

    #[test]
    fn test_not_hot_initially() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        match maybe_compile(&ws, 42) {
            HotResult::NotHot => {}
            _ => panic!("expected NotHot"),
        }
    }

    #[test]
    fn test_start_tracing_at_threshold() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        // Tick 1, 2: not hot
        assert!(matches!(maybe_compile(&ws, 42), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, 42), HotResult::NotHot));
        // Tick 3: threshold reached, start tracing
        match maybe_compile(&ws, 42) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing"),
        }
    }

    #[test]
    fn test_already_tracing() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        // First tick: eviction (always false). Second tick: threshold reached.
        assert!(matches!(maybe_compile(&ws, 42), HotResult::NotHot));
        match maybe_compile(&ws, 42) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing"),
        }
        // Next call sees TRACING flag
        match maybe_compile(&ws, 42) {
            HotResult::AlreadyTracing => {}
            _ => panic!("expected AlreadyTracing"),
        }
    }

    #[test]
    fn test_run_compiled() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);
        let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
        attach_alive(&ws, 42, token);

        match maybe_compile(&ws, 42) {
            HotResult::RunCompiled => {}
            _ => panic!("expected RunCompiled"),
        }
    }

    #[test]
    fn test_finish_tracing() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        assert!(matches!(maybe_compile(&ws, 42), HotResult::NotHot));
        match maybe_compile(&ws, 42) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing"),
        }
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(42), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );

        let cell = ws
            .get_cell(
                GreenRefPin::with(&gk(42), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
            )
            .unwrap();
        assert!(!cell.is_tracing());
        assert!(cell.flags.get().contains(JcFlags::JC_TRACING_OCCURRED));
    }

    #[test]
    fn test_abort_tracing() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        assert!(matches!(maybe_compile(&ws, 42), HotResult::NotHot));
        match maybe_compile(&ws, 42) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing"),
        }
        abort_too_long_raw(&ws, 42);

        let cell = ws
            .get_cell(
                GreenRefPin::with(&gk(42), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
            )
            .unwrap();
        assert!(!cell.is_tracing());
        assert!(cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE));

        // RPython warmstate.py: a DONT_TRACE_HERE cell with no procedure token
        // still retriggers separate tracing after warming up again.
        assert!(matches!(maybe_compile(&ws, 42), HotResult::NotHot));
        match maybe_compile(&ws, 42) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing due to DONT_TRACE_HERE retrace"),
        }
    }

    #[test]
    fn test_abort_tracing_allows_retry() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        assert!(matches!(maybe_compile(&ws, 42), HotResult::NotHot));
        match maybe_compile(&ws, 42) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing"),
        }
        // Abort without DONT_TRACE_HERE
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(42), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );

        // `maybe_compile_and_run`: a tokenless aborted cell is `cleanup_chain`
        // (was: the cell stayed, so one NotHot then StartTracing). The bucket
        // then recounts from cold (threshold=2).
        assert!(matches!(maybe_compile(&ws, 42), HotResult::NotHot));
        assert!(GreenRefPin::with(&gk(42), |__p, __l| ws.get_cell_for_key(__p, __l)).is_none());
        assert!(matches!(maybe_compile(&ws, 42), HotResult::NotHot));
        match maybe_compile(&ws, 42) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing on retry"),
        }
    }

    #[test]
    fn test_different_green_keys() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        // Key 1: tick 1 (eviction), tick 2 (count=2 < 3)
        assert!(matches!(maybe_compile(&ws, 1), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, 1), HotResult::NotHot));
        // Key 2: tick 1 (eviction)
        assert!(matches!(maybe_compile(&ws, 2), HotResult::NotHot));
        // Key 1: tick 3 -> threshold, starts tracing
        match maybe_compile(&ws, 1) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing for key 1"),
        }
        // Key 2 still not hot (only 2 total ticks: eviction + one more needed)
        assert!(matches!(maybe_compile(&ws, 2), HotResult::NotHot));
    }

    #[test]
    fn test_set_threshold() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        assert_eq!(ws.threshold(), 100);
        ws.set_threshold(50);
        assert_eq!(ws.threshold(), 50);
    }

    #[test]
    fn test_get_compiled() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);
        assert!(
            ws.get_compiled(
                GreenRefPin::with(&gk(42), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
            )
            .is_none()
        );

        let token = JitCellToken::new(0);
        attach_alive(&ws, 42, token);

        let compiled = ws.get_compiled(
            GreenRefPin::with(&gk(42), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        assert!(compiled.is_some());
        assert_eq!(compiled.unwrap().number(), 0);
    }

    #[test]
    fn test_full_lifecycle() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        let key = 0xDEAD;

        // Phase 1: Not hot (need 3 ticks to reach threshold=3)
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));

        // Phase 2: Start tracing (third tick reaches threshold)
        assert!(matches!(maybe_compile(&ws, key), HotResult::StartTracing));

        // Phase 3: Already tracing
        assert!(matches!(maybe_compile(&ws, key), HotResult::AlreadyTracing));

        // Phase 4: Finish tracing, install compiled code
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
        attach_alive(&ws, key, token);

        // Phase 5: Run compiled
        assert!(matches!(maybe_compile(&ws, key), HotResult::RunCompiled));
    }

    #[test]
    fn test_trace_eagerness_default() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        assert_eq!(ws.trace_eagerness(), 200);
    }

    #[test]
    fn test_trace_eagerness_custom() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        ws.set_param_trace_eagerness(10);
        assert_eq!(ws.trace_eagerness(), 10);
    }

    // ── Quasi-immutable invalidation tests ──

    #[test]
    fn test_quasiimmut_invalidate_all() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);
        for green_key in [1, 2, 3] {
            let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
            attach_alive(&ws, green_key, token);
        }

        ws.invalidate_all();

        for green_key in [1, 2, 3] {
            let cell = ws
                .get_cell(
                    GreenRefPin::with(&gk(green_key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                        .expect("cell"),
                )
                .unwrap();
            assert!(resolved_token(&cell).is_invalidated());
        }
    }

    // ── Function threshold tests ──

    #[test]
    fn test_function_threshold_default() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        assert_eq!(ws.function_threshold(), 1619); // PyPy default
    }

    #[test]
    fn test_function_threshold_custom() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        ws.set_function_threshold(10);
        assert_eq!(ws.function_threshold(), 10);
    }

    // ── Trace limit lifecycle tests (RPython: test_tracelimit.py) ──

    #[test]
    fn test_abort_tracing_too_long_sets_dont_trace() {
        let _test_gil = crate::test_gil();
        // When a trace is too long, the meta-interpreter calls
        // abort_tracing(key, true) to prevent future tracing at that location.
        // This mirrors RPython's ABORT_TOO_LONG behavior.
        let ws = WarmEnterState::new(2);
        assert!(matches!(maybe_compile(&ws, 42), HotResult::NotHot));
        match maybe_compile(&ws, 42) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing"),
        }

        // Simulate: recorder.is_too_long() was true, so abort with dont_trace.
        abort_too_long_raw(&ws, 42);

        // The key is now blacklisted.
        let cell = ws
            .get_cell(
                GreenRefPin::with(&gk(42), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
            )
            .unwrap();
        assert!(cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE));
        assert!(!cell.is_tracing());

        // RPython warmstate.py: DONT_TRACE_HERE still allows separate
        // tracing later for keys without a procedure token.
        assert!(matches!(maybe_compile(&ws, 42), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, 42), HotResult::StartTracing));
    }

    #[test]
    fn test_disable_noninlinable_function_blocks_inlining() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);

        // Fresh cell: can_inline_callable returns true by default.
        assert!(ws.can_inline_callable(
            GreenRefPin::with(&gk(42), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
        ));

        // dont_trace_here → JC_DONT_TRACE_HERE flag, can_inline_callable
        // returns false (warmstate.py parity).
        GreenRefPin::with(&gk(42), |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        assert!(!ws.can_inline_callable(
            GreenRefPin::with(&gk(42), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
        ));
    }

    #[test]
    fn typed_disable_blocks_the_same_typed_inline_lookup() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        let key = GreenKey::new(vec![7, 11]);

        assert!(GreenRefPin::with(&key, |__p, __l| ws.can_inline_callable_for_key(__p, __l)));
        GreenRefPin::with(&key, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        assert!(!GreenRefPin::with(&key, |__p, __l| ws.can_inline_callable_for_key(__p, __l)));
    }

    #[test]
    fn test_abort_too_long_then_retry_different_key() {
        let _test_gil = crate::test_gil();
        // Aborting one key's trace as too long should not affect other keys.
        let ws = WarmEnterState::new(2);

        // Key 42: start and abort as too long.
        assert!(matches!(maybe_compile(&ws, 42), HotResult::NotHot));
        match maybe_compile(&ws, 42) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing for key 42"),
        }
        abort_too_long_raw(&ws, 42);

        // Key 99: should still work normally.
        assert!(matches!(maybe_compile(&ws, 99), HotResult::NotHot));
        match maybe_compile(&ws, 99) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing for key 99"),
        }
    }

    #[test]
    fn test_lifecycle_with_trace_abort_and_recompile() {
        let _test_gil = crate::test_gil();
        // Full lifecycle: trace starts, is too long (abort without blacklist),
        // then on retry a shorter trace succeeds and gets compiled.
        let ws = WarmEnterState::new(2);
        let key = 0xCAFE;

        // Phase 1: reach threshold, start tracing.
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        match maybe_compile(&ws, key) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing"),
        }

        // Phase 2: trace is too long, abort without blacklist.
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );

        // Phase 3: `maybe_compile_and_run` drops the tokenless aborted cell
        // (`cleanup_chain`; was: the cell stayed and one NotHot re-armed it),
        // then the bucket recounts from cold.
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        assert!(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.get_cell_for_key(__p, __l)).is_none()
        );
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        match maybe_compile(&ws, key) {
            HotResult::StartTracing => {
                // Phase 4: this time the trace succeeds.
                end_tracing_key(
                    &ws,
                    GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                        .expect("cell"),
                );
                let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
                attach_alive(&ws, key, token);
            }
            _ => panic!("expected StartTracing on retry"),
        }

        // Phase 5: compiled code should be available.
        assert!(matches!(maybe_compile(&ws, key), HotResult::RunCompiled));
    }

    #[test]
    fn test_multiple_aborts_before_success() {
        let _test_gil = crate::test_gil();
        // Mirrors RPython's segmented trace behavior: a location can fail
        // multiple times before eventually compiling.
        // threshold=2 because the first tick always evicts (returns NotHot).
        let ws = WarmEnterState::new(2);
        let key = 0xBEEF;

        // First attempt: tick once (eviction), tick twice (threshold) -> StartTracing.
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        match maybe_compile(&ws, key) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing (attempt 1)"),
        }
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );

        // Second attempt: `maybe_compile_and_run` `cleanup_chain`s the aborted
        // cell (was: the cell stayed, one NotHot then StartTracing), then the
        // bucket recounts from cold.
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        assert!(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.get_cell_for_key(__p, __l)).is_none()
        );
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        match maybe_compile(&ws, key) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing (attempt 2)"),
        }
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );

        // Third attempt: succeeds and gets compiled.
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        assert!(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.get_cell_for_key(__p, __l)).is_none()
        );
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        match maybe_compile(&ws, key) {
            HotResult::StartTracing => {
                end_tracing_key(
                    &ws,
                    GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                        .expect("cell"),
                );
                let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
                attach_alive(&ws, key, token);
            }
            _ => panic!("expected StartTracing (attempt 3)"),
        }
        assert!(matches!(maybe_compile(&ws, key), HotResult::RunCompiled));
    }

    #[test]
    fn test_tracing_occurred_flag_persists_after_abort() {
        let _test_gil = crate::test_gil();
        // The TRACING_OCCURRED flag should remain set even after abort.
        // This mirrors RPython's tracking of whether tracing was ever attempted.
        let ws = WarmEnterState::new(2);
        let key = 42;

        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        match maybe_compile(&ws, key) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing"),
        }

        let cell = ws
            .get_cell(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell"),
            )
            .unwrap();
        assert!(cell.flags.get().contains(JcFlags::JC_TRACING_OCCURRED));

        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );

        let cell = ws
            .get_cell(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell"),
            )
            .unwrap();
        assert!(!cell.is_tracing());
        assert!(
            cell.flags.get().contains(JcFlags::JC_TRACING_OCCURRED),
            "TRACING_OCCURRED should persist after abort"
        );
    }

    // ── MemoryManager (memmgr.py parity) tests ──
    //
    // Ported from rpython/jit/metainterp/test/test_memmgr.py.  Each
    // test creates real `Arc<JitCellToken>` instances since
    // `MemoryManager.alive_loops` keys on token identity per
    // memmgr.py (the looptoken Python object is the dict key
    // upstream).

    fn make_token(number: i64) -> Arc<JitCellToken> {
        Arc::new(JitCellToken::new(number))
    }

    #[test]
    fn test_loop_aging_basic() {
        let _test_gil = crate::test_gil();
        // memmgr.py:_kill_old_loops_now predicate:
        //   0 <= looptoken.generation < current_generation - (max_age - 1)
        // With max_age=3 and a token kept alive at current_generation=1:
        //   after 2 next_generation: cg=3, max_gen=3-2=1, 1<1=false → keep
        //   after 3 next_generation: cg=4, max_gen=4-2=2, 1<2=true  → evict
        let mgr = MemoryManager::new(3);
        let t1 = make_token(1);
        let t2 = make_token(2);

        mgr.keep_loop_alive(&t1);
        mgr.keep_loop_alive(&t2);
        assert_eq!(mgr.alive_count(), 2);

        mgr.next_generation();
        mgr.next_generation();
        assert_eq!(mgr.alive_count(), 2);

        mgr.next_generation();
        assert_eq!(mgr.alive_count(), 0);
    }

    #[test]
    fn test_loop_aging_disabled() {
        let _test_gil = crate::test_gil();
        // memmgr.py:43-44: max_age <= 0 disables eviction.
        let mgr = MemoryManager::new(0);
        let t1 = make_token(1);
        let t2 = make_token(2);

        mgr.keep_loop_alive(&t1);
        mgr.keep_loop_alive(&t2);

        for _ in 0..100 {
            mgr.next_generation();
        }
        assert_eq!(mgr.alive_count(), 2);
    }

    /// Pins the PRODUCTION default, which is upstream's **test** default.
    ///
    /// The tests above prove the memmgr mechanism is a faithful port. What
    /// nothing watched is which mode a real `WarmEnterState` ships in.
    /// `WarmEnterState::new` (the only production constructor — `pyjitpl.rs`
    /// `warm_state: WarmEnterState::new(threshold)`) builds
    /// `MemoryManager::new(0)`, so `next_check == -1` and
    /// `_kill_old_loops_now` is unreachable: `alive_loops` never prunes.
    ///
    /// Upstream splits these two defaults and pyre collapsed them:
    ///
    /// | | `loop_longevity` |
    /// |---|---|
    /// | `rlib/jit.py` PARAMETERS — **production** | **1000** |
    /// | `warmspot.py` `jittify_and_run` — **test harness** | **0** |
    /// | pyre, every path unless `PYRE_JIT` overrides | **0** |
    ///
    /// So this asserts a **divergence**, not a desired value. It is here so
    /// the literal is watched: changing `MemoryManager::new(0)` at the
    /// construction site turns eviction on across the JIT, and that is a
    /// behavioural change (it starts feeding `try_to_free_some_loops`) which
    /// must be measured, not slipped in. If you are here because this test
    /// failed, that is the intended alarm — see default-retirement.
    ///
    /// This governs `alive_loops` (loop TOKENS) only. The `cells` map is a
    /// different population and is NOT bounded by `max_age`; it sheds
    /// entries only through `install_new_cell`'s `should_remove_jitcell`
    /// gate (typed-key eviction). Turning `max_age` on does not bound the cell table.
    ///
    /// `install_new_cell` runs the gate over the whole existing chain at the
    /// bucket on *every* typed install, collision or not — so the gate is
    /// reached routinely, it simply keeps most cells (a token, `TRACING`,
    /// `DONT_TRACE_HERE` without a dead token, or `FORCE_FINISH` all veto
    /// removal). The unbounded-growth conclusion survives; the stated reason
    /// for it does not.
    #[test]
    fn production_warmstate_ships_loop_eviction_disabled() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        assert_eq!(
            ws.memory_manager.next_check(),
            -1,
            "next_check must be -1 (eviction disabled) — memmgr.py:43-44",
        );
        assert_eq!(
            ws.memory_manager.loop_longevity_param(),
            0,
            "production ships loop_longevity=0, upstream's TEST default; \
             rlib/jit.py:594 gives production 1000",
        );
    }

    #[test]
    fn test_loop_aging_refresh() {
        let _test_gil = crate::test_gil();
        // keep_loop_alive resets `looptoken.generation` to
        // `current_generation`, postponing eviction.
        let mgr = MemoryManager::new(3);
        let t1 = make_token(1);
        let t2 = make_token(2);

        mgr.keep_loop_alive(&t1);
        mgr.keep_loop_alive(&t2);

        // Refresh t1 each generation; t2 ages out.
        mgr.next_generation();
        mgr.keep_loop_alive(&t1);
        mgr.next_generation();
        mgr.keep_loop_alive(&t1);
        mgr.next_generation();
        // cg=4, max_gen=2; t1.gen=3 (refreshed), 3<2=false → keep;
        //                  t2.gen=1, 1<2=true → evict.
        assert_eq!(mgr.alive_count(), 1);
        assert!(mgr.contains(&t1));
        assert!(!mgr.contains(&t2));

        // Refreshing t1 each generation keeps it indefinitely.
        for _ in 0..10 {
            mgr.keep_loop_alive(&t1);
            mgr.next_generation();
        }
        assert!(mgr.contains(&t1));
    }

    #[test]
    fn test_loop_aging_mixed() {
        let _test_gil = crate::test_gil();
        // Tokens kept alive at different generations age independently.
        let mgr = MemoryManager::new(2);
        let t1 = make_token(1);
        let t2 = make_token(2);

        mgr.keep_loop_alive(&t1); // t1.gen=1
        mgr.next_generation(); // cg=2, max_gen=2-1=1, t1.gen=1, 1<1=false → keep
        mgr.keep_loop_alive(&t2); // t2.gen=2

        mgr.next_generation(); // cg=3, max_gen=2, t1.gen=1<2=true → evict, t2.gen=2<2=false → keep
        assert_eq!(mgr.alive_count(), 1);
        assert!(!mgr.contains(&t1));
        assert!(mgr.contains(&t2));
    }

    // ── Memmgr deeper coverage (RPython: test_memmgr.py parity) ──

    #[test]
    fn test_evicted_loops_can_be_recompiled() {
        let _test_gil = crate::test_gil();
        // After eviction the same JitCellToken can be re-inserted by a
        // fresh keep_loop_alive (or a freshly compiled token can take
        // its place — RPython gets a brand-new LoopToken object).
        let mgr = MemoryManager::new(2);
        let t1 = make_token(1);

        mgr.keep_loop_alive(&t1); // t1.gen=1
        mgr.next_generation(); // cg=2, max_gen=2-1=1, 1<1=false → keep
        mgr.next_generation(); // cg=3, max_gen=2, 1<2=true → evict
        assert_eq!(mgr.alive_count(), 0);

        // Re-register the same token (or a fresh one).
        mgr.keep_loop_alive(&t1); // t1.gen=3
        assert_eq!(mgr.alive_count(), 1);

        mgr.next_generation(); // cg=4, max_gen=3, 3<3=false → keep
        assert!(mgr.contains(&t1));
        mgr.next_generation(); // cg=5, max_gen=4, 3<4=true → evict
        assert!(!mgr.contains(&t1));
    }

    #[test]
    fn test_generation_does_not_panic_at_high_values() {
        let _test_gil = crate::test_gil();
        // Verify that generation arithmetic survives many advances.
        // RPython uses r_int64; Rust uses i64 with the same wraparound
        // semantics.
        let mgr = MemoryManager::new(3);

        for _ in 0..1000 {
            mgr.next_generation();
        }
        assert_eq!(mgr.current_generation(), 1001);

        let t = make_token(42);
        mgr.keep_loop_alive(&t);
        assert_eq!(mgr.alive_count(), 1);

        mgr.next_generation();
        mgr.next_generation();
        assert!(mgr.contains(&t));
        mgr.next_generation();
        assert!(!mgr.contains(&t));
    }

    #[test]
    fn test_loop_aging_with_warm_state_integration() {
        let _test_gil = crate::test_gil();
        // memmgr cooperates with WarmEnterState: attach a token via
        // `attach_procedure_to_interp` (warmstate.py parity)
        // then mirror it into MemoryManager via keep_loop_alive.
        let ws = WarmEnterState::new(2);
        let mgr = MemoryManager::new(2);
        let key = 0xF00D;

        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        match maybe_compile(&ws, key) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing"),
        }
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        let token = make_token(JitCellToken::NUMBER_UNASSIGNED);
        GreenRefPin::with(&gk(key as i64), |__p, __l| {
            ws.attach_procedure_to_interp_for_key(__p, __l, Arc::clone(&token))
        });
        mgr.keep_loop_alive(&token);

        assert!(matches!(maybe_compile(&ws, key), HotResult::RunCompiled));
        assert_eq!(mgr.alive_count(), 1);

        mgr.next_generation();
        mgr.next_generation();
        assert!(!mgr.contains(&token));

        // Re-install: a fresh compile produces a fresh token; the
        // warmstate cell records the new procedure token, MemoryManager
        // tracks it under its own pointer identity.
        let token2 = make_token(JitCellToken::NUMBER_UNASSIGNED);
        GreenRefPin::with(&gk(key as i64), |__p, __l| {
            ws.attach_procedure_to_interp_for_key(__p, __l, Arc::clone(&token2))
        });
        mgr.keep_loop_alive(&token2);

        assert!(matches!(maybe_compile(&ws, key), HotResult::RunCompiled));
        assert_eq!(mgr.alive_count(), 1);
    }

    #[test]
    fn test_loop_aging_does_not_affect_active_loops() {
        let _test_gil = crate::test_gil();
        // A loop continually kept alive is never evicted, even while
        // peers are aged out.
        let mgr = MemoryManager::new(2);
        let t_active = make_token(1);
        let t_idle_a = make_token(2);
        let t_idle_b = make_token(3);

        mgr.keep_loop_alive(&t_active);
        mgr.keep_loop_alive(&t_idle_a);
        mgr.keep_loop_alive(&t_idle_b);

        for _ in 0..20 {
            mgr.keep_loop_alive(&t_active);
            mgr.next_generation();
            assert!(mgr.contains(&t_active));
        }

        // Idle loops were aged out long ago.
        assert!(!mgr.contains(&t_idle_a));
        assert!(!mgr.contains(&t_idle_b));
    }

    #[test]
    fn test_loop_aging_set_max_age_dynamic() {
        let _test_gil = crate::test_gil();
        // memmgr.py set_max_age — shrinking max_age accelerates
        // eviction of older loops.
        let mgr = MemoryManager::new(10);
        let t = make_token(1);

        mgr.keep_loop_alive(&t); // t.gen=1
        mgr.next_generation(); // cg=2, max_gen=2-9=-7 → keep

        // Shrink max_age — next sweep evicts t.
        mgr.set_max_age(1, 0);
        mgr.next_generation(); // cg=3, max_gen=3-0=3, 1<3 → evict
        assert!(!mgr.contains(&t));
    }

    #[test]
    fn test_loop_aging_interleaved_register_and_evict() {
        let _test_gil = crate::test_gil();
        // Mirrors RPython's test_basic_3: tokens registered at different
        // generations, even-indexed kept alive each step.  After the
        // loop, even-indexed tokens are alive; old odd-indexed ones
        // (registered ≥ max_age generations ago and never refreshed)
        // are evicted.
        let mgr = MemoryManager::new(4);
        let mut tokens: Vec<Arc<JitCellToken>> = Vec::new();

        for i in 0..10u64 {
            let t = make_token(i as i64);
            mgr.keep_loop_alive(&t);
            tokens.push(t);
            mgr.next_generation();

            // Refresh even-indexed tokens.
            for j in (0..=i).step_by(2) {
                mgr.keep_loop_alive(&tokens[j as usize]);
            }
        }

        for (i, t) in tokens.iter().enumerate() {
            let is_alive = mgr.contains(t);
            if i % 2 == 0 {
                assert!(is_alive, "even-indexed token {} should be alive", i);
            } else if i < 6 {
                // Odd tokens registered early enough are evicted.
                // Token i registered at cg=i+1; cg now ~11; max_gen=11-3=8.
                // For i < 6: t.gen=i+1 < 8 → evict.
                assert!(!is_alive, "odd token {} should be evicted", i);
            }
        }
    }

    #[test]
    fn test_abort_tracing_retry_with_lower_threshold() {
        let _test_gil = crate::test_gil();
        // Simulates the scenario where a trace is too long, the location
        // is aborted (without blacklisting), and on retry the WarmEnterState
        // has a lower threshold so it starts tracing sooner.
        let ws = WarmEnterState::new(5);
        let key = 0xABCD;

        // Reach threshold=5, start tracing
        for _ in 0..4 {
            assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        }
        match maybe_compile(&ws, key) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing at threshold 5"),
        }

        // Abort without blacklisting
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );

        // Lower threshold for retry
        ws.set_threshold(2);

        // `maybe_compile_and_run` drops the tokenless aborted cell
        // (`cleanup_chain`; was: the cell stayed, so the first is NotHot).
        // Threshold 2 then needs two fresh ticks.
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        assert!(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.get_cell_for_key(__p, __l)).is_none()
        );
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        match maybe_compile(&ws, key) {
            HotResult::StartTracing => {
                end_tracing_key(
                    &ws,
                    GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                        .expect("cell"),
                );
                let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
                attach_alive(&ws, key, token);
            }
            _ => panic!("expected StartTracing with lower threshold"),
        }
        assert!(matches!(maybe_compile(&ws, key), HotResult::RunCompiled));
    }

    #[test]
    fn test_force_start_tracing_bypasses_counter() {
        let _test_gil = crate::test_gil();
        // force_start_tracing is used for function-entry tracing where
        // the caller already decided to trace. It should work regardless
        // of the counter state.
        let ws = WarmEnterState::new(100); // very high threshold
        let key = gk(42);

        // Without any ticks, force_start_tracing should start tracing
        match GreenRefPin::with(&key, |__p, __l| force_start_for_key(&ws, __p, __l)) {
            HotResult::StartTracing => {}
            _ => panic!("force_start_tracing should start tracing immediately"),
        }

        // The cell should be in TRACING state
        let cell = ws
            .get_cell(GreenRefPin::with(&key, |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"))
            .unwrap();
        assert!(cell.is_tracing());

        // One thread traces from a cell at a time.
        match GreenRefPin::with(&key, |__p, __l| force_start_for_key(&ws, __p, __l)) {
            HotResult::AlreadyTracing => {}
            _ => panic!("a second start finds the cell marked"),
        }
    }

    /// Another thread can remove the cell the decision matched before the
    /// commit (`warmstate.py bound_reached(hash, cell, *args)`). The commit
    /// then marks the cell that is filed for the same greens, never the
    /// removed one or a neighbour in the bucket.
    #[test]
    fn commit_marks_the_filed_cell_when_the_matched_one_was_removed() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        let key = GreenKey::new(vec![0xA11, 0xB22]);
        let hash = key.get_uhash();
        GreenRefPin::with(&key, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        let matched = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("decision cell");

        let usurper = Arc::new({
            let other = GreenKey::new(vec![0xC33, 0xD44]);
            let pin = GreenRefPin::pin_slices(&other.values, &other.types);
            let mut live = GreenKey::from_greenargs(&other.values, &other.types);
            BaseJitCell::new_for_driver_with_greens(0, &pin, &mut live)
        });
        ws.counter
            .install_new_cell(hash, Some(Arc::clone(&usurper)));
        let head = ws.lookup_chain(hash).expect("new head");
        assert!(
            !head.comparekey(&key.values, &key.types),
            "fixture: the head is no longer the decision cell"
        );

        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.force_start_tracing_for_key(
                &ResolvedJitCell::matched(Arc::clone(&matched), hash),
                __p,
                __l,
                &[]
            )),
            HotResult::StartTracing
        ));
        assert!(!matched.is_tracing(), "no lookup reaches the removed cell");
        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
                .is_some_and(|cell| cell.is_tracing()),
            "commit marks the cell filed for these greens"
        );
        assert!(
            !usurper.is_tracing(),
            "a neighbour in the bucket is not the bound_reached cell"
        );
    }

    /// `warmstate.py bound_reached` steps 4-5 do not re-admit: compiled and
    /// `JC_DONT_TRACE_HERE` cells still start. A cell another thread marked
    /// after the decision does not.
    #[test]
    fn commit_starts_compiled_and_dont_trace_cells_but_not_a_traced_one() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        let key = GreenKey::new(vec![0xE01, 0xE02]);
        let token = attach_alive_for_key(&ws, &key, token_with_compiled_code());
        let _ = token;
        let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("compiled cell");
        let hash = key.get_uhash();
        assert!(
            matches!(
                GreenRefPin::with(&key, |__p, __l| ws.force_start_tracing_for_key(
                    &ResolvedJitCell::matched(Arc::clone(&cell), hash),
                    __p,
                    __l,
                    &[]
                )),
                HotResult::StartTracing
            ),
            "a compiled cell is still marked"
        );
        assert!(
            matches!(
                GreenRefPin::with(&key, |__p, __l| ws.force_start_tracing_for_key(
                    &ResolvedJitCell::matched(Arc::clone(&cell), hash),
                    __p,
                    __l,
                    &[]
                )),
                HotResult::AlreadyTracing
            ),
            "one thread traces from a cell at a time"
        );

        let ws = WarmEnterState::new(3);
        let key = GreenKey::new(vec![0xE03, 0xE04]);
        attach_alive_for_key(&ws, &key, token_with_compiled_code());
        GreenRefPin::with(&key, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("dont-trace cell");
        assert!(cell.has_seen_a_procedure_token());
        assert!(
            matches!(
                GreenRefPin::with(&key, |__p, __l| ws.force_start_tracing_for_key(
                    &ResolvedJitCell::matched(Arc::clone(&cell), key.get_uhash()),
                    __p,
                    __l,
                    &[]
                )),
                HotResult::StartTracing
            ),
            "JC_DONT_TRACE_HERE with a seen token is still marked"
        );
    }

    /// `JitCounter.tick` resets when it fires; a `JC_DONT_TRACE_HERE` start
    /// with no tick does not (`warmstate.py bound_reached` has no reset).
    #[test]
    fn dont_trace_start_leaves_the_counter_and_a_firing_tick_resets() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![0xD17, 0xD18]);
        let hash = key.get_uhash();
        assert!(!ws.counter.tick(hash, 0.4));
        assert!(
            ws.counter.would_tick_fire(hash, 0.7),
            "fixture: a later increment would fire"
        );

        GreenRefPin::with(&key, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("dont-trace cell");
        assert!(!cell.flags.get().contains(JcFlags::JC_TRACING_OCCURRED));
        assert!(matches!(
            GreenRefPin::with(&key, |p, l| ws.maybe_compile_decision_with_key(p, l, &[])),
            HotResult::StartTracing
        ));
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.force_start_tracing_for_key(
                &ResolvedJitCell::matched(Arc::clone(&cell), hash),
                __p,
                __l,
                &[]
            )),
            HotResult::StartTracing
        ));
        assert!(
            ws.counter.would_tick_fire(hash, 0.7),
            "a JC_DONT_TRACE_HERE start does not reset the slot"
        );

        assert!(ws.counter.tick(hash, 0.7), "a firing tick resets");
        assert!(
            !ws.counter.would_tick_fire(hash, 0.7),
            "after tick fires the slot is reset"
        );
    }

    // ── BaseJitCell state machine tests ──

    #[test]
    fn test_jitcell_state_transitions() {
        let _test_gil = crate::test_gil();
        // Full lifecycle: NotHot → Tracing → Compiled → Invalidated
        let ws = WarmEnterState::new(2);
        let key = 0xA1;

        // Initially no cell → NotHot
        assert_eq!(
            ws.get_cell_state(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            ),
            BaseJitCellState::NotHot
        );

        // Tick to threshold → Tracing
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        match maybe_compile(&ws, key) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing"),
        }
        assert_eq!(
            ws.get_cell_state(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            ),
            BaseJitCellState::Tracing
        );

        // Finish tracing and install → Compiled
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
        attach_alive(&ws, key, token);
        assert_eq!(
            ws.get_cell_state(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            ),
            BaseJitCellState::Compiled
        );

        // Invalidate via transition_cell → Invalidated
        ws.transition_cell(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
            BaseJitCellState::Invalidated,
        );
        assert_eq!(
            ws.get_cell_state(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            ),
            BaseJitCellState::Invalidated
        );

        // The loop_token's invalidated flag should be set
        let cell = ws
            .get_cell(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell"),
            )
            .unwrap();
        assert!(resolved_token(&cell).is_invalidated());
        assert!(cell.has_seen_a_procedure_token());
    }

    #[test]
    fn test_procedure_token_ownership() {
        let _test_gil = crate::test_gil();
        // Compiled cell owns a token; invalidation revokes ownership.
        let ws = WarmEnterState::new(2);
        let key = 0xB2;

        // Compile a loop
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        match maybe_compile(&ws, key) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing"),
        }
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
        attach_alive(&ws, key, token);

        // Cell owns the token
        let cell = ws
            .get_cell(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell"),
            )
            .unwrap();
        assert!(cell.get_procedure_token().is_some());
        assert!(cell.has_seen_a_procedure_token());

        // Invalidate via quasiimmut
        let cell_key =
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell");
        invalidate_token_of(&ws, cell_key);

        // Token ownership revoked (state is Invalidated); the weak slot
        // still records that a procedure token existed.
        let cell = ws
            .get_cell(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell"),
            )
            .unwrap();
        assert_eq!(cell.derived_state(), BaseJitCellState::Invalidated);
        // get_procedure_token returns None because the token is invalidated
        assert!(cell.get_procedure_token().is_none());
        // But we still know a token existed
        assert!(cell.has_seen_a_procedure_token());
    }

    #[test]
    fn test_set_param_threshold() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        assert_eq!(ws.threshold(), 100);

        ws.set_param("threshold", 42);
        assert_eq!(ws.threshold(), 42);

        ws.set_param("trace_limit", 5000);
        assert_eq!(ws.trace_limit(), 5000);

        ws.set_param("trace_eagerness", 10);
        assert_eq!(ws.trace_eagerness(), 10);

        ws.set_param("function_threshold", 8);
        assert_eq!(ws.function_threshold(), 8);

        ws.set_param("max_inline_depth", 15);
        assert_eq!(ws.max_inline_depth(), 15);

        // Unknown param is ignored
        ws.set_param("nonexistent", 999);
    }

    #[test]
    fn test_get_stats() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);

        // Initially empty
        let stats = ws.get_stats();
        assert_eq!(stats.num_cells, 0);
        assert_eq!(stats.num_compiled, 0);

        // Start tracing two keys
        assert!(matches!(maybe_compile(&ws, 1), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, 1), HotResult::StartTracing));
        assert!(matches!(maybe_compile(&ws, 2), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, 2), HotResult::StartTracing));

        let stats = ws.get_stats();
        assert_eq!(stats.num_cells, 2);
        assert_eq!(stats.num_tracing, 2);

        // Compile key 1
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(1), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
        attach_alive(&ws, 1, token);

        let stats = ws.get_stats();
        assert_eq!(stats.num_compiled, 1);
        assert_eq!(stats.num_tracing, 1);

        // Abort key 2 with dont_trace
        abort_too_long_raw(&ws, 2);

        let stats = ws.get_stats();
        assert_eq!(stats.num_compiled, 1);
        assert_eq!(stats.num_tracing, 0);
        assert_eq!(stats.num_disable_noninlinable_function, 1);

        // Invalidate key 1
        ws.transition_cell(
            GreenRefPin::with(&gk(1), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
            BaseJitCellState::Invalidated,
        );

        let stats = ws.get_stats();
        assert_eq!(stats.num_compiled, 0);
        assert_eq!(stats.num_invalidated, 1);
        assert_eq!(stats.num_disable_noninlinable_function, 1);
        assert_eq!(stats.num_cells, 2);
    }

    #[test]
    fn test_jitcell_state_disable_noninlinable_function() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        let key = 0xC3;

        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        match maybe_compile(&ws, key) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing"),
        }

        // Abort with DONT_TRACE_HERE → the cell carries the flag
        abort_too_long_raw(&ws, key as i64);
        assert!(
            ws.get_cell(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            )
            .unwrap()
            .flags
            .get()
            .contains(JcFlags::JC_DONT_TRACE_HERE)
        );

        // Future calls return NotHot
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));

        // Can manually reset to NotHot
        ws.transition_cell(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
            BaseJitCellState::NotHot,
        );
        assert_eq!(
            ws.get_cell_state(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            ),
            BaseJitCellState::NotHot
        );
        // DONT_TRACE_HERE flag should be cleared
        let cell = ws
            .get_cell(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell"),
            )
            .unwrap();
        assert!(!cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE));
    }

    /// `warmstate.py maybe_compile_and_run`: `JC_DONT_TRACE_HERE` with no
    /// token and no `JC_TRACING_OCCURRED` traces immediately (`tick = True`).
    /// Threshold 100 would stay cold if the door only counted.
    #[test]
    fn a_disabled_never_traced_cell_retries_immediately() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = 0xD017u64;
        GreenRefPin::with(&gk(key as i64), |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        assert!(matches!(maybe_compile(&ws, key), HotResult::StartTracing));
    }

    /// A frontend coverage decline happens before upstream enters
    /// `MetaInterp._interpret`, so it cannot raise `SwitchToBlackhole` or
    /// contribute to `aborted_tracing`.
    #[test]
    fn a_pretrace_decline_leaves_no_dont_trace_here() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        let key = GreenKey::new(vec![0xDEC11E]);
        let hash = key.get_uhash();

        for _ in 0..6 {
            GreenRefPin::with(&key, |__p, __l| ws.mark_as_being_traced_for_key(__p, __l));
            end_tracing_key(&ws, hash);
        }

        let cell = GreenRefPin::with(&key, |__p, __l| ws.get_cell_for_key(__p, __l))
            .expect("decline keeps the warm-state cell");
        assert_eq!(cell.derived_state(), BaseJitCellState::NotHot);
        assert!(!cell.flags.get().contains(JcFlags::JC_TRACING));
        assert!(!cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE));
        assert!(GreenRefPin::with(&key, |__p, __l| ws.can_inline_callable_for_key(__p, __l)));
    }

    #[test]
    fn test_tracing_generation_increments() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        let gen0 = ws.tracing_generation();
        assert_eq!(gen0, 0);

        // Start tracing key 1 → generation 1
        assert!(matches!(maybe_compile(&ws, 1), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, 1), HotResult::StartTracing));
        assert_eq!(ws.tracing_generation(), 1);

        let cell = ws
            .get_cell(
                GreenRefPin::with(&gk(1), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
            )
            .unwrap();
        assert_eq!(cell.tracing_generation.load(Ordering::Relaxed), 1);

        // Start tracing key 2 → generation 2
        assert!(matches!(maybe_compile(&ws, 2), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, 2), HotResult::StartTracing));
        assert_eq!(ws.tracing_generation(), 2);

        let cell = ws
            .get_cell(
                GreenRefPin::with(&gk(2), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
            )
            .unwrap();
        assert_eq!(cell.tracing_generation.load(Ordering::Relaxed), 2);
    }

    /// Slot 66 fires only for a cell whose `JC_TRACING` outlived the session
    /// that set it; slot 65 also counts a decline taken while a trace is
    /// running.
    ///
    /// This test calls `should_trace_function_entry` DIRECTLY, so it can
    /// reach the gate mid-trace. Production cannot: the one production caller
    /// guards on `!driver.is_tracing()`, so there every 65 is already a leak
    /// and 66 only says how old. Do not read this test as evidence that a
    /// production 65 is healthy — see the slot legend in `lib.rs`.
    ///
    /// Deltas are asserted as lower bounds because `MC_DIAG` is a process-wide
    /// static — a concurrent test bumping the same slot can only inflate them.
    #[test]
    fn stale_tracing_generation_is_counted_apart_from_a_live_trace() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        let key_a = GreenKey::new(vec![0xA]);

        // Cell A is marked as being traced under the current generation.
        GreenRefPin::with(&key_a, |__p, __l| ws.mark_as_being_traced_for_key(__p, __l));
        let cell = GreenRefPin::with(&key_a, |__p, __l| ws.get_cell_for_key(__p, __l))
            .expect("mark_as_being_traced_for_key installs it");
        assert!(cell.is_tracing(), "fixture: A carries JC_TRACING");
        assert_eq!(
            cell.tracing_generation.load(Ordering::Relaxed),
            ws.tracing_generation(),
            "fixture: A's generation is the live one, so it is NOT stale yet"
        );

        // While A's trace is still the live one, the decline is the healthy
        // case: 65 moves, 66 must not.
        let live_65 = crate::mc_diag(65);
        let live_66 = crate::mc_diag(66);
        assert!(!GreenRefPin::with(&key_a, |__p, __l| ws
            .should_trace_function_entry_for_key(__p, __l)));
        assert!(
            crate::mc_diag(65) > live_65,
            "a decline on the tracing term bumps 65"
        );
        assert_eq!(
            crate::mc_diag(66),
            live_66,
            "a LIVE trace must not read as stale — this is what 65 alone cannot say"
        );

        // Starting a trace on another key supersedes A's session without
        // clearing A's flag: only start_tracing_cell increments the generation.
        assert!(matches!(maybe_compile(&ws, 0xB), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, 0xB), HotResult::StartTracing));
        let cell = GreenRefPin::with(&key_a, |__p, __l| ws.get_cell_for_key(__p, __l))
            .expect("A is still installed");
        assert!(cell.is_tracing(), "fixture: A's flag was never cleared");
        assert!(
            cell.tracing_generation.load(Ordering::Relaxed) < ws.tracing_generation(),
            "fixture: A's session has been superseded"
        );

        let stale_66 = crate::mc_diag(66);
        assert!(!GreenRefPin::with(&key_a, |__p, __l| ws
            .should_trace_function_entry_for_key(__p, __l)));
        assert!(
            crate::mc_diag(66) > stale_66,
            "a stale JC_TRACING at this gate is what slot 66 reports"
        );
    }

    /// The set/clear pair for `JC_TRACING` agrees on the one cell a green
    /// key owns. `mark_as_being_traced_for_key` writes that cell;
    /// `bound_reached` `finally` on that cell object clears it.
    #[test]
    fn a_typed_clear_reaches_the_cell_a_typed_mark_wrote() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![100, 200]);
        let hash = key.get_uhash();

        GreenRefPin::with(&key, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });

        GreenRefPin::with(&key, |__p, __l| ws.mark_as_being_traced_for_key(__p, __l));
        assert_eq!(ws.get_stats().num_cells, 1, "one green key, one cell");
        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
                .expect("the cell exists")
                .is_tracing(),
        );
        assert!(
            ws.get_cell(hash).expect("the cell").is_tracing(),
            "the hash key and the typed key name one cell",
        );

        end_tracing_key(&ws, hash);
        assert!(
            !GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
                .expect("the cell exists")
                .is_tracing(),
            "clearing the hash key clears the one cell",
        );
    }

    #[test]
    fn test_jitcell_should_remove() {
        let _test_gil = crate::test_gil();
        // A freshly created cell with no token and no flags should be removable
        let cell = {
            let _zbh_pin = GreenRefPin::pin_slices(&[], &[]);
            let mut _zbh_live = GreenKey::from_greenargs(&[], &[]);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        assert!(cell.should_remove_jitcell());

        // A cell that is tracing should NOT be removable
        let cell = {
            let _zbh_pin = GreenRefPin::pin_slices(&[], &[]);
            let mut _zbh_live = GreenKey::from_greenargs(&[], &[]);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        cell.flags.insert(JcFlags::JC_TRACING);
        assert!(!cell.should_remove_jitcell());

        // A cell with DONT_TRACE_HERE but no token history is removable
        let cell = {
            let _zbh_pin = GreenRefPin::pin_slices(&[], &[]);
            let mut _zbh_live = GreenKey::from_greenargs(&[], &[]);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        cell.flags.insert(JcFlags::JC_DONT_TRACE_HERE);
        assert!(!cell.should_remove_jitcell()); // has_seen_a_procedure_token is false

        // warmstate.py — a `JC_DONT_TRACE_HERE` cell that HAD a
        // procedure token and no longer has one is removable ("i.e. dead
        // weakref"). The state is built by letting the token die, not by
        // stamping a number: `has_seen_a_procedure_token` reads the weakref
        // slot (warmstate.py), which is what the arm below is a
        // reading of.
        let cell = {
            let _zbh_pin = GreenRefPin::pin_slices(&[], &[]);
            let mut _zbh_live = GreenKey::from_greenargs(&[], &[]);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        cell.flags.insert(JcFlags::JC_DONT_TRACE_HERE);
        {
            let token = Arc::new(JitCellToken::new(42));
            cell.set_procedure_token(Arc::clone(&token), false);
            assert!(
                !cell.should_remove_jitcell(),
                "a live procedure token pins the cell (warmstate.py:213-214)"
            );
        }
        // `token` dropped — `MemoryManager` is the only other owner and this
        // cell was never registered, so nothing holds it now.
        assert!(
            cell.get_procedure_token().is_none(),
            "the weakref no longer upgrades"
        );
        assert!(
            cell.has_seen_a_procedure_token(),
            "but the SLOT is still set, which is what distinguishes \
             'had one and lost it' from 'never had one'"
        );
        assert!(cell.should_remove_jitcell());

        // warmstate.py:222-225: FORCE_FINISH must NOT be removed
        let cell = {
            let _zbh_pin = GreenRefPin::pin_slices(&[], &[]);
            let mut _zbh_live = GreenKey::from_greenargs(&[], &[]);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        cell.flags.insert(JcFlags::JC_FORCE_FINISH);
        assert!(!cell.should_remove_jitcell());
    }

    #[test]
    fn test_gc_cells() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);

        // Create some cells in various states
        // Key 1: compiled (should NOT be removed)
        assert!(matches!(maybe_compile(&ws, 1), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, 1), HotResult::StartTracing));
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(1), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
        attach_alive(&ws, 1, token);

        // Key 2: tracing (should NOT be removed)
        assert!(matches!(maybe_compile(&ws, 2), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, 2), HotResult::StartTracing));

        // Key 3: aborted without dont_trace → NotHot, removable
        assert!(matches!(maybe_compile(&ws, 3), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, 3), HotResult::StartTracing));
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(3), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );

        assert_eq!(ws.get_stats().num_cells, 3);
        let removed = ws.gc_cells();
        assert_eq!(removed, 1); // key 3 removed
        assert_eq!(ws.get_stats().num_cells, 2);
        assert!(
            ws.get_cell(
                GreenRefPin::with(&gk(1), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
            )
            .is_some()
        );
        assert!(
            ws.get_cell(
                GreenRefPin::with(&gk(2), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
            )
            .is_some()
        );
        assert!(
            ws.get_cell(
                GreenRefPin::with(&gk(3), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
            )
            .is_none()
        );
    }

    #[test]
    fn test_invalidated_cell_allows_recompilation() {
        let _test_gil = crate::test_gil();
        // After invalidation, transitioning back to NotHot allows recompilation.
        let ws = WarmEnterState::new(2);
        let key = 0xD4;

        // Compile
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, key), HotResult::StartTracing));
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
        attach_alive(&ws, key, token);
        assert_eq!(
            ws.get_cell_state(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            ),
            BaseJitCellState::Compiled
        );

        // Invalidate
        ws.transition_cell(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
            BaseJitCellState::Invalidated,
        );
        assert_eq!(
            ws.get_cell_state(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            ),
            BaseJitCellState::Invalidated
        );

        // Reset to NotHot and recompile
        ws.transition_cell(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
            BaseJitCellState::NotHot,
        );
        let token2 = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
        attach_alive(&ws, key, token2);
        assert_eq!(
            ws.get_cell_state(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            ),
            BaseJitCellState::Compiled
        );
        assert!(matches!(maybe_compile(&ws, key), HotResult::RunCompiled));
    }

    #[test]
    fn test_get_param() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        assert_eq!(ws.get_param("threshold"), Some(100));
        assert_eq!(ws.get_param("vectorize"), Some(0));
        assert_eq!(ws.get_param("unknown_param"), None);
    }

    #[test]
    fn test_param_names() {
        let _test_gil = crate::test_gil();
        let names = WarmEnterState::param_names();
        assert!(names.contains(&"threshold"));
        assert!(names.contains(&"trace_limit"));
        assert!(names.contains(&"vectorize"));
        assert!(names.len() >= 10);
    }

    #[test]
    fn test_quasiimmut_dependency_lifecycle() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        let key = 0xF00D;

        // Compile a loop
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, key), HotResult::StartTracing));
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
        attach_alive(&ws, key, token);

        // Register quasi-immutable dependency
        let cell_key =
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell");

        // Invalidate
        invalidate_token_of(&ws, cell_key);

        // Loop should now be invalidated state
        assert_eq!(
            ws.get_cell_state(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            ),
            BaseJitCellState::Invalidated
        );
    }

    #[test]
    fn test_quasiimmut_invalidated_cell_rearms_hot_counter() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        let key = 0xD00D;

        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, key), HotResult::StartTracing));
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
        attach_alive(&ws, key, token);
        let cell_key =
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell");

        invalidate_token_of(&ws, cell_key);
        assert_eq!(
            ws.get_cell_state(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            ),
            BaseJitCellState::Invalidated
        );

        // warmstate.py:483-500: the next entry removes the invalidated
        // token cell and resets the counter; following entries count fresh.
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        assert!(
            ws.get_cell(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            )
            .is_none()
        );
        assert!(matches!(maybe_compile(&ws, key), HotResult::NotHot));
        assert!(matches!(maybe_compile(&ws, key), HotResult::StartTracing));
    }

    #[test]
    fn tick_empty_chain_is_the_counter_tick_on_an_unoccupied_hash() {
        let _test_gil = crate::test_gil();
        // warmstate.py:465-469: no cell → `jitcounter.tick(hash, increment)`.
        // Threshold 2 fires on the second add (compute_threshold(2) ≈ 0.5).
        let ws = WarmEnterState::new(2);
        let hash = 0xA11C_u64;
        assert!(ws.lookup_chain(hash).is_none());
        assert!(!ws.tick_empty_chain(hash));
        assert!(ws.lookup_chain(hash).is_none());
        assert!(ws.tick_empty_chain(hash));
        assert!(ws.lookup_chain(hash).is_none());
    }

    #[test]
    fn back_edge_step_rearms_after_quasiimmut_invalidation() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        let key = 0xD00E;

        assert!(!matches!(
            back_edge_step_for_key(&ws, &gk(key as i64)),
            HotResult::StartTracing
        ));
        assert!(matches!(
            back_edge_step_for_key(&ws, &gk(key as i64)),
            HotResult::StartTracing
        ));
        GreenRefPin::with(&gk(key as i64), |__p, __l| {
            force_start_for_key(&ws, __p, __l)
        });
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
        attach_alive(&ws, key, token);
        let cell_key =
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell");

        invalidate_token_of(&ws, cell_key);
        assert_eq!(
            ws.get_cell_state(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            ),
            BaseJitCellState::Invalidated
        );

        assert!(!matches!(
            back_edge_step_for_key(&ws, &gk(key as i64)),
            HotResult::StartTracing
        ));
        assert!(
            ws.get_cell(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            )
            .is_none()
        );
        assert!(!matches!(
            back_edge_step_for_key(&ws, &gk(key as i64)),
            HotResult::StartTracing
        ));
        assert!(matches!(
            back_edge_step_for_key(&ws, &gk(key as i64)),
            HotResult::StartTracing
        ));
    }

    #[test]
    fn test_function_entry_rearms_after_quasiimmut_invalidation() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        ws.set_function_threshold(2);
        let key = 0xD00F;

        assert!(!ws.should_trace_function_entry(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
        ));
        assert!(ws.should_trace_function_entry(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
        ));
        GreenRefPin::with(&gk(key as i64), |__p, __l| {
            force_start_for_key(&ws, __p, __l)
        });
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
        attach_alive(&ws, key, token);
        let cell_key =
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell");

        invalidate_token_of(&ws, cell_key);
        assert_eq!(
            ws.get_cell_state(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            ),
            BaseJitCellState::Invalidated
        );

        assert!(!ws.should_trace_function_entry(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
        ));
        assert!(
            ws.get_cell(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            )
            .is_none()
        );
        assert!(!ws.should_trace_function_entry(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
        ));
        assert!(ws.should_trace_function_entry(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
        ));
    }

    /// `warmstate.py maybe_compile_and_run`: a dead procedure token
    /// (`get_procedure_token() is None` after `has_seen_a_procedure_token`)
    /// is `cleanup_chain`.
    #[test]
    fn function_entry_cleans_up_a_dead_token() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        ws.set_function_threshold(2);
        let key = 0xD010;

        assert!(!ws.should_trace_function_entry(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
        ));
        assert!(ws.should_trace_function_entry(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
        ));
        GreenRefPin::with(&gk(key as i64), |__p, __l| {
            force_start_for_key(&ws, __p, __l)
        });
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        let token = JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED);
        attach_alive(&ws, key, token);
        let cell_key =
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell");

        invalidate_token_of(&ws, cell_key);
        assert_eq!(
            ws.get_cell_state(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            ),
            BaseJitCellState::Invalidated
        );

        assert!(!ws.should_trace_function_entry(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
        ));
        assert!(
            ws.get_cell(
                GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("cell")
            )
            .is_none(),
            "a dead token must reach cleanup_chain"
        );
        assert!(!ws.should_trace_function_entry(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
        ));
        assert!(ws.should_trace_function_entry(
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
        ));
    }

    /// The three answers [`WarmEnterState::function_entry_step`] gives.
    ///
    /// `warmstate.py maybe_compile_and_run` ticks a miss, then enters on
    /// `cell.get_procedure_token()` once that cell holds a live token.
    #[test]
    fn function_entry_step_answers_the_whole_door_from_one_walk() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        ws.set_function_threshold(2);
        let key = 0xD011;
        let miss = ResolvedJitCell::miss(gk(key as i64).get_uhash());

        // Cold, no trace running: the counter gate, unchanged.
        assert!(matches!(
            ws.function_entry_step(miss.clone(), None, &[]),
            FunctionEntryStep::NotHot
        ));
        assert!(matches!(
            ws.function_entry_step(miss, None, &[]),
            FunctionEntryStep::Proceed
        ));

        GreenRefPin::with(&gk(key as i64), |__p, __l| {
            force_start_for_key(&ws, __p, __l)
        });
        end_tracing_key(
            &ws,
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
        );
        let token = token_with_compiled_code();
        attach_alive(&ws, key, token);
        let cell_key =
            GreenRefPin::with(&gk(key as i64), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell");

        assert!(matches!(
            ws.function_entry_step(fe_resolved(&ws, cell_key), None, &[]),
            FunctionEntryStep::RunCompiled(_)
        ));
        assert!(matches!(
            ws.function_entry_step(fe_resolved(&ws, cell_key), None, &[]),
            FunctionEntryStep::RunCompiled(_)
        ));
    }

    /// `warmstate.py maybe_compile_and_run`: only the cell with `JC_TRACING`
    /// returns early. A sibling key still ticks toward `bound_reached`.
    #[test]
    fn function_entry_step_ticks_a_sibling_while_another_cell_is_tracing() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);
        ws.set_function_threshold(1);
        let tracing_key = 0xD011;
        let sibling = 0xD012;
        assert!(matches!(
            maybe_compile(&ws, tracing_key),
            HotResult::StartTracing
        ));
        assert!(
            GreenRefPin::with(&gk(tracing_key as i64), |__p, __l| ws
                .get_cell_for_key(__p, __l))
            .is_some_and(|c| c.is_tracing())
        );
        let tracing_cell = GreenRefPin::with(&gk(tracing_key as i64), |__p, __l| {
            ws.cell_key_for(__p, __l)
        })
        .expect("cell");
        assert!(matches!(
            ws.function_entry_step(fe_resolved(&ws, tracing_cell), None, &[]),
            FunctionEntryStep::NotHot
        ));
        assert!(matches!(
            ws.function_entry_step(
                ResolvedJitCell::miss(gk(sibling as i64).get_uhash()),
                None,
                &[],
            ),
            FunctionEntryStep::Proceed
        ));
    }

    /// Two green keys share `get_uhash()`. The first occupies the bucket with
    /// `cell_key == hash` and a compiled token. The second misses `comparekey`.
    /// `warmstate.py maybe_compile_and_run` ticks that miss (`cell is None`);
    /// it does not run the first cell's token.
    #[test]
    fn function_entry_miss_does_not_run_a_foreign_cells_token() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        ws.set_function_threshold(2);
        let head = GreenKey::new(vec![2100, 2200]);
        let miss = GreenKey::new(vec![2300, colliding_last_green(&head, 2300)]);
        let hash = head.get_uhash();
        assert_eq!(
            miss.get_uhash(),
            hash,
            "fixture: the two keys must share get_uhash()",
        );
        assert_ne!(head, miss, "fixture: and they must be different keys");

        GreenRefPin::with(&head, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        let token = token_with_compiled_code();
        attach_alive_for_key(&ws, &head, token);

        let old_key = ws.resolve_cell_key_with_greenargs(hash, &miss.values, &miss.types);
        assert_eq!(
            old_key, hash,
            "the miss used to stand in as the head cell's key"
        );
        assert!(
            ws.cell_by_key(old_key)
                .is_some_and(|c| c.get_procedure_token().is_some()),
            "fixture: looking the miss up as a cell key finds the head token"
        );

        let resolved = ws.resolve_jit_cell(hash, &miss.values, &miss.types);
        assert!(
            resolved.cell.is_none(),
            "the comparekey walk reports no cell"
        );
        assert_eq!(resolved.hash, hash);

        assert!(
            matches!(
                ws.function_entry_step(resolved.clone(), None, &[]),
                FunctionEntryStep::NotHot
            ),
            "a miss ticks rather than entering the foreign token"
        );
        assert!(
            matches!(
                ws.function_entry_step(resolved, None, &[]),
                FunctionEntryStep::Proceed
            ),
            "the second miss fires the function-entry counter"
        );
        assert!(
            GreenRefPin::with(&head, |__p, __l| ws.get_procedure_token_for_key(__p, __l)).is_some(),
            "the head cell still holds its compiled token"
        );
    }

    /// A miss whose `get_uhash` equals a tracing occupant's `cell_key` ticks.
    /// `cell_is_tracing(hash)` would read the occupant; the decision does not.
    #[test]
    fn back_edge_miss_does_not_inherit_a_tracing_occupants_flag() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);
        let occupant = GreenKey::new(vec![2100, 2200]);
        let miss = GreenKey::new(vec![2300, colliding_last_green(&occupant, 2300)]);
        let hash = occupant.get_uhash();
        assert_eq!(
            miss.get_uhash(),
            hash,
            "fixture: the two keys must share get_uhash()",
        );
        GreenRefPin::with(&occupant, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        GreenRefPin::with(&occupant, |__p, __l| {
            ws.mark_as_being_traced_for_key(__p, __l)
        });
        assert!(
            GreenRefPin::with(&occupant, |__p, __l| ws.lookup_chain_with_key(__p, __l))
                .is_some_and(|c| c.is_tracing()),
            "fixture: the occupant carries JC_TRACING"
        );
        let resolved = ws.resolve_jit_cell(hash, &miss.values, &miss.types);
        assert!(
            resolved.cell.is_none(),
            "comparekey does not match the occupant"
        );
        assert!(
            matches!(
                ws.back_edge_step(resolved, None, &[]).0,
                HotResult::StartTracing
            ),
            "a comparekey miss ticks; it does not inherit the occupant's JC_TRACING"
        );
    }

    /// Two green keys share `get_uhash()`. The first occupies the bucket
    /// with `cell_key == hash`. The second misses `comparekey`.
    /// `warmstate.py maybe_compile_and_run` ticks that miss; it does not
    /// run a foreign compiled token, nor return `AlreadyTracing` for a
    /// foreign `JC_TRACING` / `JC_TEMPORARY` cell.
    #[test]
    fn back_edge_miss_does_not_take_a_foreign_cells_flags() {
        let _test_gil = crate::test_gil();
        fn colliding() -> (GreenKey, GreenKey, u64) {
            let head = GreenKey::new(vec![2100, 2200]);
            let miss = GreenKey::new(vec![2300, colliding_last_green(&head, 2300)]);
            let hash = head.get_uhash();
            assert_eq!(
                miss.get_uhash(),
                hash,
                "fixture: the two keys must share get_uhash()",
            );
            (head, miss, hash)
        }

        fn tick_miss_twice(ws: &WarmEnterState, hash: u64, miss: &GreenKey) {
            let resolved = ws.resolve_jit_cell(hash, &miss.values, &miss.types);
            assert!(
                resolved.cell.is_none(),
                "the comparekey walk reports no cell"
            );
            let first = ws.back_edge_step(resolved.clone(), None, &[]);
            assert!(
                matches!(first, (HotResult::NotHot, _, _)),
                "a miss ticks rather than taking the foreign cell"
            );
            let second = ws.back_edge_step(resolved, None, &[]);
            assert!(
                matches!(second, (HotResult::StartTracing, _, _)),
                "the second miss fires the back-edge counter"
            );
        }

        {
            let ws = WarmEnterState::new(2);
            let (head, miss, hash) = colliding();
            GreenRefPin::with(&head, |__p, __l| ws.ensure_cell_for_key(__p, __l));
            attach_alive_for_key(&ws, &head, token_with_compiled_code());
            tick_miss_twice(&ws, hash, &miss);
            assert!(
                GreenRefPin::with(&head, |__p, __l| ws.get_procedure_token_for_key(__p, __l))
                    .is_some(),
                "the head cell still holds its compiled token"
            );
        }

        {
            let ws = WarmEnterState::new(2);
            let (head, miss, hash) = colliding();
            GreenRefPin::with(&head, |__p, __l| force_start_for_key(&ws, __p, __l));
            assert!(
                GreenRefPin::with(&head, |__p, __l| ws.get_cell_for_key(__p, __l))
                    .is_some_and(|c| c.is_tracing()),
                "fixture: the occupant carries JC_TRACING"
            );
            tick_miss_twice(&ws, hash, &miss);
        }

        {
            let ws = WarmEnterState::new(2);
            let (head, miss, hash) = colliding();
            let token = Arc::new(JitCellToken::new(0xbe11));
            GreenRefPin::with(&head, |__p, __l| {
                ws.get_assembler_token_with_key::<(), _>(__p, __l, |_memmgr| Ok(token.clone()))
            })
            .expect("tmp token");
            assert!(
                GreenRefPin::with(&head, |__p, __l| ws.lookup_chain_with_key(__p, __l))
                    .is_some_and(|c| c.flags.get().contains(JcFlags::JC_TEMPORARY)),
                "fixture: the occupant carries JC_TEMPORARY"
            );
            tick_miss_twice(&ws, hash, &miss);
        }
    }

    /// A compiled cell's function-entry door is `RunCompiled` from
    /// `cell.get_procedure_token()` and does not tick toward a new trace.
    #[test]
    fn function_entry_does_not_tick_a_compiled_not_runnable_cell() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        ws.set_function_threshold(2);
        let key = GreenKey::new(vec![0xC0, 0xDE]);
        let token = token_with_compiled_code();
        attach_alive_for_key(&ws, &key, Arc::clone(&token));

        for _ in 0..50 {
            assert!(!GreenRefPin::with(&key, |__p, __l| ws
                .should_trace_function_entry_for_key(__p, __l)));
        }
        let held = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .and_then(|cell| cell.get_procedure_token())
            .expect("the compiled cell still holds a token");
        assert!(
            Arc::ptr_eq(&held, &token),
            "the compiled cell still holds its token",
        );

        let ws = WarmEnterState::new(2);
        ws.set_function_threshold(2);
        let key = gk(0xC0DE);
        let token = token_with_compiled_code();
        attach_alive_for_key(&ws, &key, token);
        let cell_key = GreenRefPin::with(&key, |__p, __l| ws.cell_key_for(__p, __l)).expect("cell");
        for _ in 0..50 {
            assert!(matches!(
                ws.function_entry_step(fe_resolved(&ws, cell_key), None, &[]),
                FunctionEntryStep::RunCompiled(_)
            ));
        }
    }

    /// `warmstate.py maybe_compile_and_run`: `increment_threshold == 0` is
    /// "jit is off" — not hot, no tick, no cleanup — before any cell lookup.
    #[test]
    fn zero_increment_returns_not_hot_without_ticking() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        let key = gk(0xA11);
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_decision_with_key(
                __p,
                __l,
                &[]
            )),
            HotResult::NotHot
        ));
        ws.set_threshold(0);
        for _ in 0..8 {
            assert!(matches!(
                GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_decision_with_key(
                    __p,
                    __l,
                    &[]
                )),
                HotResult::NotHot
            ));
        }
        ws.set_threshold(2);
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_decision_with_key(
                __p,
                __l,
                &[]
            )),
            HotResult::StartTracing
        ));

        let ws = WarmEnterState::new(2);
        let compiled = gk(0xA12);
        attach_alive_for_key(&ws, &compiled, JitCellToken::new(1));
        ws.set_threshold(0);
        assert!(matches!(
            GreenRefPin::with(&compiled, |__p, __l| ws.maybe_compile_decision_with_key(
                __p,
                __l,
                &[]
            )),
            HotResult::NotHot
        ));

        let ws = WarmEnterState::new(2);
        ws.set_function_threshold(0);
        assert!(matches!(
            ws.function_entry_step(ResolvedJitCell::miss(gk(0xA12).get_uhash()), None, &[],),
            FunctionEntryStep::NotHot
        ));

        let ws = WarmEnterState::new(2);
        let aborted = GreenKey::new(vec![0xA13]);
        assert!(matches!(
            GreenRefPin::with(&aborted, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
            HotResult::NotHot
        ));
        assert!(matches!(
            GreenRefPin::with(&aborted, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
            HotResult::StartTracing
        ));
        end_tracing_key(&ws, aborted.get_uhash());
        assert!(
            GreenRefPin::with(&aborted, |__p, __l| ws.lookup_chain_with_key(__p, __l)).is_some()
        );
        ws.set_threshold(0);
        assert!(matches!(
            GreenRefPin::with(&aborted, |__p, __l| ws.maybe_compile_decision_with_key(
                __p,
                __l,
                &[]
            )),
            HotResult::NotHot
        ));
        assert!(
            GreenRefPin::with(&aborted, |__p, __l| ws.lookup_chain_with_key(__p, __l)).is_some(),
            "increment 0 does not cleanup_chain",
        );
    }

    /// `warmstate.py maybe_compile_and_run` reads `JC_TRACING` before the
    /// procedure token, so compiled+tracing chooses already-tracing.
    #[test]
    fn tracing_and_compiled_is_already_tracing() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        let key = GreenKey::new(vec![0xA21, 0xA22]);
        let token = token_with_compiled_code();
        attach_alive_for_key(&ws, &key, token);
        let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("compiled cell");
        cell.flags.insert(JcFlags::JC_TRACING);
        let cell_key = GreenRefPin::with(&key, |__p, __l| ws.cell_key_for(__p, __l))
            .expect("compiled cell key");

        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_decision_with_key(
                __p,
                __l,
                &[]
            )),
            HotResult::AlreadyTracing
        ));
        assert!(matches!(
            back_edge_step_for_key(&ws, &key),
            HotResult::AlreadyTracing
        ));
        assert!(matches!(
            GreenRefPin::with(&key, |p, l| ws.function_entry_step(
                fe_resolved(&ws, cell_key),
                Some((p, l)),
                &[]
            )),
            FunctionEntryStep::NotHot
        ));
    }

    /// `warmstate.py maybe_compile_and_run` counts `JC_TEMPORARY` normally,
    /// including when `JC_DONT_TRACE_HERE` is also set.
    #[test]
    fn temporary_dont_trace_here_counts_toward_start() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        let key = GreenKey::new(vec![0x7E, 0x11]);
        let token = Arc::new(JitCellToken::new(0x7e11));
        GreenRefPin::with(&key, |__p, __l| {
            ws.get_assembler_token_with_key::<(), _>(__p, __l, |_memmgr| Ok(token.clone()))
        })
        .expect("tmp token");
        GreenRefPin::with(&key, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("tmp cell");
        assert!(cell.flags.get().contains(JcFlags::JC_TEMPORARY));
        assert!(cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE));

        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_decision_with_key(
                __p,
                __l,
                &[]
            )),
            HotResult::NotHot
        ));
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_decision_with_key(
                __p,
                __l,
                &[]
            )),
            HotResult::StartTracing
        ));

        let ws = WarmEnterState::new(2);
        ws.set_function_threshold(2);
        let key = GreenKey::new(vec![0x7E, 0x12]);
        let token = Arc::new(JitCellToken::new(0x7e12));
        GreenRefPin::with(&key, |__p, __l| {
            ws.get_assembler_token_with_key::<(), _>(__p, __l, |_memmgr| Ok(token.clone()))
        })
        .expect("tmp token");
        GreenRefPin::with(&key, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        assert!(!GreenRefPin::with(&key, |__p, __l| ws
            .should_trace_function_entry_for_key(__p, __l)));
        assert!(GreenRefPin::with(&key, |__p, __l| ws
            .should_trace_function_entry_for_key(__p, __l)));
    }

    /// `warmstate.py maybe_compile_and_run`: a tokenless aborted cell is
    /// `cleanup_chain` on every door, including the typed function-entry one.
    #[test]
    fn tokenless_aborted_cell_function_entry_runs_cleanup_chain() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        let key = GreenKey::new(vec![0xC1, 0xEA]);
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
            HotResult::NotHot
        ));
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
            HotResult::StartTracing
        ));
        end_tracing_key(&ws, key.get_uhash());
        assert!(GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l)).is_some());
        assert!(!GreenRefPin::with(&key, |__p, __l| ws
            .should_trace_function_entry_for_key(__p, __l)));
        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l)).is_none(),
            "an ordinary tokenless aborted cell is cleanup_chain",
        );
    }

    /// `warmstate.py maybe_compile_and_run`: `JC_TRACING` returns before the
    /// `JC_TEMPORARY` tick. A cell that is both must not count toward a nested
    /// `bound_reached` of the same greens.
    #[test]
    fn function_entry_step_tracing_temporary_cell_does_not_tick() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);
        ws.set_function_threshold(1);
        let key = GreenKey::new(vec![0xD0C3]);
        let tmp_token = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
        ws.memory_manager.keep_loop_alive(&tmp_token);
        GreenRefPin::with(&key, |__p, __l| {
            ws.get_assembler_token_with_key::<(), _>(__p, __l, |_| Ok(tmp_token))
        })
        .expect("tmp callback token");
        let cell_key = GreenRefPin::with(&key, |__p, __l| ws.cell_key_for(__p, __l))
            .expect("tmp callback installed a cell");
        {
            let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
                .expect("tmp callback installed a cell");
            cell.flags.insert(JcFlags::JC_TRACING);
        }
        assert!(ws.get_cell(cell_key).is_some_and(|cell| {
            cell.flags.get().contains(JcFlags::JC_TEMPORARY) && cell.is_tracing()
        }));
        assert!(
            matches!(
                ws.function_entry_step(fe_resolved(&ws, cell_key), None, &[]),
                FunctionEntryStep::NotHot
            ),
            "JC_TRACING returns before the temporary-cell tick"
        );
        assert!(
            matches!(
                ws.function_entry_step(fe_resolved(&ws, cell_key), None, &[]),
                FunctionEntryStep::NotHot
            ),
            "the first probe must not have ticked toward bound_reached"
        );
    }

    /// `warmstate.py maybe_compile_and_run` never reads
    /// `get_procedure_token()` while the cell's `JC_TRACING` is set, so the
    /// typed function-entry door does not trace a compiled cell that is
    /// already being traced.
    #[test]
    fn should_trace_function_entry_for_key_does_not_read_token_while_cell_is_tracing() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);
        ws.set_function_threshold(1);
        let key = GreenKey::new(vec![0xD0, 0xC8]);
        let token = token_with_compiled_code();
        attach_alive_for_key(&ws, &key, token);
        {
            let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
                .expect("attach_alive_for_key installed a cell");
            cell.flags.insert(JcFlags::JC_TRACING);
        }
        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l)).is_some_and(
                |cell| {
                    cell.is_tracing()
                        && !cell.flags.get().contains(JcFlags::JC_TEMPORARY)
                        && cell.get_procedure_token().is_some()
                }
            )
        );
        assert!(
            !GreenRefPin::with(&key, |__p, __l| ws
                .should_trace_function_entry_for_key(__p, __l)),
            "JC_TRACING returns before get_procedure_token"
        );
        assert!(
            !GreenRefPin::with(&key, |__p, __l| ws
                .should_trace_function_entry_for_key(__p, __l)),
            "the first probe must not have ticked toward bound_reached"
        );
    }

    /// Typed twin of [`function_entry_step_tracing_temporary_cell_does_not_tick`].
    #[test]
    fn should_trace_function_entry_for_key_tracing_temporary_cell_does_not_tick() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);
        ws.set_function_threshold(1);
        let key = GreenKey::new(vec![0xD0, 0xC9]);
        let tmp_token = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
        ws.memory_manager.keep_loop_alive(&tmp_token);
        GreenRefPin::with(&key, |__p, __l| {
            ws.get_assembler_token_with_key::<(), _>(__p, __l, |_| Ok(tmp_token))
        })
        .expect("tmp callback token");
        {
            let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
                .expect("tmp callback installed a cell");
            cell.flags.insert(JcFlags::JC_TRACING);
        }
        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l)).is_some_and(
                |cell| { cell.flags.get().contains(JcFlags::JC_TEMPORARY) && cell.is_tracing() }
            )
        );
        assert!(
            !GreenRefPin::with(&key, |__p, __l| ws
                .should_trace_function_entry_for_key(__p, __l)),
            "JC_TRACING returns before the temporary-cell tick"
        );
        assert!(
            !GreenRefPin::with(&key, |__p, __l| ws
                .should_trace_function_entry_for_key(__p, __l)),
            "the first probe must not have ticked toward bound_reached"
        );
    }

    /// `warmstate.py maybe_compile_and_run` handles `JC_TEMPORARY` before
    /// `cell.get_procedure_token()`. A dead weakref plus `JC_DONT_TRACE_HERE`
    /// would `cleanup_chain` if the token were read first; the flag path ticks.
    #[test]
    fn a_temporary_cell_with_a_dead_token_ticks_without_reading_it() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);
        ws.set_function_threshold(1);
        let key = GreenKey::new(vec![0x70, 0xCE]);
        GreenRefPin::with(&key, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        let cell_key = GreenRefPin::with(&key, |__p, __l| ws.cell_key_for(__p, __l))
            .expect("ensure_cell_for_key installed a cell");
        {
            let token = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
            token.set_compiled(Box::new(()));
            let cell = ws.cell_by_key(cell_key).expect("installed cell");
            cell.set_procedure_token(token, true);
            cell.flags.insert(JcFlags::JC_DONT_TRACE_HERE);
        }
        assert!(ws.cell_by_key(cell_key).is_some_and(|cell| {
            cell.has_seen_a_procedure_token()
                && cell.get_procedure_token().is_none()
                && cell.flags.get().contains(JcFlags::JC_TEMPORARY)
        }));
        assert!(
            matches!(
                ws.function_entry_step(fe_resolved(&ws, cell_key), None, &[]),
                FunctionEntryStep::Proceed
            ),
            "JC_TEMPORARY ticks before get_procedure_token"
        );
        assert!(
            ws.cell_by_key(cell_key).is_some(),
            "the flag path must not cleanup_chain a temporary cell"
        );
    }

    /// `warmstate.py maybe_compile_and_run` returns on `JC_TRACING` before
    /// `cell.get_procedure_token()`. A dead weakref plus `JC_DONT_TRACE_HERE`
    /// would `cleanup_chain` if the token were read first.
    #[test]
    fn a_tracing_cell_with_a_dead_token_returns_without_reading_it() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(1);
        ws.set_function_threshold(1);
        let key = GreenKey::new(vec![0x71, 0xCE]);
        GreenRefPin::with(&key, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        let cell_key = GreenRefPin::with(&key, |__p, __l| ws.cell_key_for(__p, __l))
            .expect("ensure_cell_for_key installed a cell");
        {
            let token = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
            token.set_compiled(Box::new(()));
            let cell = ws.cell_by_key(cell_key).expect("installed cell");
            cell.set_procedure_token(token, false);
            cell.flags
                .insert(JcFlags::JC_TRACING | JcFlags::JC_DONT_TRACE_HERE);
        }
        assert!(ws.cell_by_key(cell_key).is_some_and(|cell| {
            cell.has_seen_a_procedure_token()
                && cell.get_procedure_token().is_none()
                && cell.is_tracing()
        }));
        assert!(
            matches!(
                ws.function_entry_step(fe_resolved(&ws, cell_key), None, &[]),
                FunctionEntryStep::NotHot
            ),
            "JC_TRACING returns before get_procedure_token"
        );
        assert!(
            ws.cell_by_key(cell_key)
                .is_some_and(|cell| cell.is_tracing()),
            "the flag path must not cleanup_chain a tracing cell"
        );
        assert!(
            matches!(
                GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_decision_with_key(
                    __p,
                    __l,
                    &[]
                )),
                HotResult::AlreadyTracing
            ),
            "the back-edge wrapper returns on JC_TRACING with a dead token"
        );
    }

    #[test]
    fn test_set_param_roundtrip() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        for name in WarmEnterState::param_names() {
            for value in [0, 1] {
                ws.set_param(name, value);
                // `set_param_decay` keeps only the multiplier it derives.
                let read_back = (*name != "decay").then_some(value);
                assert_eq!(ws.get_param(name), read_back, "{name}");
            }
        }
    }

    /// warmstate.py `hash_whatever` routes a generic GC pointer through
    /// `lltype.identityhash`; minimark's implementation is
    /// `mangle_hash(id_or_identityhash(obj))`, not the raw pointer bits.
    #[test]
    fn warm_state_registers_gc_ref_identity_hash() {
        let _test_gil = crate::test_gil();
        let _ws = WarmEnterState::new(100);
        let addr = 0x5eed_1230usize;
        let identity = majit_gc::gc_id_or_identityhash(addr) as u64;
        assert_eq!(
            majit_ir::value::hash_whatever(majit_ir::GreenType::Ref, addr as i64),
            identity ^ (identity >> 4),
        );
        assert_eq!(
            majit_ir::value::hash_whatever(majit_ir::GreenType::Ref, 0),
            0,
        );
    }

    /// warmstate.py comparekey — `comparekey_matches` returns true only
    /// when the cell's stored greens equal the probe (`JitCell.comparekey`).
    #[test]
    fn comparekey_matches_only_with_stored_key() {
        let _test_gil = crate::test_gil();
        let cell = {
            let _zbh_pin = GreenRefPin::pin_slices(&[], &[]);
            let mut _zbh_live = GreenKey::from_greenargs(&[], &[]);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        let key = GreenKey::new(vec![1, 2, 3]);
        assert!(
            !cell.comparekey_matches(&key),
            "empty greens must not match a longer probe"
        );
        let cell = {
            let _zbh_pin = GreenRefPin::pin_slices(&key.values, &key.types);
            let mut _zbh_live = GreenKey::from_greenargs(&key.values, &key.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        assert!(
            cell.comparekey_matches(&key),
            "cell with stored comparekey must match equal probe"
        );
        assert!(
            cell.comparekey(&key.values, &key.types),
            "slice comparekey is the same body as comparekey_matches"
        );
        let other = GreenKey::new(vec![1, 2, 4]);
        assert!(
            !cell.comparekey_matches(&other),
            "cell with stored comparekey must not match unequal probe"
        );
        assert!(!cell.comparekey(&other.values, &other.types));
    }

    // Sentinel-tagged retain/release log for the ownership test below.
    //
    // `set_ref_resolver` is a process-global `OnceLock`, so exactly one test in
    // this binary may register and it cannot be scoped to a single case.
    // Everything is therefore asserted by SENTINEL VALUE rather than by call
    // count: any other fixture that installs a Ref green while this resolver is
    // live would move a count, but cannot forge these addresses.
    static RETAIN_LOG: parking_lot::Mutex<Vec<i64>> = parking_lot::Mutex::new(Vec::new());
    static RELEASE_LOG: parking_lot::Mutex<Vec<i64>> = parking_lot::Mutex::new(Vec::new());
    static CURRENT_REF_GREEN: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

    fn test_retain(value: i64) -> usize {
        RETAIN_LOG.lock().push(value);
        value as usize
    }

    fn test_current(handle: usize) -> i64 {
        const REF_GREEN: i64 = 0x5EED_0001;
        if handle as i64 == REF_GREEN {
            let current = CURRENT_REF_GREEN.load(std::sync::atomic::Ordering::SeqCst);
            if current != 0 {
                return current;
            }
        }
        handle as i64
    }

    fn test_release(handle: usize) {
        RELEASE_LOG.lock().push(handle as i64);
    }

    /// warmstate.py JitCell — a cell's stored green key OWNS its `Ref`
    /// referents, so the address it names cannot be freed and recycled by a
    /// different object while the cell is alive.
    ///
    /// Four legs, and the second is the localization control:
    ///
    /// 1. the `Ref` slot is retained on install;
    /// 2. an `Int` slot holding an equally pointer-shaped value is **not**
    ///    retained — ownership must key off the declared `GreenType`, not off
    ///    "looks like an address", which is the only way it can be right;
    /// 3. a null `Ref` is skipped (`hash_whatever` folds null to 0, and there
    ///    is nothing to own);
    /// 4. dropping the cell releases exactly what it retained.
    #[test]
    fn stored_green_key_owns_its_ref_referents() {
        let _test_gil = crate::test_gil();
        majit_ir::set_ref_resolver(test_retain, test_current, test_release);

        const REF_GREEN: i64 = 0x5EED_0001;
        const MOVED_REF_GREEN: i64 = 0x5EED_1001;
        const INT_GREEN: i64 = 0x5EED_0002;
        CURRENT_REF_GREEN.store(0, std::sync::atomic::Ordering::SeqCst);

        let key = GreenKey::with_types(
            vec![7, INT_GREEN, REF_GREEN, 0],
            vec![Type::Int, Type::Int, Type::Ref, Type::Ref],
        );

        {
            let ws = WarmEnterState::new(3);
            GreenRefPin::with(&key, |__p, __l| ws.ensure_cell_for_key(__p, __l));

            let retained = RETAIN_LOG.lock().clone();
            assert!(
                retained.contains(&REF_GREEN),
                "installing a cell must retain its Ref green; log={retained:x?}"
            );
            assert!(
                !retained.contains(&INT_GREEN),
                "an Int green must NOT be retained even when its value is \
                 pointer-shaped — ownership keys off GreenType, not off the \
                 bit pattern; log={retained:x?}"
            );
            assert!(
                !retained.contains(&0),
                "a null Ref green has no referent to own; log={retained:x?}"
            );

            assert_eq!(
                ws.get_stats().num_pinned_refs,
                1,
                "the pinned-population counter must see exactly the one Ref \
                 referent this cell owns"
            );

            assert!(
                !RELEASE_LOG.lock().contains(&REF_GREEN),
                "nothing may be released while the cell that owns it is alive"
            );

            CURRENT_REF_GREEN.store(MOVED_REF_GREEN, std::sync::atomic::Ordering::SeqCst);
            let moved_key = GreenKey::with_types(
                vec![7, INT_GREEN, MOVED_REF_GREEN, 0],
                vec![Type::Int, Type::Int, Type::Ref, Type::Ref],
            );
            let cell = ws
                .lookup_chain(key.get_uhash())
                .expect("the retained cell stays in its original identity-hash bucket");
            assert!(
                cell.comparekey_matches(&moved_key),
                "comparekey must read the collector-forwarded owner-root value"
            );
            assert_eq!(
                cell.current_greens()[2],
                MOVED_REF_GREEN,
                "current_greens reads the same forwarded gN as comparekey"
            );
            let cell_key = cell.cell_key().expect("installed cell has a key");
            let types = [
                GreenType::Int,
                GreenType::Int,
                GreenType::Ref,
                GreenType::Ref,
            ];
            let installed = ws
                .installed_greenkey(cell_key, &types)
                .expect("the retained cell is named by its cell key");
            assert_eq!(
                installed.values[2], MOVED_REF_GREEN,
                "installed_greenkey reconstructs from forwarded gN values"
            );
        }

        let released = RELEASE_LOG.lock().clone();
        assert!(
            released.contains(&REF_GREEN),
            "dropping the cell must release its Ref green; log={released:x?}"
        );
        assert!(
            !released.contains(&INT_GREEN),
            "an unretained Int green must never be released; log={released:x?}"
        );
    }

    /// warmstate.py ensure_jit_cell_at_key + 596-604 — `ensure_cell_for_key` allocates
    /// a fresh cell on miss and `lookup_chain_with_key` returns it on a
    /// repeat probe with the same typed greens.
    #[test]
    fn ensure_and_lookup_chain_with_key_round_trips() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![42, 100]);

        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l)).is_none(),
            "no cell for fresh key"
        );
        GreenRefPin::with(&key, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("ensure must install a cell");
        assert_eq!(
            &cell.greens[..],
            &key.values[..],
            "stored comparekey must equal the install key"
        );
    }

    /// warmstate.py `dont_trace_here(*greenargs)` — the typed form stores
    /// `comparekey` (`JitCell(*greenargs)`). The hash form names that
    /// installed cell and sets `DONT_TRACE_HERE` on it.
    #[test]
    fn dont_trace_here_typed_form_installs_and_the_hash_form_flags_the_installed_cell() {
        let _test_gil = crate::test_gil();
        let key = GreenKey::new(vec![7, 11]);

        let typed = WarmEnterState::new(100);
        GreenRefPin::with(&key, |__p, __l| {
            typed.disable_noninlinable_function_for_key(__p, __l)
        });
        let typed_cell = typed
            .get_cell(key.get_uhash())
            .expect("typed form installs a cell");
        assert!(
            typed_cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE),
            "typed form must set DONT_TRACE_HERE"
        );
        assert_eq!(
            &typed_cell.greens[..],
            &key.values[..],
            "typed form must store the greens it was called with"
        );

        let hashed = WarmEnterState::new(100);
        GreenRefPin::with(&key, |__p, __l| hashed.ensure_cell_for_key(__p, __l));
        hashed.disable_noninlinable_function(key.get_uhash());
        let hashed_cell = hashed
            .get_cell(key.get_uhash())
            .expect("hash form names the installed cell");
        assert!(
            hashed_cell
                .flags
                .get()
                .contains(JcFlags::JC_DONT_TRACE_HERE),
            "hash form on an installed cell sets DONT_TRACE_HERE"
        );
        assert_eq!(&hashed_cell.greens[..], &key.values[..]);
    }

    #[test]
    #[should_panic(expected = "disable_noninlinable_function names an installed cell")]
    fn hash_form_disable_on_a_missing_key_panics() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![7, 11]);
        ws.disable_noninlinable_function(key.get_uhash());
    }

    #[test]
    #[should_panic(expected = "mark_force_finish_tracing names an installed cell")]
    fn hash_form_mark_force_finish_on_a_missing_key_panics() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![7, 11]);
        ws.mark_force_finish_tracing(key.get_uhash());
    }

    /// warmstate.py get_jitcell — chain walk distinguishes hash collisions:
    /// two distinct GreenKeys sharing one bucket must each resolve to
    /// their own cell via `comparekey` rather than aliasing. The test
    /// exploits `install_new_cell`'s `should_remove_jitcell` gate
    /// (`BaseJitCell::should_remove_jitcell`, counter.py parity): a cell with
    /// no `loop_token` / no flags is treated as dead and dropped on
    /// the next install. Setting `JC_TRACING` on the first-installed
    /// cell keeps it alive across the second install so both end up
    /// chained through `head.next`. The walker must then skip the
    /// non-matching head when looking up the chained cell.
    #[test]
    fn lookup_chain_with_key_resolves_hash_collisions_via_comparekey() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key_head_after_chain = GreenKey::new(vec![1, 2]);
        let key_chained = GreenKey::new(vec![3, 4]);
        let bucket = key_head_after_chain.get_uhash();

        // First install: TRACING flag so should_remove_jitcell == false
        // and install_new_cell preserves the cell across the second
        // install. Stays at the back of the chain after the second
        // install per install_new_cell's "prepend new cell, fold
        // existing keepable cells in front" semantics.
        let cell_first = {
            let _zbh_pin =
                GreenRefPin::pin_slices(&key_head_after_chain.values, &key_head_after_chain.types);
            let mut _zbh_live =
                GreenKey::from_greenargs(&key_head_after_chain.values, &key_head_after_chain.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        cell_first.flags.insert(JcFlags::JC_TRACING);
        ws.install_new_cell(bucket, Some(cell_first));
        // Second install — keep predicate doesn't matter for this one,
        // it lands as `keep` and the prior head folds in front, so the
        // resulting chain shape is head=cell_first, head.next = cell_for_key_chained.
        // Wait — install_new_cell folds the EXISTING chain in front of
        // `keep`. So after the second install: head=cell_first (the
        // existing one, since !should_remove), head.next=cell_chained.
        let cell_chained = {
            let _zbh_pin = GreenRefPin::pin_slices(&key_chained.values, &key_chained.types);
            let mut _zbh_live = GreenKey::from_greenargs(&key_chained.values, &key_chained.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        ws.install_new_cell(bucket, Some(cell_chained));

        let head = ws
            .lookup_chain(bucket)
            .expect("bucket head exists after install");
        assert_eq!(&head.greens[..], &key_head_after_chain.values[..]);
        // SAFETY: this test starts no collection.
        let next = unsafe { head.next.get() }.expect("chain has a second cell");
        assert_eq!(&next.greens[..], &key_chained.values[..]);

        // Fast path: lookup_chain_with_key(key_head_after_chain) finds
        // the head's comparekey on first probe.
        let hit_head = GreenRefPin::with(&key_head_after_chain, |__p, __l| {
            ws.lookup_chain_with_key(__p, __l)
        })
        .expect("walker must find chain head via comparekey");
        assert_eq!(&hit_head.greens[..], &key_head_after_chain.values[..]);
    }

    /// `JitCell.get_jitcell`: a unique hash occupant is still accepted
    /// only after `comparekey`. A different green key with the same
    /// `get_uhash` must miss even when the occupant already holds an
    /// executable token.
    #[test]
    fn unique_hash_candidate_still_compares_greens() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        // Closed-form `get_uhash` collision: Int greens `[1, 0]` and
        // `[2, 13080698639]` fold to the same u64.
        let key_hit = GreenKey::new(vec![1, 0]);
        let key_miss = GreenKey::new(vec![2, 13080698639]);
        let hash = key_hit.get_uhash();
        assert_eq!(
            hash,
            key_miss.get_uhash(),
            "fixture is a full-hash collision"
        );
        GreenRefPin::with(&key_hit, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        attach_alive_for_key(
            &ws,
            &key_hit,
            JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED),
        );
        assert!(
            ws.lookup_chain(hash).expect("installed").next.is_end(),
            "test needs a unique occupant"
        );
        let miss = (key_miss.values.as_slice(), key_miss.types.as_slice());
        let hit = (key_hit.values.as_slice(), key_hit.types.as_slice());
        assert!(
            ws.resolved_cell_procedure_token(hash, Some(hit))
                .1
                .is_some(),
            "occupant holds an executable token"
        );

        let occupant_key = GreenRefPin::with(&key_hit, |__p, __l| ws.cell_key_for(__p, __l))
            .expect("installed occupant has a cell key");
        assert_eq!(
            ws.resolve_cell_key(hash, || key_hit.clone()),
            occupant_key,
            "matching greens resolve to the occupant's cell key"
        );
        assert_eq!(
            ws.resolve_cell_key(hash, || key_miss.clone()),
            hash,
            "JitCell.get_jitcell returns None; do not hand back the occupant's key"
        );

        let (_cell_key, cell) = ws.resolved_cell(hash, Some(miss));
        assert!(
            cell.is_none(),
            "unique hash occupant must not win without comparekey"
        );

        let (_cell_key, cell_hit) = ws.resolved_cell(hash, Some(hit));
        assert!(
            cell_hit
                .expect("matching greens must hit")
                .comparekey_matches(&key_hit)
        );

        let (_cell_key, token) = ws.resolved_cell_procedure_token(hash, Some(miss));
        assert!(
            token.is_none(),
            "comparekey miss must not recover the occupant's token"
        );

        // count==0 typed lookup: `hash` is a minted cell key sitting in
        // another bucket. `cell_named_by_hash` would return that cell;
        // `get_jitcell` walks this hash's chain and misses.
        let minted_ws = WarmEnterState::new(100);
        let parked = GreenKey::new(vec![7100, 7200]);
        let parked_bucket = parked.get_uhash();
        let squatter = GreenKey::new(vec![7300, colliding_last_green(&parked, 7300)]);
        assert_eq!(squatter.get_uhash(), parked_bucket);
        GreenRefPin::with(&squatter, |__p, __l| {
            minted_ws.ensure_cell_for_key(__p, __l)
        });
        let parked_token = token_with_compiled_code();
        GreenRefPin::with(&parked, |__p, __l| {
            minted_ws.attach_procedure_to_interp_for_key(__p, __l, Arc::clone(&parked_token))
        });
        let minted = GreenRefPin::with(&parked, |__p, __l| minted_ws.cell_key_for(__p, __l))
            .expect("colliding squatter forces a minted key");
        assert_ne!(minted, parked_bucket);
        let arriving = gk_with_uhash(minted, 8100);
        assert_eq!(arriving.get_uhash(), minted);
        assert_ne!(arriving, parked);
        let arriving_args = (arriving.values.as_slice(), arriving.types.as_slice());
        let (_cell_key, minted_cell) = minted_ws.resolved_cell(minted, Some(arriving_args));
        assert!(
            minted_cell.is_none(),
            "typed miss must not recover a minted cell from another bucket"
        );
        let (_cell_key, minted_token) =
            minted_ws.resolved_cell_procedure_token(minted, Some(arriving_args));
        assert!(
            minted_token.is_none(),
            "typed miss must not return the minted cell's token"
        );
        assert_eq!(
            minted_ws.resolve_cell_key(minted, || arriving.clone()),
            minted,
            "get_jitcell miss carries the arriving hash"
        );
    }

    /// The door keeps the token `maybe_compile_and_run` would carry after
    /// `JC_TRACING | JC_TEMPORARY` then `cell.get_procedure_token()`. A live
    /// occupant is Enter; a temporary cell ticks (Empty); an invalidated or
    /// dead token is Occupied. A comparekey miss at that hash is Occupied.
    #[test]
    fn door_cell_carries_the_resolved_token() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key_hit = GreenKey::new(vec![1, 0]);
        let key_miss = GreenKey::new(vec![2, 13080698639]);
        let hash = key_hit.get_uhash();
        assert_eq!(
            hash,
            key_miss.get_uhash(),
            "fixture is a full-hash collision"
        );
        GreenRefPin::with(&key_hit, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        attach_alive_for_key(
            &ws,
            &key_hit,
            JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED),
        );
        assert!(
            ws.lookup_chain(hash).expect("installed").next.is_end(),
            "test needs a unique occupant"
        );
        let hit = (key_hit.values.as_slice(), key_hit.types.as_slice());
        let miss = (key_miss.values.as_slice(), key_miss.types.as_slice());
        let (resolved_key, resolved_token) = ws.resolved_cell_procedure_token(hash, Some(hit));
        let resolved_token = resolved_token.expect("occupant holds an executable token");
        let DoorCell::Enter { cell_key, token } = ws.door_cell(hash, Some(hit)) else {
            panic!("door_cell must carry the compiled occupant's token");
        };
        assert_eq!(cell_key, resolved_key);
        assert!(
            Arc::ptr_eq(&token, &resolved_token),
            "door_cell carries the same token resolved_cell_procedure_token found"
        );
        assert!(
            matches!(ws.door_cell(hash, Some(miss)), DoorCell::Occupied),
            "comparekey miss with the same hash is Occupied"
        );

        let ws_tmp = WarmEnterState::new(100);
        let key_tmp = GreenKey::new(vec![0x7E, 0x11]);
        let token_tmp = Arc::new(JitCellToken::new(0x7e11));
        GreenRefPin::with(&key_tmp, |__p, __l| {
            ws_tmp.get_assembler_token_with_key::<(), _>(__p, __l, |_memmgr| Ok(token_tmp.clone()))
        })
        .expect("tmp token");
        let hash_tmp = key_tmp.get_uhash();
        let hit_tmp = (key_tmp.values.as_slice(), key_tmp.types.as_slice());
        assert!(
            ws_tmp
                .lookup_chain(hash_tmp)
                .expect("installed")
                .flags
                .get()
                .contains(JcFlags::JC_TEMPORARY),
            "fixture: occupant is JC_TEMPORARY"
        );
        assert!(
            matches!(ws_tmp.door_cell(hash_tmp, Some(hit_tmp)), DoorCell::Empty),
            "a temporary cell ticks; it is not entered"
        );

        let ws_inv = WarmEnterState::new(100);
        let key_inv = GreenKey::new(vec![0x3, 0x4]);
        let token_inv = attach_alive_for_key(
            &ws_inv,
            &key_inv,
            JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED),
        );
        token_inv.invalidate();
        let hash_inv = key_inv.get_uhash();
        let hit_inv = (key_inv.values.as_slice(), key_inv.types.as_slice());
        assert!(
            matches!(
                ws_inv.door_cell(hash_inv, Some(hit_inv)),
                DoorCell::Occupied
            ),
            "an invalidated token is Occupied"
        );

        let ws_dead = WarmEnterState::new(100);
        let key_dead = GreenKey::new(vec![0x70, 0xCE]);
        GreenRefPin::with(&key_dead, |__p, __l| ws_dead.ensure_cell_for_key(__p, __l));
        {
            let token = token_with_compiled_code();
            let cell = GreenRefPin::with(&key_dead, |__p, __l| {
                ws_dead.lookup_chain_with_key(__p, __l)
            })
            .expect("installed");
            cell.set_procedure_token(token, false);
        }
        let hash_dead = key_dead.get_uhash();
        let hit_dead = (key_dead.values.as_slice(), key_dead.types.as_slice());
        assert!(
            ws_dead.lookup_chain(hash_dead).is_some_and(|cell| {
                cell.has_seen_a_procedure_token() && cell.get_procedure_token().is_none()
            }),
            "fixture: occupant holds a dead token"
        );
        assert!(
            matches!(
                ws_dead.door_cell(hash_dead, Some(hit_dead)),
                DoorCell::Occupied
            ),
            "a dead token is Occupied"
        );
    }

    /// A tracing occupant whose comparekey misses is Occupied, not Tracing.
    /// `maybe_compile_and_run` establishes identity before `cell.flags`.
    #[test]
    fn door_cell_tracing_comparekey_miss_is_occupied() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key_hit = GreenKey::new(vec![1, 0]);
        let key_miss = GreenKey::new(vec![2, 13080698639]);
        let hash = key_hit.get_uhash();
        assert_eq!(
            hash,
            key_miss.get_uhash(),
            "fixture is a full-hash collision"
        );
        GreenRefPin::with(&key_hit, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        let cell = ws.lookup_chain(hash).expect("installed");
        assert!(cell.next.is_end(), "test needs a unique occupant");
        cell.flags.insert(JcFlags::JC_TRACING);
        let hit = (key_hit.values.as_slice(), key_hit.types.as_slice());
        let miss = (key_miss.values.as_slice(), key_miss.types.as_slice());
        assert!(
            matches!(ws.door_cell(hash, Some(miss)), DoorCell::Occupied),
            "comparekey miss on a tracing cell is Occupied"
        );
        assert!(
            matches!(ws.door_cell(hash, Some(hit)), DoorCell::Tracing),
            "comparekey hit on a tracing cell is Tracing"
        );
    }

    /// Build a 2-cell chain in `target`'s bucket: a decoy cell at the head
    /// (different comparekey) and `target`'s cell chained behind it, both
    /// TRACING.  The typed-key lifecycle mutators must walk past the decoy
    /// head and touch only `target`'s cell.
    fn chain_decoy_then_target(target: &GreenKey, decoy: &GreenKey) -> WarmEnterState {
        let ws = WarmEnterState::new(100);
        let bucket = target.get_uhash();
        let decoy_cell = {
            let _zbh_pin = GreenRefPin::pin_slices(&decoy.values, &decoy.types);
            let mut _zbh_live = GreenKey::from_greenargs(&decoy.values, &decoy.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        decoy_cell.flags.insert(JcFlags::JC_TRACING);
        ws.install_new_cell(bucket, Some(decoy_cell));
        let target_cell = {
            let _zbh_pin = GreenRefPin::pin_slices(&target.values, &target.types);
            let mut _zbh_live = GreenKey::from_greenargs(&target.values, &target.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        target_cell.flags.insert(JcFlags::JC_TRACING);
        ws.install_new_cell(bucket, Some(target_cell));
        ws
    }

    #[test]
    fn bound_reached_finally_clears_tracing_on_the_marked_cell_only() {
        let _test_gil = crate::test_gil();
        let target = GreenKey::new(vec![5, 6]);
        let decoy = GreenKey::new(vec![7, 8]);
        let ws = chain_decoy_then_target(&target, &decoy);
        let hit = GreenRefPin::with(&target, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("target cell");
        bound_reached_finally(&hit);
        let head = ws.lookup_chain(target.get_uhash()).expect("bucket head");
        assert_eq!(&head.greens[..], &decoy.values[..]);
        assert!(
            head.flags.get().contains(JcFlags::JC_TRACING),
            "decoy head untouched"
        );
        assert_eq!(&hit.greens[..], &target.values[..]);
        assert!(
            !hit.flags.get().contains(JcFlags::JC_TRACING),
            "target TRACING cleared"
        );
    }

    /// `warmstate.py` `get_assembler_token` — a fresh typed key
    /// installs a temporary procedure token (tmp=true → JC_TEMPORARY)
    /// and returns it; subsequent calls with the same key return the
    /// same token without invoking `make_token` again.
    #[test]
    fn get_assembler_token_with_key_caches_token_per_typed_key() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![10, 20]);
        let token = std::sync::Arc::new(JitCellToken::new(0xa55e_b1ed_u64 as i64));

        let mut make_token_calls = 0;
        let token_clone_1 = {
            let token_for_closure = token.clone();
            GreenRefPin::with(&key, |__p, __l| {
                ws.get_assembler_token_with_key::<(), _>(__p, __l, |_memmgr| {
                    make_token_calls += 1;
                    Ok(token_for_closure)
                })
            })
            .expect("install ok")
        };
        assert_eq!(make_token_calls, 1, "first call invokes make_token");
        assert!(std::sync::Arc::ptr_eq(&token_clone_1, &token));

        let token_clone_2 = GreenRefPin::with(&key, |__p, __l| {
            ws.get_assembler_token_with_key::<(), _>(__p, __l, |_memmgr| {
                make_token_calls += 1;
                Ok(std::sync::Arc::new(JitCellToken::new(
                    0xdead_beef_u64 as i64,
                )))
            })
        })
        .expect("re-fetch ok");
        assert_eq!(
            make_token_calls, 1,
            "second call hits the cached token, does not invoke make_token"
        );
        assert!(
            std::sync::Arc::ptr_eq(&token_clone_2, &token),
            "second call returns the originally installed token"
        );

        // JC_TEMPORARY must be set since tmp=true.
        let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("cell installed");
        assert!(
            cell.flags.get().contains(JcFlags::JC_TEMPORARY),
            "tmp token must set JC_TEMPORARY"
        );
    }

    #[test]
    #[should_panic(expected = "attach_procedure_to_interp names an installed cell")]
    fn attach_procedure_to_interp_expects_an_installed_cell() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let _ = ws.attach_procedure_to_interp(0xDEAD, JitCellToken::new(1));
    }

    /// A cell can be removed while its temporary token is compiled, and a new
    /// cell can take over its key. The token does not go to that one.
    #[test]
    fn get_assembler_token_does_not_touch_a_cell_that_took_over_the_key() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![10, 20]);
        let ensure = || GreenRefPin::with(&key, |pin, live| ws.ensure_cell(pin, live));

        let cell = ensure();
        let mut other = None;
        let token = ws
            .get_assembler_token::<(), _>(&cell, |_| {
                ws.counter.cleanup_chain(key.get_uhash());
                other = Some(ensure());
                Ok(Arc::new(JitCellToken::new(1)))
            })
            .expect("temporary token");
        let other = other.expect("make_token ran");

        assert_eq!(token.number(), 1);
        assert!(!Arc::ptr_eq(&cell, &other));
        assert_eq!(cell.cell_key(), other.cell_key());
        assert!(other.get_procedure_token().is_none());
        assert!(!other.flags.get().contains(JcFlags::JC_TEMPORARY));
    }

    /// `warmstate.py maybe_compile_and_run` checks JC_TEMPORARY before
    /// JC_DONT_TRACE_HERE.  A callee blamed for a trace-too-long abort can
    /// carry all of TEMPORARY (its residual CALL_ASSEMBLER callback),
    /// DONT_TRACE_HERE (do not inline it again), and FORCE_FINISH (segment its
    /// standalone trace).  That combination must count and then start tracing
    /// the matching typed cell; otherwise the callee can never replace its
    /// temporary callback with a real loop.
    #[test]
    fn temporary_noninlinable_function_entry_traces_its_typed_cell() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        ws.set_function_threshold(1);
        let key = GreenKey::new(vec![30, 40]);
        let bucket = key.get_uhash();

        // Put a comparator-less cell at the bucket head first. This is the
        // production migration shape in which a raw-hash precheck and a typed
        // force-start used to inspect different cells for one green key.
        GreenRefPin::with(&key, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        let token = std::sync::Arc::new(JitCellToken::new(0xcafe));
        GreenRefPin::with(&key, |__p, __l| {
            ws.get_assembler_token_with_key::<(), _>(__p, __l, |_memmgr| Ok(token.clone()))
        })
        .expect("temporary token install");
        GreenRefPin::with(&key, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        GreenRefPin::with(&key, |__p, __l| {
            ws.mark_force_finish_tracing_for_key(__p, __l)
        });

        let typed = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("typed callee cell");
        assert_eq!(
            typed.cell_key(),
            Some(bucket),
            "one green key, one cell key"
        );
        assert!(typed.flags.get().contains(JcFlags::JC_TEMPORARY));
        assert!(typed.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE));
        assert!(typed.flags.get().contains(JcFlags::JC_FORCE_FINISH));

        assert!(
            GreenRefPin::with(&key, |__p, __l| ws
                .should_trace_function_entry_for_key(__p, __l)),
            "JC_TEMPORARY counts normally despite DONT_TRACE_HERE"
        );
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| force_start_for_key(&ws, __p, __l)),
            HotResult::StartTracing
        ));

        let typed = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("typed callee cell");
        assert!(typed.is_tracing(), "the matching typed cell starts tracing");
        assert!(
            ws.cell_by_key(bucket).expect("the one cell").is_tracing(),
            "the hash key names the same cell",
        );
        assert!(
            typed.flags.get().contains(JcFlags::JC_FORCE_FINISH),
            "the standalone retry retains its segmenting request"
        );
    }

    /// `warmstate.py get_assembler_token` + `626-641` — typed variant must
    /// disambiguate hash collisions: two `GreenKey`s that share a hash
    /// but compare unequal under `equal_whatever` get distinct tokens.
    #[test]
    fn get_assembler_token_with_key_disambiguates_hash_collisions() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);

        // Build a GreenKey pair guaranteed to collide on hash via the
        // existing collision fixture (install_new_cell uses bucket-by-hash).
        // Reuse the same shape as the chain-walk test: install a typed
        // cell first, then call get_assembler_token_with_key for another
        // typed key in the same bucket.
        let key_a = GreenKey::new(vec![100, 200]);
        let key_b = GreenKey::new(vec![300, 400]);

        let token_a = std::sync::Arc::new(JitCellToken::new(0xaaaa));
        let token_b = std::sync::Arc::new(JitCellToken::new(0xbbbb));

        let got_a = GreenRefPin::with(&key_a, |__p, __l| {
            ws.get_assembler_token_with_key::<(), _>(__p, __l, |_memmgr| Ok(token_a.clone()))
        })
        .expect("install a");
        let got_b = GreenRefPin::with(&key_b, |__p, __l| {
            ws.get_assembler_token_with_key::<(), _>(__p, __l, |_memmgr| Ok(token_b.clone()))
        })
        .expect("install b");

        assert!(
            std::sync::Arc::ptr_eq(&got_a, &token_a),
            "key_a returns token_a"
        );
        assert!(
            std::sync::Arc::ptr_eq(&got_b, &token_b),
            "key_b returns token_b"
        );
        assert!(
            !std::sync::Arc::ptr_eq(&got_a, &got_b),
            "distinct typed keys must not alias to the same token"
        );

        // Repeat fetch must not invoke make_token.
        let mut count = 0;
        let _ = GreenRefPin::with(&key_a, |__p, __l| {
            ws.get_assembler_token_with_key::<(), _>(__p, __l, |_memmgr| {
                count += 1;
                Ok(std::sync::Arc::new(JitCellToken::new(0xcccc)))
            })
        })
        .expect("re-fetch a");
        let _ = GreenRefPin::with(&key_b, |__p, __l| {
            ws.get_assembler_token_with_key::<(), _>(__p, __l, |_memmgr| {
                count += 1;
                Ok(std::sync::Arc::new(JitCellToken::new(0xdddd)))
            })
        })
        .expect("re-fetch b");
        assert_eq!(count, 0, "cached lookups must not invoke make_token");
    }

    /// The hash form names the installed typed cell. One green key reached
    /// through either form owns one cell with a comparekey.
    #[test]
    fn a_hash_write_and_a_typed_read_of_one_key_use_one_cell() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        let key = GreenKey::new(vec![7, 9]);
        assert_eq!(ws.get_stats().num_cells, 0);
        assert!(ws.get_cell(key.get_uhash()).is_none());
        GreenRefPin::with(&key, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        assert_eq!(ws.occupied_buckets(), 1, "one hash, so one bucket");
        assert_eq!(ws.get_stats().num_cells, 1, "typed install is one cell");
        ws.disable_noninlinable_function(key.get_uhash());
        assert_eq!(
            ws.get_stats().num_cells,
            1,
            "hash write on an existing cell does not chain a sibling",
        );
        let typed_cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("typed install is one cell");
        assert_eq!(&typed_cell.greens[..], &key.values[..]);
        assert!(
            typed_cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE),
            "hash form on an installed cell sets DONT_TRACE_HERE",
        );

        let typed = WarmEnterState::new(3);
        let key2 = GreenKey::new(vec![7, 9]);
        GreenRefPin::with(&key2, |__p, __l| {
            typed.disable_noninlinable_function_for_key(__p, __l)
        });
        assert!(
            matches!(
                GreenRefPin::with(&key2, |__p, __l| typed.maybe_compile_with_key(__p, __l)),
                HotResult::StartTracing
            ),
            "the typed mark IS consulted, so the dont-trace-here rule applies              at once instead of waiting for the counter",
        );
        assert_eq!(typed.get_stats().num_cells, 1, "no split on the typed path");
    }

    /// Drive `key` to the tick that would start a trace.
    ///
    /// `WarmEnterState::new(3)` needs three ticks; the first two answer
    /// `NotHot` from the counter alone and reach no veto position.
    fn tick_to_threshold(ws: &WarmEnterState, key: &GreenKey) -> HotResult {
        GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l));
        GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l));
        GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l))
    }

    /// `warmstate.py:427-428` — a hook that refuses stops the trace before the
    /// cell is marked, so the location keeps interpreting and stays startable.
    ///
    /// Without a hook installed the same fixture answers `StartTracing`
    /// (`maybe_compile_with_key_lazily_installs_on_threshold_tick` above), so
    /// the veto is what the answer turns on here.
    #[test]
    fn a_confirm_enter_jit_veto_stops_the_tracing_start() {
        let _test_gil = crate::test_gil();
        fn refuse(_args: &[Value]) -> bool {
            false
        }
        let ws = WarmEnterState::new(3);
        ws.set_confirm_enter_jit(Some(refuse));
        let key = GreenKey::new(vec![11, 13]);

        assert!(
            matches!(tick_to_threshold(&ws, &key), HotResult::NotHot),
            "the threshold tick reaches the veto, and a refusal is `return` \
             upstream — the caller keeps interpreting",
        );
        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
                .is_none_or(|cell| !cell.is_tracing()),
            "`cell.flags |= JC_TRACING` is below the veto (warmstate.py:441), \
             so a refused start must leave no cell claiming to be tracing",
        );
    }

    /// The callback receives the typed green tuple itself, not the bucket hash
    /// that the cell table uses internally.
    #[test]
    fn the_confirm_enter_jit_hook_can_inspect_the_greens() {
        let _test_gil = crate::test_gil();
        static FIRST: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
        static SECOND: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
        fn refuse(args: &[Value]) -> bool {
            FIRST.store(args[0].as_int(), std::sync::atomic::Ordering::Relaxed);
            SECOND.store(args[1].as_int(), std::sync::atomic::Ordering::Relaxed);
            false
        }

        let ws = WarmEnterState::new(1);
        ws.set_confirm_enter_jit(Some(refuse));
        let key = GreenKey::new(vec![41, 43]);

        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
            HotResult::NotHot
        ));
        assert_eq!(FIRST.load(std::sync::atomic::Ordering::Relaxed), 41);
        assert_eq!(SECOND.load(std::sync::atomic::Ordering::Relaxed), 43);
    }

    /// `warmstate.py:501` — the second veto position, between finding a live
    /// procedure token and `raise EnterJitAssembler`.
    #[test]
    fn a_confirm_enter_jit_veto_stops_entry_into_compiled_code() {
        let _test_gil = crate::test_gil();
        fn refuse(_args: &[Value]) -> bool {
            false
        }
        let ws = WarmEnterState::new(3);
        let key = GreenKey::new(vec![21, 23]);
        let _token = attach_alive_for_key(&ws, &key, JitCellToken::new(1));
        assert!(
            matches!(
                GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
                HotResult::RunCompiled
            ),
            "fixture: the cell is compiled and entered before any hook exists",
        );

        ws.set_confirm_enter_jit(Some(refuse));
        assert!(
            matches!(
                GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
                HotResult::NotHot
            ),
            "a refusal at :501 leaves the caller interpreting rather than \
             entering the machine code",
        );
        assert!(
            matches!(
                GreenRefPin::with(&key, |__p, __l| force_start_for_key(&ws, __p, __l)),
                HotResult::StartTracing
            ),
            "force_start_tracing is bound_reached steps 4-5; a compiled cell \
             is still marked. Compiled-entry confirm lives in \
             maybe_compile_and_run_decision",
        );
    }

    /// A permissive hook preserves the compiled-entry answer and runs once
    /// for it; the mark `bound_reached` makes does not consult the hook.
    #[test]
    fn a_permissive_confirm_enter_jit_preserves_compiled_entry() {
        let _test_gil = crate::test_gil();
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        fn allow(_args: &[Value]) -> bool {
            CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            true
        }

        CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        let ws = WarmEnterState::new(3);
        let key = GreenKey::new(vec![22, 24]);
        let hash = key.get_uhash();
        let _token = attach_alive_for_key(&ws, &key, JitCellToken::new(1));
        ws.set_confirm_enter_jit(Some(allow));

        assert!(matches!(
            back_edge_step_for_key(&ws, &key),
            HotResult::RunCompiled
        ));
        let cell = ws.cell_by_key(hash);
        assert!(matches!(
            ws.force_start_tracing(cell.as_ref()),
            HotResult::StartTracing
        ));
        assert_eq!(
            CALLS.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "compiled-entry confirm is maybe_compile_and_run_decision; \
             force_start_tracing is bound_reached steps 4-5",
        );
    }

    /// `warmstate.py maybe_compile_and_run`: a live `get_procedure_token()` is
    /// `confirm_enter_jit` then `EnterJitAssembler`. There is no compiled-code
    /// or `outermost_jitdriver_sd` filter on that token. Production attach
    /// (`attach_procedure_to_interp`) runs after `compile_loop`; tests may
    /// still attach a token before `set_compiled`.
    #[test]
    fn back_edge_decision_enters_a_live_token_without_compiled_code() {
        let _test_gil = crate::test_gil();
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        fn allow(_args: &[Value]) -> bool {
            CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            true
        }

        CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        let ws = WarmEnterState::new(3);
        let key = GreenKey::new(vec![0xF1, 0xA1]);
        let mut token = JitCellToken::new(1);
        token.outermost_jitdriver_index = Some(99);
        let token = attach_alive_for_key(&ws, &key, token);
        assert!(
            !token.has_compiled_code(),
            "fixture: the cell holds a token with no compiled blob"
        );
        assert_ne!(token.outermost_jitdriver_index, Some(0));
        ws.set_confirm_enter_jit(Some(allow));
        assert!(
            matches!(
                GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_decision_with_key(
                    __p,
                    __l,
                    &[]
                )),
                HotResult::RunCompiled
            ),
            "a live procedure token is entered after confirm_enter_jit"
        );
        assert_eq!(
            CALLS.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "confirm_enter_jit ran once before RunCompiled"
        );
    }

    /// `EnterJitAssembler(procedure_token)`: the back-edge step returns the
    /// token the decision read, so execution does not read the cell again.
    #[test]
    fn back_edge_step_returns_the_token_the_decision_read() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        let key = GreenKey::new(vec![0xF2, 0xA2]);
        let token = attach_alive_for_key(&ws, &key, JitCellToken::new(2));
        let resolved = ws.resolve_jit_cell(key.get_uhash(), &key.values, &key.types);
        let (result, _, procedure_token) = ws.back_edge_step(resolved, None, &[]);
        assert!(matches!(result, HotResult::RunCompiled));
        assert!(
            procedure_token.is_some_and(|t| Arc::ptr_eq(&t, &token)),
            "RunCompiled carries the matched cell's token"
        );
    }

    /// `should_trace_function_entry_for_key` asks whether the door would start
    /// a trace. A live token is `EnterJitAssembler`, so the answer is false
    /// and `confirm_enter_jit` must not run as a query side effect.
    #[test]
    fn should_trace_function_entry_for_key_does_not_confirm_a_live_token() {
        let _test_gil = crate::test_gil();
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        fn allow(_args: &[Value]) -> bool {
            CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            true
        }

        CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        let ws = WarmEnterState::new(2);
        let key = GreenKey::new(vec![0xC0, 0xDE]);
        attach_alive_for_key(&ws, &key, JitCellToken::new(1));
        ws.set_confirm_enter_jit(Some(allow));
        assert!(!GreenRefPin::with(&key, |__p, __l| ws
            .should_trace_function_entry_for_key(__p, __l)));
        assert_eq!(
            CALLS.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "the query must not run confirm_enter_jit on a live token"
        );
    }

    /// The function-entry policy owns the compiled-code door too; returning
    /// `NotHot` is the caller's instruction to keep interpreting the frame.
    #[test]
    fn a_confirm_enter_jit_veto_stops_the_function_entry_door() {
        let _test_gil = crate::test_gil();
        fn refuse(_args: &[Value]) -> bool {
            false
        }
        let ws = WarmEnterState::new(3);
        let key = GreenKey::new(vec![25, 27]);
        let token = token_with_compiled_code();
        let _token = attach_alive_for_key(&ws, &key, token);
        let cell_key = GreenRefPin::with(&key, |__p, __l| ws.cell_key_for(__p, __l))
            .expect("fixture installed the cell");

        assert!(matches!(
            GreenRefPin::with(&key, |p, l| ws.function_entry_step(
                fe_resolved(&ws, cell_key),
                Some((p, l)),
                &[]
            )),
            FunctionEntryStep::RunCompiled(_),
        ));
        ws.set_confirm_enter_jit(Some(refuse));
        assert!(matches!(
            GreenRefPin::with(&key, |p, l| ws.function_entry_step(
                fe_resolved(&ws, cell_key),
                Some((p, l)),
                &[]
            )),
            FunctionEntryStep::NotHot,
        ));
    }

    /// The hook fires once per tracing start, not once per decision.
    ///
    /// Upstream has a single `bound_reached` and calls it there
    /// (`warmstate.py`). Here the decision, the prelude, and the mark are
    /// separate: `back_edge_step` answers, `bound_reached_prelude`
    /// is steps 1-3, and `force_start_tracing_for_key` is steps 4-5.
    #[test]
    fn the_confirm_enter_jit_hook_fires_once_per_tracing_start() {
        let _test_gil = crate::test_gil();
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        fn allow(_args: &[Value]) -> bool {
            CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            true
        }
        let ws = WarmEnterState::new(3);
        ws.set_confirm_enter_jit(Some(allow));
        let key = GreenKey::new(vec![31, 33]);

        assert!(matches!(
            back_edge_step_for_key(&ws, &key),
            HotResult::NotHot
        ));
        assert!(matches!(
            back_edge_step_for_key(&ws, &key),
            HotResult::NotHot
        ));
        assert!(
            matches!(back_edge_step_for_key(&ws, &key), HotResult::StartTracing),
            "the decision alone answers, and it is not a veto position",
        );
        assert_eq!(
            CALLS.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "the decision must not consult the hook; the prelude does",
        );

        assert!(
            ws.bound_reached_prelude(&key.values, &key.types, &[]),
            "permissive confirm_enter_jit lets the prelude through"
        );
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| force_start_for_key(&ws, __p, __l)),
            HotResult::StartTracing
        ));
        assert_eq!(
            CALLS.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "one entry, one call",
        );
    }

    /// The default is upstream's own substitution: no hook declared means
    /// `def confirm_enter_jit(*args): return True` (`warmstate.py`).
    #[test]
    fn no_declared_hook_confirms_every_entry() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        assert!(ws.confirm_enter_jit(&[0], &[], &[]));
        assert!(ws.confirm_enter_jit(&[i64::MAX], &[], &[]));
    }

    /// `warmspot.py` `_make_hook_graph(..., onlygreens=False)` packs greens
    /// then reds. Each green word uses its `_green_args_spec` type
    /// (`warmstate.py` `make_entry_point` `confirm_enter_jit(*args)`).
    #[test]
    fn confirm_enter_jit_packs_typed_greens_then_reds() {
        let _test_gil = crate::test_gil();
        static SEEN0: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
        static SEEN1: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static SEEN2: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static SEEN3: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static SEEN_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        fn record(args: &[Value]) -> bool {
            SEEN_LEN.store(args.len(), std::sync::atomic::Ordering::Relaxed);
            SEEN0.store(args[0].as_int(), std::sync::atomic::Ordering::Relaxed);
            SEEN1.store(
                args[1].as_ref().as_usize(),
                std::sync::atomic::Ordering::Relaxed,
            );
            SEEN2.store(
                args[2].as_float().to_bits(),
                std::sync::atomic::Ordering::Relaxed,
            );
            SEEN3.store(
                args[3].as_ref().as_usize(),
                std::sync::atomic::Ordering::Relaxed,
            );
            true
        }

        let ws = WarmEnterState::new(3);
        ws.set_confirm_enter_jit(Some(record));
        let greens = [7i64, 0x1000, 1.5f64.to_bits() as i64];
        let types = [GreenType::Int, GreenType::Ref, GreenType::Float];
        let reds = [Value::Ref(GcRef(0x2000))];
        assert!(ws.confirm_enter_jit(&greens, &types, &reds));
        assert_eq!(SEEN_LEN.load(std::sync::atomic::Ordering::Relaxed), 4);
        let packed = [
            Value::Int(SEEN0.load(std::sync::atomic::Ordering::Relaxed)),
            Value::Ref(GcRef(SEEN1.load(std::sync::atomic::Ordering::Relaxed))),
            Value::Float(f64::from_bits(
                SEEN2.load(std::sync::atomic::Ordering::Relaxed),
            )),
            Value::Ref(GcRef(SEEN3.load(std::sync::atomic::Ordering::Relaxed))),
        ];
        assert_eq!(
            packed,
            [
                Value::Int(7),
                Value::Ref(GcRef(0x1000)),
                Value::Float(1.5),
                Value::Ref(GcRef(0x2000)),
            ]
        );
    }

    /// warmstate.py — typed variant of `maybe_compile_and_run`.
    /// Upstream installs the JitCell lazily at `bound_reached`
    /// (warmstate.py): each tick under threshold returns
    /// without writing to the celltable; on the threshold tick, the
    /// cell is created with `comparekey` and installed via
    /// `jitcounter.install_new_cell`. The typed entry point preserves
    /// that lifecycle — pre-threshold ticks see no cell installed,
    /// only the bucket counter ticks.
    #[test]
    fn maybe_compile_with_key_lazily_installs_on_threshold_tick() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        let key = GreenKey::new(vec![7, 9]);

        // Tick 1, 2: not hot. Cell is NOT yet installed — upstream
        // `maybe_compile_and_run` only allocates at `bound_reached`
        // (warmstate.py).
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
            HotResult::NotHot
        ));
        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l)).is_none(),
            "cold ticks must not install a cell (warmstate.py:466-468)",
        );
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
            HotResult::NotHot
        ));
        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l)).is_none(),
            "second cold tick still no cell",
        );

        // Tick 3: threshold reached → `start_tracing_cell`
        // installs a cell carrying `comparekey = key` (typed) and
        // sets the TRACING flags.
        match GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)) {
            HotResult::StartTracing => {}
            _ => panic!("expected StartTracing"),
        }

        let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("cell installed at threshold tick");
        assert_eq!(
            &cell.greens[..],
            &key.values[..],
            "comparekey populated on lazy install (warmstate.py:438-439)",
        );
        assert!(cell.is_tracing(), "JC_TRACING flag set on threshold tick");
    }

    /// The whole-table sweeps must walk each chain, not just its head.
    ///
    /// A table slot yields a chain HEAD, so a sweep that does not follow
    /// `next` silently skips every chained cell. "majit-metainterp: count
    /// chained cells in get_stats, not bucket heads" fixed exactly
    /// this in `get_stats`; the fix was filed at one access path and the
    /// remaining siblings kept the defect.
    ///
    /// `invalidate_all` is the one that costs a wrong answer rather than a
    /// leak: a chained cell whose token is never invalidated keeps running
    /// compiled code built under a retracted assumption.
    ///
    /// The token lives on the CHAINED cell and the head is left tokenless, so
    /// a head-only sweep reaches nothing at all — the assertions below fail
    /// before the fix.
    #[test]
    fn whole_table_sweeps_reach_chained_cells_not_only_heads() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);

        let key_head = GreenKey::new(vec![100, 200]);
        let key_tail = GreenKey::new(vec![300, 400]);
        let bucket = key_tail.get_uhash();

        // TRACING keeps the head non-removable so the second install chains
        // behind it rather than replacing it (counter.py install_new_cell).
        let head = {
            let _zbh_pin = GreenRefPin::pin_slices(&key_head.values, &key_head.types);
            let mut _zbh_live = GreenKey::from_greenargs(&key_head.values, &key_head.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        head.flags.insert(JcFlags::JC_TRACING);
        ws.install_new_cell(bucket, Some(head));

        const CHAINED_TOKEN: i64 = 0x5EED_0003;
        let chained_token = make_token(CHAINED_TOKEN);
        // `alive_loops` is the token's only strong owner once the cell's
        // handle is weak (`warmstate.py:188`, `memmgr.py:9-14`).
        ws.memory_manager.keep_loop_alive(&chained_token);
        let tail = {
            let _zbh_pin = GreenRefPin::pin_slices(&key_tail.values, &key_tail.types);
            let mut _zbh_live = GreenKey::from_greenargs(&key_tail.values, &key_tail.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        tail.flags.insert(JcFlags::JC_TRACING);
        tail.set_procedure_token(Arc::clone(&chained_token), false);
        ws.install_new_cell(bucket, Some(tail));

        // The token is on the chained cell, never on the head.
        let chain_head = ws.lookup_chain(bucket).expect("bucket has a head");
        assert!(
            !chain_head.has_seen_a_procedure_token(),
            "fixture requires a tokenless head, or a head-only sweep would pass"
        );
        assert!(
            // SAFETY: this test starts no collection.
            unsafe { chain_head.next.get() }.is_some_and(|c| c.has_seen_a_procedure_token()),
            "fixture requires the token on the CHAINED cell"
        );

        // 1. the chained cell's weak handle upgrades to the planted token.
        assert!(
            // SAFETY: this test starts no collection.
            unsafe { chain_head.next.get() }
                .and_then(|c| c.seen_procedure_token())
                .is_some_and(|tok| Arc::ptr_eq(&tok, &chained_token)),
            "a token on a chained cell must be findable"
        );

        // 2. invalidate_all — the correctness one.
        ws.invalidate_all();
        let head = ws.lookup_chain(bucket).expect("chain survives");
        // SAFETY: this test starts no collection.
        let chained = unsafe { head.next.get() }.expect("chain survives invalidate_all");
        assert!(
            chained
                .seen_procedure_token()
                .is_some_and(|t| t.is_invalidated()),
            "invalidate_all must invalidate a CHAINED cell's token — skipping \
             it leaves compiled code live under a retracted assumption"
        );
    }

    /// warmstate.py — `JitCell.get_jitcell_for_args(*greenargs)`
    /// walks the per-bucket chain by `comparekey` to read AND mutate
    /// the cell associated with `greenargs`. A hash-form delegate
    /// would alias colliding GreenKeys to the same head and read /
    /// write the wrong cell's `JC_TRACING` / `JC_COMPILED` flags.
    ///
    /// The test simulates a hash collision by directly installing two
    /// cells in the SAME bucket via [`WarmEnterState::install_new_cell`]:
    /// `key_a` carries `JC_TRACING`, `key_b` is fresh. After installs,
    /// `install_new_cell` folds non-removable cells to the front, so
    /// the chain becomes `head=key_a (TRACING) -> tail=key_b`.
    ///
    /// `maybe_compile_with_key(&key_b)` must return `NotHot` (cell B
    /// has no flags). A hash-form read path would see the head
    /// (`key_a`) and incorrectly return `AlreadyTracing`.
    #[test]
    fn maybe_compile_with_key_walks_chain_for_state_under_hash_collision() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        // Same hash bucket for both keys — install_new_cell takes the
        // bucket explicitly so we don't need a real `get_uhash`
        // collision in the GreenKey values.
        let key_b = GreenKey::new(vec![300, 400]);
        let key_a = GreenKey::new(vec![100, 200]);
        let bucket = key_b.get_uhash();

        // Pre-install A at B's bucket. JC_TRACING keeps A non-removable
        // (counter.py install_new_cell should_remove gate) so the next install
        // chains B behind A.
        let cell_a = {
            let _zbh_pin = GreenRefPin::pin_slices(&key_a.values, &key_a.types);
            let mut _zbh_live = GreenKey::from_greenargs(&key_a.values, &key_a.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        cell_a.flags.insert(JcFlags::JC_TRACING);
        ws.install_new_cell(bucket, Some(cell_a));

        // Install B at the same bucket. install_new_cell folds A in
        // front; resulting chain shape: head=A (TRACING) → tail=B.
        let cell_b = {
            let _zbh_pin = GreenRefPin::pin_slices(&key_b.values, &key_b.types);
            let mut _zbh_live = GreenKey::from_greenargs(&key_b.values, &key_b.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        // A live token keeps B out of the tokenless `cleanup_chain` arm.
        let token_b = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
        ws.memory_manager.keep_loop_alive(&token_b);
        cell_b.set_procedure_token(Arc::clone(&token_b), true);
        ws.install_new_cell(bucket, Some(cell_b));

        // Sanity — chain order matches the install_new_cell contract.
        let head = ws.lookup_chain(bucket).expect("bucket has a head");
        assert_eq!(&head.greens[..], &key_a.values[..]);
        assert!(head.is_tracing(), "head A carries the TRACING flag");
        // SAFETY: this test starts no collection.
        let chained = unsafe { head.next.get() }.expect("chained tail exists after second install");
        assert_eq!(&chained.greens[..], &key_b.values[..]);
        assert!(!chained.is_tracing(), "B is fresh");

        // Without the chain-walk fix, `maybe_compile_with_key(&key_b)`
        // would delegate to `maybe_compile(hash)`, hit `cells.get(&hash)`,
        // see the head A's TRACING flag and return AlreadyTracing —
        // contaminating B's lookup with A's tracing state. With the fix
        // it walks the chain by comparekey and reads B's clean state
        // (NotHot path: counter ticks under threshold).
        match GreenRefPin::with(&key_b, |__p, __l| ws.maybe_compile_with_key(__p, __l)) {
            HotResult::AlreadyTracing => panic!(
                "maybe_compile_with_key(&key_b) aliased to head A's TRACING flag — \
                 chain walk by comparekey is broken (warmstate.py:455-465 parity)"
            ),
            HotResult::NotHot | HotResult::StartTracing | HotResult::RunCompiled => {}
        }

        // Cell A's TRACING flag must remain on A, not migrate to B.
        let head_after = ws.lookup_chain(bucket).expect("bucket head still exists");
        assert!(
            head_after.is_tracing(),
            "head A's TRACING flag must persist across maybe_compile_with_key(&key_b)",
        );
        assert_eq!(&head_after.greens[..], &key_a.values[..]);
        // SAFETY: this test starts no collection.
        let chained_after = unsafe { head_after.next.get() }.expect("chained tail still present");
        assert_eq!(&chained_after.greens[..], &key_b.values[..]);
        assert!(
            !chained_after.is_tracing(),
            "B must not have inherited A's TRACING flag (counter under threshold)",
        );
    }

    /// The hash form flags the installed cell. ONE green key through the
    /// typed form owns one cell; a later hash write does not chain a sibling.
    #[test]
    fn one_key_through_a_hash_and_a_typed_entry_point_uses_one_cell() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![100, 200]);

        assert_eq!(ws.get_stats().num_cells, 0);
        assert!(ws.get_cell(key.get_uhash()).is_none());

        GreenRefPin::with(&key, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        assert_eq!(ws.occupied_buckets(), 1, "one bucket");
        assert_eq!(ws.get_stats().num_cells, 1, "typed form installs one cell");
        ws.disable_noninlinable_function(key.get_uhash());
        assert_eq!(
            ws.get_stats().num_cells,
            1,
            "hash form does not install a sibling",
        );
        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
                .unwrap()
                .flags
                .get()
                .contains(JcFlags::JC_DONT_TRACE_HERE),
            "hash form on an installed cell sets DONT_TRACE_HERE",
        );
        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
                .unwrap()
                .comparekey_matches(&key)
        );
        assert_eq!(
            &GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
                .unwrap()
                .greens[..],
            &key.values[..],
        );
    }

    /// The typed `_for_key` forms must select the cell belonging to the key,
    /// not whichever cell heads the bucket.
    ///
    /// Non-vacuity comes from the fixture, not from trust: both tests first
    /// assert that the bucket head is the *comparator-less* cell, so a
    /// head-reading implementation is provably looking at the wrong object.
    /// Against the hash-delegating forms these read `None` and `false`
    /// respectively.
    #[test]
    fn mark_as_being_traced_for_key_marks_the_keys_own_cell_not_the_bucket_head() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![300, 400]);

        // A hash-form writer squats the bucket with a comparator-less cell.
        GreenRefPin::with(&key, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });

        GreenRefPin::with(&key, |__p, __l| ws.mark_as_being_traced_for_key(__p, __l));

        // Delegating to the hash form set TRACING on the comparator-less head
        // and left the key still owning no cell at all.
        let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("the key must own a cell reachable by comparekey");
        assert!(
            cell.flags.get().contains(JcFlags::JC_TRACING),
            "TRACING must land on the key's own cell",
        );
        assert_eq!(
            cell.derived_state(),
            BaseJitCellState::Tracing,
            "and so must the state transition",
        );
    }

    #[test]
    fn get_cell_for_key_returns_the_keys_cell_not_whichever_heads_the_bucket() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![500, 600]);

        GreenRefPin::with(&key, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        GreenRefPin::with(&key, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        assert_eq!(ws.occupied_buckets(), 1, "one bucket");
        assert_eq!(ws.get_stats().num_cells, 1, "one cell");

        assert!(
            ws.get_cell(key.get_uhash())
                .expect("bucket is occupied")
                .comparekey_matches(&key),
            "the hash key names the cell the typed key stamped",
        );

        let cell = GreenRefPin::with(&key, |__p, __l| ws.get_cell_for_key(__p, __l))
            .expect("the key owns a cell");
        assert!(
            cell.comparekey_matches(&key),
            "get_cell_for_key must return the cell that matches the key",
        );
    }

    /// The typed creators must write to the key's own cell, not squat a new
    /// comparator-less one beside it.
    ///
    /// Same fixture discipline as the pair above: a hash-form writer takes the
    /// bucket first and the assertion that it owns nothing typed runs *before*
    /// the call under test, so a form that delegated to the hash creator would
    /// be provably writing to the comparator-less head. Against the hash forms
    /// these read `None` at the `lookup_chain_with_key` line.
    #[test]
    fn attach_procedure_to_interp_for_key_installs_on_the_keys_own_cell() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![700, 800]);

        GreenRefPin::with(&key, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        assert!(GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l)).is_some());
        GreenRefPin::with(&key, |__p, __l| ws.mark_as_being_traced_for_key(__p, __l));

        let token = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
        GreenRefPin::with(&key, |__p, __l| {
            ws.attach_procedure_to_interp_for_key(__p, __l, Arc::clone(&token))
        });

        let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("the key must own a cell reachable by comparekey");
        assert!(
            cell.get_procedure_token().is_some(),
            "the procedure token must land on the key's own cell",
        );
        assert!(
            cell.flags.get().contains(JcFlags::JC_TRACING),
            "attach_procedure_to_interp does not touch cell.flags",
        );
    }

    /// `warmstate.py maybe_compile_and_run` reads a procedure token
    /// only off a cell whose `comparekey(*greenargs)` already matched. The
    /// hash form reads the bucket head, which on a chained bucket is a
    /// different cell.
    ///
    /// Same fixture discipline as the pair above: the hash-form writer takes
    /// the bucket first, so the head is provably the comparator-less cell and
    /// a head-reading lookup is looking at the wrong object.
    #[test]
    fn get_procedure_token_for_key_reads_the_keys_own_cell_not_the_bucket_head() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![1100, 1200]);

        GreenRefPin::with(&key, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        let token = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
        GreenRefPin::with(&key, |__p, __l| {
            ws.attach_procedure_to_interp_for_key(__p, __l, Arc::clone(&token))
        });

        assert!(!ws.bucket_is_chained(key.get_uhash()));
        assert!(
            ws.get_procedure_token(key.get_uhash()).is_some(),
            "the hash key names the cell that holds the token",
        );

        let found = GreenRefPin::with(&key, |__p, __l| ws.get_procedure_token_for_key(__p, __l))
            .expect("the typed form must find the token on the key's own cell");
        assert!(
            Arc::ptr_eq(&found, &token),
            "and it must be the very token installed under this key",
        );
    }

    /// The second green of a two-`Int` key beginning with `first` that makes it
    /// hash to the same bucket as `other`.
    ///
    /// Constructed rather than searched. `get_uhash` folds
    /// `x = (x ^ hash_whatever(tp, v)) * GREEN_UHASH_MULT` (warmstate.py)
    /// and `hash_whatever(Int, v)` is `v` itself, so with the multiply the same
    /// on both sides the two hashes agree exactly when the pre-multiply words
    /// do — one xor away. A searched collision would pin the hash function; the
    /// subject here is what a chained bucket does.
    fn colliding_last_green(other: &GreenKey, first: i64) -> i64 {
        use majit_ir::{GREEN_UHASH_SEED, GreenType, green_uhash_step};
        assert_eq!(other.values.len(), 2, "written for two-green Int keys");
        let other_prefix = green_uhash_step(GREEN_UHASH_SEED, GreenType::Int, other.values[0]);
        let this_prefix = green_uhash_step(GREEN_UHASH_SEED, GreenType::Int, first);
        (this_prefix ^ other_prefix ^ (other.values[1] as u64)) as i64
    }

    /// A token that answers `has_compiled_code()`, which is what both halves of
    /// the entry gate test. The payload is never read — `has_compiled_code` is
    /// `self.compiled.get().is_some()` — so its type only has to satisfy the
    /// `Any + Send` bound.
    fn token_with_compiled_code() -> Arc<JitCellToken> {
        let token = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
        token.set_compiled(Box::new(()));
        assert!(token.has_compiled_code());
        token
    }

    /// **The entry path decides on one cell and executes off another.**
    ///
    /// `jitdriver.rs entry_cell_has_compiled_code` resolves a chained bucket
    /// through `comparekey` — `has_compiled_loop_for_key`, i.e.
    /// `get_procedure_token_for_key` — but the runner it then calls,
    /// `MetaInterp::run_compiled_detailed_with_values_at_dispatch_key`, reads
    /// `warm_state.get_procedure_token(hash)`: the bucket HEAD.
    ///
    /// [`get_procedure_token_for_key_reads_the_keys_own_cell_not_the_bucket_head`]
    /// above pins the reader in isolation, and its head cell holds no token at
    /// all — so the entry it models DECLINES, which is safe. This one gives the
    /// head a compiled token of its own, which is the shape a real collision
    /// between two warm keys has, and then nothing declines: the decision is
    /// about the chained cell's artifact and the execution is the head cell's.
    ///
    /// `warmstate.py` reaches a token only through the cell it has
    /// already matched on greens + comparekey + `get_uhash` together, so the
    /// two can never name different objects upstream. `warmstate.py/511`
    /// then carries that resolved `procedure_token` to the executor
    /// (`raise EnterJitAssembler(procedure_token, *execute_args)`) rather than
    /// handing on the key for a second lookup — which is why upstream has no
    /// second reader that could disagree.
    ///
    /// The entry path now carries the token the same way: `back_edge_internal`
    /// binds it at the decision and hands it to
    /// `MetaInterp::execute_assembler_at_dispatch_key` as an argument, so on
    /// that route there is no longer a second reader for the resolved key to
    /// keep honest — only the one modelled below. The u64 reader survives for
    /// callers that reach a run without having decided anything about the cell
    /// first, which is what the `executed` line stands in for.
    ///
    /// # What this used to pin, and what it pins now
    ///
    /// This is the rewritten body of the `#[ignore]`d pin
    /// `the_entry_decision_and_the_entry_execution_can_name_different_tokens`,
    /// rewritten with the repo owner's explicit approval. The fixture below —
    /// two cells, one bucket, a compiled token each — is the original's,
    /// unchanged. The assertion is inverted from "these two readers disagree,
    /// and that is the open defect" to "these two readers resolve through one
    /// cell key, so they cannot disagree", which is what the cell-unique-key
    /// migration makes true.
    ///
    /// **Pre-migration failure, recorded from the run that authorised this
    /// rewrite.** On `add4516a533` the same fixture and the same final
    /// assertion, with the executed side reading `chained_key.get_uhash()` —
    /// the raw bucket hash, which is the only u64 the runner had to carry
    /// then — reports:
    ///
    /// ```text
    /// thread 'warmstate::tests::the_entry_decision_and_the_entry_execution_can_name_different_tokens'
    /// panicked at majit/majit-metainterp/src/warmstate.rs:4842:9:
    /// the entry decided `chained_key` has compiled code and then ran a DIFFERENT
    /// key's artifact: decided token #2, executed token #1. The two must resolve
    /// through the same cell.
    /// ```
    ///
    /// The old pin's stated blocker — a u64-keyed artifact table with one
    /// slot per hash, so two colliding keys cannot both file — is what the
    /// migration dissolves rather than works around: the u64 those tables
    /// are keyed by became cell-unique, so two colliding green keys file
    /// two entries and nothing had to move onto the cell.
    ///
    /// **Measured again after the migration, by substitution.** Replacing
    /// `carried` with `bucket` on the `executed` line below — the only
    /// difference between this body and the pre-migration one — reproduces the
    /// same failure on the migrated tree:
    ///
    /// ```text
    /// panicked at majit/majit-metainterp/src/warmstate.rs:5127:9:
    /// the entry decided `chained_key` has compiled code and then ran a DIFFERENT
    /// key's artifact: decided token #2, executed token #1.
    /// ```
    ///
    /// So the resolve is what carries this test, not a fixture that stopped
    /// colliding. The last two assertions pin that in-test: the raw bucket
    /// hash still names the HEAD cell's artifact.
    #[test]
    fn the_entry_decision_and_the_entry_execution_resolve_through_one_cell_key() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let head_key = GreenKey::new(vec![2100, 2200]);
        let chained_key = GreenKey::new(vec![2300, colliding_last_green(&head_key, 2300)]);
        let bucket = head_key.get_uhash();
        assert_eq!(
            chained_key.get_uhash(),
            bucket,
            "fixture: the two keys must land in one bucket by their own hash, \
             not by being installed there — `lookup_chain_with_key` starts \
             from `key.get_uhash()`, so a hand-placed cell would simply be \
             unreachable and the test would pass for the wrong reason",
        );
        assert_ne!(
            head_key, chained_key,
            "fixture: and they must be DIFFERENT keys, which is what makes \
             one bucket two artifacts",
        );

        // Installed first, and keepable (a cell holding a procedure token is
        // never `should_remove_jitcell`), so `install_new_cell` folds it in
        // front of the second and it ends up HEADING the bucket.
        let head_token = token_with_compiled_code();
        let head_cell = {
            let _zbh_pin = GreenRefPin::pin_slices(&head_key.values, &head_key.types);
            let mut _zbh_live = GreenKey::from_greenargs(&head_key.values, &head_key.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        head_cell.set_procedure_token(Arc::clone(&head_token), false);
        ws.install_new_cell(bucket, Some(head_cell));

        let chained_token = token_with_compiled_code();
        let chained_cell = {
            let _zbh_pin = GreenRefPin::pin_slices(&chained_key.values, &chained_key.types);
            let mut _zbh_live = GreenKey::from_greenargs(&chained_key.values, &chained_key.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        chained_cell.set_procedure_token(Arc::clone(&chained_token), false);
        ws.install_new_cell(bucket, Some(chained_cell));

        assert!(
            ws.bucket_is_chained(bucket),
            "fixture: both cells must share one bucket, which is the only \
             case in which the two readers can disagree",
        );
        assert!(
            !Arc::ptr_eq(&head_token, &chained_token),
            "fixture: the two cells must hold DIFFERENT artifacts, or the \
             defect has nothing to show",
        );

        // THE RESOLVE, once, at the entry — `jitdriver.rs back_edge_internal`
        // calls `MetaInterp::resolve_cell_key` exactly here, with the bucket
        // hash it arrived with and the greens behind it. Everything after this
        // line carries `carried` and looks nothing up by bucket again.
        let carried = ws.resolve_cell_key(bucket, || chained_key.clone());
        assert_ne!(
            carried, bucket,
            "fixture: the chained cell had to be minted its own key, or the \
             two halves below would agree for the trivial reason",
        );

        // What the driver decides on for `chained_key` — the `comparekey`
        // walk, `has_compiled_loop_for_key`.
        let decided = GreenRefPin::with(&chained_key, |__p, __l| {
            ws.get_procedure_token_for_key(__p, __l)
        })
        .expect("the decision resolves the chain and finds the key's cell");
        assert!(
            Arc::ptr_eq(&decided, &chained_token),
            "the decision is about the chained cell's artifact",
        );

        // What the runner then executes: the u64 reader, handed the key the
        // entry resolved rather than the bucket hash it arrived with.
        let executed = ws
            .get_procedure_token(carried)
            .expect("the carried cell key names the cell the decision matched");

        assert!(
            Arc::ptr_eq(&executed, &decided),
            "the entry decided `chained_key` has compiled code and then ran a \
             DIFFERENT key's artifact: decided token #{}, executed token #{}. \
             The two must resolve through the same cell.",
            decided.number(),
            executed.number(),
        );

        let by_bucket_hash = ws
            .get_procedure_token(bucket)
            .expect("the head cell holds the bucket's raw hash as its key");
        assert!(
            Arc::ptr_eq(&by_bucket_hash, &head_token),
            "the raw hash names the bucket's first occupant, as it always did",
        );
    }

    /// Two typed keys share `get_uhash()`. The second cell's compiled token
    /// is the one `maybe_compile_and_run_decision` reads after
    /// `JC_TRACING | JC_TEMPORARY`. A walk that answered the head cell would
    /// have no token and would tick.
    #[test]
    fn maybe_compile_decision_with_key_runs_the_colliding_cell_under_its_minted_key() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let head = GreenKey::new(vec![2100, 2200]);
        let second = GreenKey::new(vec![2300, colliding_last_green(&head, 2300)]);
        let hash = head.get_uhash();
        assert_eq!(
            second.get_uhash(),
            hash,
            "fixture: the two keys must share get_uhash()",
        );
        assert_ne!(head, second, "fixture: and they must be different keys");

        GreenRefPin::with(&head, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        GreenRefPin::with(&second, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        let minted = GreenRefPin::with(&second, |__p, __l| ws.cell_key_for(__p, __l))
            .expect("the second key owns a cell");
        assert_ne!(
            minted, hash,
            "the second cell must carry the key install_new_cell minted once \
             the raw hash was taken",
        );

        let token = token_with_compiled_code();
        attach_alive_for_key(&ws, &second, token);
        assert!(
            GreenRefPin::with(&second, |__p, __l| ws.lookup_chain_with_key(__p, __l))
                .is_some_and(|cell| cell.is_compiled()),
            "fixture: the second cell holds a live compiled token",
        );

        assert!(
            matches!(
                GreenRefPin::with(&second, |__p, __l| ws.maybe_compile_decision_with_key(
                    __p,
                    __l,
                    &[]
                )),
                HotResult::RunCompiled
            ),
            "the second cell's compiled metadata lives under its minted key",
        );
    }

    /// A producer that reaches a chained bucket with no greens DECLINES rather
    /// than guessing which sibling was meant.
    ///
    /// This is the answer to the hazard the former hash-form installers leave
    /// behind. That population is not a list kept in prose but a property of
    /// one function: a creator is exactly a caller of
    /// [`WarmEnterState::ensure_cell_for_key`]. The hash form no longer installs; Anything
    /// reaching the celltable with a `&GreenKey` goes through
    /// `ensure_cell_for_key` instead and stores its comparator. A cell with no
    /// comparator cannot be told from a colliding neighbour by any mechanism —
    /// upstream cannot even express the state, since `JitCell.__init__`
    /// (warmstate.py) always stores the greens.
    ///
    /// So the resolve does not try. With no greens it answers the raw bucket
    /// hash, which names the bucket's ORIGINAL occupant — the cell that took
    /// the hash as its key — and names nothing at all once that cell is gone.
    /// That is a miss, and a miss is the honest port: a `None` from
    /// `cell_key_for` and a raw hash naming no cell both dead-end in the same
    /// "not found" arm `maybe_compile_and_run` has at warmstate.py.
    #[test]
    fn a_chained_bucket_reached_without_greens_answers_the_first_occupant() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let first = GreenKey::new(vec![3500, 3600]);
        let second = GreenKey::new(vec![3700, colliding_last_green(&first, 3700)]);
        let bucket = first.get_uhash();

        // A procedure token keeps the first cell non-removable, so the second
        // install chains it rather than pruning it (counter.py install_new_cell's
        // `should_remove_jitcell` gate — a cold, tokenless cell is dropped).
        let token = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
        attach_alive_for_key(&ws, &first, token);
        let first_key = GreenRefPin::with(&first, |__p, __l| ws.cell_key_for(__p, __l))
            .expect("the first key owns the cell it just installed");
        let second_key = GreenRefPin::with(&second, |__p, __l| ws.ensure_cell_key(__p, __l));
        assert!(
            ws.bucket_is_chained(bucket),
            "fixture: the two keys must share a bucket",
        );

        assert_eq!(
            first_key, bucket,
            "the first occupant keeps the raw hash, so every workload that \
             never collides is bit-for-bit unchanged",
        );
        assert_ne!(second_key, bucket, "the second had to be minted one");
        assert_eq!(
            ws.sole_cell_key(bucket),
            None,
            "and a greens-less producer gets no answer from the bucket: two \
             candidates, nothing to choose between them",
        );

        // Which leaves the raw hash, and the raw hash names the first
        // occupant — never the minted sibling.
        assert_eq!(
            ws.cell_by_key(bucket).and_then(|cell| cell.cell_key()),
            Some(first_key),
        );
    }

    /// The one-walk resolve answers an ambiguous bucket with no greens exactly
    /// as the two readers it replaced did.
    ///
    /// [`WarmEnterState::resolved_cell`] folds
    /// [`WarmEnterState::cell_keys_at`] and [`WarmEnterState::cell_by_key`]
    /// into a single traversal, and its `(count > 1, greenargs: None)` arm is
    /// the one that cannot be checked against a caller's greens: it reports the
    /// raw hash and whatever cell that hash names. That arm reaches the cell
    /// through `by_key`, a candidate noted DURING the walk, where the readers
    /// it replaced reached it by walking back from the key — so the two can
    /// only be shown to agree on a bucket that actually holds more than one
    /// candidate, which is the fixture below.
    #[test]
    fn an_ambiguous_bucket_resolved_without_greens_names_the_cell_its_key_names() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let first = GreenKey::new(vec![4100, 4200]);
        let second = GreenKey::new(vec![4300, colliding_last_green(&first, 4300)]);
        let bucket = first.get_uhash();

        // A procedure token keeps the first cell non-removable so the second
        // install chains it rather than pruning it — the same shape
        // `a_chained_bucket_reached_without_greens_answers_the_first_occupant`
        // builds, because a single-candidate bucket takes the `(1, _)` arm and
        // never reaches the branch under test.
        let token = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
        attach_alive_for_key(&ws, &first, token);
        let first_key = GreenRefPin::with(&first, |__p, __l| ws.cell_key_for(__p, __l))
            .expect("the first key owns the cell it just installed");
        let _second_key = GreenRefPin::with(&second, |__p, __l| ws.ensure_cell_key(__p, __l));

        let (count, first_found) = ws.cell_keys_at(bucket);
        assert!(
            count > 1,
            "fixture: the bucket must own two candidates, or the resolve takes              its single-candidate arm and the branch under test never runs",
        );
        assert_eq!(
            first_found,
            Some(first_key),
            "fixture: and the first of them is the occupant that kept the raw              hash",
        );

        let (cell_key, cell) = ws.resolved_cell(bucket, None);
        assert_eq!(
            cell_key, bucket,
            "with no greens to settle the bucket, the resolve reports the raw              hash, exactly as `sole_cell_key` declines and `resolve_cell_key`              falls back",
        );

        let by_key = ws
            .cell_by_key(bucket)
            .expect("the raw hash names the bucket's original occupant");
        let cell = cell.expect("and the resolve hands that same cell back");
        assert!(
            Arc::ptr_eq(&cell, &by_key),
            "the cell noted during the walk must BE the one a walk back from              the key finds, not merely one with equal fields",
        );
        assert_eq!(cell.cell_key(), Some(first_key));
    }

    /// The number of cells linked at `hash`'s table slot, counting the
    /// neighbours the index truncation put there as well as `hash`'s own.
    fn chain_len(ws: &WarmEnterState, hash: u64) -> usize {
        let mut len = 0;
        let mut cell = ws.lookup_chain(hash);
        while let Some(c) = cell {
            len += 1;
            // SAFETY: the walk reaches no safepoint.
            cell = unsafe { c.next.get().map(|next| next.to_arc()) };
        }
        len
    }

    /// **Three DIFFERENT full hashes share ONE chain, because the table index
    /// is a truncation of the hash.**
    ///
    /// counter.py `self.celltable = [None] * size` sizes the table once,
    /// and counter.py reads it at `self._get_index(hash)`, which
    /// "truncates the hash to 32 bits, and then keep the *highest* remaining
    /// bits" (counter.py). Both halves of that truncation are pinned
    /// here: one sibling differs from the subject only BELOW the shift, the
    /// other only ABOVE bit 31, so all three hashes are pairwise distinct and
    /// `_get_index` still maps them to one slot.
    ///
    /// A table keyed by the whole 64-bit hash cannot express this state at all.
    /// Three distinct hashes are three separate entries there, each holding a
    /// one-cell chain, so the assertions below read 1 instead of 3 — which is
    /// what makes this test about the table's geometry and not about
    /// `install_new_cell`'s linking, already covered elsewhere.
    ///
    /// The second half is the property the truncation must NOT cost: sharing a
    /// chain with strangers must not make any of the three hashes ambiguous.
    /// Upstream separates them with `cell.comparekey(*greenargs)`
    /// (warmstate.py); a caller holding no greens separates them by the
    /// full hash the cell key preserves ([`WarmEnterState::cell_keys_at`]).
    #[test]
    fn three_distinct_hashes_sharing_a_truncated_index_share_one_chain() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);

        // `_get_index` truncates, so distinct hashes can share a slot.
        let owned = keys_sharing_index(|h| ws.counter._get_index(h), 3);
        let subject = owned[0].clone();
        let below_the_shift = owned[1].clone();
        let above_bit_31 = owned[2].clone();
        let keys = [&subject, &below_the_shift, &above_bit_31];
        let hashes: Vec<u64> = keys.iter().map(|k| k.get_uhash()).collect();

        assert_ne!(hashes[0], hashes[1], "fixture: three DIFFERENT hashes");
        assert_ne!(hashes[0], hashes[2]);
        assert_ne!(hashes[1], hashes[2]);
        for hash in &hashes {
            assert_eq!(
                ws.counter._get_index(*hash),
                ws.counter._get_index(hashes[0]),
                "fixture: one table slot for all three",
            );
        }

        // A procedure token each, so `should_remove_jitcell` keeps every cell
        // and the slot really chains rather than pruning back to one
        // (counter.py install_new_cell).
        let mut tokens = Vec::new();
        for key in keys {
            let token = token_with_compiled_code();
            GreenRefPin::with(key, |__p, __l| {
                ws.attach_procedure_to_interp_for_key(__p, __l, Arc::clone(&token))
            });
            tokens.push(token);
        }

        assert_eq!(
            ws.occupied_buckets(),
            1,
            "the fixed-size table put all three under one index",
        );
        assert_eq!(
            chain_len(&ws, hashes[0]),
            3,
            "and the chain there holds all three cells — the state a table \
             keyed by the whole hash has no way to reach",
        );
        assert_eq!(ws.get_stats().num_cells, 3, "three cells, one slot");

        // Sharing a chain with strangers must not cost any of them its
        // identity: each hash still owns exactly one cell, and it is its own.
        for (i, key) in keys.iter().enumerate() {
            assert!(
                !ws.bucket_is_chained(hashes[i]),
                "the OTHER two cells are not this hash's candidates",
            );
            assert_eq!(
                ws.sole_cell_key(hashes[i]),
                Some(hashes[i]),
                "so the greens-less reader still answers, and with this \
                 hash's own cell",
            );
            assert_eq!(
                GreenRefPin::with(&key, |__p, __l| ws.cell_key_for(__p, __l)),
                Some(hashes[i])
            );
            let token =
                GreenRefPin::with(&key, |__p, __l| ws.get_procedure_token_for_key(__p, __l))
                    .expect("each key kept the token installed for it");
            assert!(
                Arc::ptr_eq(&token, &tokens[i]),
                "and it is that key's token, not a chain neighbour's",
            );
        }
    }

    /// **A hash that owns NO cell must not be answered with the cell of a
    /// truncation neighbour that happens to share its slot.**
    ///
    /// This is the hazard the fixed-size table introduces and the reason the
    /// greens-less readers count by full hash. `counter.py lookup_chain` hands back
    /// `celltable[self._get_index(hash)]` and every upstream walk over it is
    /// gated on `cell.comparekey(*greenargs)` (warmstate.py, :599-603,
    /// :634-638), so a slot occupant belonging to another green key is passed
    /// over. A reader that took "one cell in the slot" for "one candidate"
    /// would instead resolve this hash to the resident's cell and read its
    /// procedure token — a compiled loop belonging to different greens.
    ///
    /// Against a `head.next.is_end()` rule this reads `Some(resident_hash)`
    /// and `resolve_cell_key` returns the resident's key.
    #[test]
    fn a_hash_owning_no_cell_is_not_answered_with_a_slot_neighbours() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);

        // Two hashes that share `_get_index` and therefore one table slot.
        let pair = keys_sharing_index(|h| ws.counter._get_index(h), 2);
        let resident = pair[0].clone();
        let stranger = pair[1].clone();
        let resident_hash = resident.get_uhash();
        let stranger_hash = stranger.get_uhash();
        assert_ne!(resident_hash, stranger_hash, "fixture: different hashes");
        assert_eq!(
            ws.counter._get_index(stranger_hash),
            ws.counter._get_index(resident_hash),
            "fixture: one table slot",
        );

        let token = token_with_compiled_code();
        GreenRefPin::with(&resident, |__p, __l| {
            ws.attach_procedure_to_interp_for_key(__p, __l, Arc::clone(&token))
        });
        assert_eq!(
            chain_len(&ws, stranger_hash),
            1,
            "fixture: the slot holds exactly one cell, and it is not this \
             hash's — the shape in which a slot-counting reader is wrong",
        );

        assert_eq!(
            ws.sole_cell_key(stranger_hash),
            None,
            "the one occupant is another hash's, so this hash has no candidate",
        );
        assert_eq!(
            ws.resolve_cell_key(stranger_hash, || stranger.clone()),
            stranger_hash,
            "and the resolve is a miss returning the hash itself, not the \
             resident's key",
        );
        assert!(
            ws.get_procedure_token(stranger_hash).is_none(),
            "so nothing hands back a loop compiled for different greens",
        );
        assert!(
            GreenRefPin::with(&stranger, |__p, __l| ws
                .get_procedure_token_for_key(__p, __l))
            .is_none()
        );

        // The resident is untouched by any of this.
        assert_eq!(ws.sole_cell_key(resident_hash), Some(resident_hash));
        assert!(
            GreenRefPin::with(&resident, |__p, __l| ws
                .get_procedure_token_for_key(__p, __l))
            .is_some_and(|t| Arc::ptr_eq(&t, &token)),
        );
    }

    /// **A bucket that has to mint twice must get two different keys.**
    ///
    /// [`WarmEnterState::mint_cell_key`] retries `green_uhash_step` against the
    /// live key set, which only terminates if the candidate MOVES between
    /// retries. Mixing the serial into the accumulator instead of passing it as
    /// the folded value cancels it — `green_uhash_step(bucket ^ serial, Int,
    /// serial)` folds `(bucket ^ serial) ^ serial`, which is `bucket` — so
    /// every retry re-proposes the single number `bucket * GREEN_UHASH_MULT`.
    /// The first mint in a bucket takes it and the second spins forever.
    ///
    /// Three cells in one bucket is the smallest state that asks for two mints,
    /// and nothing exotic reaches it: `install_new_cell` (counter.py)
    /// chains every cell whose `should_remove_jitcell` is false, so three warm
    /// keys sharing a bucket is enough.
    ///
    /// A regression does not reach an assertion: it hangs in
    /// `mint_cell_key`'s retry loop because every retry proposes the same key.
    #[test]
    fn a_bucket_that_mints_twice_gets_two_different_keys() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let first = GreenKey::new(vec![9100, 9200]);
        let second = GreenKey::new(vec![9300, colliding_last_green(&first, 9300)]);
        let third = GreenKey::new(vec![9400, colliding_last_green(&first, 9400)]);
        let bucket = first.get_uhash();
        assert_eq!(second.get_uhash(), bucket, "fixture: one bucket");
        assert_eq!(third.get_uhash(), bucket, "fixture: three keys");

        // A procedure token each, so `should_remove_jitcell` keeps all three
        // and the bucket really chains rather than pruning down to one.
        let mut keys = Vec::new();
        for key in [&first, &second, &third] {
            let token = token_with_compiled_code();
            attach_alive_for_key(&ws, key, token);
            keys.push(
                GreenRefPin::with(&key, |__p, __l| ws.cell_key_for(__p, __l))
                    .expect("each key owns the cell just installed for it"),
            );
        }

        assert_eq!(keys[0], bucket, "the first occupant keeps the raw hash");
        assert_ne!(keys[1], keys[0], "the second had to be minted one");
        assert_ne!(
            keys[2], keys[1],
            "and the third must be minted a DIFFERENT one, or the two cells \
             share an identity and the artifact tables indexed by it collapse",
        );
        assert_ne!(keys[2], keys[0]);
        for (key, cell_key) in [&first, &second, &third].iter().zip(&keys) {
            assert_eq!(
                ws.cell_by_key(*cell_key).and_then(|cell| cell.cell_key()),
                Some(*cell_key),
                "each minted key must name its own cell",
            );
            assert_eq!(
                GreenRefPin::with(&key, |__p, __l| ws.cell_key_for(__p, __l)),
                Some(*cell_key)
            );
        }
    }

    /// **Two readers of one raw hash inspected two different buckets.**
    ///
    /// [`WarmEnterState::resolve_cell_key`] asks
    /// [`WarmEnterState::bucket_is_chained`] whether a `GreenKey` has to be
    /// built at all, and answers from [`WarmEnterState::sole_cell_key`] when it
    /// does not. Both take a raw green-key hash, but they reached the celltable
    /// by different routes: `bucket_is_chained` went through
    /// [`WarmEnterState::bucket_of`], which maps a CELL KEY to the bucket that
    /// cell lives in, while `sole_cell_key` indexed the celltable directly.
    ///
    /// The routes agree on every number that is not a live minted key, and a
    /// minted key is reachable as a raw hash: `mint_cell_key` steps
    /// `green_uhash_step` against the live set and every `u64` is a hash some
    /// green key produces (see its doc), so [`gk_with_uhash`] builds the
    /// green key whose own hash IS the minted number. `bucket_of` then sent
    /// `bucket_is_chained` to the minted cell's bucket while `sole_cell_key`
    /// read the bucket the hash names — two buckets, one number, opposite
    /// answers.
    ///
    /// Upstream has one route and cannot express the split: every reader starts
    /// at `jitcounter.lookup_chain(hash)` with `hash = JitCell.get_uhash(...)`
    /// — `maybe_compile_and_run` (warmstate.py), `get_jitcell`
    /// (warmstate.py) and `_ensure_jit_cell_at_key`
    /// (warmstate.py) all spell it that way — and `lookup_chain`
    /// (counter.py) is a bare `celltable[self._get_index(hash)]` with
    /// nothing in front of it.
    ///
    /// Routing `bucket_is_chained` through `bucket_of` makes the readers
    /// disagree about whether this raw hash names a chained bucket. The later
    /// assertions pin the consequence: the entry would resolve to a cell
    /// belonging to neither the arriving key nor its sibling.
    #[test]
    fn a_raw_hash_equal_to_a_minted_key_resolves_through_one_bucket() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);

        let parked = GreenKey::new(vec![7100, 7200]);
        let parked_bucket = parked.get_uhash();
        // A different key already holds the raw hash, so `parked` is minted.
        // The occupant is tokenless and is dropped when `parked` is filed
        // (`should_remove_jitcell`), leaving the minted cell alone.
        let occupant = GreenKey::new(vec![7300, colliding_last_green(&parked, 7300)]);
        assert_eq!(occupant.get_uhash(), parked_bucket);
        assert_ne!(occupant, parked);
        GreenRefPin::with(&occupant, |__p, __l| ws.ensure_cell_for_key(__p, __l));
        let parked_token = token_with_compiled_code();
        GreenRefPin::with(&parked, |__p, __l| {
            ws.attach_procedure_to_interp_for_key(__p, __l, Arc::clone(&parked_token))
        });
        let minted = GreenRefPin::with(&parked, |__p, __l| ws.cell_key_for(__p, __l))
            .expect("the typed writer's cell is reachable by its own key");
        assert_ne!(
            minted, parked_bucket,
            "a distinct key already held the raw hash, so this cell was minted",
        );
        assert!(
            !ws.bucket_is_chained(parked_bucket),
            "fixture: the squatter was pruned, so the minted cell's bucket holds \
             exactly one cell and both routes call it unchained",
        );

        // The green key whose own hash IS that minted number, plus a sibling
        // colliding with it, so the bucket the number names is CHAINED while
        // the bucket `bucket_of` maps it to is not.
        let arriving = gk_with_uhash(minted, 8100);
        let sibling = gk_with_uhash(minted, 8200);
        assert_ne!(arriving, sibling, "fixture: two different green keys");
        let arriving_token = token_with_compiled_code();
        GreenRefPin::with(&arriving, |__p, __l| {
            ws.attach_procedure_to_interp_for_key(__p, __l, Arc::clone(&arriving_token))
        });
        let sibling_token = token_with_compiled_code();
        GreenRefPin::with(&sibling, |__p, __l| {
            ws.attach_procedure_to_interp_for_key(__p, __l, Arc::clone(&sibling_token))
        });
        assert!(
            !Arc::ptr_eq(&arriving_token, &sibling_token),
            "fixture: the two cells hold different artifacts",
        );
        assert!(
            ws.lookup_chain(minted)
                .is_some_and(|head| !head.next.is_end()),
            "fixture: the bucket this hash names holds both keys' cells",
        );

        // THE DISAGREEMENT.
        assert_eq!(
            ws.sole_cell_key(minted),
            None,
            "the bucket this hash names has two candidates, so the greens-less \
             reader declines",
        );
        assert!(
            ws.bucket_is_chained(minted),
            "the two readers of one raw hash must describe ONE bucket: \
             `sole_cell_key` declined because the bucket this hash names is \
             chained, and this answered `unchained` about the bucket `bucket_of` \
             sent it to instead",
        );

        // What that costs, end to end: the entry arrives with this hash and the
        // greens behind it, and has to reach the arriving key's own cell.
        let carried = ws.resolve_cell_key(minted, || arriving.clone());
        assert!(
            Arc::ptr_eq(
                &ws.get_procedure_token(carried)
                    .expect("the carried cell key names a cell"),
                &arriving_token,
            ),
            "the resolve answered a key naming a cell that belongs to neither \
             the arriving key nor its sibling",
        );

        // Non-vacuity: the raw hash has not stopped naming the parked key's
        // cell, so answering it unchanged is answering a foreign cell.
        assert_ne!(carried, minted);
        assert!(
            Arc::ptr_eq(
                &ws.get_procedure_token(minted)
                    .expect("the minted key names its own cell"),
                &parked_token,
            ),
            "and the cell it would have answered is the parked key's",
        );
    }

    /// Two colliding green keys get distinct cell keys from
    /// [`WarmEnterState::ensure_cell_key`].
    ///
    /// `get_uhash` names a bucket, not a cell. The first occupant keeps the
    /// raw hash and the second is minted one, so each key has a u64 of its
    /// own.
    #[test]
    fn two_colliding_keys_get_distinct_cell_keys() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key_a = GreenKey::new(vec![3100, 3200]);
        let key_b = GreenKey::new(vec![3300, colliding_last_green(&key_a, 3300)]);
        assert_eq!(
            key_a.get_uhash(),
            key_b.get_uhash(),
            "fixture: one bucket, two keys",
        );

        let cell_a = GreenRefPin::with(&key_a, |__p, __l| ws.ensure_cell_key(__p, __l));
        let cell_b = GreenRefPin::with(&key_b, |__p, __l| ws.ensure_cell_key(__p, __l));
        assert_ne!(
            cell_a, cell_b,
            "colliding keys must get distinct cell keys, or one of them has \
             no identity of its own",
        );
    }

    /// An unchained bucket has one candidate, so the head IS the match and the
    /// hash form is exact — this is what lets the entry path skip building a
    /// `GreenKey` on every warm entry.
    #[test]
    fn an_unchained_bucket_answers_the_same_through_both_forms() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![1300, 1400]);

        let token = Arc::new(JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED));
        GreenRefPin::with(&key, |__p, __l| {
            ws.attach_procedure_to_interp_for_key(__p, __l, Arc::clone(&token))
        });

        assert!(
            !ws.bucket_is_chained(key.get_uhash()),
            "one typed writer and no hash-form squatter builds no chain",
        );
        assert!(
            Arc::ptr_eq(
                &ws.get_procedure_token(key.get_uhash())
                    .expect("the hash form finds the only cell"),
                &token,
            ),
            "both forms must name the same token when there is nothing to walk",
        );
        assert!(Arc::ptr_eq(
            &GreenRefPin::with(&key, |__p, __l| ws.get_procedure_token_for_key(__p, __l))
                .expect("the typed form finds it too"),
            &token,
        ));
    }

    #[test]
    fn mark_force_finish_tracing_for_key_sets_the_flag_on_the_keys_own_cell() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key = GreenKey::new(vec![900, 1000]);

        GreenRefPin::with(&key, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        assert!(GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l)).is_some());

        GreenRefPin::with(&key, |__p, __l| {
            ws.mark_force_finish_tracing_for_key(__p, __l)
        });

        let cell = GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("the key must own a cell reachable by comparekey");
        assert!(
            cell.flags.get().contains(JcFlags::JC_FORCE_FINISH),
            "FORCE_FINISH is sticky and never cleared, so landing it on the \
             wrong cell of the bucket is permanent",
        );
    }

    /// `get_stats` counts every cell in a chain, not just the bucket head.
    ///
    /// Non-vacuity: a chain is the *only* shape that separates the two
    /// implementations, so this fixture hands `install_new_cell` a shared
    /// bucket directly — as the collision fixture above does, and for the
    /// same reason (`cells` is keyed by the full `get_uhash()`, so two real
    /// green keys will not collide). Head and tail are put in *different*
    /// states so a head-only reader is caught twice: once on the total and
    /// once on the per-state split.
    ///
    /// The parenthetical above says only that a *collision* is
    /// impractical to reach from two real keys; it is not a claim that
    /// chains are rare. The fixture directly above shows a chain forming
    /// from a SINGLE key with no collision at all.
    ///
    /// Measured against the previous body (`num_cells` counted per table slot
    /// instead of per cell): fails `num_cells` 1 vs 2. The
    /// per-state assertions below are not separately observed in that run —
    /// the first failure ends it — but they cover the same head-only read
    /// on a second axis, so a future body that fixes the total and keeps a
    /// head-only state walk still fails here.
    #[test]
    fn get_stats_counts_chained_cells_not_just_bucket_heads() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(100);
        let key_head = GreenKey::new(vec![100, 200]);
        let key_tail = GreenKey::new(vec![300, 400]);
        let bucket = key_head.get_uhash();

        // TRACING keeps the tail non-removable so the second install chains
        // it rather than dropping it (counter.py install_new_cell should_remove gate).
        let tail = {
            let _zbh_pin = GreenRefPin::pin_slices(&key_tail.values, &key_tail.types);
            let mut _zbh_live = GreenKey::from_greenargs(&key_tail.values, &key_tail.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        tail.flags.insert(JcFlags::JC_TRACING);
        ws.install_new_cell(bucket, Some(tail));

        let head = {
            let _zbh_pin = GreenRefPin::pin_slices(&key_head.values, &key_head.types);
            let mut _zbh_live = GreenKey::from_greenargs(&key_head.values, &key_head.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        head.flags.insert(JcFlags::JC_TRACING);
        ws.install_new_cell(bucket, Some(head));

        // Precondition: one occupied slot holding a two-cell chain. Without
        // this the assertions below would pass for the wrong reason.
        assert_eq!(ws.occupied_buckets(), 1, "fixture must build ONE bucket");
        assert!(
            ws.lookup_chain(bucket)
                .is_some_and(|head| !head.next.is_end()),
            "fixture must build a TWO-cell chain, or it cannot tell the \
             implementations apart",
        );

        let stats = ws.get_stats();
        assert_eq!(stats.num_cells, 2, "both chained cells must be counted");
        assert_eq!(stats.num_tracing, 2, "both cells carry JC_TRACING");
    }

    /// warmstate.py bound_reached + 596-604 — typed-key transition writes
    /// land on the matching chained cell, not the bucket head. A
    /// collision-shaped chain `head=A → tail=B` followed by enough
    /// `maybe_compile_with_key(&key_b)` ticks to exhaust the counter
    /// must flip `B.is_tracing()` to true while A's flags stay intact.
    #[test]
    fn maybe_compile_with_key_start_tracing_writes_to_chained_cell() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2); // threshold=2 → 2 ticks fire
        let key_b = GreenKey::new(vec![700, 800]);
        let key_a = GreenKey::new(vec![500, 600]);
        let bucket = key_b.get_uhash();

        // Head A: must stay non-removable across B's install.
        let cell_a = {
            let _zbh_pin = GreenRefPin::pin_slices(&key_a.values, &key_a.types);
            let mut _zbh_live = GreenKey::from_greenargs(&key_a.values, &key_a.types);
            BaseJitCell::new_for_driver_with_greens(0, &_zbh_pin, &mut _zbh_live)
        };
        cell_a.flags.insert(JcFlags::JC_TRACING);
        ws.install_new_cell(bucket, Some(cell_a));

        // Tick #1 — counter not at threshold yet, NotHot.
        match GreenRefPin::with(&key_b, |__p, __l| ws.maybe_compile_with_key(__p, __l)) {
            HotResult::NotHot => {}
            _ => panic!("tick #1 expected NotHot"),
        }
        // Tick #2 — counter fires; start_tracing_cell must
        // mark B, not the head A.
        match GreenRefPin::with(&key_b, |__p, __l| ws.maybe_compile_with_key(__p, __l)) {
            HotResult::StartTracing => {}
            _ => panic!("tick #2 expected StartTracing"),
        }

        // Walk the chain — A still TRACING (its own flag), B now
        // additionally TRACING.
        let head = ws.lookup_chain(bucket).expect("head exists");
        assert_eq!(&head.greens[..], &key_a.values[..]);
        assert!(head.is_tracing(), "A's TRACING flag is its own");
        let b_cell = GreenRefPin::with(&key_b, |__p, __l| ws.lookup_chain_with_key(__p, __l))
            .expect("typed lookup finds B in the chain");
        assert!(
            b_cell.is_tracing(),
            "B's TRACING flag set by start_tracing_cell — \
             the mark reaches the tail, not just the head",
        );
    }

    /// Attach a never-owned token (dead weakref, `has_seen_a_procedure_token`
    /// true). `maybe_compile_and_run` then `cleanup_chain`s it.
    #[test]
    fn a_cell_whose_token_died_is_removed_from_the_chain() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        // Seen once, held no longer. `set_procedure_token` stores only a
        // weak handle (`_makeref`) and takes no ownership, and this fixture
        // registers the token with no owner, so the weakref is already dead
        // when `attach_procedure_to_interp` returns while the SLOT stays
        // `Some` — which is the state `has_seen_a_procedure_token` reads.
        // Nulling the slot would erase the record and make the cell read as
        // "never had a token".
        GreenRefPin::with(&gk(42), |__p, __l| {
            ws.attach_procedure_to_interp_for_key(
                __p,
                __l,
                JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED),
            )
        });
        let cell = ws
            .get_cell(
                GreenRefPin::with(&gk(42), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell"),
            )
            .expect("fixture: the cell is still there");
        assert!(
            cell.has_seen_a_procedure_token() && cell.get_procedure_token().is_none(),
            "fixture: the token must be dead, not merely absent",
        );

        assert!(matches!(
            back_edge_step_for_key(&ws, &gk(42)),
            HotResult::NotHot
        ));
        assert!(
            ws.get_cell(
                GreenRefPin::with(&gk(42), |__p, __l| ws.cell_key_for(__p, __l)).expect("cell")
            )
            .is_none(),
            "the dead cell must be gone: cleanup_chain dropped it",
        );
    }

    /// Typed-key half of `a_cell_whose_token_died_is_removed_from_the_chain`.
    /// `maybe_compile_with_key` is a parallel implementation, so an ordering
    /// fixed in one says nothing about the other.
    #[test]
    fn a_typed_cell_whose_token_died_is_removed_from_the_chain() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(2);
        let key = GreenKey::new(vec![7, 11]);
        GreenRefPin::with(&key, |__p, __l| {
            ws.attach_procedure_to_interp_for_key(
                __p,
                __l,
                JitCellToken::new(JitCellToken::NUMBER_UNASSIGNED),
            )
        });
        let cell = GreenRefPin::with(&key, |__p, __l| ws.get_cell_for_key(__p, __l))
            .expect("fixture: the cell is still there");
        assert!(
            cell.has_seen_a_procedure_token() && cell.get_procedure_token().is_none(),
            "fixture: the token must be dead, not merely absent",
        );

        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
            HotResult::NotHot
        ));
        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.get_cell_for_key(__p, __l)).is_none(),
            "the dead cell must be gone: cleanup_chain dropped it",
        );
    }

    /// `maybe_compile_and_run`: a tokenless aborted cell is `cleanup_chain`;
    /// a never-traced `JC_DONT_TRACE_HERE` cell is not.
    #[test]
    fn tokenless_aborted_cell_reaches_cleanup_chain() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        let key = GreenKey::new(vec![0xAB, 0xCD]);
        let hash = key.get_uhash();

        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
            HotResult::NotHot
        ));
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
            HotResult::NotHot
        ));
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_with_key(__p, __l)),
            HotResult::StartTracing
        ));
        end_tracing_key(&ws, hash);

        // Two leftover ticks would fire threshold=3 if cleanup did not reset.
        assert!(!ws.tick_empty_chain(hash));
        assert!(!ws.tick_empty_chain(hash));

        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_decision_with_key(
                __p,
                __l,
                &[]
            )),
            HotResult::NotHot
        ));
        assert!(
            GreenRefPin::with(&key, |__p, __l| ws.lookup_chain_with_key(__p, __l)).is_none(),
            "a tokenless aborted cell is cleanup_chain",
        );
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_decision_with_key(
                __p,
                __l,
                &[]
            )),
            HotResult::NotHot
        ));
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_decision_with_key(
                __p,
                __l,
                &[]
            )),
            HotResult::NotHot
        ));
        assert!(matches!(
            GreenRefPin::with(&key, |__p, __l| ws.maybe_compile_decision_with_key(
                __p,
                __l,
                &[]
            )),
            HotResult::StartTracing
        ));

        let dnt = GreenKey::new(vec![0xD017, 0x11]);
        GreenRefPin::with(&dnt, |__p, __l| {
            ws.disable_noninlinable_function_for_key(__p, __l)
        });
        assert!(matches!(
            GreenRefPin::with(&dnt, |__p, __l| ws.maybe_compile_decision_with_key(
                __p,
                __l,
                &[]
            )),
            HotResult::StartTracing
        ));
        assert!(
            GreenRefPin::with(&dnt, |__p, __l| ws.lookup_chain_with_key(__p, __l)).is_some(),
            "a never-traced JC_DONT_TRACE_HERE cell is not cleanup_chain",
        );
    }

    /// warmstate.py names each `JC_*` at a value, and so does `JcFlags`.
    /// Nothing tied the two together, so a bit corrected upstream and not here
    /// -- or the reverse -- would leave a cell reading a different bit than the
    /// one it means, with nothing noticing.
    ///
    /// `JcFlags::FLAGS` is what makes the walk complete: it carries every
    /// constant the `bitflags!` block declares, so a flag added there is
    /// compared here without anyone remembering to list it.
    #[test]
    fn every_jc_flag_is_the_bit_warmstate_gives_it() {
        let _test_gil = crate::test_gil();
        use bitflags::Flags as _;

        const WARMSTATE: &str = include_str!("../../../rpython/jit/metainterp/warmstate.py");

        // `JC_X = 0xNN`, whose name and `=` are padded to a column.
        let mut upstream: Vec<(&str, u8)> = Vec::new();
        for line in WARMSTATE.lines() {
            let Some(rest) = line.strip_prefix("JC_") else {
                continue;
            };
            let Some((name, body)) = rest.split_once('=') else {
                continue;
            };
            let Some(digits) = body.trim().strip_prefix("0x") else {
                continue;
            };
            let Ok(value) = u8::from_str_radix(digits, 16) else {
                continue;
            };
            upstream.push((name.trim_end(), value));
        }

        // A parser that read nothing would agree with every flag below, so the
        // floor comes first.  warmstate.py declares five.
        assert_eq!(
            upstream.len(),
            5,
            "warmstate.py declares {} JC_ flags, not the 5 this read",
            upstream.len()
        );

        for flag in super::JcFlags::FLAGS {
            let name = flag
                .name()
                .strip_prefix("JC_")
                .expect("every flag is declared under warmstate.py's own name");
            let ours = flag.value().bits();
            let (_, theirs) = upstream
                .iter()
                .find(|(known, _)| *known == name)
                .unwrap_or_else(|| panic!("warmstate.py declares no JC_{name}"));
            assert_eq!(
                ours, *theirs,
                "JC_{name} is {theirs:#x} in warmstate.py and {ours:#x} here"
            );
        }
    }
    #[test]
    fn disable_unrolling_defaults_to_parameters_and_is_settable() {
        let _test_gil = crate::test_gil();
        let ws = WarmEnterState::new(3);
        assert_eq!(ws.disable_unrolling_threshold(), 200);
        ws.set_param("disable_unrolling", 6000);
        assert_eq!(ws.disable_unrolling_threshold(), 6000);
        ws.set_default_params();
        assert_eq!(ws.disable_unrolling_threshold(), 200);
    }

    #[test]
    fn get_location_str_uses_ptr_or_missing_text() {
        let ws = WarmEnterState::new(1);
        ws.set_get_printable_location_ptr(None, "name".into());
        assert_eq!(
            ws.location_str(&[5, 42], true),
            "(name: no get_printable_location)"
        );
        fn loc(greens: &[i64]) -> String {
            format!("hi {greens:?}")
        }
        ws.set_get_printable_location_ptr(Some(loc), "name".into());
        assert_eq!(
            ws.location_str(&[5, 42], false),
            "(name: get_printable_location disabled, no debug_print)"
        );
        assert_eq!(ws.location_str(&[5, 42], true), "hi [5, 42]");
    }

    #[test]
    fn root_ref_values_rewrites_only_concrete_refs() {
        use majit_gc::shadow_stack::{
            mutator_is_registered, register_mutator, unregister_mutator, walk_my_extra_areas,
        };

        struct UnregisterOnDrop(bool);
        impl Drop for UnregisterOnDrop {
            fn drop(&mut self) {
                if self.0 {
                    unregister_mutator();
                }
            }
        }

        let registered_here = !mutator_is_registered();
        if registered_here {
            register_mutator();
        }
        let _unregister = UnregisterOnDrop(registered_here);

        let a = GcRef(0x1110);
        let b = GcRef(0x2220);
        let mut values = [
            Value::Int(1),
            Value::Ref(a),
            Value::Ref(GcRef::NO_CONCRETE),
            Value::Ref(b),
        ];
        let live_roots = root_ref_values(&mut values, "trace_start");
        walk_my_extra_areas(|root| {
            if *root == a {
                *root = GcRef(0x1190);
            } else if *root == b {
                *root = GcRef(0x22A0);
            }
        });
        assert_eq!(live_roots.value(1), Value::Ref(GcRef(0x1190)));
        assert_eq!(live_roots.value(0), Value::Int(1));
        drop(live_roots);
        assert_eq!(values[0], Value::Int(1));
        assert_eq!(values[1], Value::Ref(GcRef(0x1190)));
        assert_eq!(values[2], Value::Ref(GcRef::NO_CONCRETE));
        assert_eq!(values[3], Value::Ref(GcRef(0x22A0)));
    }
}
