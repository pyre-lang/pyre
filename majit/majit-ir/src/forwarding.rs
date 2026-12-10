//! `_forwarded` slot mirror of RPython's `AbstractResOpOrInputArg`.
//!
//! Direct port of the shared forwarding slot from
//! `rpython/jit/metainterp/resoperation.py AbstractResOpOrInputArg`,
//! carried on `Op` / `InputArg` themselves (`resoperation.py`).
//! The optimizer holds producer identities as [`crate::operand::Operand`];
//! this module hosts the [`Forwarded`] slot variant, the [`ForwardingHost`]
//! trait that exposes the `get_forwarded` / `set_forwarded_*` /
//! `ptr_info` / `int_bound` projections, and the borrow-guard wrappers those
//! projections hand back.
//!
//! Hosted in `majit-ir` so the slot can carry `Rc<Op>` / `Rc<InputArg>`
//! without a `majit-metainterp -> majit-ir` circular dep.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

#[cfg(feature = "test-support")]
use crate::OpRef;
use crate::compile_arena::CompileArena;
pub use crate::const_cell::ConstRc;
use crate::const_cell::WideStored;
use crate::intbound::{IntBound, IntBoundRc};
use crate::lifetime::Lifetime;
use crate::op_info::OpInfo;
use crate::ptr_info::PtrInfo;
use crate::resoperation::Op;
use crate::value::{Const, InputArg, Value};

/// Variant of the `_forwarded` slot.
///
/// `Const` is an `AbstractValue` subclass too (`history.py
/// ConstInt`), so forwarding to a constant is its own shape: `Const`
/// is a value-typed `Copy` payload with no `_forwarded` slot of its
/// own, unlike `ResOp`/`InputArg`. Keeping it as a separate variant
/// retires a dedicated const-as-chain-target carrier.
#[derive(Clone)]
pub enum Forwarded {
    None,

    /// `resoperation.py AbstractResOp` forwarding — direct
    /// `OpRc` reference. The chain walker steps straight into a
    /// producer-bound `Operand::Op` and continues from there.
    ///
    /// The slot OWNS its target, because `_forwarded` is an ordinary
    /// attribute assignment in RPython and the target is additionally
    /// reachable from the trace `operations` list, so a forwarding target
    /// is never collected while a chain step still names it. Holding a
    /// `Weak` here instead made that reachability a pyre-side invariant
    /// spread over the optimizer's live-op lists (`phase1_emit_ops` /
    /// `new_operations`), and
    /// a target held by none of them died mid-optimization: the walker then
    /// stopped one hop early and handed its caller an operand that was still
    /// forwarding.
    Op(crate::resoperation::OpRc),

    /// `resoperation.py AbstractInputArg` forwarding — direct
    /// `InputArgRc` reference. Same chain-walk and same ownership as `Op`.
    /// RPython uses this for inputarg→inputarg redirects in bridge import
    /// and retrace remap (compile.py / unroll.py).
    InputArg(crate::value::InputArgRc),

    /// `history.py ConstInt` / `ConstFloat` / `ConstPtr` object assigned to
    /// `_forwarded`. The slot owns one [`ConstRc`] handle (`optimizer.py`
    /// `make_constant` stores the Const object). A Ref cell stores a
    /// `const_ptr_table` index, never a raw `GcRef`.
    Const(ConstRc),

    /// `Operand::SmallInt` twin — a freshly-minted `ConstInt` whose value
    /// fits in i32. Same identity-token encoding, no process allocator.
    SmallConst(u64),

    /// `optimizeopt/info.py AbstractInfo (is_info_class = True)` family —
    /// `PtrInfo`, `IntBound`, `FloatConstInfo`, `EmptyInfo`, etc.
    Info(OpInfo),
    // No `VectorInfo` variant here yet — PRE-EXISTING-ADAPTATION, not parity.
    // RPython attaches vectorizer scratch to the op itself:
    // `op.set_forwarded(VectorizationInfo(op))` (`vector.py
    // setup_vectorization`, read back by `schedule.py forwarded_vecinfo`),
    // and re-propagates it across its SINGLE clone path `copy_resop`
    // (`vector.py`), which COPIES the already-resolved struct — INT_SIGNEXT's
    // arg1 bytesize is resolved once at setup time (`resoperation.py`) and
    // never recomputed on clone. So the INT_SIGNEXT dynamic-arg concern argues FOR
    // attach-and-copy, not against it. pyre instead keys the scratch in the
    // OpRef-keyed `VecScheduleState.vecinfo_cache` (optimizeopt/schedule.rs)
    // because it has no `copy_resop` analog: `Op::clone` resets `forwarded` to
    // `None` (resoperation.rs) and `DependencyGraph::build` clones ops by value
    // into `Node`s (optimizeopt/dependency.rs) where RPython shares the op
    // reference, so a `_forwarded`-borne vecinfo would clone-drop. Convergence
    // path: add a `Forwarded::VectorInfo` variant + a `copy_resop`-equivalent that
    // re-attaches it at every vectorizer clone site (`DependencyGraph::build` and
    // the unroll paths), keeping the const resolver only at the single setup-time
    // INT_SIGNEXT stamp. That touches the shared `_forwarded` core (GC-adjacent)
    // and the vectorizer is off by default, so it needs x86_64 + vectorizer-on
    // validation before landing. `Op.vecinfo` (resoperation.rs) is the SEPARATE
    // permanent `resoperation.py` VecOp datatype/bytesize/signed/count
    // store and stays.
}

impl Forwarded {
    /// Mint the `_forwarded` Const object `optimizer.py make_constant` stores.
    /// i32 ConstInts stay [`Self::SmallConst`]; every other constant is an
    /// owned [`ConstRc`] cell (`resoperation.py` `set_forwarded`).
    pub fn from_const_value_in(value: Value, arena: &CompileArena) -> Self {
        if let Value::Int(v) = value
            && let Some(enc) = crate::operand::fresh_small_int(v)
        {
            return Forwarded::SmallConst(enc);
        }
        // `mint_const` / `from_opref_in` also `adopt_const`: Operand is Copy
        // and names the cell without a count, so the arena keeps the Const
        // object after `forget_optimization_info` clears `_forwarded`
        // (`compile.py` `send_loop_to_backend`).
        let rc = ConstRc::new_in(arena, crate::const_cell::store_wide(value));
        arena.adopt_const(&rc);
        Forwarded::Const(rc)
    }

    /// `resoperation.py` `set_forwarded(newop)` with a Const `newop`: the
    /// slot names that same Const object.
    pub fn from_const_operand_in(operand: &crate::operand::Operand, arena: &CompileArena) -> Self {
        if let Some(enc) = operand.small_int_encoding() {
            return Forwarded::SmallConst(enc);
        }
        if let Some(cell) = operand.const_handle() {
            arena.adopt_const(&cell);
            return Forwarded::Const(cell);
        }
        Self::from_const_value_in(
            operand
                .const_value()
                .expect("from_const_operand_in requires a Const operand"),
            arena,
        )
    }

    pub fn is_const(&self) -> bool {
        matches!(self, Forwarded::Const(_) | Forwarded::SmallConst(_))
    }

    pub fn const_value(&self) -> Option<Value> {
        match self {
            Forwarded::Const(c) => Some(c.value()),
            Forwarded::SmallConst(enc) => Some(Value::Int(crate::operand::small_int_value(*enc))),
            _ => None,
        }
    }

    /// Non-null `ConstPtr` payload, if this slot is a const-ref terminal.
    pub fn const_ref(&self) -> Option<crate::value::GcRef> {
        match self.const_value() {
            Some(Value::Ref(gcref)) if !gcref.is_null() => Some(gcref),
            _ => None,
        }
    }

    /// Trace a `ConstPtr` table index this terminal holds (`walk_const_ptr_refs`).
    pub fn walk_const_ptr_refs(&self, visitor: &mut dyn FnMut(&mut crate::value::GcRef)) {
        match self {
            Forwarded::Const(rc) => {
                if let Some(index) = rc.ref_index() {
                    crate::const_ptr_table::trace_index(index, visitor);
                }
            }
            // `info.py` `AbstractStructPtrInfo._fields` live on `_forwarded`.
            Forwarded::Info(info) => {
                if let Some(ptr) = info.get_ptr_info() {
                    ptr.borrow_mut().walk_const_ptr_refs_mut(visitor);
                }
            }
            _ => {}
        }
    }

    /// Overwrite a const-ref terminal's table slot after a collection.
    pub fn refresh_const_ref(&self, updated: crate::value::GcRef) {
        if let Forwarded::Const(rc) = self
            && let Some(index) = rc.ref_index()
        {
            crate::const_ptr_table::set_slot(index, updated);
        }
    }

    #[cfg(test)]
    pub(crate) fn const_strong_count(&self) -> Option<usize> {
        match self {
            Forwarded::Const(rc) => Some(ConstRc::strong_count(rc)),
            _ => None,
        }
    }
}

impl std::fmt::Debug for Forwarded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Compact by design: `Info(OpInfo)` carries the abstract-value graph
        // (nested ops / virtual fields whose own `forwarded` slots reference
        // back through `Info` edges), so a derived Debug recurses
        // without bound and overflows the stack when a `forwarded`-bearing
        // `Op` / `InputArg` is printed. Render the variant shape only.
        match self {
            Forwarded::None => f.write_str("None"),
            Forwarded::Op(_) => f.write_str("Op(..)"),
            Forwarded::InputArg(_) => f.write_str("InputArg(..)"),
            Forwarded::Const(c) => write!(f, "Const({:?})", c.value()),
            Forwarded::SmallConst(enc) => {
                write!(f, "SmallConst({})", crate::operand::small_int_value(*enc))
            }
            Forwarded::Info(_) => f.write_str("Info(..)"),
        }
    }
}

/// `resoperation.py AbstractResOpOrInputArg` — the shared `_forwarded`
/// host. Both `Op` (`AbstractResOp`, resoperation.py) and `InputArg`
/// (`AbstractInputArg`, resoperation.py) carry a
/// `forwarded: RefCell<Forwarded>` slot and inherit `get_forwarded` /
/// `set_forwarded` from this base class; the Rust mirror is a shared trait
/// whose one required method exposes that slot. The `ptr_info` / `int_bound`
/// readers project the `Forwarded::Info` payload (the
/// `optimizer.py getptrinfo` / `getintbound` reads of
/// `box.get_forwarded()`), re-homed here so production can read forwarding
/// state straight off a producer identity.
///
/// `Operand`'s same-named methods route through its carried `Op` /
/// `InputArg` to these impls — the canonical forwarding logic lives on the
/// bound `Op` / `InputArg`.
pub trait ForwardingHost {
    /// `resoperation.py get_forwarded` — clone the slot.
    fn get_forwarded(&self) -> Forwarded;

    /// `resoperation.py self._forwarded = forwarded_to` — the slot write
    /// shared by every typed setter. Prefer the typed `set_forwarded_*`,
    /// which carry the self-cycle assert.
    fn store_forwarded(&self, value: Forwarded);

    /// Pointer-identity probes backing the `resoperation.py
    /// assert forwarded_to is not self` self-cycle guard. A different
    /// concrete type can never be `self`, so the cross-type default is
    /// `false`; each host overrides only its own-type probe.
    fn is_same_op(&self, _op: &crate::resoperation::OpRc) -> bool {
        false
    }
    fn is_same_inputarg(&self, _ia: &crate::value::InputArgRc) -> bool {
        false
    }

    /// `optimizer.py op.set_forwarded(newop)` — Op target.
    fn set_forwarded_op(&self, target: &crate::resoperation::OpRc) {
        assert!(
            !self.is_same_op(target),
            "set_forwarded_op on the same Op creates a one-node chain cycle"
        );
        self.store_forwarded(Forwarded::Op(target.clone()));
    }

    /// `compile.py` / `unroll.py` InputArg→InputArg redirect.
    fn set_forwarded_inputarg(&self, target: &crate::value::InputArgRc) {
        assert!(
            !self.is_same_inputarg(target),
            "set_forwarded_inputarg on the same InputArg creates a one-node \
             chain cycle"
        );
        self.store_forwarded(Forwarded::InputArg(target.clone()));
    }

    /// `optimizer.py make_constant(box, constbox)` — terminate the chain
    /// in an inline constant value.
    fn set_forwarded_const(&self, value: Const, arena: &CompileArena) {
        // `optimizer.py make_constant` stores the Const object itself in the
        // box's `_forwarded` slot. Mint that object once at the write, not on
        // every `get_box_replacement` read. Small ConstInts use the same
        // inline identity encoding as `Operand::SmallInt`.
        self.store_forwarded(Forwarded::from_const_value_in(value.to_value(), arena));
    }

    /// `optimizer.py Optimizer.make_equal_to` — terminate the chain at the
    /// Const object `newop` already is.
    fn set_forwarded_const_operand(&self, newop: &crate::operand::Operand, arena: &CompileArena) {
        self.store_forwarded(Forwarded::from_const_operand_in(newop, arena));
    }

    /// `resoperation.py set_forwarded(forwarded_to)` — Info target.
    fn set_forwarded_info(&self, info: OpInfo) {
        self.store_forwarded(Forwarded::Info(info));
    }

    /// Packed `_forwarded` word without cloning the slot.
    fn packed_forwarded_word(&self) -> u64;

    /// `regalloc.py get_lifetime` read: peek the OTHER Lifetime subtag and
    /// clone the thin `Rc<Lifetime>`.
    fn get_lifetime_info(&self) -> Option<Rc<Lifetime>> {
        lifetime_info_from_packed(self.packed_forwarded_word())
    }

    /// `LifetimeManager.__setitem__` → `box.set_forwarded(lt)`.
    fn set_lifetime_info(&self, info: Rc<Lifetime>) {
        self.set_forwarded_info(OpInfo::Lifetime(info));
    }

    /// `_forwarded = None` (optimizer state reset).
    fn clear_forwarded(&self) {
        self.store_forwarded(Forwarded::None);
    }

    /// `optimizer.py getptrinfo` — project a `Forwarded::Info(Ptr)`
    /// into a shared borrow guard. Other states yield `None`. Does not walk
    /// the chain; the caller advances to the terminal identity first.
    fn ptr_info(&self) -> Option<PtrInfoBorrow> {
        ptr_info_from_packed(self.packed_forwarded_word())
    }

    /// Live `Rc<RefCell<PtrInfo>>` handle (for `Rc::ptr_eq` identity / handoff).
    fn ptr_info_handle(&self) -> Option<Rc<std::cell::RefCell<PtrInfo>>> {
        ptr_info_rc_from_packed(self.packed_forwarded_word())
    }

    /// Mutable counterpart of `ptr_info`.
    fn ptr_info_mut(&self) -> Option<PtrInfoBorrowMut> {
        ptr_info_rc_from_packed(self.packed_forwarded_word()).map(PtrInfoBorrowMut::new)
    }

    /// `optimizer.py getintbound`.
    fn int_bound(&self) -> Option<IntBoundBorrow> {
        int_bound_from_packed(self.packed_forwarded_word())
    }

    /// Live [`IntBoundRc`] handle.
    fn int_bound_handle(&self) -> Option<IntBoundRc> {
        int_bound_rc_from_packed(self.packed_forwarded_word())
    }

    /// Mutable counterpart of `int_bound`.
    fn int_bound_mut(&self) -> Option<IntBoundBorrowMut> {
        int_bound_rc_from_packed(self.packed_forwarded_word()).map(IntBoundBorrowMut::new)
    }
}

impl ForwardingHost for Op {
    fn get_forwarded(&self) -> Forwarded {
        self.forwarded.borrow()
    }
    fn store_forwarded(&self, value: Forwarded) {
        self.forwarded.set(value);
    }
    fn packed_forwarded_word(&self) -> u64 {
        self.forwarded.packed_word()
    }
    fn is_same_op(&self, op: &crate::resoperation::OpRc) -> bool {
        std::ptr::eq(self, crate::resoperation::OpRc::as_ptr(op))
    }
}

impl ForwardingHost for InputArg {
    fn get_forwarded(&self) -> Forwarded {
        self.forwarded.borrow()
    }
    fn store_forwarded(&self, value: Forwarded) {
        self.forwarded.set(value);
    }
    fn packed_forwarded_word(&self) -> u64 {
        self.forwarded.packed_word()
    }
    fn is_same_inputarg(&self, ia: &crate::value::InputArgRc) -> bool {
        std::ptr::eq(self, crate::value::InputArgRc::as_ptr(ia))
    }
}

/// Owning borrow guard: a shared `Ref<T>` transmuted to `'static`, kept
/// sound by holding the source `Rc<RefCell<T>>` alongside it.
///
/// SAFETY invariant (centralised here for all guard types): `_rc` keeps
/// the `RefCell` allocation alive for at least as long as `Self` exists,
/// so the `'static` `Ref` never dangles. Struct fields drop in
/// declaration order, so `inner` (the borrow) is released before `_rc`
/// drops the allocation.
pub struct BorrowGuard<T: 'static> {
    inner: std::cell::Ref<'static, T>,
    _rc: Rc<std::cell::RefCell<T>>,
}

impl<T> BorrowGuard<T> {
    pub(crate) fn new(rc: Rc<std::cell::RefCell<T>>) -> Self {
        // SAFETY: see the type-level invariant above.
        let r: std::cell::Ref<'_, T> = rc.borrow();
        let r: std::cell::Ref<'static, T> = unsafe { std::mem::transmute(r) };
        Self { inner: r, _rc: rc }
    }
}

impl<T> std::ops::Deref for BorrowGuard<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.inner
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for BorrowGuard<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&*self.inner, f)
    }
}

/// Mutable counterpart of [`BorrowGuard`]. Holds the inner `RefCell`
/// exclusive borrow; a concurrent shared or exclusive borrow on the same
/// handle panics at runtime per `RefCell` semantics. Same `'static`
/// transmute + drop-order invariant as [`BorrowGuard`].
pub struct BorrowGuardMut<T: 'static> {
    inner: std::cell::RefMut<'static, T>,
    _rc: Rc<std::cell::RefCell<T>>,
}

impl<T> BorrowGuardMut<T> {
    pub(crate) fn new(rc: Rc<std::cell::RefCell<T>>) -> Self {
        // SAFETY: see the [`BorrowGuard`] type-level invariant.
        let r: std::cell::RefMut<'_, T> = rc.borrow_mut();
        let r: std::cell::RefMut<'static, T> = unsafe { std::mem::transmute(r) };
        Self { inner: r, _rc: rc }
    }
}

impl<T> std::ops::Deref for BorrowGuardMut<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.inner
    }
}

impl<T> std::ops::DerefMut for BorrowGuardMut<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.inner
    }
}

/// Owning shared borrow guard for `ptr_info()`.
pub type PtrInfoBorrow = BorrowGuard<PtrInfo>;
/// Owning exclusive borrow guard for `ptr_info_mut()`.
pub type PtrInfoBorrowMut = BorrowGuardMut<PtrInfo>;

/// Owning shared borrow of a slab `IntBound`. Same drop-order
/// invariant as [`BorrowGuard`]: `_rc` outlives `inner`.
pub struct IntBoundBorrow {
    inner: std::cell::Ref<'static, IntBound>,
    _rc: IntBoundRc,
}

impl IntBoundBorrow {
    pub(crate) fn new(rc: IntBoundRc) -> Self {
        let r: std::cell::Ref<'_, IntBound> = rc.borrow();
        let r: std::cell::Ref<'static, IntBound> = unsafe { std::mem::transmute(r) };
        Self { inner: r, _rc: rc }
    }
}

impl std::ops::Deref for IntBoundBorrow {
    type Target = IntBound;
    fn deref(&self) -> &IntBound {
        &self.inner
    }
}

/// Owning exclusive borrow of a slab `IntBound`.
pub struct IntBoundBorrowMut {
    inner: std::cell::RefMut<'static, IntBound>,
    _rc: IntBoundRc,
}

impl IntBoundBorrowMut {
    pub(crate) fn new(rc: IntBoundRc) -> Self {
        let r: std::cell::RefMut<'_, IntBound> = rc.borrow_mut();
        let r: std::cell::RefMut<'static, IntBound> = unsafe { std::mem::transmute(r) };
        Self { inner: r, _rc: rc }
    }
}

impl std::ops::Deref for IntBoundBorrowMut {
    type Target = IntBound;
    fn deref(&self) -> &IntBound {
        &self.inner
    }
}

impl std::ops::DerefMut for IntBoundBorrowMut {
    fn deref_mut(&mut self) -> &mut IntBound {
        &mut self.inner
    }
}

/// Packed `_forwarded` word. Low 3 bits are the tag; an 8-aligned Rc
/// pointer uses tag 0 (`None` is the zero word). SmallConst keeps the
/// i32 payload and identity token in the remaining 61 bits so the slot
/// on every `Op` is 8 B and `Rc<Op>` leaves the 144-byte class.
const FW_TAG: u64 = 0b111;
const FW_OP: u64 = 0;
const FW_INPUTARG: u64 = 1;
const FW_CONST: u64 = 2;
const FW_SMALL_CONST: u64 = 3;
// Tag 4 is kept free; do not reuse it in this change.
const FW_INFO_PTR: u64 = 5;
const FW_INFO_BOUND: u64 = 6;
const FW_INFO_OTHER: u64 = 7;
/// Bit 3 of an OTHER word: 0 = boxed `EmptyInfo` / `FloatConstInfo`,
/// 1 = thin `Rc<Lifetime>`. Heap pointers are 16-byte aligned, so bits
/// 0–3 of the payload are free (`FW_TAG` occupies 0–2).
const FW_OTHER_SUBTAG: u64 = 1 << 3;
const FW_OTHER_ALIGN: u64 = 0b1111;
/// Heap pointers are 48-bit.
const FWD_PTR_MASK: u64 = (1 << 48) - 1;

#[inline]
fn fwd_ptr(w: u64) -> u64 {
    w & FWD_PTR_MASK & !FW_TAG
}

/// OTHER payload pointer: also drop the bit-3 subtag.
#[inline]
fn fwd_ptr_other(w: u64) -> u64 {
    w & FWD_PTR_MASK & !FW_OTHER_ALIGN
}

#[inline]
fn is_lifetime_other(w: u64) -> bool {
    w & FW_TAG == FW_INFO_OTHER && w & FW_OTHER_SUBTAG != 0
}

/// 16-byte-aligned heap box for OTHER infos that are not `Lifetime`.
#[repr(align(16))]
struct OtherInfoHeap(OpInfo);

#[inline(always)]
pub(crate) fn pack_forwarded(v: Forwarded) -> u64 {
    match v {
        Forwarded::None => 0,
        Forwarded::Op(rc) => {
            let p = crate::resoperation::OpRc::into_raw(rc) as u64;
            debug_assert_eq!(p & FW_TAG, 0);
            p
        }
        Forwarded::InputArg(rc) => {
            let p = crate::value::InputArgRc::into_raw(rc) as u64;
            debug_assert_eq!(p & FW_TAG, 0);
            p | FW_INPUTARG
        }
        Forwarded::Const(rc) => {
            let p = ConstRc::into_raw(rc) as u64;
            debug_assert_eq!(p & FW_TAG, 0);
            p | FW_CONST
        }
        Forwarded::SmallConst(enc) => {
            let id = enc >> 32;
            let val = enc as u32 as u64;
            debug_assert!(id < (1 << 29), "SmallConst identity exceeds 29 bits");
            FW_SMALL_CONST | (val << 3) | (id << 35)
        }
        Forwarded::Info(info) => pack_info(info),
    }
}

/// Peek a packed `_forwarded` word for a thin `Rc<Lifetime>` and clone it.
#[inline]
pub(crate) fn lifetime_info_from_packed(w: u64) -> Option<Rc<Lifetime>> {
    if !is_lifetime_other(w) {
        return None;
    }
    // SAFETY: OTHER subtag 1 payload is `Rc<Lifetime>` owned by the slot.
    let rc = unsafe { Rc::from_raw(fwd_ptr_other(w) as *const Lifetime) };
    let out = Rc::clone(&rc);
    std::mem::forget(rc);
    Some(out)
}

/// Tag predicates on a packed `_forwarded` word (no `Rc` clone).
#[inline(always)]
pub(crate) const fn packed_is_info(w: u64) -> bool {
    (w & FW_TAG) >= FW_INFO_PTR
}

#[inline(always)]
pub(crate) const fn packed_is_ptr_info(w: u64) -> bool {
    w & FW_TAG == FW_INFO_PTR
}

#[inline(always)]
pub(crate) const fn packed_is_int_bound(w: u64) -> bool {
    w & FW_TAG == FW_INFO_BOUND
}

#[inline(always)]
pub(crate) const fn packed_is_op_or_inputarg(w: u64) -> bool {
    w != 0 && (w & FW_TAG == FW_OP || w & FW_TAG == FW_INPUTARG)
}

/// Borrow `PtrInfo` directly from a packed `_forwarded` word without cloning
/// the `Rc` (`optimizer.py getptrinfo` / `isinstance(fw, PtrInfo)`).
///
/// # Safety
/// The slot that produced `w` must keep the `FW_INFO_PTR` payload alive for
/// `'a` (i.e. must not overwrite that `_forwarded` slot while the guard lives).
#[inline(always)]
pub(crate) unsafe fn borrow_ptr_info_from_packed<'a>(
    w: u64,
) -> Option<std::cell::Ref<'a, PtrInfo>> {
    if w & FW_TAG != FW_INFO_PTR {
        return None;
    }
    // SAFETY: `FW_INFO_PTR` payload is `Rc::into_raw` pointing directly at the
    // `RefCell<PtrInfo>`, kept alive by the slot for `'a`.
    let cell = unsafe { &*(fwd_ptr(w) as *const RefCell<PtrInfo>) };
    Some(cell.borrow())
}

/// Mutable counterpart of [`borrow_ptr_info_from_packed`].
///
/// # Safety
/// Same as [`borrow_ptr_info_from_packed`].
#[inline(always)]
pub(crate) unsafe fn borrow_ptr_info_mut_from_packed<'a>(
    w: u64,
) -> Option<std::cell::RefMut<'a, PtrInfo>> {
    if w & FW_TAG != FW_INFO_PTR {
        return None;
    }
    // SAFETY: `FW_INFO_PTR` payload is `Rc::into_raw` pointing directly at the
    // `RefCell<PtrInfo>`, kept alive by the slot for `'a`.
    let cell = unsafe { &*(fwd_ptr(w) as *const RefCell<PtrInfo>) };
    Some(cell.borrow_mut())
}

/// Borrow `IntBound` directly from a packed `_forwarded` word without cloning
/// the [`IntBoundRc`] (`optimizer.py getintbound`).
///
/// # Safety
/// The slot that produced `w` must keep the `FW_INFO_BOUND` payload alive for
/// `'a`.
#[inline(always)]
pub(crate) unsafe fn borrow_int_bound_from_packed<'a>(
    w: u64,
) -> Option<std::cell::Ref<'a, IntBound>> {
    if w & FW_TAG != FW_INFO_BOUND {
        return None;
    }
    // SAFETY: `FW_INFO_BOUND` payload is `IntBoundRc::into_raw`, kept alive by
    // the slot for `'a`.
    Some(unsafe { IntBoundRc::borrow_raw(fwd_ptr(w) as *const ()) })
}

/// Mutable counterpart of [`borrow_int_bound_from_packed`].
///
/// # Safety
/// Same as [`borrow_int_bound_from_packed`].
#[inline(always)]
pub(crate) unsafe fn borrow_int_bound_mut_from_packed<'a>(
    w: u64,
) -> Option<std::cell::RefMut<'a, IntBound>> {
    if w & FW_TAG != FW_INFO_BOUND {
        return None;
    }
    // SAFETY: `FW_INFO_BOUND` payload is `IntBoundRc::into_raw`, kept alive by
    // the slot for `'a`.
    Some(unsafe { IntBoundRc::borrow_mut_raw(fwd_ptr(w) as *const ()) })
}

/// Peek the packed `_forwarded` tag; clone the `Rc` only on `FW_INFO_PTR`
/// (`optimizer.py getptrinfo` / `isinstance(fw, PtrInfo)`).
#[inline]
pub(crate) fn ptr_info_rc_from_packed(w: u64) -> Option<Rc<RefCell<PtrInfo>>> {
    if w & FW_TAG != FW_INFO_PTR {
        return None;
    }
    // SAFETY: `FW_INFO_PTR` payload is `Rc<RefCell<PtrInfo>>` owned by the slot.
    let rc = unsafe { Rc::from_raw(fwd_ptr(w) as *const RefCell<PtrInfo>) };
    let out = Rc::clone(&rc);
    std::mem::forget(rc);
    Some(out)
}

#[inline]
pub(crate) fn ptr_info_from_packed(w: u64) -> Option<PtrInfoBorrow> {
    ptr_info_rc_from_packed(w).map(PtrInfoBorrow::new)
}

/// Peek the packed `_forwarded` tag; clone the handle only on `FW_INFO_BOUND`
/// (`optimizer.py getintbound`).
#[inline]
pub(crate) fn int_bound_rc_from_packed(w: u64) -> Option<IntBoundRc> {
    if w & FW_TAG != FW_INFO_BOUND {
        return None;
    }
    // SAFETY: `FW_INFO_BOUND` payload is `IntBoundRc` owned by the slot.
    let rc = unsafe { IntBoundRc::from_raw(fwd_ptr(w) as *const ()) };
    let out = rc.clone();
    std::mem::forget(rc);
    Some(out)
}

#[inline]
pub(crate) fn int_bound_from_packed(w: u64) -> Option<IntBoundBorrow> {
    int_bound_rc_from_packed(w).map(IntBoundBorrow::new)
}

fn pack_info(info: OpInfo) -> u64 {
    match info {
        OpInfo::Ptr(rc) => {
            let p = Rc::into_raw(rc) as u64;
            debug_assert_eq!(p & FW_TAG, 0);
            p | FW_INFO_PTR
        }
        OpInfo::IntBound(rc) => {
            let p = IntBoundRc::into_raw(rc) as u64;
            debug_assert_eq!(p & FW_TAG, 0);
            p | FW_INFO_BOUND
        }
        OpInfo::Lifetime(rc) => {
            let p = Rc::into_raw(rc) as u64;
            debug_assert_eq!(p & FW_OTHER_ALIGN, 0);
            p | FW_INFO_OTHER | FW_OTHER_SUBTAG
        }
        other => {
            let p = Box::into_raw(Box::new(OtherInfoHeap(other))) as u64;
            debug_assert_eq!(p & FW_OTHER_ALIGN, 0);
            p | FW_INFO_OTHER
        }
    }
}

#[inline(always)]
pub(crate) fn unpack_forwarded(w: u64) -> Forwarded {
    if w == 0 {
        return Forwarded::None;
    }
    match w & FW_TAG {
        FW_OP => {
            let rc = unsafe { crate::resoperation::OpRc::from_raw(fwd_ptr(w) as *const Op) };
            let out = Forwarded::Op(rc.clone());
            std::mem::forget(rc);
            out
        }
        FW_INPUTARG => {
            let rc = unsafe { crate::value::InputArgRc::from_raw(fwd_ptr(w) as *const InputArg) };
            let out = Forwarded::InputArg(rc.clone());
            std::mem::forget(rc);
            out
        }
        FW_CONST => {
            // SAFETY: `FW_CONST` payload is `ConstRc::into_raw` of a live
            // cell this slot owns. `forget` keeps the borrowed view from
            // releasing it while `clone` takes another handle.
            let rc = unsafe { ConstRc::from_raw(fwd_ptr(w) as *const Cell<WideStored>) };
            let out = Forwarded::Const(rc.clone());
            std::mem::forget(rc);
            out
        }
        FW_SMALL_CONST => {
            let val = ((w >> 3) as u32) as u64;
            let id = w >> 35;
            Forwarded::SmallConst((id << 32) | val)
        }
        FW_INFO_PTR => {
            let rc = unsafe { Rc::from_raw(fwd_ptr(w) as *const RefCell<PtrInfo>) };
            let out = Forwarded::Info(OpInfo::Ptr(Rc::clone(&rc)));
            std::mem::forget(rc);
            out
        }
        FW_INFO_BOUND => {
            let rc = unsafe { IntBoundRc::from_raw(fwd_ptr(w) as *const ()) };
            let out = Forwarded::Info(OpInfo::IntBound(rc.clone()));
            std::mem::forget(rc);
            out
        }
        FW_INFO_OTHER => {
            if is_lifetime_other(w) {
                let rc = unsafe { Rc::from_raw(fwd_ptr_other(w) as *const Lifetime) };
                let out = Forwarded::Info(OpInfo::Lifetime(Rc::clone(&rc)));
                std::mem::forget(rc);
                out
            } else {
                let boxed = unsafe { Box::from_raw(fwd_ptr_other(w) as *mut OtherInfoHeap) };
                let out = Forwarded::Info(boxed.0.clone());
                std::mem::forget(boxed);
                out
            }
        }
        _ => Forwarded::None,
    }
}

/// Borrowed classification of a packed `_forwarded` word.
/// Pointers are not owned; the slot that produced `w` keeps them alive.
#[derive(Clone, Copy)]
pub(crate) enum PackedForwarded {
    None,
    Op(*const Op),
    InputArg(*const InputArg),
    Const(*const Cell<WideStored>),
    SmallConst(u64),
    Info,
}

/// Same tag split as [`unpack_forwarded`], without cloning any Rc / Box.
#[inline]
pub(crate) fn classify_packed_forwarded(w: u64) -> PackedForwarded {
    if w == 0 {
        return PackedForwarded::None;
    }
    match w & FW_TAG {
        FW_OP => PackedForwarded::Op(fwd_ptr(w) as *const Op),
        FW_INPUTARG => PackedForwarded::InputArg(fwd_ptr(w) as *const InputArg),
        FW_CONST => PackedForwarded::Const(fwd_ptr(w) as *const Cell<WideStored>),
        FW_SMALL_CONST => {
            let val = ((w >> 3) as u32) as u64;
            let id = w >> 35;
            PackedForwarded::SmallConst((id << 32) | val)
        }
        FW_INFO_PTR | FW_INFO_BOUND | FW_INFO_OTHER => PackedForwarded::Info,
        _ => PackedForwarded::None,
    }
}

#[inline(always)]
pub(crate) fn drop_packed_forwarded(w: u64) {
    if w == 0 {
        return;
    }
    match w & FW_TAG {
        FW_OP => drop(unsafe { crate::resoperation::OpRc::from_raw(fwd_ptr(w) as *const Op) }),
        FW_INPUTARG => {
            drop(unsafe { crate::value::InputArgRc::from_raw(fwd_ptr(w) as *const InputArg) })
        }
        FW_CONST => {
            // SAFETY: this slot owned the `ConstRc` handle packed as `FW_CONST`.
            drop(unsafe { ConstRc::from_raw(fwd_ptr(w) as *const Cell<WideStored>) })
        }
        FW_INFO_PTR => drop(unsafe { Rc::from_raw(fwd_ptr(w) as *const RefCell<PtrInfo>) }),
        FW_INFO_BOUND => drop(unsafe { IntBoundRc::from_raw(fwd_ptr(w) as *const ()) }),
        FW_INFO_OTHER => {
            if is_lifetime_other(w) {
                drop(unsafe { Rc::from_raw(fwd_ptr_other(w) as *const Lifetime) })
            } else {
                drop(unsafe { Box::from_raw(fwd_ptr_other(w) as *mut OtherInfoHeap) })
            }
        }
        _ => {}
    }
}

/// Turn an `OpRef` into a **bound** [`Operand`](crate::operand::Operand) for
/// op-argument / fail-arg fixtures: `None` / `Const` shed inline or into
/// `arena`, an `InputArg` / `ResOp` position binds to a freshly-minted
/// synthetic producer (`Operand::Op` / `Operand::InputArg`) carrying the same
/// `pos`. The minted producer is adopted into `arena`. Used behind the
/// per-crate `as rb` import in the backend / gc / jit-trace test suites.
#[cfg(feature = "test-support")]
pub fn bound_operand_from_opref(
    a: OpRef,
    arena: &crate::compile_arena::CompileArena,
) -> crate::operand::Operand {
    crate::operand::Operand::bound_from_opref_in(a, arena)
}

/// Shared helpers for building **bound** operands from majit-ir test modules
/// (`resoperation.rs`, ...). Production binds every `AbstractResOp` /
/// `AbstractInputArg` to its `Op` / `InputArg` identity, so tests that seed op
/// operands directly must do the same.
#[cfg(test)]
pub(crate) mod test_support {
    use crate::compile_arena::CompileArena;
    use crate::operand::Operand;
    use crate::{OpRef, Type};

    /// A bound `Operand::Op` at `position`. The minted producer is adopted
    /// into `arena`.
    pub(crate) fn bound_resop_operand(tp: Type, position: u32, arena: &CompileArena) -> Operand {
        Operand::bound_from_opref_in(OpRef::op_typed(position, tp), arena)
    }
}
