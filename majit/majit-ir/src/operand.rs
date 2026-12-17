//! `Operand` — the operand-union carrier for `Op.args` /
//! `Op.fail_args` (#9).
//!
//! `resoperation.py` `N_aryOp._args` stores operands as the
//! `AbstractValue` objects themselves — a result op, an input arg, or a
//! constant — with no integer-position indirection. `Operand` is the Rust
//! shape of that: a packed-word union naming the producer by pointer, so
//! operand identity is pointer equality and forwarding reads straight off the
//! carried producer's `_forwarded` slot — with no position→producer
//! registry, no `Op::box_cache` memoization, and no position-only ref
//! fabrication.
//!
//! The packed word does not keep the producer alive. Keepalive is the
//! compile owner (`CompileArena`, `Trace.ops`, `ShortPreamble.arena`,
//! `ExportedState.arena`, `Forwarded::{Op,InputArg}`), matching
//! `resoperation.py` boxes as GC references. An operand that outlives every
//! owner of the named box is a dangling pointer.
//!
//! This module is the #9 foundation: `Op.args` / `Op.fail_args` carry
//! `Operand` directly, and the `from_bound_*` constructors bind each producer
//! identity at construction.

use crate::compile_arena::CompileArena;
use crate::const_cell::{
    ConstRc, WideStored, stored_same, stored_to_opref, stored_value, wide_stored_type,
};
use crate::forwarding::{
    Forwarded, ForwardingHost, IntBoundBorrow, IntBoundBorrowMut, PackedForwarded, PtrInfoBorrow,
    PtrInfoBorrowMut, borrow_int_bound_from_packed, borrow_int_bound_mut_from_packed,
    borrow_ptr_info_from_packed, borrow_ptr_info_mut_from_packed, classify_packed_forwarded,
    int_bound_from_packed, int_bound_rc_from_packed, packed_is_info, packed_is_int_bound,
    packed_is_op_or_inputarg, packed_is_ptr_info, ptr_info_from_packed, ptr_info_rc_from_packed,
};
use crate::intbound::{IntBound, IntBoundRc};
use crate::op_info::OpInfo;
use crate::ptr_info::PtrInfo;
use crate::resoperation::{OpRc, OpRef};
use crate::tempvar::{TempVar, TempVarRc};
use crate::value::{Const, GcRef, InputArgRc, Type, Value};
use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::rc::Rc;
use std::sync::atomic::{AtomicU32, Ordering};

/// Allocation-free identity source for the small-`ConstInt` arm below.
///
/// RPython's opencoder writes small integers directly into the byte stream and
/// only mints the `ConstInt` object when an iterator decodes the operation. The
/// legacy structured recorder has to expose an `Operand` immediately, but it
/// need not ask the process allocator for the overwhelmingly common small-int
/// object. The high word is an object-identity token; the low word is the
/// sign-preserving `i32` payload. A clone keeps the token, while a fresh mint
/// gets a new one, preserving `AbstractValue` identity and hashing.
///
/// The token is packed in 29 bits (`Operand::SmallInt` / `Forwarded::SmallConst`).
/// Once this inline identity space is used up, `fresh_small_int` returns `None`
/// and callers mint an arena `ConstRc` cell instead.
static NEXT_SMALL_INT_ID: AtomicU32 = AtomicU32::new(1);

/// Packed-word identity bits for `Operand::SmallInt` / `Forwarded::SmallConst`
/// (`id << 35` beside a 3-bit tag). `try_update` returns the old id, so the
/// largest issued id is `SMALL_INT_ID_LIMIT - 1`.
const SMALL_INT_ID_LIMIT: u32 = 1 << 29;

/// Encode `value` as an inline small `ConstInt`, or `None` if `value` is
/// outside i32 or the 29-bit identity space is exhausted. Exhaustion
/// falls back to an arena cell (`CompileArena::mint_const`,
/// `Forwarded::from_const_value_in`).
#[inline]
pub(crate) fn fresh_small_int(value: i64) -> Option<u64> {
    let value = i32::try_from(value).ok()?;
    let id = NEXT_SMALL_INT_ID
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| {
            id.checked_add(1).filter(|next| *next <= SMALL_INT_ID_LIMIT)
        })
        .ok()?;
    Some((u64::from(id) << 32) | u64::from(value as u32))
}

#[inline]
pub(crate) fn small_int_value(encoded: u64) -> i64 {
    (encoded as u32 as i32) as i64
}

/// An operand stored in `Op.args` / `Op.fail_args`.
///
/// Mirror of `OpRef`'s four logical cases, packing the producer pointer:
/// `Op` ⇆ `OpRef::*Op`, `InputArg` ⇆ `OpRef::InputArg*`, `Const` ⇆ the
/// inline `OpRef::Const*`, and `None` ⇆ `OpRef::None` (an absent
/// `fail_args` slot).
///
/// Packed to 8 B so four inline args are 32 B and `Rc<Op>` leaves the
/// 128-byte class; a 4-/6-failarg list is 32/48 B instead of 64/96 B.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Operand {
    packed: u64,
}

const OP_TAG: u64 = 0b111;
const OP_OP: u64 = 0;
const OP_INPUTARG: u64 = 1;
const OP_CONST: u64 = 2;
const OP_SMALLINT: u64 = 3;
const OP_NULLREF: u64 = 5;
const OP_TEMPVAR: u64 = 6;

/// Result of walking an [`Operand`]'s `_forwarded` chain once
/// (`resoperation.py get_box_replacement`), carrying both the terminal operand
/// and its already-loaded packed `_forwarded` word so callers can classify or
/// borrow `PtrInfo` / `IntBound` without a second host dispatch or `Rc` clone.
///
/// The packed word is a non-owning snapshot of the terminal's slot at walk
/// time; callers must not overwrite that terminal's `_forwarded` slot while a
/// `with_*` closure is running.
#[derive(Clone, Copy)]
pub struct ResolvedOperand {
    pub operand: Operand,
    packed_fwd: u64,
}

impl ResolvedOperand {
    /// Wrap a constant operand (which carries no `_forwarded` slot).
    #[inline(always)]
    pub const fn from_const(operand: Operand) -> Self {
        Self {
            operand,
            packed_fwd: 0,
        }
    }

    #[inline(always)]
    pub const fn is_fwd_none(&self) -> bool {
        self.packed_fwd == 0
    }

    #[inline(always)]
    pub const fn is_fwd_ptr_info(&self) -> bool {
        packed_is_ptr_info(self.packed_fwd)
    }

    #[inline(always)]
    pub const fn is_fwd_int_bound(&self) -> bool {
        packed_is_int_bound(self.packed_fwd)
    }

    /// Clone the terminal's `Rc<RefCell<PtrInfo>>` handle directly from the
    /// already-loaded packed word (single refcount bump, no host dispatch).
    #[inline]
    pub fn ptr_info_handle(&self) -> Option<Rc<RefCell<PtrInfo>>> {
        ptr_info_rc_from_packed(self.packed_fwd)
    }

    /// Clone the terminal's [`IntBoundRc`] handle directly from the
    /// already-loaded packed word (single refcount bump, no host dispatch).
    #[inline]
    pub fn int_bound_handle(&self) -> Option<IntBoundRc> {
        int_bound_rc_from_packed(self.packed_fwd)
    }

    /// Borrow the terminal's `PtrInfo` without cloning its `Rc`.
    #[inline]
    pub fn with_ptr_info<R>(&self, f: impl FnOnce(Option<&PtrInfo>) -> R) -> R {
        if !packed_is_ptr_info(self.packed_fwd) {
            return f(None);
        }
        // SAFETY: the terminal's `_forwarded` slot keeps the `PtrInfo` alive
        // across `f` (caller must not rewrite that terminal's slot inside `f`).
        let guard = unsafe { borrow_ptr_info_from_packed(self.packed_fwd) };
        f(guard.as_deref())
    }

    /// Mutably borrow the terminal's `PtrInfo` without cloning its `Rc`.
    #[inline]
    pub fn with_ptr_info_mut<R>(&self, f: impl FnOnce(&mut PtrInfo) -> R) -> Option<R> {
        // SAFETY: same as `with_ptr_info`.
        let mut guard = unsafe { borrow_ptr_info_mut_from_packed(self.packed_fwd)? };
        Some(f(&mut guard))
    }

    /// Borrow the terminal's `IntBound` without cloning its [`IntBoundRc`].
    #[inline]
    pub fn with_int_bound<R>(&self, f: impl FnOnce(Option<&IntBound>) -> R) -> R {
        if !packed_is_int_bound(self.packed_fwd) {
            return f(None);
        }
        // SAFETY: same as `with_ptr_info`.
        let guard = unsafe { borrow_int_bound_from_packed(self.packed_fwd) };
        f(guard.as_deref())
    }

    /// Mutably borrow the terminal's `IntBound` without cloning its [`IntBoundRc`].
    #[inline]
    pub fn with_int_bound_mut<R>(&self, f: impl FnOnce(&mut IntBound) -> R) -> Option<R> {
        // SAFETY: same as `with_ptr_info`.
        let mut guard = unsafe { borrow_int_bound_mut_from_packed(self.packed_fwd)? };
        Some(f(&mut guard))
    }
}

const _: () = {
    assert!(std::mem::size_of::<ResolvedOperand>() == 16);
};

/// Decoded view. Pointer variants borrow the operand's own reference without
/// taking a count; the view must not outlive the operand it was read from.
enum Opnd {
    None,
    Op(ManuallyDrop<OpRc>),
    InputArg(ManuallyDrop<InputArgRc>),
    SmallInt(u64),
    NullRef,
    Const(ManuallyDrop<ConstRc>),
    TempVar(ManuallyDrop<TempVarRc>),
}

/// Borrowed tagged view of an [`Operand`]. [`Operand::with_view`] decodes the
/// packed word once so `type_` and `const_value` share that decode. The view
/// does not increment an `Rc` (`resoperation.py` `AbstractValue` field reads).
pub struct OperandView<'a> {
    inner: Opnd,
    _lt: PhantomData<&'a Operand>,
}

impl OperandView<'_> {
    /// The operand's `Type` (`Int` / `Float` / `Ref` / `Void`).
    #[inline(always)]
    pub fn type_(&self) -> Type {
        match &self.inner {
            Opnd::Op(op) => op.pos().get().ty().unwrap_or(op.type_),
            Opnd::InputArg(ia) => ia.tp.get(),
            Opnd::SmallInt(_) => Type::Int,
            Opnd::NullRef => Type::Ref,
            Opnd::Const(cell) => wide_stored_type(cell.stored()),
            Opnd::None => Type::Void,
            Opnd::TempVar(_) => Type::Int,
        }
    }

    /// The inline constant value (`history.py` `Const.getint` family),
    /// `None` for non-`Const`.
    #[inline(always)]
    pub fn const_value(&self) -> Option<Value> {
        match &self.inner {
            Opnd::SmallInt(encoded) => Some(Value::Int(small_int_value(*encoded))),
            Opnd::NullRef => Some(Value::Ref(GcRef::NULL)),
            Opnd::Const(cell) => Some(stored_value(cell.stored())),
            Opnd::Op(_) | Opnd::InputArg(_) | Opnd::TempVar(_) | Opnd::None => None,
        }
    }

    /// `resoperation.py is_constant`.
    pub fn is_constant(&self) -> bool {
        matches!(
            self.inner,
            Opnd::SmallInt(_) | Opnd::NullRef | Opnd::Const(_)
        )
    }
}

impl Operand {
    /// Absent slot — the mirror of `OpRef::None`.
    #[allow(non_upper_case_globals)]
    pub const None: Operand = Operand { packed: 0 };

    /// `opencoder.py Trace._cached_const_ptr` null.
    #[allow(non_upper_case_globals)]
    pub const NullRef: Operand = Operand { packed: OP_NULLREF };

    #[allow(non_snake_case)]
    pub fn Op(op: &OpRc) -> Operand {
        let p = OpRc::as_ptr(op) as u64;
        debug_assert_eq!(p & OP_TAG, 0);
        Operand { packed: p }
    }

    #[allow(non_snake_case)]
    pub fn InputArg(ia: &InputArgRc) -> Operand {
        let p = InputArgRc::as_ptr(ia) as u64;
        debug_assert_eq!(p & OP_TAG, 0);
        Operand {
            packed: p | OP_INPUTARG,
        }
    }

    #[allow(non_snake_case)]
    pub fn SmallInt(enc: u64) -> Operand {
        let id = enc >> 32;
        let val = enc as u32 as u64;
        debug_assert!(id < (1 << 29), "SmallInt identity exceeds 29 bits");
        Operand {
            packed: OP_SMALLINT | (val << 3) | (id << 35),
        }
    }

    /// `regalloc.py TempVar()` as an operand. The caller keeps `tv` alive.
    pub fn temp_var(tv: &TempVarRc) -> Operand {
        let p = Rc::as_ptr(tv) as u64;
        debug_assert_eq!(p & OP_TAG, 0);
        Operand {
            packed: p | OP_TEMPVAR,
        }
    }

    fn view(&self) -> Opnd {
        if self.packed == 0 {
            return Opnd::None;
        }
        match self.packed & OP_TAG {
            OP_OP => Opnd::Op(ManuallyDrop::new(unsafe {
                OpRc::from_raw(self.packed as *const crate::resoperation::Op)
            })),
            OP_INPUTARG => Opnd::InputArg(ManuallyDrop::new(unsafe {
                InputArgRc::from_raw((self.packed & !OP_TAG) as *const crate::value::InputArg)
            })),
            OP_CONST => {
                let ptr = (self.packed & !OP_TAG) as *const Cell<WideStored>;
                ConstRc::debug_assert_live(ptr);
                // SAFETY: `OP_CONST` packs `ConstRc::as_ptr`; the compile
                // arena (or an adopted owner) keeps the cell alive.
                Opnd::Const(ManuallyDrop::new(unsafe { ConstRc::from_raw(ptr) }))
            }
            OP_SMALLINT => {
                let val = (self.packed >> 3) as u32 as u64;
                let id = self.packed >> 35;
                Opnd::SmallInt((id << 32) | val)
            }
            OP_NULLREF => Opnd::NullRef,
            OP_TEMPVAR => Opnd::TempVar(ManuallyDrop::new(unsafe {
                Rc::from_raw((self.packed & !OP_TAG) as *const TempVar)
            })),
            _ => Opnd::None,
        }
    }

    pub fn is_small_int(&self) -> bool {
        self.packed != 0 && self.packed & OP_TAG == OP_SMALLINT
    }

    /// Packed identity+payload word of an inline `Operand::SmallInt`.
    pub(crate) fn small_int_encoding(&self) -> Option<u64> {
        match self.view() {
            Opnd::SmallInt(enc) => Some(enc),
            _ => None,
        }
    }

    pub fn is_null_ref(&self) -> bool {
        self.packed == OP_NULLREF
    }

    /// Copy the packed word. The word names a producer; it does not own a count.
    pub(crate) fn into_packed(self) -> u64 {
        self.packed
    }

    /// Rebuild an operand from a packed word. No count is taken.
    #[inline]
    pub(crate) fn clone_from_packed(packed: u64) -> Operand {
        Operand { packed }
    }
}

impl std::fmt::Debug for Operand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.view() {
            Opnd::None => f.write_str("None"),
            Opnd::Op(op) => f.debug_tuple("Op").field(&op.pos().get()).finish(),
            Opnd::InputArg(ia) => f.debug_tuple("InputArg").field(&ia.index).finish(),
            Opnd::SmallInt(enc) => f
                .debug_tuple("SmallInt")
                .field(&small_int_value(enc))
                .finish(),
            Opnd::NullRef => f.write_str("NullRef"),
            Opnd::Const(c) => f
                .debug_tuple("Const")
                .field(&stored_value(c.stored()))
                .finish(),
            Opnd::TempVar(tv) => f.debug_tuple("TempVar").field(&tv.id).finish(),
        }
    }
}

enum MintedBox {
    Plain(Operand),
    Op(OpRc),
    InputArg(InputArgRc),
}

fn mint_bound_producer(r: OpRef, arena: &CompileArena) -> MintedBox {
    use crate::resoperation::Op;
    use crate::resoperation::OpCode;
    use crate::value::InputArg;
    if r.is_none() || r.is_constant() {
        return MintedBox::Plain(Operand::from_opref_in(r, arena));
    }
    let ty = r.ty().unwrap_or(Type::Void);
    match r {
        OpRef::InputArgInt(_) | OpRef::InputArgFloat(_) | OpRef::InputArgRef(_) => {
            MintedBox::InputArg(InputArgRc::new(InputArg::from_type(ty, r.raw())))
        }
        _ => {
            let opcode = match ty {
                Type::Int => OpCode::SameAsI,
                Type::Float => OpCode::SameAsF,
                Type::Ref => OpCode::SameAsR,
                Type::Void => OpCode::Jump,
            };
            let op: OpRc = OpRc::new_in(arena, Op::new(opcode, &[]));
            op.pos().set(r);
            MintedBox::Op(op)
        }
    }
}

impl Operand {
    /// Wrap a bound op as `Operand::Op`. The successor
    /// (`resoperation.py AbstractResOp`) — no `box_cache` memoization; the
    /// pointer IS the stable identity. The caller keeps the `OpRc` alive.
    pub fn from_bound_op(op: &OpRc) -> Operand {
        Operand::Op(op)
    }

    /// Wrap a bound input arg as `Operand::InputArg`. Successor
    /// (`resoperation.py AbstractInputArg`). The caller keeps the `InputArgRc`
    /// alive.
    pub fn from_bound_inputarg(ia: &InputArgRc) -> Operand {
        Operand::InputArg(ia)
    }

    /// Wrap an arena-owned constant cell. Takes no count; `arena.consts`
    /// (or another `ConstRc`) keeps the cell alive.
    pub(crate) fn from_bound_const(c: &ConstRc) -> Operand {
        let p = ConstRc::as_ptr(c) as u64;
        debug_assert_eq!(p & OP_TAG, 0);
        Operand {
            packed: p | OP_CONST,
        }
    }

    /// A constant operand minted in `arena` (`history.py` `ConstInt(value)`
    /// object construction; identity starts here and is shared by every
    /// read of the slot).
    pub fn const_in(value: Const, arena: &CompileArena) -> Operand {
        arena.mint_const(value.to_value())
    }

    /// A constant operand straight from a [`Value`], minted in `arena`
    /// (`history.py` `ConstInt`).
    pub fn const_from_value_in(value: Value, arena: &CompileArena) -> Operand {
        arena.mint_const(value)
    }

    /// The absent-slot sentinel.
    pub fn none() -> Operand {
        Operand::None
    }

    /// Build an operand from a flat `OpRef`, for the producer-resolution sites
    /// that pick between a bound producer and the absent/const cases off a
    /// position ref. `None` and the three `Const*` variants carry their value
    /// inline or in an arena cell (the non-position `OpRef` arms); a
    /// position-only ref (a `*Op` / `InputArg*` with no producer `Rc`) has no
    /// `Operand` representation under the #9 union and panics, the same
    /// #9 invariant tripwire the operand-union relies on. Callers route bound
    /// positions through [`from_bound_op`](Self::from_bound_op) /
    /// [`from_bound_inputarg`](Self::from_bound_inputarg) and reach here only on
    /// `None` / `Const`. `ConstPtr(index)` stores that index; it is not
    /// resolved and re-interned.
    pub fn from_opref_in(r: OpRef, arena: &CompileArena) -> Operand {
        match r {
            OpRef::None => Operand::None,
            OpRef::ConstInt(v) => arena.mint_const(Value::Int(v)),
            OpRef::ConstFloat(v) => arena.mint_const(Value::Float(v)),
            OpRef::ConstPtr(0) => Operand::NullRef,
            OpRef::ConstPtr(v) => {
                let c = ConstRc::new_in(arena, WideStored::Ref(v));
                let operand = Operand::from_bound_const(&c);
                arena.adopt_const(&c);
                operand
            }
            _ => panic!(
                "from_opref: position-only ref {r:?} has no producer to bind — \
                 every operand source must carry a bound producer or a const (#9)"
            ),
        }
    }

    /// Bind `r` to a producer-carrying operand whose [`to_opref`](Self::to_opref)
    /// equals `r`. A `None`/`Const` ref sheds through [`from_opref_in`]; a
    /// ResOp / InputArg position binds to a freshly-minted synthetic producer
    /// (`SameAs*` / `InputArg`) carrying the same `pos`, adopted into `arena`
    /// so the box lives for the compile.
    pub fn bound_from_opref_in(r: OpRef, arena: &CompileArena) -> Operand {
        match mint_bound_producer(r, arena) {
            MintedBox::Plain(o) => o,
            MintedBox::Op(rc) => {
                arena.adopt_op(&rc);
                Operand::Op(&rc)
            }
            MintedBox::InputArg(ia) => {
                arena.adopt_inputarg(&ia);
                Operand::InputArg(&ia)
            }
        }
    }

    /// [`bound_from_opref_in`](Self::bound_from_opref_in) plus keepalive in
    /// explicit lists: push the minted producer into `ops` / `inputargs` so a
    /// non-`CompileArena` list holds the box. `arena` owns any constant cell.
    pub fn bound_from_opref_into(
        r: OpRef,
        ops: &mut Vec<OpRc>,
        inputargs: &mut Vec<InputArgRc>,
        arena: &CompileArena,
    ) -> Operand {
        match mint_bound_producer(r, arena) {
            MintedBox::Plain(o) => o,
            MintedBox::Op(rc) => {
                let operand = Operand::Op(&rc);
                ops.push(rc);
                operand
            }
            MintedBox::InputArg(ia) => {
                let operand = Operand::InputArg(&ia);
                inputargs.push(ia);
                operand
            }
        }
    }

    /// Flat-`OpRef` view for the OpRef-keyed side tables, `op.pos`
    /// comparisons, and backend/gc encoding (`forwarding.rs` parity). This
    /// is the PERMANENT handoff boundary where the optimizer's operand
    /// identity converts to the backend's `OpRef` encoding; it is
    /// re-expressed, never retired. An `Op` reads its (post-compaction)
    /// position straight off `op.pos`; a `Const*` maps to the matching inline
    /// `OpRef` (`history.py:227/268/314`).
    #[inline(always)]
    pub fn to_opref(&self) -> OpRef {
        if self.packed == 0 {
            return OpRef::NONE;
        }
        match self.packed & OP_TAG {
            OP_OP => {
                let ptr = self.packed as *const crate::resoperation::Op;
                OpRc::debug_assert_live(ptr);
                // SAFETY: the producer's owner (compile arena / op list) outlives every operand naming it.
                let op = unsafe { &*ptr };
                op.pos().get()
            }
            OP_INPUTARG => {
                let ptr = (self.packed & !OP_TAG) as *const crate::value::InputArg;
                InputArgRc::debug_assert_live(ptr);
                // SAFETY: the producer's owner (compile arena / op list) outlives every operand naming it.
                let ia = unsafe { &*ptr };
                OpRef::input_arg_typed(ia.index, ia.tp.get())
            }
            OP_SMALLINT => {
                let val = (self.packed >> 3) as u32 as u64;
                let id = self.packed >> 35;
                OpRef::const_int(small_int_value((id << 32) | val))
            }
            OP_NULLREF => OpRef::const_ptr(GcRef::NULL),
            OP_CONST => stored_to_opref(self.const_cell_stored()),
            OP_TEMPVAR => {
                let ptr = (self.packed & !OP_TAG) as *const TempVar;
                // SAFETY: the operand holds a strong count for the borrow.
                OpRef::TempVar(unsafe { (*ptr).id })
            }
            _ => OpRef::NONE,
        }
    }

    /// `resoperation.py AbstractResOpOrInputArg _pos` accessor: the pool index for `Op` /
    /// `InputArg`; `Const` / `None` have no canonical position.
    pub fn position(&self) -> Option<u32> {
        match self.view() {
            Opnd::Op(op) => Some(op.pos().get().raw()),
            Opnd::InputArg(ia) => Some(ia.index),
            Opnd::TempVar(tv) => Some(tv.id),
            _ => None,
        }
    }

    /// The operand's `Type` (`Int` / `Float` / `Ref` / `Void`).
    /// An arena `OP_CONST` cell reads `WideStored` (`history.py` Const type
    /// on the object).
    #[inline(always)]
    pub fn type_(&self) -> Type {
        match self.packed & OP_TAG {
            OP_SMALLINT => Type::Int,
            OP_NULLREF => Type::Ref,
            OP_TEMPVAR => Type::Int,
            OP_OP => {
                if self.packed == 0 {
                    Type::Void
                } else {
                    let ptr = self.packed as *const crate::resoperation::Op;
                    OpRc::debug_assert_live(ptr);
                    // SAFETY: the producer's owner (compile arena / op list) outlives every operand naming it.
                    let op = unsafe { &*ptr };
                    op.pos().get().ty().unwrap_or(op.type_)
                }
            }
            OP_INPUTARG => {
                let ptr = (self.packed & !OP_TAG) as *const crate::value::InputArg;
                InputArgRc::debug_assert_live(ptr);
                // SAFETY: the producer's owner (compile arena / op list) outlives every operand naming it.
                unsafe { (*ptr).tp.get() }
            }
            OP_CONST => wide_stored_type(self.const_cell_stored()),
            _ => Type::Void,
        }
    }

    /// The inline constant value (`history.py` `Const.getint` family),
    /// `None` for non-`Const`.
    #[inline(always)]
    pub fn const_value(&self) -> Option<Value> {
        match self.packed & OP_TAG {
            OP_SMALLINT => {
                let val = (self.packed >> 3) as u32 as u64;
                let id = self.packed >> 35;
                Some(Value::Int(small_int_value((id << 32) | val)))
            }
            OP_NULLREF => Some(Value::Ref(GcRef::NULL)),
            OP_CONST => Some(stored_value(self.const_cell_stored())),
            _ => None,
        }
    }

    /// `history.py IntFrontendOp(pos, intval)` parity — read the
    /// concrete intrinsic value off this operand. `Const` reads its inline
    /// cell; a bound `Op` / `InputArg` reads the producer's value carrier
    /// (`resoperation.py IntOp._resint`); `None` carries no value.
    /// `history.py` concrete-value read.
    pub fn get_value(&self) -> Option<Value> {
        match self.view() {
            Opnd::SmallInt(encoded) => Some(Value::Int(small_int_value(encoded))),
            Opnd::NullRef => Some(Value::Ref(GcRef::NULL)),
            Opnd::Const(cell) => Some(stored_value(cell.stored())),
            Opnd::Op(op) => op.get_value(),
            Opnd::InputArg(ia) => ia.get_value(),
            Opnd::TempVar(_) | Opnd::None => None,
        }
    }

    /// Raw `ConstInt` value with no `IntBound` synthesis (`forwarding.rs`
    /// parity).
    pub fn const_int(&self) -> Option<i64> {
        match self.view() {
            Opnd::SmallInt(encoded) => Some(small_int_value(encoded)),
            Opnd::Const(cell) => match cell.stored() {
                WideStored::Int(v) => Some(v),
                _ => None,
            },
            _ => None,
        }
    }

    /// `resoperation.py is_constant`.
    pub fn is_constant(&self) -> bool {
        if self.packed == 0 {
            return false;
        }
        matches!(self.packed & OP_TAG, OP_SMALLINT | OP_NULLREF | OP_CONST)
            || self.packed == OP_NULLREF
    }

    pub fn is_inputarg(&self) -> bool {
        self.packed != 0 && self.packed & OP_TAG == OP_INPUTARG
    }

    /// Recorder slot of an `InputArg` operand (`optimizer.py` `self.inputargs[idx]`).
    #[inline]
    pub fn inputarg_index(&self) -> Option<u32> {
        if self.packed == 0 || self.packed & OP_TAG != OP_INPUTARG {
            return None;
        }
        let ptr = (self.packed & !OP_TAG) as *const crate::value::InputArg;
        InputArgRc::debug_assert_live(ptr);
        // SAFETY: the producer's owner (compile arena / op list) outlives every operand naming it.
        Some(unsafe { (*ptr).index })
    }

    pub fn is_resop(&self) -> bool {
        self.packed != 0 && self.packed & OP_TAG == OP_OP
    }

    pub fn is_temp_var(&self) -> bool {
        self.packed != 0 && self.packed & OP_TAG == OP_TEMPVAR
    }

    /// Pointer identity of the bound object: same tag and same pointer.
    pub fn is_same_box(&self, other: &Operand) -> bool {
        self.packed == other.packed
    }

    /// True for the absent-slot sentinel — the mirror of `OpRef::is_none`.
    pub fn is_none(&self) -> bool {
        self.packed == 0
    }

    /// Object-identity token (`AbstractValue` `is`). Distinct mints of
    /// the same bits get distinct keys; a clone keeps the token.
    pub fn identity_key(&self) -> u64 {
        self.packed
    }

    /// `resoperation.py AbstractValue.same_box`: packed-word identity
    /// (`self is other`) for producers and `None`. After packed inequality,
    /// constants still match by value (`history.py Const.same_box` →
    /// `same_constant`; `Value` `==` is bit-exact).
    #[inline]
    pub fn same_box(&self, other: &Operand) -> bool {
        if self.packed == other.packed {
            return true;
        }
        if self.is_constant() && other.is_constant() {
            if let (Some(a), Some(b)) = (self.const_stored(), other.const_stored()) {
                return stored_same(a, b);
            }
            return self.const_value() == other.const_value();
        }
        false
    }

    /// `resoperation.py get_box_replacement(not_const=False)`.
    ///
    /// Walk the `_forwarded` chain from this operand, returning the operand
    /// one step before the chain hits `None`, an `Info` instance, or (when
    /// `not_const`) a constant. Only `Op` / `InputArg` carry a `_forwarded`
    /// slot (`AbstractResOpOrInputArg`); `Const` / `None` are terminal
    /// (`resoperation.py while isinstance(op, AbstractResOpOrInputArg)`).
    /// This is the canonical walker; the former box-wrapper `get_box_replacement`
    /// delegates here.
    #[inline]
    pub fn get_box_replacement(&self, not_const: bool) -> Operand {
        Operand::clone_from_packed(self.replacement_packed(not_const))
    }

    /// Borrowing form of `get_box_replacement(false)` for read-only queries:
    /// `f` sees the chain terminal without the terminal handle's count being
    /// taken and released. `self`'s chain keeps the terminal alive for the
    /// call, so `f` must not rewrite `_forwarded` on that chain.
    #[inline]
    pub fn with_box_replacement<R>(&self, f: impl FnOnce(&Operand) -> R) -> R {
        let view = Operand {
            packed: self.replacement_packed(false),
        };
        f(&view)
    }

    /// Decode the packed tag once and pass a borrowed [`OperandView`]. Combined
    /// type/constant queries share that decode (`resoperation.py` field reads
    /// on the already-held box).
    #[inline]
    pub fn with_view<R>(&self, f: impl FnOnce(OperandView<'_>) -> R) -> R {
        f(OperandView {
            inner: self.view(),
            _lt: PhantomData,
        })
    }

    /// Walk the `_forwarded` chain once and return both the terminal operand
    /// and its packed `_forwarded` word ([`ResolvedOperand`]) so callers can
    /// read `PtrInfo` / `IntBound` without a second host dispatch or `Rc` clone.
    ///
    /// Keeps the common 0-hop cases (`Op` whose slot is `None`/`Info`, or any
    /// constant / `None`) inline with no call overhead, outlining multi-hop
    /// chains and `InputArg`/`TempVar` walks to [`Self::resolve_with_forwarded_slow`].
    #[inline(always)]
    pub fn resolve_with_forwarded(&self, not_const: bool) -> ResolvedOperand {
        let p = self.packed;
        let tag = p & OP_TAG;
        if tag == OP_OP {
            if p == 0 {
                return ResolvedOperand::from_const(*self);
            }
            let ptr = p as *const crate::resoperation::Op;
            OpRc::debug_assert_live(ptr);
            // SAFETY: the producer's owner (compile arena / op list) outlives every operand naming it.
            let packed_fwd = unsafe { crate::resoperation::packed_forwarded_of_op(ptr) };
            if packed_fwd == 0 || packed_is_info(packed_fwd) {
                return ResolvedOperand {
                    operand: *self,
                    packed_fwd,
                };
            }
            return self.resolve_with_forwarded_slow(not_const);
        }
        if tag != OP_INPUTARG && tag != OP_TEMPVAR {
            // OP_CONST, OP_SMALLINT, OP_NULLREF — constants never carry `_forwarded`.
            return ResolvedOperand::from_const(*self);
        }
        self.resolve_with_forwarded_slow(not_const)
    }

    #[inline(never)]
    fn resolve_with_forwarded_slow(&self, not_const: bool) -> ResolvedOperand {
        let (operand_packed, packed_fwd) = self.replacement_packed_with_fwd(not_const);
        ResolvedOperand {
            operand: Operand {
                packed: operand_packed,
            },
            packed_fwd,
        }
    }

    /// Packed word of the `_forwarded` chain terminal, not counted: `self`
    /// or a hop's `_forwarded` slot keeps it alive.
    #[inline]
    fn replacement_packed(&self, not_const: bool) -> u64 {
        self.resolve_with_forwarded(not_const).operand.packed
    }

    /// Walk the `_forwarded` chain and return `(terminal_operand_packed,
    /// terminal_packed_fwd)`. Constants return `(const_packed, 0)`.
    #[inline]
    fn replacement_packed_with_fwd(&self, not_const: bool) -> (u64, u64) {
        if !self.is_resop() && !self.is_inputarg() && !self.is_temp_var() {
            return (self.packed, 0);
        }
        // Packed-tag walk: `self` keeps the first producer alive, and each
        // hop is kept alive by the `_forwarded` slot that points at it.
        let mut cur = self.packed;
        loop {
            let packed_fwd = if cur & OP_TAG == OP_OP {
                let ptr = cur as *const crate::resoperation::Op;
                OpRc::debug_assert_live(ptr);
                // SAFETY: the producer's owner (compile arena / op list) outlives every operand naming it.
                unsafe { crate::resoperation::packed_forwarded_of_op(ptr) }
            } else if cur & OP_TAG == OP_INPUTARG {
                let ptr = (cur & !OP_TAG) as *const crate::value::InputArg;
                InputArgRc::debug_assert_live(ptr);
                // SAFETY: the producer's owner (compile arena / op list) outlives every operand naming it.
                unsafe { crate::resoperation::packed_forwarded_of_inputarg(ptr) }
            } else {
                unsafe {
                    crate::tempvar::packed_forwarded_of_tempvar(
                        (cur & !OP_TAG) as *const crate::tempvar::TempVar,
                    )
                }
            };
            match classify_packed_forwarded(packed_fwd) {
                PackedForwarded::None | PackedForwarded::Info => return (cur, packed_fwd),
                PackedForwarded::Op(p) => cur = p as u64,
                PackedForwarded::InputArg(p) => cur = (p as u64) | OP_INPUTARG,
                // `_forwarded` contains the Const object itself in RPython;
                // its identity is reused.
                PackedForwarded::Const(p) => {
                    return if not_const {
                        (cur, packed_fwd)
                    } else {
                        ((p as u64) | OP_CONST, 0)
                    };
                }
                PackedForwarded::SmallConst(enc) => {
                    return if not_const {
                        (cur, packed_fwd)
                    } else {
                        (Operand::SmallInt(enc).packed, 0)
                    };
                }
            }
        }
    }

    /// The bound producer `Op` (`Operand::Op` arm), or `None` for
    /// `InputArg` / `Const` / `None`. The operand IS the producer `Rc` — no
    /// indirection and no `box_cache`.
    pub fn bound_op(&self) -> Option<OpRc> {
        if !self.is_resop() {
            return None;
        }
        let ptr = self.packed as *const crate::resoperation::Op;
        unsafe {
            OpRc::increment_strong_count(ptr);
            Some(OpRc::from_raw(ptr))
        }
    }

    /// The bound `InputArg` (`Operand::InputArg` arm); `None` otherwise.
    /// The carried `InputArg` producer handle, if this is an `InputArg`.
    pub fn bound_inputarg(&self) -> Option<InputArgRc> {
        if !self.is_inputarg() {
            return None;
        }
        let ptr = (self.packed & !OP_TAG) as *const crate::value::InputArg;
        unsafe {
            InputArgRc::increment_strong_count(ptr);
            Some(InputArgRc::from_raw(ptr))
        }
    }

    /// Route a forwarding read to the carried `_forwarded` host
    /// ([`ForwardingHost`]): the bound `Op` / `InputArg`. `Const` / `None`
    /// have no `_forwarded` slot and take the default (mirror of
    /// the carried producer's forwarding host).
    fn read_forwarding_host<R>(&self, default: R, f: impl FnOnce(&dyn ForwardingHost) -> R) -> R {
        match self.view() {
            Opnd::Op(op) => f(&**op),
            Opnd::InputArg(ia) => f(&**ia),
            Opnd::TempVar(tv) => f(&**tv),
            _ => default,
        }
    }

    /// Route a forwarding write to the carried `_forwarded` host. `Const` is
    /// rejected by the caller's assert first; `None` has no slot and panics
    /// (routes to the carried producer's forwarding host).
    fn with_forwarding_host(&self, what: &str, f: impl FnOnce(&dyn ForwardingHost)) {
        match self.view() {
            Opnd::Op(op) => f(&**op),
            Opnd::InputArg(ia) => f(&**ia),
            Opnd::TempVar(tv) => f(&**tv),
            _ => panic!(
                "Operand::{what} on a non-producer operand — only a bound \
                 Op/InputArg/TempVar carries a _forwarded slot (box identity precondition)"
            ),
        }
    }

    /// `resoperation.py get_forwarded`. Clone of the canonical
    /// `_forwarded` slot routed through the carried `Op` / `InputArg`; `Const`
    /// and `None` return `Forwarded::None`. Successor to
    /// `resoperation.py get_forwarded`.
    pub fn get_forwarded(&self) -> Forwarded {
        self.read_forwarding_host(Forwarded::None, |h| h.get_forwarded())
    }

    /// `optimizer.py:394 op.set_forwarded(newop)` — `Op` target. Routes to
    /// [`ForwardingHost::set_forwarded_op`], which carries the
    /// `resoperation.py` self-cycle assert. Const has no `_forwarded`
    /// slot (`AbstractValue` invariant).
    pub fn set_forwarded_op(&self, target: &OpRc) {
        assert!(
            !self.is_constant(),
            "set_forwarded_op on Const violates the AbstractValue invariant \
             (Const has no _forwarded slot)"
        );
        self.with_forwarding_host("set_forwarded_op", |h| h.set_forwarded_op(target));
    }

    /// `optimizer.py:394 op.set_forwarded(newop)` — `InputArg` target
    /// (compile.py:478, unroll.py:497). Routes to
    /// [`ForwardingHost::set_forwarded_inputarg`].
    pub fn set_forwarded_inputarg(&self, target: &InputArgRc) {
        assert!(
            !self.is_constant(),
            "set_forwarded_inputarg on Const violates the AbstractValue \
             invariant (Const has no _forwarded slot)"
        );
        self.with_forwarding_host("set_forwarded_inputarg", |h| {
            h.set_forwarded_inputarg(target)
        });
    }

    /// `optimizer.py make_constant(box, constbox)` — terminates the chain
    /// in a value-typed payload. Routes to
    /// [`ForwardingHost::set_forwarded_const`].
    pub fn set_forwarded_const(&self, value: Const, arena: &CompileArena) {
        assert!(
            !self.is_constant(),
            "set_forwarded_const on Const violates the AbstractValue \
             invariant (Const has no _forwarded slot)"
        );
        self.with_forwarding_host("set_forwarded_const", |h| {
            h.set_forwarded_const(value, arena)
        });
    }

    /// `optimizer.py Optimizer.make_equal_to` / `resoperation.py`
    /// `set_forwarded(newop)` with a Const `newop`: the slot names that
    /// same Const object. Routes to
    /// [`ForwardingHost::set_forwarded_const_operand`].
    pub fn set_forwarded_const_operand(&self, newop: &Operand, arena: &CompileArena) {
        assert!(
            !self.is_constant(),
            "set_forwarded_const_operand on Const violates the AbstractValue \
             invariant (Const has no _forwarded slot)"
        );
        self.with_forwarding_host("set_forwarded_const_operand", |h| {
            h.set_forwarded_const_operand(newop, arena)
        });
    }

    /// `resoperation.py set_forwarded(forwarded_to)` — `Info` target.
    /// Routes to [`ForwardingHost::set_forwarded_info`].
    pub fn set_forwarded_info(&self, info: OpInfo) {
        assert!(
            !self.is_constant(),
            "set_forwarded_info on Const violates the AbstractValue invariant \
             (Const has no _forwarded slot)"
        );
        self.with_forwarding_host("set_forwarded_info", |h| h.set_forwarded_info(info));
    }

    /// Load the carried producer's packed `_forwarded` word directly without
    /// constructing `&dyn ForwardingHost` or cloning the payload. Returns `0`
    /// (`Forwarded::None`) for `None` / `Const`.
    #[inline(always)]
    fn packed_forwarded_word(&self) -> u64 {
        if self.packed == 0 {
            return 0;
        }
        match self.packed & OP_TAG {
            OP_OP => {
                let ptr = self.packed as *const crate::resoperation::Op;
                OpRc::debug_assert_live(ptr);
                // SAFETY: the producer's owner (compile arena / op list) outlives every operand naming it.
                unsafe { crate::resoperation::packed_forwarded_of_op(ptr) }
            }
            OP_INPUTARG => {
                let ptr = (self.packed & !OP_TAG) as *const crate::value::InputArg;
                InputArgRc::debug_assert_live(ptr);
                // SAFETY: the producer's owner (compile arena / op list) outlives every operand naming it.
                unsafe { crate::resoperation::packed_forwarded_of_inputarg(ptr) }
            }
            OP_TEMPVAR => {
                // SAFETY: `OP_TEMPVAR` packs the `TempVar` pointer; this operand holds it.
                unsafe {
                    crate::tempvar::packed_forwarded_of_tempvar(
                        (self.packed & !OP_TAG) as *const crate::tempvar::TempVar,
                    )
                }
            }
            _ => 0,
        }
    }

    /// `resoperation.py op.get_forwarded() is not None` without cloning the slot.
    #[inline]
    pub fn has_forwarded(&self) -> bool {
        self.packed_forwarded_word() != 0
    }

    /// True iff `_forwarded` holds an `Op` or `InputArg` redirect (no clone).
    #[inline]
    pub fn has_op_forwarded(&self) -> bool {
        packed_is_op_or_inputarg(self.packed_forwarded_word())
    }

    /// `regalloc.py get_lifetime` — clone the thin `Rc<Lifetime>`.
    #[inline]
    pub fn get_lifetime_info(&self) -> Option<Rc<crate::lifetime::Lifetime>> {
        crate::forwarding::lifetime_info_from_packed(self.packed_forwarded_word())
    }

    /// `LifetimeManager.__setitem__` → `box.set_forwarded(lt)`.
    pub fn set_lifetime_info(&self, info: Rc<crate::lifetime::Lifetime>) {
        assert!(
            !self.is_constant(),
            "set_lifetime_info on Const violates the AbstractValue invariant \
             (Const has no _forwarded slot)"
        );
        self.with_forwarding_host("set_lifetime_info", |h| h.set_lifetime_info(info));
    }

    /// `_forwarded = None`. No-op on `Const` (no slot); routes to
    /// [`ForwardingHost::clear_forwarded`] on a bound producer.
    pub fn clear_forwarded(&self) {
        if self.is_constant() {
            return;
        }
        self.with_forwarding_host("clear_forwarded", |h| h.clear_forwarded());
    }

    /// `optimizer.py getintbound getptrinfo` reader: the inner `PtrInfo` when
    /// `_forwarded` is `Info(OpInfo::Ptr(_))`, else `None`. Does not walk the
    /// chain (`optimizer.py getintbound getptrinfo`).
    #[inline]
    pub fn ptr_info(&self) -> Option<PtrInfoBorrow> {
        ptr_info_from_packed(self.packed_forwarded_word())
    }

    /// Zero-clone borrow of `self`'s own `_forwarded` `PtrInfo` (no chain walk,
    /// no `Rc::clone`). `f` must not overwrite `self`'s `_forwarded` slot.
    #[inline]
    pub fn with_ptr_info<R>(&self, f: impl FnOnce(Option<&PtrInfo>) -> R) -> R {
        let w = self.packed_forwarded_word();
        if !packed_is_ptr_info(w) {
            return f(None);
        }
        // SAFETY: `self`'s slot keeps the `PtrInfo` alive across `f`.
        let guard = unsafe { borrow_ptr_info_from_packed(w) };
        f(guard.as_deref())
    }

    /// Zero-clone mutable borrow of `self`'s own `_forwarded` `PtrInfo`.
    #[inline]
    pub fn with_ptr_info_mut<R>(&self, f: impl FnOnce(&mut PtrInfo) -> R) -> Option<R> {
        let w = self.packed_forwarded_word();
        // SAFETY: `self`'s slot keeps the `PtrInfo` alive across `f`.
        let mut guard = unsafe { borrow_ptr_info_mut_from_packed(w)? };
        Some(f(&mut guard))
    }

    /// Live `Rc<RefCell<PtrInfo>>` handle for identity-preserving callers
    /// (`Rc::ptr_eq`-based `same_info`).
    #[inline]
    pub fn ptr_info_handle(&self) -> Option<Rc<RefCell<PtrInfo>>> {
        ptr_info_rc_from_packed(self.packed_forwarded_word())
    }

    /// Mutable `PtrInfo` guard for in-place mutation through the shared `Rc`.
    /// Mutable counterpart of [`Operand::ptr_info`].
    #[inline]
    pub fn ptr_info_mut(&self) -> Option<PtrInfoBorrowMut> {
        ptr_info_rc_from_packed(self.packed_forwarded_word()).map(PtrInfoBorrowMut::new)
    }

    /// `optimizer.py getintbound` reader: the inner `IntBound` when
    /// `_forwarded` is `Info(OpInfo::IntBound(_))`, else `None`. Mirror of
    /// `optimizer.py getintbound`.
    #[inline]
    pub fn int_bound(&self) -> Option<IntBoundBorrow> {
        int_bound_from_packed(self.packed_forwarded_word())
    }

    /// Zero-clone borrow of `self`'s own `_forwarded` `IntBound` (no chain walk,
    /// no [`IntBoundRc`] clone). `f` must not overwrite `self`'s `_forwarded` slot.
    #[inline]
    pub fn with_int_bound<R>(&self, f: impl FnOnce(Option<&IntBound>) -> R) -> R {
        let w = self.packed_forwarded_word();
        if !packed_is_int_bound(w) {
            return f(None);
        }
        // SAFETY: `self`'s slot keeps the `IntBound` alive across `f`.
        let guard = unsafe { borrow_int_bound_from_packed(w) };
        f(guard.as_deref())
    }

    /// Zero-clone mutable borrow of `self`'s own `_forwarded` `IntBound`.
    #[inline]
    pub fn with_int_bound_mut<R>(&self, f: impl FnOnce(&mut IntBound) -> R) -> Option<R> {
        let w = self.packed_forwarded_word();
        // SAFETY: `self`'s slot keeps the `IntBound` alive across `f`.
        let mut guard = unsafe { borrow_int_bound_mut_from_packed(w)? };
        Some(f(&mut guard))
    }

    /// Live `Rc<RefCell<IntBound>>` handle.
    #[inline]
    pub fn int_bound_handle(&self) -> Option<crate::intbound::IntBoundRc> {
        int_bound_rc_from_packed(self.packed_forwarded_word())
    }

    /// Mutable `IntBound` guard for in-place mutation.
    /// Mutable counterpart of [`Operand::int_bound`].
    #[inline]
    pub fn int_bound_mut(&self) -> Option<IntBoundBorrowMut> {
        int_bound_rc_from_packed(self.packed_forwarded_word()).map(IntBoundBorrowMut::new)
    }

    /// True for the live-tracking producer variants (`Op` / `InputArg`),
    /// whose `to_opref()` reads the producer's CURRENT `op.pos`. The
    /// position-remap passes use this to skip operands that auto-track a
    /// renumbered producer (no snapshot rewrite needed); `Const` / `None`
    /// carry no position to remap.
    pub fn is_bound(&self) -> bool {
        self.is_resop() || self.is_inputarg() || self.is_temp_var()
    }

    /// GC walk over any inline `ConstPtr` reachable from this operand
    /// (`resoperation.py` `walk_const_ptr_refs`). An `OP_CONST` Ref cell
    /// stores a [`crate::const_ptr_table`] index; tracing that index
    /// forwards `ConstPtr.value` while this operand is live.
    pub fn walk_const_ptr_refs(&self, visitor: &mut dyn FnMut(&mut GcRef)) {
        if self.packed == 0 || self.packed & OP_TAG != OP_CONST {
            return;
        }
        if let WideStored::Ref(index) = self.const_cell_stored() {
            crate::const_ptr_table::trace_index(index, visitor);
        }
    }

    /// Cloned handle for an arena-owned `OP_CONST` cell.
    pub(crate) fn const_handle(&self) -> Option<ConstRc> {
        if self.packed == 0 || self.packed & OP_TAG != OP_CONST {
            return None;
        }
        let ptr = (self.packed & !OP_TAG) as *const Cell<WideStored>;
        ConstRc::debug_assert_live(ptr);
        // SAFETY: `OP_CONST` packs `ConstRc::as_ptr`; an arena or adopted
        // owner keeps the cell alive for this increment.
        let rc = ManuallyDrop::new(unsafe { ConstRc::from_raw(ptr) });
        Some((*rc).clone())
    }

    #[inline]
    fn const_cell_stored(&self) -> WideStored {
        let ptr = (self.packed & !OP_TAG) as *const Cell<WideStored>;
        ConstRc::debug_assert_live(ptr);
        // SAFETY: `OP_CONST` packs the `value` field of a live `ConstInner`.
        unsafe { (*ptr).get() }
    }

    fn const_stored(&self) -> Option<WideStored> {
        if self.packed == 0 {
            return None;
        }
        match self.packed & OP_TAG {
            OP_SMALLINT => Some(WideStored::Int(small_int_value({
                let val = (self.packed >> 3) as u32 as u64;
                let id = self.packed >> 35;
                (id << 32) | val
            }))),
            OP_NULLREF => Some(WideStored::Ref(0)),
            OP_CONST => Some(self.const_cell_stored()),
            _ => None,
        }
    }
}

impl PartialEq for Operand {
    /// Object identity — pure `Rc::ptr_eq`
    /// (`forwarding.rs`): `AbstractValue` defines no `__eq__`
    /// (`resoperation.py`), so every plain box-keyed dict keys by `is`.
    /// `Op` / `InputArg` / `Const` each carry an `Rc`, so `==` is `ptr_eq` on
    /// that producer/const handle; two `none()` sentinels match (Python's
    /// singleton `None`). Equal-valued constants minted separately are NOT
    /// equal here — value equality is the opt-in [`same_box`](Self::same_box)
    /// (`history.py`), never `==`, so a `same_box`-deduping table must
    /// build an explicit value-keyed map, not key on `Operand`.
    fn eq(&self, other: &Self) -> bool {
        self.packed == other.packed
    }
}

impl Eq for Operand {}

impl std::hash::Hash for Operand {
    /// Identity hashing consistent with [`eq`](Self::eq) — the
    /// `compute_identity_hash` default (`resoperation.py:33-35`). A
    /// per-variant tag keeps cross-variant collisions from aliasing, and the
    /// `Rc` address is the identity for `Op` / `InputArg` / `Const`.
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.packed.hash(state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile_arena::CompileArena;
    use crate::resoperation::{Op, OpCode};
    use crate::value::{Const, InputArg, Type, Value};

    fn op_at(pos: u32, tp: Type) -> OpRc {
        let op = OpRc::new(Op::new(OpCode::SameAsI, &[]));
        op.pos().set(OpRef::op_typed(pos, tp));
        op
    }

    #[test]
    fn to_opref_round_trips_each_variant() {
        let arena = CompileArena::new();
        let op = op_at(3, Type::Int);
        assert_eq!(
            Operand::from_bound_op(&op).to_opref(),
            OpRef::op_typed(3, Type::Int)
        );

        let ia = InputArgRc::new(InputArg::from_type(Type::Ref, 2));
        assert_eq!(
            Operand::from_bound_inputarg(&ia).to_opref(),
            OpRef::input_arg_typed(2, Type::Ref),
        );

        assert_eq!(
            Operand::const_in(Const::Int(7), &arena).to_opref(),
            OpRef::const_int(7)
        );
        assert_eq!(Operand::none().to_opref(), OpRef::NONE);
    }

    #[test]
    fn accessors_match_variant() {
        let op = op_at(5, Type::Int);
        let o_op = Operand::from_bound_op(&op);
        assert!(o_op.is_resop());
        assert_eq!(o_op.position(), Some(5));
        assert_eq!(o_op.type_(), Type::Int);
        assert_eq!(o_op.const_value(), None);

        let ia = InputArgRc::new(InputArg::from_type(Type::Float, 1));
        let o_ia = Operand::from_bound_inputarg(&ia);
        assert!(o_ia.is_inputarg());
        assert_eq!(o_ia.position(), Some(1));
        assert_eq!(o_ia.inputarg_index(), Some(1));
        assert_eq!(o_ia.type_(), Type::Float);

        let arena = CompileArena::new();
        let o_c = Operand::const_in(Const::Int(9), &arena);
        assert!(o_c.is_constant());
        assert_eq!(o_c.position(), None);
        assert_eq!(o_c.type_(), Type::Int);
        assert_eq!(o_c.const_value(), Some(Value::Int(9)));
        assert_eq!(o_c.const_int(), Some(9));
        o_c.with_view(|v| {
            assert_eq!(v.type_(), Type::Int);
            assert_eq!(v.const_value(), Some(Value::Int(9)));
            assert!(v.is_constant());
        });
        o_op.with_view(|v| {
            assert_eq!(v.type_(), Type::Int);
            assert_eq!(v.const_value(), None);
            assert!(!v.is_constant());
        });

        let o_n = Operand::none();
        assert!(o_n.is_none());
        assert_eq!(o_n.position(), None);
        assert_eq!(o_n.type_(), Type::Void);
    }

    #[test]
    fn same_box_is_pointer_identity_for_producers_value_for_const() {
        let arena = CompileArena::new();
        let op = op_at(0, Type::Int);
        // Same Rc -> same box.
        assert!(Operand::from_bound_op(&op).same_box(&Operand::from_bound_op(&op)));
        // Distinct ops at the same position -> distinct boxes.
        let op_other = op_at(0, Type::Int);
        assert!(!Operand::from_bound_op(&op).same_box(&Operand::from_bound_op(&op_other)));

        // Equal-valued constants -> same box (value identity).
        assert!(
            Operand::const_in(Const::Int(4), &arena)
                .same_box(&Operand::const_in(Const::Int(4), &arena))
        );
        assert!(
            !Operand::const_in(Const::Int(4), &arena)
                .same_box(&Operand::const_in(Const::Int(5), &arena))
        );

        // None matches only None.
        assert!(Operand::none().same_box(&Operand::none()));
        assert!(!Operand::none().same_box(&Operand::const_in(Const::Int(0), &arena)));
    }

    /// Native same_box edge cases the round-trip version also met: the
    /// InputArg `Rc::ptr_eq` arm, the float bit-exact Const compare (hazard 3:
    /// `0.0 != -0.0`, `NaN == NaN`), and cross-kind always-false.
    #[test]
    fn same_box_inputarg_float_and_cross_kind() {
        let arena = CompileArena::new();
        let ia = InputArgRc::new(InputArg::from_type(Type::Int, 0));
        assert!(Operand::from_bound_inputarg(&ia).same_box(&Operand::from_bound_inputarg(&ia)));
        let ia_other = InputArgRc::new(InputArg::from_type(Type::Int, 0));
        assert!(
            !Operand::from_bound_inputarg(&ia).same_box(&Operand::from_bound_inputarg(&ia_other))
        );

        // Float Const compares bit-exact (Value::eq is to_bits-based).
        assert!(
            Operand::const_in(Const::Float(1.5), &arena)
                .same_box(&Operand::const_in(Const::Float(1.5), &arena))
        );
        assert!(
            !Operand::const_in(Const::Float(0.0), &arena)
                .same_box(&Operand::const_in(Const::Float(-0.0), &arena))
        );
        assert!(
            Operand::const_in(Const::Float(f64::NAN), &arena)
                .same_box(&Operand::const_in(Const::Float(f64::NAN), &arena))
        );

        // Cross-kind is never the same box.
        let op = op_at(0, Type::Int);
        assert!(!Operand::from_bound_op(&op).same_box(&Operand::from_bound_inputarg(&ia)));
        assert!(!Operand::from_bound_op(&op).same_box(&Operand::const_in(Const::Int(0), &arena)));
        assert!(!Operand::from_bound_inputarg(&ia).same_box(&Operand::none()));
    }

    #[test]
    fn same_box_wide_constants_compare_stored_values() {
        let arena = CompileArena::new();
        let v = i64::MAX - 7;
        let a = Operand::const_from_value_in(Value::Int(v), &arena);
        let b = Operand::const_from_value_in(Value::Int(v), &arena);
        assert!(a.const_handle().is_some());
        assert!(b.const_handle().is_some());
        assert!(a.same_box(&b));
        assert!(!a.same_box(&Operand::const_from_value_in(Value::Int(v - 1), &arena)));

        let f1 = Operand::const_from_value_in(Value::Float(1.25), &arena);
        let f2 = Operand::const_from_value_in(Value::Float(1.25), &arena);
        assert!(f1.const_handle().is_some());
        assert!(f1.same_box(&f2));

        let n1 = Operand::const_from_value_in(Value::Float(f64::NAN), &arena);
        let n2 = Operand::const_from_value_in(Value::Float(f64::NAN), &arena);
        assert!(n1.same_box(&n2));

        assert!(
            !Operand::const_from_value_in(Value::Float(0.0), &arena)
                .same_box(&Operand::const_from_value_in(Value::Float(-0.0), &arena))
        );

        assert!(!a.same_box(&Operand::const_from_value_in(Value::Float(1.0), &arena)));
        assert!(a.same_box(&a.clone()));
    }

    /// `from_opref` builds the absent / inline-const arms natively (mirror of
    /// the non-position `OpRef` cases); a position-only ref has no
    /// operand representation and panics (#9 invariant tripwire).
    #[test]
    fn from_opref_none_and_const_arms() {
        let arena = CompileArena::new();
        assert!(Operand::from_opref_in(OpRef::None, &arena).is_none());
        assert_eq!(
            Operand::from_opref_in(OpRef::ConstInt(7), &arena).const_value(),
            Some(Value::Int(7))
        );
        assert_eq!(
            Operand::from_opref_in(OpRef::ConstFloat(1.5), &arena).const_value(),
            Some(Value::Float(1.5))
        );
    }

    #[test]
    fn from_opref_in_none_and_const_arms() {
        let arena = CompileArena::new();
        assert!(Operand::from_opref_in(OpRef::None, &arena).is_none());
        assert_eq!(
            Operand::from_opref_in(OpRef::ConstInt(7), &arena).const_value(),
            Some(Value::Int(7))
        );
        let wide = Operand::from_opref_in(OpRef::ConstFloat(1.5), &arena);
        assert_eq!(wide.const_value(), Some(Value::Float(1.5)));
        assert!(wide.const_handle().is_some());
    }

    #[test]
    #[should_panic(expected = "position-only")]
    fn from_opref_position_only_panics() {
        let arena = CompileArena::new();
        let _ = Operand::from_opref_in(OpRef::IntOp(3), &arena);
    }

    #[test]
    #[should_panic(expected = "position-only")]
    fn from_opref_in_position_only_panics() {
        let arena = CompileArena::new();
        let _ = Operand::from_opref_in(OpRef::IntOp(3), &arena);
    }

    /// `Eq` is object identity (`Rc::ptr_eq`), the box-key behaviour the
    /// re-keyed side tables depend on: same `Rc` is equal, a fresh mint is
    /// not — including for constants (value equality is `same_box`, never
    /// `==`). A clone shares the `Rc`, so it stays equal and `HashSet`-stable.
    #[test]
    fn eq_and_hash_are_object_identity() {
        use std::collections::HashSet;

        let op = op_at(0, Type::Int);
        // Same producer Rc -> equal; a clone shares the Rc -> equal.
        let a = Operand::from_bound_op(&op);
        assert_eq!(a, a.clone());
        assert_eq!(Operand::from_bound_op(&op), Operand::from_bound_op(&op));
        // Distinct ops at the same position -> distinct identity.
        let op_other = op_at(0, Type::Int);
        assert_ne!(
            Operand::from_bound_op(&op),
            Operand::from_bound_op(&op_other)
        );

        // Equal-valued constants minted separately are NOT `==` (distinct Rc),
        // even though they are `same_box`-equal.
        let arena = CompileArena::new();
        let c1 = Operand::const_in(Const::Int(4), &arena);
        let c2 = Operand::const_in(Const::Int(4), &arena);
        assert_ne!(c1, c2);
        assert!(c1.same_box(&c2));
        // A clone shares the const Rc -> equal.
        assert_eq!(c1, c1.clone());

        // None is a singleton; cross-variant never matches.
        assert_eq!(Operand::none(), Operand::none());
        assert_ne!(Operand::none(), Operand::const_in(Const::Int(0), &arena));

        // Hash agrees with Eq: a clone resolves the same bucket/membership.
        #[expect(
            clippy::mutable_key_type,
            reason = "Operand hashing follows immutable OpRef/constant identity; interior mutation belongs to the referenced JIT box and is excluded from Eq and Hash"
        )]
        let mut set = HashSet::new();
        set.insert(Operand::from_bound_op(&op));
        assert!(set.contains(&Operand::from_bound_op(&op)));
        assert!(!set.contains(&Operand::from_bound_op(&op_other)));
        set.insert(c1.clone());
        assert!(set.contains(&c1));
        assert!(!set.contains(&c2));
    }

    /// Forwarding read/write/clear routes through the carried `Op` host,
    /// exercising `{get,set,clear}_forwarded` on the carried producer.
    #[test]
    fn forwarding_get_set_clear_on_op() {
        let a_op = op_at(0, Type::Int);
        let a = Operand::from_bound_op(&a_op);
        let b = op_at(1, Type::Int);
        assert!(matches!(a.get_forwarded(), Forwarded::None));
        a.set_forwarded_op(&b);
        match a.get_forwarded() {
            Forwarded::Op(target) => assert!(OpRc::ptr_eq(&target, &b)),
            other => panic!("expected Forwarded::Op, got {other:?}"),
        }
        // The walker follows a -> b to the terminal.
        match a.get_box_replacement(false).bound_op() {
            Some(op) => assert!(OpRc::ptr_eq(&op, &b)),
            None => panic!(
                "expected Operand::Op(b), got {:?}",
                a.get_box_replacement(false)
            ),
        }
        a.clear_forwarded();
        assert!(matches!(a.get_forwarded(), Forwarded::None));
    }

    /// The `_forwarded` slot keeps its target alive on its own.
    ///
    /// RPython reaches a forwarding target two ways at once — the assignment
    /// in `resoperation.py set_forwarded` and the trace `operations` list — so
    /// `get_box_replacement` never meets a collected target. While this slot
    /// held a `Weak`, only the second of those existed on the pyre side, spread
    /// over the optimizer's live-op lists (`phase1_emit_ops` /
    /// `new_operations`);
    /// a target held by none of them was dropped, the walk stopped one hop
    /// early, and it handed back an operand that was still forwarding. Its
    /// callers assert that cannot happen — `getnullness` reached an
    /// `unreachable!` on an `int_or` of two `int_is_true` results.
    ///
    /// Dropping every other reference is the point of this test: it is what
    /// no registry-side keep-alive can be asked to prevent.
    #[test]
    fn a_forwarded_target_survives_every_other_reference_being_dropped() {
        let a_op = op_at(0, Type::Int);
        let a = Operand::from_bound_op(&a_op);

        // Two hops, so the walk has to hold the middle alive to reach the end.
        let (b_ptr, c_ptr) = {
            let b = op_at(1, Type::Int);
            let c = op_at(2, Type::Int);
            b.set_forwarded_op(&c);
            a.set_forwarded_op(&b);
            (OpRc::as_ptr(&b), OpRc::as_ptr(&c))
        };

        match a.get_box_replacement(false).bound_op() {
            Some(op) => assert!(
                std::ptr::eq(OpRc::as_ptr(&op), c_ptr),
                "the walk stopped short of the chain terminal",
            ),
            None => panic!(
                "the walk returned {:?}; landing back on `a` is the \
                 dropped-target termination this test exists to refuse \
                 (middle was {b_ptr:?})",
                a.get_box_replacement(false),
            ),
        }

        // The InputArg twin: `compile.py` / `unroll.py` redirect inputargs the
        // same way in bridge import and retrace remap.
        let d_op = op_at(3, Type::Int);
        let d = Operand::from_bound_op(&d_op);
        let e_ptr = {
            let e = InputArgRc::new(InputArg::from_type(Type::Int, 9));
            d.set_forwarded_inputarg(&e);
            InputArgRc::as_ptr(&e)
        };
        match d.get_box_replacement(false).bound_inputarg() {
            Some(ia) => assert!(std::ptr::eq(InputArgRc::as_ptr(&ia), e_ptr)),
            None => panic!(
                "the InputArg walk returned {:?}",
                d.get_box_replacement(false)
            ),
        }
    }

    /// Borrowed `_forwarded` walk: one owned Operand at the end, no
    /// intermediate producer refcount churn.
    #[test]
    fn get_box_replacement_borrowed_walk_keeps_intermediate_counts() {
        use crate::op_info::OpInfo;
        use crate::ptr_info::PtrInfo;

        // Op -> Op -> Const
        let a = op_at(0, Type::Int);
        let b = op_at(1, Type::Int);
        a.set_forwarded_op(&b);
        let arena = CompileArena::new();
        b.set_forwarded_const(Const::Int(99), &arena);
        let start = Operand::from_bound_op(&a);
        let before_a = OpRc::strong_count(&a);
        let before_b = OpRc::strong_count(&b);
        {
            let r_false = start.get_box_replacement(false);
            assert_eq!(r_false.const_value(), Some(Value::Int(99)));
            assert!(r_false.is_small_int());
            let r_true = start.get_box_replacement(true);
            assert!(r_true.bound_op().is_some_and(|op| OpRc::ptr_eq(&op, &b)));
        }
        assert_eq!(OpRc::strong_count(&a), before_a);
        assert_eq!(OpRc::strong_count(&b), before_b);

        // Op -> InputArg
        let c = op_at(2, Type::Int);
        let ia = InputArgRc::new(InputArg::from_type(Type::Int, 4));
        let start_ia = Operand::from_bound_op(&c);
        start_ia.set_forwarded_inputarg(&ia);
        let before_c = OpRc::strong_count(&c);
        let before_ia = InputArgRc::strong_count(&ia);
        {
            let r_false = start_ia.get_box_replacement(false);
            assert!(
                r_false
                    .bound_inputarg()
                    .is_some_and(|got| InputArgRc::ptr_eq(&got, &ia))
            );
            let r_true = start_ia.get_box_replacement(true);
            assert!(
                r_true
                    .bound_inputarg()
                    .is_some_and(|got| InputArgRc::ptr_eq(&got, &ia))
            );
        }
        assert_eq!(OpRc::strong_count(&c), before_c);
        assert_eq!(InputArgRc::strong_count(&ia), before_ia);

        // Op whose slot holds Info
        let d = op_at(3, Type::Ref);
        let start_info = Operand::from_bound_op(&d);
        start_info.set_forwarded_info(OpInfo::ptr(PtrInfo::nonnull()));
        let before_d = OpRc::strong_count(&d);
        {
            let r_false = start_info.get_box_replacement(false);
            let r_true = start_info.get_box_replacement(true);
            assert!(r_false.bound_op().is_some_and(|op| OpRc::ptr_eq(&op, &d)));
            assert!(r_true.bound_op().is_some_and(|op| OpRc::ptr_eq(&op, &d)));
        }
        assert_eq!(OpRc::strong_count(&d), before_d);
    }

    /// `bound_op` / `bound_inputarg` expose the carried producer `Rc` for the
    /// matching arm and `None` everywhere else.
    #[test]
    fn bound_op_and_bound_inputarg_arms() {
        let op = op_at(2, Type::Int);
        let o_op = Operand::from_bound_op(&op);
        assert!(o_op.bound_op().is_some_and(|o| OpRc::ptr_eq(&o, &op)));
        assert!(o_op.bound_inputarg().is_none());

        let ia = InputArgRc::new(InputArg::from_type(Type::Ref, 1));
        let o_ia = Operand::from_bound_inputarg(&ia);
        assert!(
            o_ia.bound_inputarg()
                .is_some_and(|i| InputArgRc::ptr_eq(&i, &ia))
        );
        assert!(o_ia.bound_op().is_none());

        let arena = CompileArena::new();
        let o_c = Operand::const_in(Const::Int(3), &arena);
        assert!(o_c.bound_op().is_none() && o_c.bound_inputarg().is_none());
        assert!(Operand::none().bound_op().is_none());
    }

    /// `resoperation.py:241` self-cycle assert fires straight off the carried
    /// producer (the production-direct write path).
    #[test]
    #[should_panic(expected = "one-node chain cycle")]
    fn set_forwarded_op_to_self_panics() {
        let op = op_at(0, Type::Int);
        Operand::from_bound_op(&op).set_forwarded_op(&op);
    }

    /// Const has no `_forwarded` slot — a forwarding write is rejected before
    /// it can silently lose data (`AbstractValue` invariant).
    #[test]
    #[should_panic(expected = "AbstractValue invariant")]
    fn set_forwarded_on_const_panics() {
        let op = op_at(0, Type::Int);
        let arena = CompileArena::new();
        Operand::const_in(Const::Int(0), &arena).set_forwarded_op(&op);
    }

    /// The `None` sentinel carries no host, so a forwarding write panics
    /// rather than no-op away the write.
    #[test]
    #[should_panic(expected = "non-producer operand")]
    fn set_forwarded_on_none_panics() {
        let op = op_at(0, Type::Int);
        Operand::none().set_forwarded_op(&op);
    }

    /// `ptr_info` / `int_bound` read the inner `OpInfo` payload off the
    /// carried host; the `_mut` guard mutates it in place through the shared
    /// `Rc`. Const / unset operands read `None`.
    #[test]
    fn ptr_info_and_int_bound_readers() {
        use crate::intbound::IntBound;
        use crate::op_info::OpInfo;
        use crate::ptr_info::PtrInfo;

        let a_op = op_at(0, Type::Ref);
        let a = Operand::from_bound_op(&a_op);
        assert!(a.ptr_info().is_none() && a.int_bound().is_none());
        assert!(a.ptr_info_handle().is_none() && a.int_bound_handle().is_none());
        assert!(a.ptr_info_mut().is_none() && a.int_bound_mut().is_none());
        a.set_forwarded_info(OpInfo::ptr(PtrInfo::nonnull()));
        assert!(a.ptr_info().expect("ptr_info Some").is_nonnull());
        assert!(a.ptr_info_handle().is_some());
        assert!(a.int_bound().is_none());
        assert!(a.int_bound_handle().is_none());
        assert!(a.int_bound_mut().is_none());

        let arena = CompileArena::new();
        let b_op = op_at(1, Type::Int);
        let b = Operand::from_bound_op(&b_op);
        b.set_forwarded_info(OpInfo::int_bound_in(IntBound::from_constant(42), &arena));
        let ib = b.int_bound().expect("int_bound Some");
        assert!(ib.is_constant());
        assert_eq!(ib.get_constant_int(), 42);
        assert!(b.int_bound_handle().is_some());
        assert!(b.ptr_info().is_none());
        assert!(b.ptr_info_handle().is_none());
        assert!(b.ptr_info_mut().is_none());

        // Const has no _forwarded slot -> readers return None (no panic).
        assert!(
            Operand::const_in(Const::Int(0), &arena)
                .ptr_info()
                .is_none()
        );
        assert!(Operand::none().int_bound().is_none());
    }

    /// The structured-recorder adapter keeps RPython ConstInt object identity
    /// without allocating the small values that opencoder.py writes inline.
    #[test]
    fn small_int_is_inline_but_keeps_fresh_object_identity() {
        let arena = CompileArena::new();
        let first = Operand::const_in(Const::Int(42), &arena);
        let second = Operand::const_in(Const::Int(42), &arena);
        assert!(first.is_small_int());
        assert!(second.is_small_int());
        assert_ne!(
            first, second,
            "fresh ConstInt objects have distinct identity"
        );
        assert_eq!(first, first.clone(), "cloning preserves ConstInt identity");
        assert!(first.same_box(&second), "ConstInt.same_box compares values");

        let edge = Operand::const_in(Const::Int(i32::MAX as i64), &arena);
        let outside = Operand::const_in(Const::Int(i32::MAX as i64 + 1), &arena);
        assert!(edge.is_small_int());
        assert!(outside.const_handle().is_some());

        // Tagged-word packing: four inline Operand slots stay in 32 B.
        #[cfg(target_pointer_width = "64")]
        assert_eq!(std::mem::size_of::<Operand>(), 8);
    }

    #[test]
    fn wide_const_keeps_fresh_object_identity() {
        let arena = CompileArena::new();
        let f1 = Operand::const_in(Const::Float(1.5), &arena);
        let f2 = Operand::const_in(Const::Float(1.5), &arena);
        assert!(f1.const_handle().is_some());
        assert!(f2.const_handle().is_some());
        assert_ne!(f1, f2, "fresh ConstFloat objects have distinct identity");
        assert_eq!(f1, f1.clone(), "cloning preserves ConstFloat identity");
        assert!(f1.same_box(&f2), "ConstFloat.same_box compares bits");

        let p1 = Operand::const_in(Const::from_gcref(GcRef(0x1000)), &arena);
        let p2 = Operand::const_in(Const::from_gcref(GcRef(0x1000)), &arena);
        assert!(p1.const_handle().is_some());
        assert_ne!(p1, p2, "fresh ConstPtr objects have distinct identity");
        assert_eq!(p1, p1.clone());
        assert!(p1.same_box(&p2));
        assert_eq!(p1.to_opref(), OpRef::const_ptr(GcRef(0x1000)));

        #[cfg(target_pointer_width = "64")]
        assert_eq!(std::mem::size_of::<Operand>(), 8);
    }

    #[test]
    fn arena_const_type_and_identity_follow_cell() {
        let arena = CompileArena::new();
        let f = Operand::const_in(Const::Float(1.5), &arena);
        assert!(f.const_handle().is_some());
        assert_eq!(f.type_(), Type::Float);
        f.with_view(|v| assert_eq!(v.type_(), Type::Float));
        assert_eq!(f, f.clone());
        let rebuilt = Operand::from_bound_const(&f.const_handle().expect("arena const"));
        assert_eq!(rebuilt, f);
        assert_eq!(rebuilt.type_(), Type::Float);
        let f2 = Operand::const_in(Const::Float(1.5), &arena);
        assert_ne!(f, f2);
        assert!(f.same_box(&f2));

        let r = Operand::const_in(Const::from_gcref(GcRef(0x1000)), &arena);
        assert_eq!(r.type_(), Type::Ref);
        r.with_view(|v| assert_eq!(v.type_(), Type::Ref));
        assert_eq!(
            Operand::from_bound_const(&r.const_handle().expect("arena const")),
            r
        );

        let n = Operand::const_in(Const::Int(i32::MAX as i64 + 1), &arena);
        assert!(n.const_handle().is_some());
        assert_eq!(n.type_(), Type::Int);
        n.with_view(|v| assert_eq!(v.type_(), Type::Int));
        assert_eq!(
            Operand::from_bound_const(&n.const_handle().expect("arena const")),
            n
        );
        assert_eq!(n.const_value(), Some(Value::Int(i32::MAX as i64 + 1)));
    }

    #[test]
    fn arena_const_int_float_ref_match_stored_payload() {
        let arena = CompileArena::new();
        let i = Operand::const_from_value_in(Value::Int(i64::MAX - 3), &arena);
        assert!(i.const_handle().is_some());
        assert_eq!(i.const_value(), Some(Value::Int(i64::MAX - 3)));
        assert_eq!(
            i.const_handle().expect("arena const").value(),
            Value::Int(i64::MAX - 3)
        );

        let f = Operand::const_from_value_in(Value::Float(-0.0), &arena);
        assert_eq!(f.const_value(), Some(Value::Float(-0.0)));
        assert_eq!(
            f.const_handle().expect("arena const").value(),
            Value::Float(-0.0)
        );

        let r = Operand::const_from_value_in(Value::Ref(GcRef(0x2000)), &arena);
        assert_eq!(r.const_value(), Some(Value::Ref(GcRef(0x2000))));
        assert_eq!(
            r.const_handle().expect("arena const").value(),
            Value::Ref(GcRef(0x2000))
        );
    }

    #[test]
    fn set_forwarded_const_wide_keeps_token_identity() {
        let host_op = op_at(0, Type::Ref);
        let host = Operand::from_bound_op(&host_op);
        let arena = CompileArena::new();
        host.set_forwarded_const(Const::from_gcref(GcRef(0x1000)), &arena);
        let first = host.get_box_replacement(false);
        let second = host.get_box_replacement(false);
        assert!(first.is_constant());
        assert!(!first.is_small_int());
        assert_eq!(first, second);
        assert_eq!(first.const_value(), Some(Value::Ref(GcRef(0x1000))));
        assert!(host.get_forwarded().is_const());
        assert!(
            matches!(host.get_forwarded(), Forwarded::Const(_)),
            "wide ConstPtr must pack as owned ConstRc"
        );
    }

    #[test]
    fn set_forwarded_const_operand_keeps_wide_and_small_identity() {
        let arena = CompileArena::new();
        let host_op = op_at(0, Type::Ref);
        let host = Operand::from_bound_op(&host_op);
        let wide = Operand::const_from_value_in(Value::Ref(GcRef(0x1000)), &arena);
        host.set_forwarded_const_operand(&wide, &arena);
        let replaced = host.get_box_replacement(false);
        assert_eq!(replaced, wide);
        assert!(ConstRc::ptr_eq(
            &replaced.const_handle().expect("wide replacement"),
            &wide.const_handle().expect("wide const"),
        ));

        let host_int = op_at(1, Type::Int);
        let host_int_op = Operand::from_bound_op(&host_int);
        let small = Operand::const_in(Const::Int(7), &arena);
        assert!(small.is_small_int());
        host_int_op.set_forwarded_const_operand(&small, &arena);
        let replaced_small = host_int_op.get_box_replacement(false);
        assert_eq!(replaced_small, small);
        assert!(replaced_small.is_small_int());
        assert_eq!(
            replaced_small.small_int_encoding(),
            small.small_int_encoding()
        );
    }

    /// `opencoder.py Trace._cached_const_ptr` reserves ref-pool index zero for
    /// null, so recording and decoding it must not mint a forwarding cell.
    #[test]
    fn null_ref_is_inline_and_round_trips() {
        let arena = CompileArena::new();
        let null = Operand::from_opref_in(OpRef::const_ptr(GcRef::NULL), &arena);
        assert!(null.is_null_ref());
        assert!(null.is_constant());
        assert_eq!(null.type_(), Type::Ref);
        assert_eq!(null.const_value(), Some(Value::Ref(GcRef::NULL)));
        assert_eq!(null.to_opref(), OpRef::const_ptr(GcRef::NULL));
        assert!(null.same_box(&Operand::const_in(Const::from_gcref(GcRef::NULL), &arena)));

        #[cfg(target_pointer_width = "64")]
        assert_eq!(std::mem::size_of::<Operand>(), 8);
    }

    #[test]
    fn temp_var_operand_is_bound_int_and_round_trips_to_opref() {
        let tv_rc = crate::tempvar::TempVar::new_rc(0xFFFF_0003);
        let tv = Operand::temp_var(&tv_rc);
        assert!(tv.is_temp_var());
        assert!(tv.is_bound());
        assert!(!tv.is_constant());
        assert_eq!(tv.type_(), Type::Int);
        assert_eq!(tv.to_opref(), OpRef::TempVar(0xFFFF_0003));
        assert!(tv.is_same_box(&tv.clone()));
        assert!(matches!(tv.get_forwarded(), Forwarded::None));
    }

    #[test]
    fn inputarg_index_loads_recorder_slot() {
        let ia = InputArgRc::new(InputArg::from_type(Type::Int, 7));
        let o = Operand::from_bound_inputarg(&ia);
        assert_eq!(o.inputarg_index(), Some(7));
        assert_eq!(o.to_opref().raw(), 7);
        let arena = CompileArena::new();
        assert_eq!(
            Operand::const_in(Const::Int(1), &arena).inputarg_index(),
            None
        );
        assert_eq!(Operand::none().inputarg_index(), None);
        let op = op_at(3, Type::Int);
        assert_eq!(Operand::from_bound_op(&op).inputarg_index(), None);
    }

    fn opref_from_view(op: &Operand) -> OpRef {
        match op.view() {
            Opnd::None => OpRef::NONE,
            Opnd::Op(o) => o.pos().get(),
            Opnd::InputArg(ia) => OpRef::input_arg_typed(ia.index, ia.tp.get()),
            Opnd::SmallInt(encoded) => OpRef::const_int(small_int_value(encoded)),
            Opnd::NullRef => OpRef::const_ptr(GcRef::NULL),
            Opnd::Const(cell) => stored_to_opref(cell.stored()),
            Opnd::TempVar(tv) => OpRef::TempVar(tv.id),
        }
    }

    fn assert_accessors_match_view(op: &Operand) {
        op.with_view(|v| {
            assert_eq!(op.type_(), v.type_());
            assert_eq!(op.const_value(), v.const_value());
        });
        assert_eq!(op.to_opref(), opref_from_view(op));
    }

    #[test]
    fn type_const_value_to_opref_match_view_for_each_kind() {
        let arena = CompileArena::new();
        assert_accessors_match_view(&Operand::const_in(Const::Int(42), &arena));
        assert_accessors_match_view(&Operand::const_in(Const::Int(i32::MAX as i64 + 1), &arena));
        assert_accessors_match_view(&Operand::const_in(Const::Float(1.5), &arena));
        assert_accessors_match_view(&Operand::const_in(Const::from_gcref(GcRef(0x1000)), &arena));
        assert_accessors_match_view(&Operand::NullRef);
        assert_accessors_match_view(&Operand::none());
        assert_accessors_match_view(&arena.mint_const(Value::Int(7)));
        assert_accessors_match_view(&arena.mint_const(Value::Int(i32::MAX as i64 + 1)));
        assert_accessors_match_view(&arena.mint_const(Value::Float(1.5)));
        assert_accessors_match_view(&arena.mint_const(Value::Ref(GcRef(0x1000))));
        assert_accessors_match_view(&arena.mint_const(Value::Void));
        let op = op_at(3, Type::Int);
        assert_accessors_match_view(&Operand::from_bound_op(&op));
        let ia = InputArgRc::new(InputArg::from_type(Type::Ref, 2));
        assert_accessors_match_view(&Operand::from_bound_inputarg(&ia));
        let tv_rc = crate::tempvar::TempVar::new_rc(0xFFFF_0003);
        assert_accessors_match_view(&Operand::temp_var(&tv_rc));
    }

    #[test]
    fn arena_const_ref_survives_moving_visitor() {
        let _serial = crate::const_ptr_table::test_serial();
        let arena = CompileArena::new();
        let original = GcRef(0xABC0);
        let moved = GcRef(0xDEF0);
        let operand = arena.mint_const(Value::Ref(original));
        assert!(operand.const_handle().is_some());
        let index = match operand.to_opref() {
            OpRef::ConstPtr(i) => i,
            other => panic!("expected ConstPtr, got {other:?}"),
        };
        assert_ne!(index, 0);
        assert_eq!(operand.const_value(), Some(Value::Ref(original)));
        operand.walk_const_ptr_refs(&mut |slot| {
            assert_eq!(*slot, original);
            *slot = moved;
        });
        assert_eq!(operand.const_value(), Some(Value::Ref(moved)));
        assert_eq!(operand.to_opref(), OpRef::ConstPtr(index));
        assert_eq!(crate::const_ptr_table::resolve(index), moved);
    }

    #[test]
    fn mint_const_small_int_and_null_are_allocation_free() {
        let arena = CompileArena::new();
        let before = arena.const_count();
        let i = arena.mint_const(Value::Int(7));
        let n = arena.mint_const(Value::Ref(GcRef::NULL));
        assert!(i.is_small_int());
        assert!(n.is_null_ref());
        assert_eq!(arena.const_count(), before);
        assert_eq!(i.const_value(), Some(Value::Int(7)));
        assert_eq!(n.const_value(), Some(Value::Ref(GcRef::NULL)));
    }

    #[test]
    fn from_opref_in_constptr_keeps_index() {
        let arena = CompileArena::new();
        let minted = arena.mint_const(Value::Ref(GcRef(0x4000)));
        let index = match minted.to_opref() {
            OpRef::ConstPtr(i) => i,
            other => panic!("expected ConstPtr, got {other:?}"),
        };
        let rebound = Operand::from_opref_in(OpRef::ConstPtr(index), &arena);
        assert_eq!(rebound.to_opref(), OpRef::ConstPtr(index));
        assert_eq!(rebound.const_value(), Some(Value::Ref(GcRef(0x4000))));
        assert!(rebound.const_handle().is_some());
    }
}
