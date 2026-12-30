//! Unsigned `checked_{add,sub,mul}()` → native unsigned-overflow ops + a
//! virtualized `Option`.
//!
//! ## Positioning
//!
//! `core::num::<Impl>::checked_add` / `checked_sub` / `checked_mul` on
//! **unsigned** operands
//! are Opaque core bodies (Charon cannot extract `core`), so the caller
//! carries a residual `checked_*` call the rtyper census cannot type.
//! [`crate::front::checked_arith`] lowers the **signed** match-shape into a
//! `*_ovf` op + `OverflowError` edge, but that path is wrong for unsigned
//! arithmetic: RPython has no unsigned overflow op (`r_uint` wraps), so a
//! signed `mul_ovf` would diverge for operands in `(i64::MAX, usize::MAX]`.
//!
//! The unsigned overflow tests have native, wrapping-safe forms:
//!   - Bank `checked_mul(x, y)` overflows iff the high word of the widening
//!     product is non-zero: `uint_mul_high(x, y) != 0`.
//!   - Bank `checked_add(x, y)` overflows iff the sum wrapped below an addend
//!     (carry): `uint_lt(x + y, x)`.
//!   - `checked_sub(x, y)` underflows iff the subtrahend is above the
//!     minuend (borrow): `uint_lt(x, y)`.
//!   - Narrow add/mul (`bits < JIT_BANK_BITS`) never wrap the 64-bit box, so
//!     overflow is `uint_gt(result, atom_max)`.
//!
//! **Signed** operands narrower than the bank take this pass too: `*_ovf`
//! tests the bank's bound, not theirs. All three operators are exact in the
//! box, so overflow is `ne(int_signext(result, nbytes), result)`.
//!
//! ## The rewrite (`rewire_one_checked_arith_uint_site`)
//!
//! Block A's last op is the residual `opt = checked_*(x, y)` call.  The
//! rewrite drops that call and emits the native sequence followed by a
//! Some/None construction diamond forwarding to the original continuation:
//!   - bank `checked_mul`: `lo = mul(x, y)`, `hi = uint_mul_high(x, y)`,
//!     `disc = eq(hi, 0)`, value = `lo`.
//!   - bank `checked_add`: `sum = add(x, y)`, `ovf = uint_lt(sum, x)`,
//!     `disc = eq(ovf, 0)`, value = `sum`.
//!   - `checked_sub`: `diff = sub(x, y)`, `ovf = uint_lt(x, y)`,
//!     `disc = eq(ovf, 0)`, value = `diff`.
//!   - narrow add/mul: the same `add`/`mul` payload, `ovf = uint_gt(result, max)`.
//!   - narrow signed: the same payload, `ovf = ne(signext(result, nbytes), result)`.
//!   - branch on `disc`; Some carries `value`, None carries no payload.
//!
//! Unlike [`crate::front::checked_arith`] this
//! does not match a particular consumer diamond: it produces valid variant
//! instances that downstream `?` / match / let-else consume unchanged.
//! Ordinary annotation joins them to the enum base; no payload is stored on
//! that base (rpython/annotator/classdesc.py::ClassDef._generalize_attr).
//!
//! It is **fail-safe**: any structural mismatch returns `Err`, the caller
//! leaves the residual call untouched, and the census Skip / legacy-walker
//! fallback is unchanged.  Gating (an unsigned `checked_{add,sub,mul}` producer
//! still present as its `Call`) is applied both at the recording site (only
//! unsigned operands are recorded) and here (the producer must still be the
//! `Call`, so a site [`crate::front::checked_arith`] already rewrote is
//! skipped).

use crate::flowspace::model::Variable;
use crate::front::checked_arith::CheckedArithOption;
use crate::front::option_variant::emit_option_variant_dynamic;
use crate::model::{FunctionGraph, OpKind, SpaceOperation, ValueType};

/// A recorded unsigned, or narrow signed, `checked_{add,sub,mul}` call whose result is an
/// `Option<T>`, captured during body lowering with the `Option`/`Some` owners
/// and payload type resolved from the destination type.
#[derive(Clone)]
pub(crate) struct CheckedArithUintSite {
    /// The `checked_*` call result (the `Option<T>` value) — locates block A
    /// and is replaced on its outgoing edge by each arm's concrete instance.
    pub opt: Variable,
    pub option: CheckedArithOption,
    /// Operand atom width; `< JIT_BANK_BITS` selects the narrow overflow test.
    pub bits: u32,
    /// The atom is signed. `bits` is then below [`JIT_BANK_BITS`].
    pub signed: bool,
}

/// Rewrite every recorded unsigned `checked_{add,sub,mul}` site into the native
/// overflow-test + virtualized `Option` shape.  Returns the number of sites
/// rewritten; declined sites keep their residual call (census Skip).
pub(crate) fn rewire_checked_arith_uint_sites(
    graph: &mut FunctionGraph,
    sites: &[CheckedArithUintSite],
) -> usize {
    let mut rewritten = 0;
    for site in sites {
        match rewire_one_checked_arith_uint_site(graph, site) {
            Ok(()) => rewritten += 1,
            Err(_decline) => {
                if std::env::var_os("MAJIT_MIR_FRONTEND_DEBUG").is_some() {
                    eprintln!(
                        "[checked_arith_uint] {} decline at {:?}: {_decline}",
                        graph.name, site.opt
                    );
                }
                // Leave the residual `checked_*` call; the unregistered callee
                // makes the rtyper census Skip this graph (no regression).
            }
        }
    }
    rewritten
}

/// The unsigned `checked_*` operators this pass lowers.
#[derive(Clone, Copy)]
enum UintArith {
    Add,
    Sub,
    Mul,
}

impl UintArith {
    fn from_leaf(leaf: &str) -> Option<Self> {
        match leaf {
            "checked_add" => Some(UintArith::Add),
            "checked_sub" => Some(UintArith::Sub),
            "checked_mul" => Some(UintArith::Mul),
            _ => None,
        }
    }
}

/// The unsigned checked-arithmetic pass uses one JIT-bank operation and
/// its carry/borrow test.  Charon's flattened [`ValueType::Unsigned`]
/// erases the source width, so retain the literal atom at the capture
/// gate: a narrow `u8`/`u16`/`u32` overflow is not necessarily a bank
/// overflow.
///
/// The bank is 8 bytes. `int_add` / `uint_lt` / `uint_mul_high` lower to
/// the wasm `I64Add` / `I64LtU` / 64×64 high half, with no `intmask`
/// back to a 4-byte `usize` (`rarithmetic.intmask` / `r_uint` at
/// `LONG_BIT`). `U64` is a bank op when `lltype.Signed` is 8
/// (`target_signed_size`). `Usize` is a bank op only when the pointer is
/// 8 (`target_word_size`). wasm32: Signed 8, pointer 4 → `U64` true,
/// `Usize` false (same width as `u32`, residual). Native i686: Signed 4
/// → `U64` is `UnsignedLongLong` (`unsignedlonglong_repr`, `ullong_*`),
/// not this `uint_*` op.
pub(crate) fn is_word_sized_uint_atom_for(
    atom: &str,
    signed_bytes: usize,
    pointer_bytes: usize,
) -> bool {
    match atom {
        "U64" => signed_bytes == 8,
        "Usize" => pointer_bytes == 8,
        _ => false,
    }
}

/// Width of the JIT int box (`Value::Int(i64)`), on every backend.
///
/// Wrapping ops compare the destination word against this, not against
/// `target_word_size`: a 4-byte word on wasm32 is narrower than the box
/// (`jtransform.py` `_int_to_int_cast` when `size2 < sizeof(Signed)`).
pub(crate) const JIT_BANK_BITS: u32 = 64;

/// `I64` / `U64` are the 8-byte JIT int bank. `Isize` / `Usize` are that
/// bank only when the target word is 8 bytes; a 4-byte word wraps like
/// `i32` / `u32` and must not be lowered to an unmasked `int_*` op.
pub(crate) fn is_jit_bank_int_atom(atom: &str, word_bytes: usize) -> bool {
    match atom {
        "I64" | "U64" => true,
        "Isize" | "Usize" => word_bytes == 8,
        _ => false,
    }
}

/// Bit width of a Charon integer atom.
///
/// `Isize` / `Usize` are the pointer width, not [`JIT_BANK_BITS`]. A
/// 4-byte pointer is 32 bits so casts and wrapping ops truncate
/// (`jtransform.py` `_int_to_int_cast` when `size2 < sizeof(Signed)`).
pub(crate) fn literal_int_atom_bits(atom: &str, word_bytes: usize) -> Option<u32> {
    match atom {
        "I8" | "U8" => Some(8),
        "I16" | "U16" => Some(16),
        "I32" | "U32" => Some(32),
        "I64" | "U64" => Some(64),
        "Isize" | "Usize" => Some((word_bytes * 8) as u32),
        "I128" | "U128" => Some(128),
        _ => None,
    }
}

/// Truncation after a box-wide wrapping op (`jtransform.py`
/// `_int_to_int_cast`: `int_and` unsigned, `int_signext` signed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WrappingTruncation {
    None,
    /// `int_and` with `(1 << bits) - 1`.
    Mask(u32),
    /// `int_signext` by this many bytes (`size2` in `_int_to_int_cast`).
    SignExt(u32),
}

/// How a `core::num::<Impl>::wrapping_*` leaf lowers for `atom` at
/// `word_bytes`. `Call` stays residual; `None` is not a wrapping leaf.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WrappingPlan {
    Call,
    Inline {
        op: &'static str,
        unsigned_receiver: bool,
        /// `bits - 1` of the receiver, for `wrapping_shl` / `wrapping_shr`.
        shift_count_mask: Option<u32>,
        truncation: WrappingTruncation,
    },
    /// Unsigned `is_power_of_two`. `highest_bit` spells the test
    /// `n and (n & (n - 1)) == 0`; it is not one wrapping op.
    /// `truncation` masks the receiver (`_int_to_int_cast`) when the
    /// atom is narrower than the box.
    IsPowerOfTwo {
        truncation: WrappingTruncation,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WrapKind {
    Arith,
    DivRem,
    Shift,
    Neg,
}

/// Width decision for wrapping lowering. Pure in `atom`, `leaf`, and
/// `word_bytes` — the lowering passes [`crate::layout::target_word_size`].
///
/// A receiver narrower than [`JIT_BANK_BITS`] takes the box op, then
/// truncation (`rint.py` `cast_primitive`). Compare against the box, not
/// the word: a 4-byte word on wasm32 is still narrower than the box, so
/// it matches `u32` / `i32`. `wrapping_shr` inlines without truncation:
/// the receiver is already canonical. `wrapping_div` / `wrapping_rem`
/// stay a `Call` unless the receiver is the signed bank (`I64` / 8-byte
/// `Isize`): `uint_floordiv` / `uint_mod` are different insns.
/// Unsigned `is_power_of_two` is a row of this table too: `highest_bit`
/// assumes `n and (n & (n - 1)) == 0`. A signed receiver stays residual.
/// `U128` stays a `Call`, same as `wrapping_add`.
pub(crate) fn wrapping_plan(atom: &str, leaf: &str, word_bytes: usize) -> Option<WrappingPlan> {
    // Same leaf table as the wrapping rows. Signed `is_power_of_two` is a
    // different test (`n > 0` and one set bit) and is not this row.
    if leaf == "is_power_of_two" {
        if !matches!(atom, "U8" | "U16" | "U32" | "U64" | "Usize" | "U128") {
            return None;
        }
        let bits = literal_int_atom_bits(atom, word_bytes)?;
        if bits > JIT_BANK_BITS {
            return Some(WrappingPlan::Call);
        }
        let truncation = if bits < JIT_BANK_BITS {
            WrappingTruncation::Mask(bits)
        } else {
            WrappingTruncation::None
        };
        return Some(WrappingPlan::IsPowerOfTwo { truncation });
    }
    let (op, signed_only, kind) = match leaf {
        "wrapping_add" => ("add", false, WrapKind::Arith),
        "wrapping_sub" => ("sub", false, WrapKind::Arith),
        "wrapping_mul" => ("mul", false, WrapKind::Arith),
        "wrapping_div" => ("floordiv", true, WrapKind::DivRem),
        "wrapping_rem" => ("mod", true, WrapKind::DivRem),
        "wrapping_shl" => ("lshift", false, WrapKind::Shift),
        "wrapping_shr" => ("rshift", false, WrapKind::Shift),
        "wrapping_neg" => ("neg", false, WrapKind::Neg),
        _ => return None,
    };
    let bits = literal_int_atom_bits(atom, word_bytes)?;
    if bits > JIT_BANK_BITS {
        return Some(WrappingPlan::Call);
    }
    let unsigned_receiver = matches!(atom, "U8" | "U16" | "U32" | "U64" | "Usize" | "U128");
    let bank = is_jit_bank_int_atom(atom, word_bytes);
    let signed_word = !unsigned_receiver && bank;
    let unsigned_word = unsigned_receiver && bank;
    let narrower_than_box = bits < JIT_BANK_BITS;
    let inlines_narrow = match kind {
        WrapKind::Arith | WrapKind::Shift | WrapKind::Neg => narrower_than_box,
        WrapKind::DivRem => false,
    };
    if !signed_word && !unsigned_word && !inlines_narrow {
        return Some(WrappingPlan::Call);
    }
    if signed_only && !signed_word {
        return Some(WrappingPlan::Call);
    }
    if kind == WrapKind::Shift && bits <= 1 {
        return Some(WrappingPlan::Call);
    }
    let truncates = match kind {
        WrapKind::Arith | WrapKind::Neg => narrower_than_box,
        WrapKind::Shift => narrower_than_box && leaf == "wrapping_shl",
        WrapKind::DivRem => false,
    };
    let truncation = if truncates {
        if unsigned_receiver {
            WrappingTruncation::Mask(bits)
        } else {
            WrappingTruncation::SignExt(bits / 8)
        }
    } else {
        WrappingTruncation::None
    };
    let shift_count_mask = match kind {
        WrapKind::Shift => Some(bits - 1),
        _ => None,
    };
    Some(WrappingPlan::Inline {
        op,
        unsigned_receiver,
        shift_count_mask,
        truncation,
    })
}

/// `Signed` max for a `word_bytes`-wide machine word (`sys.maxint`).
pub(crate) fn signed_word_max(word_bytes: usize) -> i64 {
    match word_bytes {
        8 => i64::MAX,
        4 => i32::MAX as i64,
        other => {
            let bits = other.saturating_mul(8);
            if bits == 0 || bits >= 64 {
                i64::MAX
            } else {
                (1i64 << (bits - 1)) - 1
            }
        }
    }
}

/// `Unsigned` max for a `word_bytes`-wide machine word.
pub(crate) fn unsigned_word_max(word_bytes: usize) -> u64 {
    match word_bytes {
        8 => u64::MAX,
        4 => u32::MAX as u64,
        other => {
            let bits = other.saturating_mul(8);
            if bits == 0 || bits >= 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            }
        }
    }
}

pub(crate) fn is_word_sized_uint_atom(atom: &str) -> bool {
    is_word_sized_uint_atom_for(
        atom,
        crate::layout::target_signed_size(),
        crate::layout::target_word_size(),
    )
}

/// Bit width of an unsigned `checked_{add,sub,mul}` operand the rewrite lowers:
/// the 8-byte bank ([`is_word_sized_uint_atom_for`]) or any unsigned atom
/// narrower than [`JIT_BANK_BITS`] (its zero-extended operands cannot wrap
/// the box). `U128` and `U64` on a 4-byte `Signed` stay residual.
pub(crate) fn checked_uint_atom_bits_for(
    atom: &str,
    signed_bytes: usize,
    pointer_bytes: usize,
) -> Option<u32> {
    if is_word_sized_uint_atom_for(atom, signed_bytes, pointer_bytes) {
        return Some(64);
    }
    if matches!(atom, "U8" | "U16" | "U32" | "Usize") {
        let bits = literal_int_atom_bits(atom, pointer_bytes)?;
        (bits < JIT_BANK_BITS).then_some(bits)
    } else {
        None
    }
}

/// Destination `Option<Self>` payload first (covers both-const
/// `1usize.checked_add(2)`), then either operand Place.  Returns the
/// chosen atom's width, or `None` for a readable unsupported payload
/// such as `U128`.
pub(crate) fn checked_uint_atom<'a>(
    dest_payload_atom: Option<&'a str>,
    operand_atoms: impl IntoIterator<Item = Option<&'a str>>,
) -> Option<u32> {
    checked_uint_atom_for(
        dest_payload_atom,
        operand_atoms,
        crate::layout::target_signed_size(),
        crate::layout::target_word_size(),
    )
}

pub(crate) fn checked_uint_atom_for<'a>(
    dest_payload_atom: Option<&'a str>,
    operand_atoms: impl IntoIterator<Item = Option<&'a str>>,
    signed_bytes: usize,
    pointer_bytes: usize,
) -> Option<u32> {
    let atom = dest_payload_atom.or_else(|| operand_atoms.into_iter().flatten().next())?;
    checked_uint_atom_bits_for(atom, signed_bytes, pointer_bytes)
}

/// Bit width of a signed `checked_{add,sub,mul}` operand narrower than the
/// box. A signed atom of the box's own width is `front::checked_arith`'s
/// `*_ovf`; `I128` stays residual.
pub(crate) fn checked_narrow_sint_atom<'a>(
    dest_payload_atom: Option<&'a str>,
    operand_atoms: impl IntoIterator<Item = Option<&'a str>>,
) -> Option<u32> {
    checked_narrow_sint_atom_for(
        dest_payload_atom,
        operand_atoms,
        crate::layout::target_word_size(),
    )
}

pub(crate) fn checked_narrow_sint_atom_for<'a>(
    dest_payload_atom: Option<&'a str>,
    operand_atoms: impl IntoIterator<Item = Option<&'a str>>,
    pointer_bytes: usize,
) -> Option<u32> {
    let atom = dest_payload_atom.or_else(|| operand_atoms.into_iter().flatten().next())?;
    if !matches!(atom, "I8" | "I16" | "I32" | "Isize") {
        return None;
    }
    literal_int_atom_bits(atom, pointer_bytes).filter(|&bits| bits < JIT_BANK_BITS)
}

fn rewire_one_checked_arith_uint_site(
    graph: &mut FunctionGraph,
    site: &CheckedArithUintSite,
) -> Result<(), String> {
    let name = graph.name.clone();
    let opt = &site.opt;

    // Block A: the `checked_*()` residual call producing `opt`, closed by
    // `lower_call` with a single forwarding exit.
    let a = graph
        .blocks
        .iter()
        .position(|b| {
            b.operations
                .iter()
                .any(|op| op.result.as_ref() == Some(opt))
        })
        .ok_or_else(|| format!("{name}: checked_* result var has no producer block"))?;

    // The dest Option is recast onto its instantiation (`Option<usize>`).
    // Drop that identity recast so the callee is again the last op.
    crate::front::result_exc::collapse_trailing_recasts_onto(graph, a, opt);

    // The call must still be A's last op (a
    // `[..]::checked_add/checked_sub/checked_mul`
    // 2-arg FunctionPath call); a site `checked_arith`'s first pass already
    // rewrote is now a `*_ovf` BinOp producer — skip it.  Recognition is
    // by the callee (`FunDecl` / FunctionPath leaf), not dest-type spelling.
    // The overflow op is resolved here (before any mutation) so an
    // unsupported leaf declines without touching the graph.
    let call_idx = graph.blocks[a]
        .operations
        .iter()
        .position(|op| {
            op.result.as_ref() == Some(opt)
                && matches!(
                    &op.kind,
                    OpKind::Call { target, args, .. }
                        if args.len() == 2
                            && crate::front::checked_arith::is_checked_arith_target(target)
                )
        })
        .ok_or_else(|| format!("{name}: no 2-arg checked_* callee producing {opt:?}"))?;
    if call_idx + 1 != graph.blocks[a].operations.len() {
        // Try-site (`rewire_option_ok_or_else_try_sites`) installs a
        // discriminant FieldRead + switch in this block after the
        // residual `checked_*`. `unsimplify.py split_block` moves the
        // trailing ops so the call is again the last op; the successor
        // keeps the switch.
        let a_id = graph.blocks[a].id;
        crate::unsimplify::split_block(graph, a_id, call_idx + 1, None);
        if call_idx + 1 != graph.blocks[a].operations.len() {
            return Err(format!(
                "{name}: block {a} last op is not the 2-arg checked_* call producing {opt:?}"
            ));
        }
    }
    let (lhs, rhs, arith) = match &graph.blocks[a].operations[call_idx] {
        SpaceOperation {
            result: Some(r),
            kind: OpKind::Call { target, args, .. },
        } if r == opt
            && args.len() == 2
            && crate::front::checked_arith::is_checked_arith_target(target) =>
        {
            let leaf =
                crate::front::checked_arith::checked_arith_callee_leaf(target).unwrap_or_default();
            let arith = UintArith::from_leaf(leaf).ok_or_else(|| {
                format!("{name}: unsigned checked lowering does not handle {leaf}")
            })?;
            (
                args[0].clone().into_variable(),
                args[1].clone().into_variable(),
                arith,
            )
        }
        _ => {
            return Err(format!(
                "{name}: block {a} last op is not the 2-arg checked_* call producing {opt:?}"
            ));
        }
    };

    crate::front::option_variant::validate_dynamic_option_exit(graph, graph.blocks[a].id)?;

    // All structural validation passed; mutate the graph.

    let a_id = graph.blocks[a].id;
    // Drop the residual call (A's last op) so `opt` is produced solely by the
    // virtualized ctor appended below, then re-emit the native sequence in
    // place of the removed call. The Some payload is written on the
    // instantiated `Option<T>` ClassDef recorded at the call (`site.some_owner`).
    graph.blocks[a].operations.truncate(call_idx);

    // The operators differ only in the payload value and the overflow
    // test; build the `Option` once from the resulting `(value, disc)`.
    //
    // A zero-extended narrow pair never wraps the 64-bit box for add/mul
    // (`rarithmetic.r_uint` at `LONG_BIT`; `jtransform.py`
    // `_int_to_int_cast` when `size2 < sizeof(Signed)`), so overflow is
    // `result > atom max` and the payload needs no mask. Sub keeps the
    // borrow test. Bank (`bits == JIT_BANK_BITS`) keeps the wrap tests.
    //
    // Sign-extended narrow operands are exact in the box for all three
    // operators, so the result fits the atom iff `int_signext` keeps it.
    let (value, ovf) = match arith {
        _ if site.signed => {
            let op = match arith {
                UintArith::Add => "add",
                UintArith::Sub => "sub",
                UintArith::Mul => "mul",
            };
            let value = push_binop(graph, a_id, op, lhs, rhs, ValueType::Int);
            let nbytes = push_const_int(graph, a_id, i64::from(site.bits / 8));
            let extended = push_binop(
                graph,
                a_id,
                "signext",
                value.clone(),
                nbytes,
                ValueType::Int,
            );
            let ovf = push_binop(graph, a_id, "ne", extended, value.clone(), ValueType::Int);
            (value, ovf)
        }
        UintArith::Sub => {
            let diff = push_binop(
                graph,
                a_id,
                "sub",
                lhs.clone(),
                rhs.clone(),
                ValueType::Unsigned,
            );
            // Unsigned borrow: the subtrahend is strictly above the minuend.
            // The difference is emitted either way and read only when the
            // discriminant says `Some`, as the wrapped sum above is.
            let ovf = push_binop(graph, a_id, "uint_lt", lhs, rhs, ValueType::Int);
            (diff, ovf)
        }
        UintArith::Mul | UintArith::Add => {
            let is_mul = matches!(arith, UintArith::Mul);
            let op = if is_mul { "mul" } else { "add" };
            let value = push_binop(
                graph,
                a_id,
                op,
                lhs.clone(),
                rhs.clone(),
                ValueType::Unsigned,
            );
            let ovf = if site.bits < JIT_BANK_BITS {
                let max = push_const_uint(graph, a_id, unsigned_word_max((site.bits / 8) as usize));
                push_binop(graph, a_id, "uint_gt", value.clone(), max, ValueType::Int)
            } else if is_mul {
                push_binop(graph, a_id, "uint_mul_high", lhs, rhs, ValueType::Unsigned)
            } else {
                // Unsigned carry: the wrapped sum is strictly below an addend.
                push_binop(
                    graph,
                    a_id,
                    "uint_lt",
                    value.clone(),
                    lhs.clone(),
                    ValueType::Int,
                )
            };
            (value, ovf)
        }
    };
    let disc = push_no_overflow_disc(graph, a_id, ovf);

    emit_option_variant_dynamic(
        graph,
        a_id,
        opt.clone(),
        &site.option.option_owner,
        disc,
        Some((
            &site.option.some_owner,
            value,
            site.option.payload_ty.clone(),
        )),
        [site.option.none_vsid, site.option.some_vsid],
    );
    Ok(())
}

/// `disc = eq(test, 0)` — the `Option` tag: `1` (`Some`) when the overflow
/// `test` is `0` (no overflow), `0` (`None`) when it is non-zero.
fn push_no_overflow_disc(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    test: Variable,
) -> Variable {
    let zero = push_const_int(graph, block, 0);
    push_binop(graph, block, "eq", test, zero, ValueType::Int)
}

pub(crate) fn push_binop(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    op: &str,
    lhs: Variable,
    rhs: Variable,
    result_ty: ValueType,
) -> Variable {
    let res = graph.alloc_value_var();
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(res.clone()),
        kind: OpKind::BinOp {
            op: op.to_string(),
            lhs,
            rhs,
            result_ty,
        },
    });
    res
}

pub(crate) fn push_const_int(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    value: i64,
) -> Variable {
    let res = graph.alloc_value_var();
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(res.clone()),
        kind: OpKind::ConstInt(value),
    });
    res
}

pub(crate) fn push_const_uint(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    value: u64,
) -> Variable {
    let res = graph.alloc_value_var();
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(res.clone()),
        kind: OpKind::ConstUInt(value),
    });
    res
}

#[cfg(test)]
mod tests {
    #[test]
    fn checked_unsigned_capture_widths() {
        for atom in ["U8", "U16", "U32", "U128"] {
            assert!(!is_word_sized_uint_atom(atom));
        }
        assert!(is_word_sized_uint_atom("Usize"));
        assert_eq!(
            is_word_sized_uint_atom("U64"),
            crate::layout::target_signed_size() == 8
        );
        assert_eq!(checked_uint_atom_bits_for("U8", 8, 8), Some(8));
        assert_eq!(checked_uint_atom_bits_for("U16", 8, 8), Some(16));
        assert_eq!(checked_uint_atom_bits_for("U32", 8, 8), Some(32));
        assert_eq!(checked_uint_atom_bits_for("Usize", 8, 8), Some(64));
        assert_eq!(checked_uint_atom_bits_for("U64", 8, 8), Some(64));
        assert_eq!(checked_uint_atom_bits_for("Usize", 8, 4), Some(32));
        assert_eq!(checked_uint_atom_bits_for("U64", 8, 4), Some(64));
        assert_eq!(checked_uint_atom_bits_for("U64", 4, 4), None);
        assert_eq!(checked_uint_atom_bits_for("U128", 8, 8), None);
        assert_eq!(checked_uint_atom_bits_for("I32", 8, 8), None);
    }

    #[test]
    fn word_sized_uint_follows_unsigned_lowleveltype() {
        assert!(is_word_sized_uint_atom_for("Usize", 8, 8));
        assert!(is_word_sized_uint_atom_for("U64", 8, 8));
        assert!(!is_word_sized_uint_atom_for("U32", 8, 8));
        assert!(
            !is_word_sized_uint_atom_for("Usize", 4, 4),
            "4-byte usize is u32-wide; the JIT int bank does not wrap there"
        );
        assert!(
            !is_word_sized_uint_atom_for("U64", 4, 4),
            "u64 on a 4-byte Signed is UnsignedLongLong, not the uint_* word op"
        );
        assert!(!is_word_sized_uint_atom_for("U32", 4, 4));
        // wasm32: Signed 8, pointer 4.
        assert!(
            is_word_sized_uint_atom_for("U64", 8, 4),
            "u64 follows Signed; wasm32 Signed is 8 so it is the uint_* bank op"
        );
        assert!(
            !is_word_sized_uint_atom_for("Usize", 8, 4),
            "usize follows the pointer; wasm32 pointer is 4 so it stays residual"
        );
    }

    #[test]
    fn four_byte_usize_wrapping_shl_is_not_a_jit_bank_op() {
        assert!(
            !is_jit_bank_int_atom("Usize", 4),
            "a 4-byte usize is not the i64 bank; wrapping_* use the narrow path"
        );
        assert!(!is_jit_bank_int_atom("Isize", 4));
        assert!(is_jit_bank_int_atom("Usize", 8));
        assert!(is_jit_bank_int_atom("Isize", 8));
        assert!(is_jit_bank_int_atom("U64", 4));
        assert!(is_jit_bank_int_atom("I64", 4));
        assert!(!is_jit_bank_int_atom("U32", 8));
        assert!(!is_jit_bank_int_atom("I32", 8));
    }

    #[test]
    fn literal_int_atom_bits_follows_target_word() {
        assert_eq!(literal_int_atom_bits("Usize", 4), Some(32));
        assert_eq!(literal_int_atom_bits("Isize", 4), Some(32));
        assert_eq!(literal_int_atom_bits("Usize", 8), Some(64));
        assert_eq!(literal_int_atom_bits("Isize", 8), Some(64));
        assert_eq!(literal_int_atom_bits("U32", 4), Some(32));
        assert_eq!(literal_int_atom_bits("U32", 8), Some(32));
        assert_eq!(literal_int_atom_bits("U64", 4), Some(64));
        assert_eq!(literal_int_atom_bits("I64", 8), Some(64));
        assert_eq!(literal_int_atom_bits("U128", 8), Some(128));
    }

    fn plan_inline(
        op: &'static str,
        unsigned: bool,
        shift: Option<u32>,
        truncation: WrappingTruncation,
    ) -> Option<WrappingPlan> {
        Some(WrappingPlan::Inline {
            op,
            unsigned_receiver: unsigned,
            shift_count_mask: shift,
            truncation,
        })
    }

    /// Every row of the pw2 wrapping leaf table, at both word sizes.
    #[test]
    fn wrapping_plan_leaf_table_both_words() {
        use WrappingTruncation::{Mask, SignExt};
        let call = Some(WrappingPlan::Call);
        let mask32 = Mask(32);
        let sext4 = SignExt(4);
        let none = WrappingTruncation::None;

        for word in [4usize, 8] {
            assert_eq!(
                wrapping_plan("U32", "wrapping_add", word),
                plan_inline("add", true, None, mask32)
            );
            assert_eq!(
                wrapping_plan("I32", "wrapping_add", word),
                plan_inline("add", false, None, sext4)
            );
            assert_eq!(
                wrapping_plan("U32", "wrapping_sub", word),
                plan_inline("sub", true, None, mask32)
            );
            assert_eq!(
                wrapping_plan("I32", "wrapping_sub", word),
                plan_inline("sub", false, None, sext4)
            );
            assert_eq!(
                wrapping_plan("U32", "wrapping_mul", word),
                plan_inline("mul", true, None, mask32)
            );
            assert_eq!(
                wrapping_plan("I32", "wrapping_mul", word),
                plan_inline("mul", false, None, sext4)
            );
            assert_eq!(
                wrapping_plan("U32", "wrapping_neg", word),
                plan_inline("neg", true, None, mask32)
            );
            assert_eq!(
                wrapping_plan("I32", "wrapping_neg", word),
                plan_inline("neg", false, None, sext4)
            );
            assert_eq!(
                wrapping_plan("U32", "wrapping_shl", word),
                plan_inline("lshift", true, Some(31), mask32)
            );
            assert_eq!(
                wrapping_plan("I32", "wrapping_shl", word),
                plan_inline("lshift", false, Some(31), sext4)
            );
            assert_eq!(
                wrapping_plan("U32", "wrapping_shr", word),
                plan_inline("rshift", true, Some(31), none)
            );
            assert_eq!(
                wrapping_plan("I32", "wrapping_shr", word),
                plan_inline("rshift", false, Some(31), none)
            );
            assert_eq!(wrapping_plan("U32", "wrapping_div", word), call);
            assert_eq!(wrapping_plan("I32", "wrapping_div", word), call);
            assert_eq!(wrapping_plan("U32", "wrapping_rem", word), call);
            assert_eq!(wrapping_plan("I32", "wrapping_rem", word), call);

            assert_eq!(
                wrapping_plan("U64", "wrapping_add", word),
                plan_inline("add", true, None, none)
            );
            assert_eq!(
                wrapping_plan("I64", "wrapping_add", word),
                plan_inline("add", false, None, none)
            );
            assert_eq!(
                wrapping_plan("U64", "wrapping_sub", word),
                plan_inline("sub", true, None, none)
            );
            assert_eq!(
                wrapping_plan("I64", "wrapping_sub", word),
                plan_inline("sub", false, None, none)
            );
            assert_eq!(
                wrapping_plan("U64", "wrapping_mul", word),
                plan_inline("mul", true, None, none)
            );
            assert_eq!(
                wrapping_plan("I64", "wrapping_mul", word),
                plan_inline("mul", false, None, none)
            );
            assert_eq!(
                wrapping_plan("U64", "wrapping_neg", word),
                plan_inline("neg", true, None, none)
            );
            assert_eq!(
                wrapping_plan("I64", "wrapping_neg", word),
                plan_inline("neg", false, None, none)
            );
            assert_eq!(
                wrapping_plan("U64", "wrapping_shl", word),
                plan_inline("lshift", true, Some(63), none)
            );
            assert_eq!(
                wrapping_plan("I64", "wrapping_shl", word),
                plan_inline("lshift", false, Some(63), none)
            );
            assert_eq!(
                wrapping_plan("U64", "wrapping_shr", word),
                plan_inline("rshift", true, Some(63), none)
            );
            assert_eq!(
                wrapping_plan("I64", "wrapping_shr", word),
                plan_inline("rshift", false, Some(63), none)
            );
            assert_eq!(wrapping_plan("U64", "wrapping_div", word), call);
            assert_eq!(
                wrapping_plan("I64", "wrapping_div", word),
                plan_inline("floordiv", false, None, none)
            );
            assert_eq!(wrapping_plan("U64", "wrapping_rem", word), call);
            assert_eq!(
                wrapping_plan("I64", "wrapping_rem", word),
                plan_inline("mod", false, None, none)
            );
            assert_eq!(wrapping_plan("U128", "wrapping_add", word), call);
            assert_eq!(wrapping_plan("I128", "wrapping_neg", word), call);
        }

        // 4-byte word: Usize/Isize match u32/i32.
        assert_eq!(
            wrapping_plan("Usize", "wrapping_add", 4),
            plan_inline("add", true, None, mask32)
        );
        assert_eq!(
            wrapping_plan("Isize", "wrapping_add", 4),
            plan_inline("add", false, None, sext4)
        );
        assert_eq!(
            wrapping_plan("Usize", "wrapping_sub", 4),
            plan_inline("sub", true, None, mask32)
        );
        assert_eq!(
            wrapping_plan("Isize", "wrapping_sub", 4),
            plan_inline("sub", false, None, sext4)
        );
        assert_eq!(
            wrapping_plan("Usize", "wrapping_mul", 4),
            plan_inline("mul", true, None, mask32)
        );
        assert_eq!(
            wrapping_plan("Isize", "wrapping_mul", 4),
            plan_inline("mul", false, None, sext4)
        );
        assert_eq!(
            wrapping_plan("Usize", "wrapping_neg", 4),
            plan_inline("neg", true, None, mask32)
        );
        assert_eq!(
            wrapping_plan("Isize", "wrapping_neg", 4),
            plan_inline("neg", false, None, sext4)
        );
        assert_eq!(
            wrapping_plan("Usize", "wrapping_shl", 4),
            plan_inline("lshift", true, Some(31), mask32)
        );
        assert_eq!(
            wrapping_plan("Isize", "wrapping_shl", 4),
            plan_inline("lshift", false, Some(31), sext4)
        );
        assert_eq!(
            wrapping_plan("Usize", "wrapping_shr", 4),
            plan_inline("rshift", true, Some(31), none)
        );
        assert_eq!(
            wrapping_plan("Isize", "wrapping_shr", 4),
            plan_inline("rshift", false, Some(31), none)
        );
        assert_eq!(wrapping_plan("Usize", "wrapping_div", 4), call);
        assert_eq!(wrapping_plan("Isize", "wrapping_div", 4), call);
        assert_eq!(wrapping_plan("Usize", "wrapping_rem", 4), call);
        assert_eq!(wrapping_plan("Isize", "wrapping_rem", 4), call);

        // 8-byte word: Usize/Isize match u64/i64.
        assert_eq!(
            wrapping_plan("Usize", "wrapping_add", 8),
            plan_inline("add", true, None, none)
        );
        assert_eq!(
            wrapping_plan("Isize", "wrapping_add", 8),
            plan_inline("add", false, None, none)
        );
        assert_eq!(
            wrapping_plan("Usize", "wrapping_sub", 8),
            plan_inline("sub", true, None, none)
        );
        assert_eq!(
            wrapping_plan("Isize", "wrapping_sub", 8),
            plan_inline("sub", false, None, none)
        );
        assert_eq!(
            wrapping_plan("Usize", "wrapping_mul", 8),
            plan_inline("mul", true, None, none)
        );
        assert_eq!(
            wrapping_plan("Isize", "wrapping_mul", 8),
            plan_inline("mul", false, None, none)
        );
        assert_eq!(
            wrapping_plan("Usize", "wrapping_neg", 8),
            plan_inline("neg", true, None, none)
        );
        assert_eq!(
            wrapping_plan("Isize", "wrapping_neg", 8),
            plan_inline("neg", false, None, none)
        );
        assert_eq!(
            wrapping_plan("Usize", "wrapping_shl", 8),
            plan_inline("lshift", true, Some(63), none)
        );
        assert_eq!(
            wrapping_plan("Isize", "wrapping_shl", 8),
            plan_inline("lshift", false, Some(63), none)
        );
        assert_eq!(
            wrapping_plan("Usize", "wrapping_shr", 8),
            plan_inline("rshift", true, Some(63), none)
        );
        assert_eq!(
            wrapping_plan("Isize", "wrapping_shr", 8),
            plan_inline("rshift", false, Some(63), none)
        );
        assert_eq!(wrapping_plan("Usize", "wrapping_div", 8), call);
        assert_eq!(
            wrapping_plan("Isize", "wrapping_div", 8),
            plan_inline("floordiv", false, None, none)
        );
        assert_eq!(wrapping_plan("Usize", "wrapping_rem", 8), call);
        assert_eq!(
            wrapping_plan("Isize", "wrapping_rem", 8),
            plan_inline("mod", false, None, none)
        );

        let pow = |truncation| Some(WrappingPlan::IsPowerOfTwo { truncation });
        for word in [4usize, 8] {
            assert_eq!(wrapping_plan("U8", "is_power_of_two", word), pow(Mask(8)));
            assert_eq!(wrapping_plan("U16", "is_power_of_two", word), pow(Mask(16)));
            assert_eq!(wrapping_plan("U32", "is_power_of_two", word), pow(mask32));
            assert_eq!(wrapping_plan("U64", "is_power_of_two", word), pow(none));
            assert_eq!(wrapping_plan("U128", "is_power_of_two", word), call);
            assert_eq!(wrapping_plan("I8", "is_power_of_two", word), None);
            assert_eq!(wrapping_plan("I32", "is_power_of_two", word), None);
            assert_eq!(wrapping_plan("I64", "is_power_of_two", word), None);
            assert_eq!(wrapping_plan("I128", "is_power_of_two", word), None);
        }
        assert_eq!(wrapping_plan("Usize", "is_power_of_two", 4), pow(mask32));
        assert_eq!(wrapping_plan("Usize", "is_power_of_two", 8), pow(none));
        assert_eq!(wrapping_plan("Isize", "is_power_of_two", 4), None);
        assert_eq!(wrapping_plan("Isize", "is_power_of_two", 8), None);

        assert_eq!(wrapping_plan("U32", "checked_add", 8), None);
    }

    /// `highest_bit`'s test, masked to the atom width, for 0, 1, 2, 3,
    /// 64, and `usize::MAX`.
    #[test]
    fn is_power_of_two_spelling_matches_unsigned_values() {
        fn spelled(x: u128, bits: u32) -> bool {
            let x = if bits >= 128 {
                x
            } else {
                x & ((1u128 << bits) - 1)
            };
            x != 0 && (x & x.wrapping_sub(1)) == 0
        }
        let samples = [0u128, 1, 2, 3, 64, usize::MAX as u128];
        for n in samples {
            assert_eq!(spelled(n, 8), (n as u8).is_power_of_two(), "u8 {n}");
            assert_eq!(spelled(n, 16), (n as u16).is_power_of_two(), "u16 {n}");
            assert_eq!(spelled(n, 32), (n as u32).is_power_of_two(), "u32 {n}");
            assert_eq!(spelled(n, 64), (n as u64).is_power_of_two(), "u64 {n}");
            assert_eq!(
                spelled(n, usize::BITS),
                (n as usize).is_power_of_two(),
                "usize {n}"
            );
        }
        assert!(!spelled(0x100, 8));
        assert!(!(0x100u16 as u8).is_power_of_two());
    }

    #[test]
    fn four_byte_usize_checked_add_is_not_an_unchecked_bank_op() {
        assert!(!is_word_sized_uint_atom_for("Usize", 8, 4));
        assert_eq!(
            checked_uint_atom_for(Some("Usize"), [None, None], 8, 4),
            Some(32),
            "usize::checked_add on a 4-byte pointer is the narrow overflow test"
        );
        assert_eq!(
            checked_uint_atom_for(Some("Usize"), [None, None], 8, 8),
            Some(64)
        );
        assert_eq!(
            checked_uint_atom_for(Some("U64"), [None, None], 8, 4),
            Some(64),
            "u64::checked_add on wasm32 (Signed 8, pointer 4) is a bank op"
        );
    }

    use super::*;
    use crate::model::CallTarget;

    fn checked_target(leaf: &str) -> CallTarget {
        CallTarget::function_path(
            ["core", "num", "<Impl>", leaf]
                .iter()
                .map(|s| s.to_string()),
        )
    }

    fn site_for(opt: &Variable) -> CheckedArithUintSite {
        CheckedArithUintSite {
            opt: opt.clone(),
            option: CheckedArithOption {
                option_owner: "core::option::Option<usize>".to_string(),
                some_owner: "core::option::Option<usize>::Some".to_string(),
                payload_ty: ValueType::Unsigned,
                some_vsid: None,
                none_vsid: None,
            },
            bits: 64,
            signed: false,
        }
    }

    /// The two operands [`build_checked_site`] fed the `checked_*` call.
    ///
    /// Matched by their literal values rather than by position: the rewrite
    /// appends a `0` of its own for the discriminant test, so a positional
    /// read would pick that up once the pass has run.
    fn const_operand_vars(graph: &FunctionGraph, a: usize) -> (Variable, Variable) {
        let mut operands = graph.blocks[a]
            .operations
            .iter()
            .filter(|op| matches!(op.kind, OpKind::ConstInt(3) | OpKind::ConstInt(8)))
            .filter_map(|op| op.result.clone());
        let x = operands.next().expect("the first operand");
        let y = operands.next().expect("the second operand");
        (x, y)
    }

    /// The op names / owners the virtualized `Option` tail carries, in order.
    fn tail_binops(graph: &FunctionGraph, a: usize) -> Vec<String> {
        graph.blocks[a]
            .operations
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::BinOp { op: name, .. } => Some(name.clone()),
                _ => None,
            })
            .collect()
    }

    fn build_checked_site(leaf: &str) -> (FunctionGraph, Variable, usize) {
        let mut g = FunctionGraph::new("test_checked_uint");
        let a = g.startblock;
        let x = g.push_op_var(a, OpKind::ConstInt(3), true).unwrap();
        let y = g.push_op_var(a, OpKind::ConstInt(8), true).unwrap();
        // Block A's last op = the residual unsigned `checked_*(x, y)`.
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: checked_target(leaf),
                    args: crate::model::call_args(vec![x, y]),
                    result_ty: ValueType::Ref(Some("core::option::Option<usize>".into())),
                },
                true,
            )
            .unwrap();
        // A continuation consuming `opt` (single forwarding goto exit).
        let (cont, _) = g.create_block_with_arg_vars(1);
        g.set_return(cont, None);
        g.set_goto(a, cont, vec![opt.clone()]);
        (g, opt, a.0)
    }

    #[test]
    fn narrow_signed_atoms_reach_the_signext_test() {
        let bits = |atom, word| checked_narrow_sint_atom_for(Some(atom), [None, None], word);
        assert_eq!(bits("Isize", 4), Some(32));
        assert_eq!(bits("Isize", 8), None, "an 8-byte isize is `*_ovf`");
        assert_eq!(bits("I32", 8), Some(32));
        assert_eq!(bits("I16", 4), Some(16));
        assert_eq!(bits("I8", 8), Some(8));
        for atom in ["I64", "I128", "U32", "Usize"] {
            assert_eq!(bits(atom, 4), None, "{atom} is not a narrow signed atom");
        }
        // The destination payload decides before an operand does.
        assert_eq!(
            checked_narrow_sint_atom_for(Some("I64"), [Some("I32"), None], 8),
            None
        );
        assert_eq!(
            checked_narrow_sint_atom_for(None, [None, Some("I32")], 8),
            Some(32)
        );
    }

    #[test]
    fn narrow_signed_checked_ops_test_the_sign_extended_result() {
        for (leaf, op) in [
            ("checked_add", "add"),
            ("checked_sub", "sub"),
            ("checked_mul", "mul"),
        ] {
            let (mut g, opt, a) = build_checked_site(leaf);
            let mut site = site_for(&opt);
            site.option.payload_ty = ValueType::Int;
            site.bits = 32;
            site.signed = true;
            assert_eq!(rewire_checked_arith_uint_sites(&mut g, &[site]), 1);
            assert_eq!(tail_binops(&g, a), vec![op, "signext", "ne", "eq"]);
            assert!(
                g.blocks[a]
                    .operations
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::ConstInt(4))),
                "int_signext takes the width in bytes"
            );
        }
    }

    #[test]
    fn checked_mul_lowers_to_uint_mul_high_and_virtualized_option() {
        let (mut g, opt, a) = build_checked_site("checked_mul");
        let rewritten = rewire_checked_arith_uint_sites(&mut g, &[site_for(&opt)]);
        assert_eq!(rewritten, 1, "the unsigned checked_mul site must rewrite");

        // No residual `checked_*` call survives in block A.
        assert!(
            !g.blocks[a].operations.iter().any(|op| matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { .. },
                    ..
                }
            )),
            "the residual checked_mul call must be gone"
        );
        // Overflow tests: `mul` (low word) + `uint_mul_high` (high word) + `eq`.
        assert_eq!(tail_binops(&g, a), vec!["mul", "uint_mul_high", "eq"]);

        assert_eq!(g.blocks[a].exits.len(), 2);
        let mut variants = Vec::new();
        for exit in &g.blocks[a].exits {
            let arm = g.block(exit.target);
            let variant = arm
                .operations
                .iter()
                .find_map(|op| match &op.kind {
                    OpKind::Call {
                        target: CallTarget::SyntheticTransparentCtor { name, .. },
                        ..
                    } => Some(name.as_str()),
                    _ => None,
                })
                .expect("arm constructor");
            variants.push(variant);
            let payloads: Vec<_> = arm
                .operations
                .iter()
                .filter_map(|op| match &op.kind {
                    OpKind::FieldWrite { field, .. } if field.name == "__pos_0" => Some(field),
                    _ => None,
                })
                .collect();
            assert_eq!(payloads.len(), usize::from(variant == "Some"));
            if let Some(field) = payloads.first() {
                assert_eq!(
                    field.owner_root.as_deref(),
                    Some("core::option::Option<usize>::Some")
                );
            }
        }
        variants.sort();
        assert_eq!(variants, vec!["None", "Some"]);
    }

    #[test]
    fn checked_mul_narrow_lowers_to_mul_and_uint_gt_max() {
        let (mut g, opt, a) = build_checked_site("checked_mul");
        let mut site = site_for(&opt);
        site.bits = 32;
        let rewritten = rewire_checked_arith_uint_sites(&mut g, &[site]);
        assert_eq!(
            rewritten, 1,
            "the narrow unsigned checked_mul site must rewrite"
        );
        assert!(
            g.blocks[a]
                .operations
                .iter()
                .any(|op| matches!(&op.kind, OpKind::BinOp { op, .. } if op == "mul")),
            "narrow mul still emits the low-word product"
        );
        assert!(
            g.blocks[a]
                .operations
                .iter()
                .any(|op| matches!(&op.kind, OpKind::ConstUInt(4294967295))),
            "narrow overflow test needs the u32 atom max"
        );
        assert!(
            g.blocks[a]
                .operations
                .iter()
                .any(|op| matches!(&op.kind, OpKind::BinOp { op, .. } if op == "uint_gt")),
            "narrow mul overflow is uint_gt(lo, max)"
        );
        assert!(
            !g.blocks[a].operations.iter().any(|op| matches!(
                &op.kind,
                OpKind::BinOp { op, .. } if op == "uint_mul_high"
            )),
            "narrow mul must not use uint_mul_high"
        );
    }

    #[test]
    fn checked_add_lowers_to_uint_lt_carry_test() {
        let (mut g, opt, a) = build_checked_site("checked_add");
        let rewritten = rewire_checked_arith_uint_sites(&mut g, &[site_for(&opt)]);
        assert_eq!(rewritten, 1, "the unsigned checked_add site must rewrite");
        // Carry test: `add` (wrapping sum) + `uint_lt(sum, x)` + `eq`.
        assert_eq!(tail_binops(&g, a), vec!["add", "uint_lt", "eq"]);
    }

    #[test]
    fn checked_add_rewrites_through_instantiation_recast() {
        let mut g = FunctionGraph::new("test_checked_uint_recast");
        let a = g.startblock;
        let x = g.push_op_var(a, OpKind::ConstInt(3), true).unwrap();
        let y = g.push_op_var(a, OpKind::ConstInt(8), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: checked_target("checked_add"),
                    args: crate::model::call_args(vec![x, y]),
                    result_ty: ValueType::Ref(Some("core::option::Option<usize>".into())),
                },
                true,
            )
            .unwrap();
        let narrowed = g
            .push_op_var(
                a,
                crate::model::cast_instance_call("Option<usize>", opt.clone()),
                true,
            )
            .unwrap();
        let (cont, _) = g.create_block_with_arg_vars(1);
        g.set_return(cont, None);
        g.set_goto(a, cont, vec![narrowed]);
        let rewritten = rewire_checked_arith_uint_sites(&mut g, &[site_for(&opt)]);
        assert_eq!(
            rewritten, 1,
            "the unsigned checked_add callee must rewrite through the dest recast"
        );
        assert_eq!(tail_binops(&g, a.0), vec!["add", "uint_lt", "eq"]);
        let some_owners: Vec<_> = g
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|op| match &op.kind {
                OpKind::FieldWrite { field, .. } if field.name == "__pos_0" => {
                    field.owner_root.clone()
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            some_owners.iter().map(String::as_str).collect::<Vec<_>>(),
            vec!["core::option::Option<usize>::Some"]
        );
    }

    #[test]
    fn checked_sub_lowers_to_uint_lt_borrow_test() {
        let (mut g, opt, a) = build_checked_site("checked_sub");
        let rewritten = rewire_checked_arith_uint_sites(&mut g, &[site_for(&opt)]);
        assert_eq!(rewritten, 1, "the unsigned checked_sub site must rewrite");
        // Borrow test: `sub` (wrapping difference) + `uint_lt(x, y)` + `eq`.
        assert_eq!(tail_binops(&g, a), vec!["sub", "uint_lt", "eq"]);

        // Which operand order makes the test a borrow is the whole of this
        // arm's correctness: `x < y` underflows, while the carry arm's
        // `sum < x` is a different question about different values. Reversed,
        // the tag would answer `Some` on exactly the inputs that underflow.
        let (x, y) = const_operand_vars(&g, a);
        let borrow = g.blocks[a]
            .operations
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::BinOp {
                    op: name, lhs, rhs, ..
                } if name == "uint_lt" => Some((lhs.clone(), rhs.clone())),
                _ => None,
            })
            .expect("the borrow test must be present");
        assert_eq!(borrow, (x, y));
    }

    #[test]
    fn checked_add_splits_trailing_ops_then_rewrites() {
        let mut g = FunctionGraph::new("test_checked_uint_trailing");
        let a = g.startblock;
        let x = g.push_op_var(a, OpKind::ConstInt(3), true).unwrap();
        let y = g.push_op_var(a, OpKind::ConstInt(8), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: checked_target("checked_add"),
                    args: crate::model::call_args(vec![x, y]),
                    result_ty: ValueType::Ref(Some("core::option::Option<usize>".into())),
                },
                true,
            )
            .unwrap();
        let _disc = g
            .push_op_var(
                a,
                OpKind::FieldRead {
                    base: opt.clone(),
                    field: crate::model::FieldDescriptor::new(
                        "__discriminant",
                        Some("core::option::Option<usize>".into()),
                    ),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        let (cont, _) = g.create_block_with_arg_vars(1);
        g.set_return(cont, None);
        g.set_goto(a, cont, vec![opt.clone()]);
        let rewritten = rewire_checked_arith_uint_sites(&mut g, &[site_for(&opt)]);
        assert_eq!(
            rewritten, 1,
            "trailing FieldRead after checked_add must split then rewrite"
        );
        assert_eq!(tail_binops(&g, a.0), vec!["add", "uint_lt", "eq"]);
        assert!(
            g.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::FieldRead { field, .. } if field.name == "__discriminant"
                    )
                })
            }),
            "trailing FieldRead must survive on the split successor"
        );
    }

    #[test]
    fn declines_when_producer_is_no_longer_the_checked_call() {
        // A site `checked_arith` already rewrote (producer is now a `mul_ovf`
        // BinOp, not the `Call`) must be left untouched.
        let mut g = FunctionGraph::new("test_already_rewritten");
        let a = g.startblock;
        let x = g.push_op_var(a, OpKind::ConstInt(3), true).unwrap();
        let y = g.push_op_var(a, OpKind::ConstInt(8), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::BinOp {
                    op: "mul_ovf".to_string(),
                    lhs: x,
                    rhs: y,
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let (cont, _) = g.create_block_with_arg_vars(1);
        g.set_return(cont, None);
        g.set_goto(a, cont, vec![opt.clone()]);

        let rewritten = rewire_checked_arith_uint_sites(&mut g, &[site_for(&opt)]);
        assert_eq!(rewritten, 0, "a non-Call producer must decline");
        assert!(
            g.blocks[a.0].operations.iter().any(|op| matches!(
                &op.kind,
                OpKind::BinOp { op, .. } if op == "mul_ovf"
            )),
            "the mul_ovf producer must survive untouched"
        );
    }

    #[test]
    fn both_const_and_const_rhs_reach_word_sized_unsigned() {
        assert_eq!(checked_uint_atom(Some("Usize"), [None, None]), Some(64));
        assert_eq!(checked_uint_atom(None, [Some("Usize"), None]), Some(64));
        assert_eq!(
            checked_uint_atom(Some("U64"), [None, None]).is_some(),
            crate::layout::target_signed_size() == 8
        );
    }

    #[test]
    fn narrow_unsigned_dest_payload_declines() {
        assert_eq!(
            checked_uint_atom(Some("U32"), [Some("U64"), None]),
            Some(32)
        );
        assert_eq!(checked_uint_atom(Some("U8"), [None, None]), Some(8));
        assert_eq!(checked_uint_atom(None, [Some("U16"), None]), Some(16));
        assert_eq!(checked_uint_atom(None, [None, None]), None);
    }
}
