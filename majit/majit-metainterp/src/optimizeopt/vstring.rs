#![allow(non_upper_case_globals)]

use majit_ir::operand::Operand;
use majit_ir::{Const, EffectInfo, OopSpecIndex, Op, OpCode, OpRc, Value};

use crate::optimizeopt::info::{PtrInfo, PtrInfoExt, VStringVariant};
use crate::optimizeopt::optimizer::{Optimizer, send_extra_operation_from};
use crate::optimizeopt::{OptContext, Optimization, OptimizationResult};

pub use crate::optimizeopt::info::{
    StrPtrInfo, VStringConcatInfo, VStringPlainInfo, VStringSliceInfo,
};

/// vstring.py MAX_CONST_LEN
const MAX_CONST_LEN: usize = 100;

/// vstring.py mode_string / mode_unicode discriminators.
pub const mode_string: u8 = 0;
pub const mode_unicode: u8 = 1;

/// vstring.py `class StrOrUnicode`.
///
/// The optimizer currently stores the active mode as the compact
/// `mode_string` / `mode_unicode` discriminator above, but the upstream
/// type name belongs to this module and callers should not need to invent
/// another name for mode metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrOrUnicode {
    pub mode: u8,
    pub newstr: OpCode,
    pub strlen: OpCode,
    pub strgetitem: OpCode,
    pub strsetitem: OpCode,
    pub copystrcontent: OpCode,
    pub os_offset: i32,
}

/// `vstring.py` `_int_add`: `optstring.optimizer.send_extra_operation(op)`
/// from `first_optimization`, so OptIntBounds (before OptString) bounds the
/// add before NEWSTR. Not keyed off `force_direct`: a child string forced
/// through `Optimizer.force_box` still reenters from pass 0. The walk runs
/// during final emission too.
pub(crate) fn _int_add_with(
    optimizer: &mut Option<&mut Optimizer>,
    box1: &Operand,
    box2: &Operand,
    ctx: &mut OptContext,
) -> Operand {
    if let Some(v1) = ctx
        .resolve_operand_operand_opt(box1)
        .and_then(|cb| cb.const_int())
    {
        if v1 == 0 {
            return box2.clone();
        }
        if let Some(v2) = ctx
            .resolve_operand_operand_opt(box2)
            .and_then(|cb| cb.const_int())
        {
            return Operand::const_in(Const::Int(v1 + v2), &ctx.arena);
        }
    } else if ctx
        .resolve_operand_operand_opt(box2)
        .and_then(|cb| cb.const_int())
        == Some(0)
    {
        return box1.clone();
    }
    let arg1 = ctx.resolve_operand_operand(box1);
    let arg2 = ctx.resolve_operand_operand(box2);
    let op = majit_ir::OpRc::new_in(&ctx.arena, Op::new(OpCode::IntAdd, &[arg1, arg2]));
    ctx.arena.adopt_op(&op);
    // vstring.py `_int_add`: `optstring.optimizer.send_extra_operation(op)`.
    send_extra_operation_from(optimizer, &op, ctx);
    Operand::from_bound_op(&op)
}

/// `vstring.py` `copy_str_content`: STRGETITEM / STRSETITEM / COPYSTRCONTENT
/// go through `optstring.emit_extra` (`emit_for_force_with`), walking the
/// passes after OptString whoever forced the string and during final
/// emission too.
#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython metainterpreter routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and frame ownership"
)]
pub(crate) fn copy_str_content_with(
    opt: &mut Option<&mut Optimizer>,
    ctx: &mut OptContext,
    srcbox: &Operand,
    targetbox: &Operand,
    srcoffsetbox: &Operand,
    offsetbox: &Operand,
    lengthbox: &Operand,
    mode: u8,
    need_next_offset: bool,
) -> Option<Operand> {
    let srcbox = ctx.resolve_operand_operand(srcbox);
    let (set_opcode, copy_opcode) = if mode != 0 {
        (OpCode::Unicodesetitem, OpCode::Copyunicodecontent)
    } else {
        (OpCode::Strsetitem, OpCode::Copystrcontent)
    };

    // vstring.py:341-347: determine inline threshold M using intbound
    // A producer-less operand has no forwarded bound; getintbound returns
    // unbounded for it, so resolve-or-unbounded matches that without minting.
    let srcoffset_bound = ctx
        .resolve_operand_operand_opt(srcoffsetbox)
        .map(|b| ctx.getintbound_handle(&b).borrow().clone())
        .unwrap_or_else(crate::optimizeopt::intutils::IntBound::unbounded);
    let lgt_bound = ctx
        .resolve_operand_operand_opt(lengthbox)
        .map(|b| ctx.getintbound_handle(&b).borrow().clone())
        .unwrap_or_else(crate::optimizeopt::intutils::IntBound::unbounded);
    // vstring.py:343: isinstance(srcbox, ConstPtr)
    let src_is_const = ctx
        .resolve_operand_operand_opt(&srcbox)
        .as_ref()
        .and_then(|b| ctx.getconst(b))
        .is_some_and(|(_, tp)| tp == majit_ir::Type::Ref);
    let m = if src_is_const && srcoffset_bound.is_constant() {
        5
    } else {
        2
    };

    // vstring.py:347: if lgt.is_constant() and lgt.get_constant_int() <= M
    // Signed comparison: a negative constant length is `<= M`, so it takes the
    // inline path where `range(length)` runs zero times (emitting nothing),
    // matching RPython rather than falling through to a bulk COPYSTRCONTENT.
    if lgt_bound.is_constant() {
        let length = lgt_bound.get_constant_int();
        if length <= m as i64 {
            // vstring.py:350-357: inline STRGETITEM/STRSETITEM
            // RPython calls optstring.strgetitem(None, srcbox, srcoffsetbox, mode)
            // which tries PtrInfo lookup first (virtual chars), falling back to
            // emitting STRGETITEM.
            let mut src_offset = srcoffsetbox.clone();
            let mut dst_offset = offsetbox.clone();
            let one = Operand::const_in(Const::Int(1), &ctx.arena);
            for _i in 0..length {
                // vstring.py: charbox = optstring.strgetitem(None,
                // srcbox, srcoffsetbox, mode). Route the read through the
                // shared strgetitem (make_nonnull_str, slice rebase, concat
                // recursion, virtual / ConstPtr fold, residual); residual
                // emissions go through `ctx.emit_for_force_rc_with` ->
                // `note_pass_emit_extra` on the installed `OptString` pass.
                let charbox = OptString::new()
                    .strgetitem(opt, None, &srcbox, &src_offset, mode, ctx)
                    .0;
                src_offset = _int_add_with(opt, &src_offset, &one, ctx);
                let arg_target = ctx.resolve_operand_operand(targetbox);
                let arg_dst_off = ctx.resolve_operand_operand(&dst_offset);
                let arg_char = ctx.resolve_operand_operand(&charbox);
                let setitem_op = Op::new(
                    set_opcode,
                    &[arg_target.clone(), arg_dst_off.clone(), arg_char.clone()],
                );
                ctx.emit_for_force_with(opt, setitem_op);
                dst_offset = _int_add_with(opt, &dst_offset, &one, ctx);
            }
            // vstring.py:369: the inline path returns the incremented
            // offsetbox unconditionally (need_next_offset only gates the
            // bulk path below).
            return Some(dst_offset);
        }
    }

    // vstring.py:359-368: bulk COPYSTRCONTENT
    // vstring.py: nextoffsetbox = _int_add(...) if need_next_offset
    // else None — the caller that passes need_next_offset=False discards it.
    let next_offset = if need_next_offset {
        Some(_int_add_with(opt, offsetbox, lengthbox, ctx))
    } else {
        None
    };
    let arg_src = ctx.resolve_operand_operand(&srcbox);
    let arg_target = ctx.resolve_operand_operand(targetbox);
    let arg_srcoff = ctx.resolve_operand_operand(srcoffsetbox);
    let arg_off = ctx.resolve_operand_operand(offsetbox);
    let arg_len = ctx.resolve_operand_operand(lengthbox);
    let copy_op = Op::new(
        copy_opcode,
        &[
            arg_src.clone(),
            arg_target.clone(),
            arg_srcoff.clone(),
            arg_off.clone(),
            arg_len.clone(),
        ],
    );
    ctx.emit_for_force_with(opt, copy_op);
    next_offset
}

/// vstring.py `VStringPlainInfo.initialize_forced_string` — the STRSETITEM
/// loop. The only copy of that loop; a virtual Plain's `string_copy_parts`
/// and Plain `initialize_forced_string` both call this.
fn vstring_plain_initialize_forced_string(
    opt: &mut Option<&mut Optimizer>,
    chars: &[Option<Operand>],
    targetbox: &Operand,
    offsetbox: &Operand,
    mode: u8,
    ctx: &mut OptContext,
) -> Operand {
    let mut offset = offsetbox.clone();
    let one = Operand::const_in(Const::Int(1), &ctx.arena);
    let set_opcode = if mode != 0 {
        OpCode::Unicodesetitem
    } else {
        OpCode::Strsetitem
    };
    for ch in chars {
        if let Some(ch_ref) = ch {
            let arg_char = ctx.resolve_operand_operand(ch_ref);
            let arg_target = ctx.resolve_operand_operand(targetbox);
            let arg_offset = ctx.resolve_operand_operand(&offset);
            let setitem_op = Op::new(
                set_opcode,
                &[arg_target.clone(), arg_offset.clone(), arg_char.clone()],
            );
            ctx.emit_for_force_with(opt, setitem_op);
        }
        offset = _int_add_with(opt, &offset, &one, ctx);
    }
    offset
}

/// `vstring.py` `string_copy_parts` / `initialize_forced_string`. `opt` is the
/// owning optimizer on the `force_box` path so STRSETITEM, STRLEN and the
/// nested `force_box` use `emit_extra` immediately.
pub(crate) fn string_copy_parts_with(
    opt: &mut Option<&mut Optimizer>,
    opref: &Operand,
    targetbox: &Operand,
    offsetbox: &Operand,
    mode: u8,
    ctx: &mut OptContext,
) -> Operand {
    // Extract variant data without keeping PtrInfo borrow alive.
    // RPython dispatches via subclass; we dispatch via enum variant.
    enum Action {
        /// vstring.py VStringPlainInfo.string_copy_parts virtual branch →
        /// initialize_forced_string
        PlainVirtual(Vec<Option<Operand>>),
        /// vstring.py VStringSliceInfo.string_copy_parts
        Slice {
            s: Operand,
            start: Operand,
            lgtop: Operand,
        },
        /// vstring.py VStringConcatInfo.string_copy_parts
        Concat { vleft: Operand, vright: Operand },
        /// vstring.py StrPtrInfo.string_copy_parts (base class, non-virtual)
        NonVirtual,
    }

    let resolved_box = ctx.resolve_operand_operand_opt(opref);
    let action = match resolved_box.as_ref().and_then(|b| ctx.getptrinfo(b)) {
        Some(info) => match info {
            // vstring.py dispatches `string_copy_parts` by class, then
            // `VStringPlainInfo` alone checks `is_virtual()`.
            PtrInfo::Str(sinfo) => match &sinfo.variant {
                VStringVariant::Plain(p) if sinfo.is_virtual() => {
                    Action::PlainVirtual(p._chars.to_vec())
                }
                VStringVariant::Plain(_) => Action::NonVirtual,
                VStringVariant::Slice(s) => Action::Slice {
                    s: s.s.clone(),
                    start: s.start.clone(),
                    lgtop: s.lgtop.clone(),
                },
                VStringVariant::Concat(c) => Action::Concat {
                    vleft: c.vleft.clone(),
                    vright: c.vright.clone(),
                },
                VStringVariant::Ptr => Action::NonVirtual,
            },
            _ => Action::NonVirtual,
        },
        None => Action::NonVirtual,
    };

    match action {
        Action::PlainVirtual(chars) => {
            // vstring.py VStringPlainInfo.string_copy_parts:
            // `return self.initialize_forced_string(...)`
            vstring_plain_initialize_forced_string(opt, &chars, targetbox, offsetbox, mode, ctx)
        }
        Action::Slice { s, start, lgtop } => {
            // vstring.py VStringSliceInfo.string_copy_parts
            copy_str_content_with(
                opt, ctx, &s, targetbox, &start, offsetbox, &lgtop, mode, true,
            )
            .expect("need_next_offset=true always returns the offset")
        }
        Action::Concat { vleft, vright } => {
            // vstring.py VStringConcatInfo.string_copy_parts
            let offset = string_copy_parts_with(opt, &vleft, targetbox, offsetbox, mode, ctx);
            string_copy_parts_with(opt, &vright, targetbox, &offset, mode, ctx)
        }
        Action::NonVirtual => {
            // vstring.py StrPtrInfo.string_copy_parts (base class)
            // lengthbox = self.getstrlen(op, optstring, mode)
            // srcbox = self.force_box(op, optstring)
            let lengthbox = ctx
                .getstrlen_with(opt, opref, mode)
                .unwrap_or_else(|| ctx.emit_strlen_for_box_with(opt, opref, opref, mode));
            let srcbox = force_child_for_string_with(opt, opref, ctx);
            let zero = Operand::const_in(Const::Int(0), &ctx.arena);
            copy_str_content_with(
                opt, ctx, &srcbox, targetbox, &zero, offsetbox, &lengthbox, mode, true,
            )
            .expect("need_next_offset=true always returns the offset")
        }
    }
}

/// vstring.py `StrPtrInfo.initialize_forced_string` /
/// `VStringPlainInfo.initialize_forced_string`. Called from `force_box`
/// after `_is_virtual = False`, so Plain still walks `_chars` (the
/// override does not check `is_virtual()`). STRSETITEM goes through
/// `optstring.emit_extra` (`emit_for_force_with`). Slice and Concat
/// inherit the base: `return self.string_copy_parts(...)`.
pub(crate) fn initialize_forced_string_with(
    opt: &mut Option<&mut Optimizer>,
    info: &StrPtrInfo,
    targetbox: &Operand,
    offsetbox: &Operand,
    mode: u8,
    ctx: &mut OptContext,
) -> Operand {
    match &info.variant {
        VStringVariant::Plain(p) => {
            vstring_plain_initialize_forced_string(opt, &p._chars, targetbox, offsetbox, mode, ctx)
        }
        _ => {
            // StrPtrInfo.initialize_forced_string = return self.string_copy_parts(...)
            string_copy_parts_with(opt, targetbox, targetbox, offsetbox, mode, ctx)
        }
    }
}

/// Force a string-typed OpRef if it's virtual. Used by string_copy_parts
/// base class path (`vstring.py` `srcbox = self.force_box(op, optstring)`).
/// `optforce` is the string pass's emitter, so this calls `force_box_impl`
/// (FromPass `emit_extra`) and does not set `force_direct`.
fn force_child_for_string_with(
    optimizer: &mut Option<&mut Optimizer>,
    opref: &Operand,
    ctx: &mut OptContext,
) -> Operand {
    // One chain walk; the position view falls back to the source.
    let resolved_box = ctx.resolve_operand_operand_opt(opref);
    let resolved = resolved_box
        .as_ref()
        .map_or_else(|| opref.clone(), |b| b.clone());
    if resolved_box.as_ref().is_some_and(|b| ctx.is_virtual(b)) {
        let resolved_box = resolved_box.expect("recorder-populated");
        let mut info = ctx.take_ptr_info(&resolved_box).unwrap();
        let forced = if let Some(opt) = optimizer.as_deref_mut() {
            crate::optimizeopt::info::force_box_impl(&mut info, &resolved_box, ctx, opt)
        } else {
            info.force_box(&resolved_box, ctx)
        };
        return ctx.resolve_operand_operand(&forced);
    }
    resolved
}

/// vstring.py `class OptString(Optimization)` — string/unicode optimization
/// pass. Per-string state lives on `PtrInfo::Str` (length, mode, virtual
/// variant, lgtop); `STRLEN`/`UNICODELEN` caching is wired through `OptPure`
/// via `postprocess_NEWSTR` / `postprocess_NEWUNICODE` (`pure_from_args1`).
#[derive(Clone)]
pub struct OptString {
    /// `optimizer.py` `Optimization.last_emitted_operation is REMOVED`
    /// (`vstring.py` `OptString.optimize_GUARD_NO_EXCEPTION`).
    /// `Cell<bool>` avoids a `RefCell` borrow across reentrant
    /// `send_extra_operation` calls (`_int_add_with` / `int_sub`).
    last_emitted_removed: std::cell::Cell<bool>,
}

impl OptString {
    pub fn new() -> Self {
        OptString {
            last_emitted_removed: std::cell::Cell::new(false),
        }
    }

    /// Run `f` against the VStringPlainInfo of `op`, auto-mirroring the
    /// operand snapshot after mutation via OptContext::with_ptr_info_mut.
    /// Returns `None` if the box has no PtrInfo, is not Str, or its variant
    /// is not Plain.
    fn with_plain_info_mut<R>(
        &self,
        op: &Operand,
        ctx: &mut OptContext,
        f: impl FnOnce(&mut VStringPlainInfo) -> R,
    ) -> Option<R> {
        ctx.with_ptr_info_mut(op, |info| {
            if let PtrInfo::Str(sinfo) = info
                && let VStringVariant::Plain(plain) = &mut sinfo.variant
            {
                return Some(f(plain));
            }
            None
        })
        .flatten()
    }

    fn is_virtual_plain(&self, op: &Operand, _ctx: &OptContext) -> bool {
        // vstring.py `_optimize_COPYSTRCONTENT`:
        // `isinstance(dst, VStringPlainInfo) and dst.is_virtual()`.
        op.resolve_with_forwarded(false).with_ptr_info(|opt| {
            matches!(
                opt,
                Some(PtrInfo::Str(sinfo))
                    if sinfo.is_virtual() && matches!(sinfo.variant, VStringVariant::Plain(_))
            )
        })
    }

    fn get_concat_info(&self, op: &Operand, ctx: &OptContext) -> Option<VStringConcatInfo> {
        ctx.resolve_operand_with_fwd(op)
            .with_ptr_info(|opt| match opt {
                Some(PtrInfo::Str(sinfo)) => match &sinfo.variant {
                    VStringVariant::Concat(info) => Some(info.clone()),
                    _ => None,
                },
                _ => None,
            })
    }

    fn get_slice_info(&self, op: &Operand, ctx: &OptContext) -> Option<VStringSliceInfo> {
        match ctx.peek_ptr_info(op) {
            Some(PtrInfo::Str(sinfo)) => match sinfo.variant {
                VStringVariant::Slice(info) => Some(info),
                _ => None,
            },
            _ => None,
        }
    }

    /// vstring.py `isinstance(sinfo, VStringSliceInfo) and sinfo.is_virtual()`
    fn get_virtual_slice_info(&self, op: &Operand, ctx: &OptContext) -> Option<VStringSliceInfo> {
        match ctx.peek_ptr_info(op) {
            Some(PtrInfo::Str(sinfo)) if sinfo.is_virtual() => match sinfo.variant {
                VStringVariant::Slice(info) => Some(info),
                _ => None,
            },
            _ => None,
        }
    }

    /// vstring.py: read the string mode (0 = byte string, 1 = unicode) from
    /// the installed `StrPtrInfo`. Returns 0 when no PtrInfo is set — callers
    /// inside the pass only hit this path for constant/forwarded refs where
    /// the mode is not observable and defaulting to string is harmless.
    #[cfg(test)]
    fn get_mode(&self, op: &Operand, ctx: &OptContext) -> u8 {
        let resolved_box = ctx.resolve_operand_operand_opt(op);
        match resolved_box.as_ref().and_then(|b| ctx.peek_ptr_info(b)) {
            Some(PtrInfo::Str(sinfo)) => sinfo.mode,
            _ => 0,
        }
    }

    /// vstring.py `StrPtrInfo.getstrlen` / `info.py` `PtrInfo.getstrlen` —
    /// routes through `OptContext::getstrlen_with` and clears
    /// `last_emitted_removed` when a standalone pass emits a residual `STRLEN`
    /// (`opt = None`). With a live `Optimizer`, `emit_for_force_rc_with` calls
    /// `note_pass_emit_extra` on the installed `OptString` pass instead.
    fn getstrlen_with(
        &self,
        opt: &mut Option<&mut Optimizer>,
        op: &Operand,
        mode: u8,
        ctx: &mut OptContext,
    ) -> Option<Operand> {
        let ops_before = ctx.new_operations.len();
        let res = ctx.getstrlen_with(opt, op, mode);
        if opt.is_none() && ctx.new_operations.len() > ops_before {
            self.last_emitted_removed.set(false);
        }
        res
    }

    /// vstring.py StrPtrInfo.getstrlen — delegates to
    /// OptContext::getstrlen_with which handles per-variant dispatch
    /// and lgtop caching (box identity reuse).
    #[cfg(test)]
    fn getstrlen(
        &self,
        opt: &mut Option<&mut Optimizer>,
        op: &Operand,
        ctx: &mut OptContext,
    ) -> Option<Operand> {
        let mode = self.get_mode(op, ctx);
        ctx.getstrlen_with(opt, op, mode)
    }

    /// vstring.py `StrPtrInfo.getstrlen` — get the strlen box if already known,
    /// without emitting a new op. Checks lgtop first (RPython parity),
    /// then structurally-known constant length on the virtual variant.
    #[cfg(test)]
    fn getstrlen_if_known(&self, op: &Operand, ctx: &mut OptContext) -> Option<Operand> {
        let resolved_box = ctx.resolve_operand_operand_opt(op);
        // vstring.py:112: if self.lgtop is not None: return self.lgtop
        if let Some(info) = resolved_box.as_ref().and_then(|b| ctx.getptrinfo(b))
            && let Some(lgtop) = info.get_cached_lgtop()
        {
            return Some(lgtop);
        }
        // vstring.py:174: self.lgtop = ConstInt(len(self._chars))
        // RPython creates a pure ConstInt — no op emission.
        let known_len = resolved_box
            .as_ref()
            .and_then(|b| ctx.getptrinfo(b))
            .and_then(|info| {
                let mode = self.get_mode(op, ctx);
                info.get_known_str_length(ctx, mode)
            });
        if let Some(len) = known_len {
            let len_box = Operand::const_in(Const::Int(len), &ctx.arena);
            // Cache in lgtop for identity reuse. `resolved_box` is Some here
            // (known_len required its ptr_info), so reuse it instead of
            // re-resolving (vstring.py:117/174/293).
            if let Some(b) = &resolved_box {
                ctx.set_str_lgtop(b, len_box.clone());
            }
            return Some(len_box);
        }
        None
    }

    /// vstring.py `OptString.strgetitem` — single unified entry point matching
    /// upstream dispatch:
    /// 1. `make_nonnull_str(s, mode)`
    /// 2. virtual `VStringSliceInfo`: rebase `index = _int_add(start, index)`, `s = slice.s`
    /// 3. `VStringPlainInfo` (even if non-virtual) with constant `IntBound` index
    /// 4. `VStringConcatInfo` (even if non-virtual) with constant `IntBound` index
    ///    and `ConstInt` left length
    /// 5. `_strgetitem` (`ConstPtr` + `ConstInt` fold, or residual emission).
    fn strgetitem(
        &self,
        opt: &mut Option<&mut Optimizer>,
        resbox: Option<(&Op, &majit_ir::OpRc)>,
        s: &Operand,
        index: &Operand,
        mode: u8,
        ctx: &mut OptContext,
    ) -> (Operand, OptimizationResult) {
        let mut s = ctx.resolve_operand_operand(s);
        let mut index = ctx.resolve_operand_operand(index);
        ctx.make_nonnull_str(&s, mode);

        if let Some(slice) = self.get_virtual_slice_info(&s, ctx) {
            index = _int_add_with(opt, &slice.start, &index, ctx);
            s = ctx.resolve_operand_operand(&slice.s);
        }

        let vindex = self.get_constant_int_bound(&index, ctx);
        if let Some(idx) = vindex
            && idx >= 0
        {
            let plain_char = match ctx.peek_ptr_info(&s) {
                Some(PtrInfo::Str(sinfo)) => match sinfo.variant {
                    VStringVariant::Plain(plain) => {
                        plain._chars.get(idx as usize).and_then(|c| c.clone())
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some(result) = plain_char {
                if let Some((_, op_rc)) = resbox {
                    let b_old = Operand::from_bound_op(op_rc);
                    let b_new = ctx.resolve_operand_operand(&result);
                    ctx.make_equal_to(&b_old, &b_new);
                }
                return (result, OptimizationResult::Remove);
            }
        }

        if let Some(idx) = vindex
            && let Some(concat) = self.get_concat_info(&s, ctx)
            && let Some(len1) = self
                .getstrlen_with(opt, &concat.vleft, mode, ctx)
                .and_then(|b| b.const_int())
        {
            if idx < len1 {
                return self.strgetitem(opt, resbox, &concat.vleft, &index, mode, ctx);
            }
            let right_idx = Operand::const_in(Const::Int(idx - len1), &ctx.arena);
            return self.strgetitem(opt, resbox, &concat.vright, &right_idx, mode, ctx);
        }

        self._strgetitem(opt, &s, &index, mode, resbox, ctx)
    }

    /// vstring.py `_strgetitem` — folds `ConstPtr` + `ConstInt` reads via
    /// `string_content_resolver`, otherwise replaces `resbox` or emits a
    /// residual `STRGETITEM`/`UNICODEGETITEM` through `emit_extra`.
    fn _strgetitem(
        &self,
        opt: &mut Option<&mut Optimizer>,
        strbox: &Operand,
        indexbox: &Operand,
        mode: u8,
        resbox: Option<(&Op, &majit_ir::OpRc)>,
        ctx: &mut OptContext,
    ) -> (Operand, OptimizationResult) {
        let strbox = ctx.resolve_operand_operand(strbox);
        let indexbox = ctx.resolve_operand_operand(indexbox);
        if let Some((raw, majit_ir::Type::Ref)) = ctx.getconst(&strbox)
            && raw != 0
            && let Some(idx) = indexbox.const_int()
            && idx >= 0
            && let Some(ch_val) = {
                let gcref = majit_ir::GcRef(raw as usize);
                ctx.string_content_resolver
                    .as_deref()
                    .and_then(|resolver| resolver(gcref, mode))
                    .and_then(|chars| chars.get(idx as usize).copied())
                    .or_else(|| match mode {
                        mode_string => ctx.cpu.bh_strgetitem(gcref, idx),
                        mode_unicode => ctx.cpu.bh_unicodegetitem(gcref, idx),
                        _ => None,
                    })
            }
        {
            let resnewbox = Operand::const_in(Const::Int(ch_val), &ctx.arena);
            if let Some((_, op_rc)) = resbox {
                let b_old = Operand::from_bound_op(op_rc);
                ctx.make_equal_to(&b_old, &resnewbox);
            }
            return (resnewbox, OptimizationResult::Remove);
        }

        let get_opcode = if mode == mode_unicode {
            OpCode::Unicodegetitem
        } else {
            OpCode::Strgetitem
        };
        if let Some((orig_op, _)) = resbox {
            if orig_op.opcode == get_opcode
                && orig_op.arg(0).same_box(&strbox)
                && orig_op.arg(1).same_box(&indexbox)
            {
                return (Operand::None, OptimizationResult::PassOn);
            }
            let getitem = Op::new(get_opcode, &[strbox, indexbox]);
            if let Some(descr) = orig_op.getdescr() {
                getitem.setdescr(descr);
            }
            getitem.pos().set(orig_op.pos().get());
            (Operand::None, OptimizationResult::Replace(getitem))
        } else {
            let getop = OpRc::new_in(&ctx.arena, Op::new(get_opcode, &[strbox, indexbox]));
            ctx.arena.adopt_op(&getop);
            self.last_emitted_removed.set(false);
            ctx.emit_for_force_rc_with(opt, getop.clone());
            (Operand::from_bound_op(&getop), OptimizationResult::PassOn)
        }
    }

    /// Get the known length of a virtual string as a constant, if available.
    /// Delegates to `PtrInfo::Str::getstrlen` which walks Plain/Slice/Concat
    /// variants. Matches vstring.py/251/281 `getstrlen()` per-variant.
    #[cfg(test)]
    fn get_known_length(&self, op: &Operand, ctx: &OptContext) -> Option<i64> {
        let resolved_box = ctx.resolve_operand_operand_opt(op);
        let info = resolved_box.as_ref().and_then(|b| ctx.getptrinfo(b))?;
        let mode = self.get_mode(op, ctx);
        info.get_known_str_length(ctx, mode)
    }

    /// vstring.py `_optimize_NEWSTR(self, op, mode)`. Virtualize if
    /// length is a small constant; otherwise install a non-virtual StrPtrInfo
    /// and emit the op. `postprocess_NEWSTR` (vstring.py) registers
    /// `pure(STRLEN, op) = length_arg` for CSE via the pure cache.
    fn _optimize_newstr(
        &self,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        mode: u8,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        if let Some(len) = ctx
            .resolve_operand_operand_opt(&op.arg(0))
            .and_then(|b_| ctx.get_constant_int_box(&b_))
            && len >= 0
            && (len as usize) <= MAX_CONST_LEN
        {
            // vstring.py `_optimize_NEWSTR`: `assert not op.get_forwarded()`.
            debug_assert!(
                ctx.peek_ptr_info(&Operand::from_bound_op(op_rc)).is_none(),
                "vstring.py _optimize_NEWSTR: assert not op.get_forwarded()"
            );
            // vstring.py: self.make_vstring_plain(op, mode, length)
            let b = Operand::from_bound_op(op_rc);
            {
                ctx.set_ptr_info(
                    &b,
                    PtrInfo::Str(StrPtrInfo {
                        lenbound: None,
                        lgtop: None,
                        mode,
                        length: len as i32,
                        _is_virtual: true,
                        variant: VStringVariant::Plain(VStringPlainInfo {
                            _chars: vec![None; len as usize],
                        }),
                        last_guard_pos: -1,
                        avpi: crate::optimizeopt::info::AbstractVirtualPtrInfo::new(),
                    }),
                );
            }
            return OptimizationResult::Remove;
        }
        // vstring.py `_optimize_NEWSTR`: `self.make_nonnull_str(op, mode); return self.emit(op)`
        // `postprocess_NEWSTR` / `postprocess_NEWUNICODE` registers
        // `pure_from_args1(mode.STRLEN, op, op.getarg(0))` via `Optimization::propagate_postprocess`.
        let op_box = Operand::from_bound_op(op_rc);
        ctx.make_nonnull_str(&op_box, mode);
        OptimizationResult::PassOn
    }

    /// Handle STRSETITEM: if target is virtual Plain and index is constant, track.
    fn optimize_strsetitem(
        &self,
        op: &Op,
        _opt: &mut Option<&mut Optimizer>,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        let str_ref = ctx.resolve_operand_operand(&op.arg(0));
        debug_assert!(
            !ctx.getptrinfo(&str_ref).is_some_and(|i| i.is_constant()),
            "vstring.py OptString.optimize_STRSETITEM: strsetitem(ConstPtr) never makes sense"
        );

        if let Some(idx) = ctx
            .resolve_operand_operand_opt(&op.arg(1))
            .and_then(|b_| ctx.get_constant_int_box(&b_))
        {
            let i = idx as usize;
            // `self.get_box_replacement(op.getarg(2))`, resolved before
            // `with_plain_info_mut` borrows `ctx`.
            let char_operand = ctx.resolve_operand_operand(&op.arg(2));
            // vstring.py `optimize_STRSETITEM`: `if opinfo and opinfo.is_virtual()`.
            // A forced Plain keeps `_chars` but is no longer virtual.
            if self.is_virtual_plain(&str_ref, ctx) {
                let did_write = self
                    .with_plain_info_mut(&str_ref, ctx, |info| {
                        if i < info._chars.len() {
                            info._chars[i] = Some(char_operand.clone());
                            return true;
                        }
                        false
                    })
                    .unwrap_or(false);
                if did_write {
                    return OptimizationResult::Remove;
                }
            }
        }
        // vstring.py: `self.make_nonnull(op.getarg(0)); return self.emit(op)`
        ctx.make_nonnull(&str_ref);
        OptimizationResult::PassOn
    }

    /// vstring.py `_optimize_STRGETITEM` -> `OptString.strgetitem`.
    fn optimize_strgetitem(
        &self,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        mode: u8,
        opt: &mut Option<&mut Optimizer>,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        self.strgetitem(opt, Some((op, op_rc)), &op.arg(0), &op.arg(1), mode, ctx)
            .1
    }

    /// vstring.py _optimize_STRLEN
    fn optimize_strlen(
        &self,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        opt: &mut Option<&mut Optimizer>,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        let mode = if op.opcode == OpCode::Unicodelen {
            1u8
        } else {
            0u8
        };
        // vstring.py OptString._optimize_STRLEN
        let arg1 = op.arg(0).get_box_replacement(false);
        if ctx.getptrinfo(&arg1).is_some()
            && let Some(lgtop) = self.getstrlen_with(opt, &arg1, mode, ctx)
        {
            // vstring.py OptString._optimize_STRLEN: self.make_equal_to(op, lgtop)
            let b_old = Operand::from_bound_op(op_rc);
            let b_lgtop = ctx.resolve_operand_operand(&lgtop);
            ctx.make_equal_to(&b_old, &b_lgtop);
            return OptimizationResult::Remove;
        }
        // vstring.py OptString._optimize_STRLEN: return self.emit(op)
        OptimizationResult::PassOn
    }

    /// `vstring.py` `OptString.optimize_STRHASH` / `optimize_UNICODEHASH` /
    /// `_optimize_STRHASH`, delegating to `PtrInfo::getstrhash` (`info.py`
    /// `ConstPtrInfo.getstrhash`).
    fn optimize_strhash(
        &self,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        mode: u8,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        let arg0 = op.arg(0).get_box_replacement(false);
        if let Some(opinfo) = ctx.getptrinfo(&arg0)
            && let Some(hash) = opinfo.getstrhash(mode, |gcref, mode| {
                let cpu_hash = match mode {
                    mode_string => ctx.cpu.bh_strhash(gcref),
                    mode_unicode => ctx.cpu.bh_unicodehash(gcref),
                    _ => None,
                };
                cpu_hash.or_else(|| {
                    ctx.string_content_resolver
                        .as_deref()
                        .and_then(|resolver| resolver(gcref, mode))
                        .map(|chars| crate::optimizeopt::info::compute_const_str_hash(&chars))
                })
            })
        {
            let lgtop = Operand::const_in(Const::Int(hash), &ctx.arena);
            let b_old = Operand::from_bound_op(op_rc);
            ctx.make_equal_to(&b_old, &lgtop);
            return OptimizationResult::Remove;
        }
        OptimizationResult::PassOn
    }

    fn get_constant_int_bound(&self, op: &Operand, ctx: &OptContext) -> Option<i64> {
        // optimizer.py getintbound resolves `op = get_box_replacement(op)`
        // before reading the bound. Route through `resolve_operand_operand` (not the raw
        // box-native walk) so a non-canonical InputArg operand reaches its
        // canonical slot (`mod.rs`'s `resolve_operand_operand`) instead of
        // missing the recorded bound.
        let op = ctx.resolve_operand_operand(op);
        ctx.peek_intbound_box(&op)
            .filter(|bound| bound.is_constant())
            .map(|bound| bound.get_constant_int())
            .or_else(|| ctx.get_constant_int_box(&op))
    }

    /// vstring.py _optimize_COPYSTRCONTENT
    fn optimize_copystrcontent(
        &self,
        opt: &mut Option<&mut Optimizer>,
        op: &Op,
        mode: u8,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        // copystrcontent(src, dst, src_start, dst_start, length)
        let src_ref_box = ctx.resolve_operand_operand(&op.arg(0));
        let dst_ref = ctx.resolve_operand_operand(&op.arg(1));
        let src_info = ctx.getptrinfo(&src_ref_box);
        let src_is_virtual_or_constant = src_info
            .as_ref()
            .is_some_and(|info| info.is_virtual() || info.is_constant());
        // vstring.py:564/568: dst = getptrinfo(op.getarg(1)) resolves once;
        // reuse the resolved box instead of re-walking the operand chain.
        let dst_virtual = self.is_virtual_plain(&dst_ref, ctx);
        let src_start = self.get_constant_int_bound(&op.arg(2), ctx);
        let dst_start = self.get_constant_int_bound(&op.arg(3), ctx);
        let length = self.get_constant_int_bound(&op.arg(4), ctx);

        if length == Some(0) {
            return OptimizationResult::Remove;
        }

        if let (Some(src_start), Some(dst_start), Some(length)) = (src_start, dst_start, length)
            && src_is_virtual_or_constant
            && (length < 20 || (src_is_virtual_or_constant && dst_virtual))
        {
            let setitem_opcode = if mode == mode_unicode {
                OpCode::Unicodesetitem
            } else {
                OpCode::Strsetitem
            };
            // vstring.py: `for index in range(actual_length)` — a
            // negative constant length runs zero iterations (the copy is a
            // no-op).
            for index in 0..length {
                // vstring.py: vresult = self.strgetitem(None, ...) —
                // const-folds a virtual/constant char or emits a STRGETITEM.
                let idx_box = Operand::const_in(Const::Int(src_start + index), &ctx.arena);
                let ch_ref = self
                    .strgetitem(opt, None, &src_ref_box, &idx_box, mode, ctx)
                    .0;
                let char_box = ctx.resolve_operand_operand(&ch_ref);
                if dst_virtual {
                    // vstring.py `_optimize_COPYSTRCONTENT`: `dst.strsetitem`
                    // per iteration, immediately after the read.
                    self.with_plain_info_mut(&dst_ref, ctx, |info| {
                        let dst_index = (dst_start as usize) + (index as usize);
                        if dst_index < info._chars.len() {
                            info._chars[dst_index] = Some(char_box);
                        }
                    });
                } else {
                    // copy_str_content: `new_op = ResOperation(
                    // mode.STRSETITEM, [op, ConstInt(index + dst_start),
                    // vresult])` then `string_optimizer.emit_extra(new_op)`.
                    let arg_dst_index =
                        Operand::const_in(Const::Int(dst_start + index), &ctx.arena);
                    let setitem = OpRc::new_in(
                        &ctx.arena,
                        Op::new(setitem_opcode, &[dst_ref.clone(), arg_dst_index, char_box]),
                    );
                    ctx.arena.adopt_op(&setitem);
                    self.last_emitted_removed.set(false);
                    ctx.emit_for_force_rc_with(opt, setitem);
                }
            }
            return OptimizationResult::Remove;
        }

        // vstring.py: fallback — emit via copy_str_content
        // which may still inline small constant-length copies.
        let ops_before = ctx.new_operations.len();
        copy_str_content_with(
            opt,
            ctx,
            &op.arg(0),
            &op.arg(1),
            &op.arg(2),
            &op.arg(3),
            &op.arg(4),
            mode,
            false, // need_next_offset=False
        );
        if opt.is_none() && ctx.new_operations.len() > ops_before {
            self.last_emitted_removed.set(false);
        }
        OptimizationResult::Remove
    }

    /// vstring.py `_int_sub`
    ///
    /// Constant-folding INT_SUB: folds sub-0 and const-const at the optimizer
    /// level. Non-constant subs emit an INT_SUB operation that is re-dispatched
    /// from `first_optimization` via `send_extra_operation`, so OptIntBounds —
    /// a pass before OptString — computes the result bound.
    fn int_sub(
        &self,
        optimizer: &mut Option<&mut Optimizer>,
        a: &Operand,
        b: &Operand,
        ctx: &mut OptContext,
    ) -> Operand {
        if let Some(vb) = ctx
            .resolve_operand_operand_opt(b)
            .and_then(|cb| cb.const_int())
        {
            if vb == 0 {
                return a.clone();
            }
            if let Some(va) = ctx
                .resolve_operand_operand_opt(a)
                .and_then(|cb| cb.const_int())
            {
                return Operand::const_in(Const::Int(va - vb), &ctx.arena);
            }
        }
        let arg_a = ctx.resolve_operand_operand(a);
        let arg_b = ctx.resolve_operand_operand(b);
        let op = majit_ir::OpRc::new_in(
            &ctx.arena,
            Op::new(OpCode::IntSub, &[arg_a.clone(), arg_b.clone()]),
        );
        ctx.arena.adopt_op(&op);
        // `optimizer.send_extra_operation` re-dispatches from `first_optimization`.
        send_extra_operation_from(optimizer, &op, ctx);
        Operand::from_bound_op(&op)
    }

    /// vstring.py optimize_CALL_I — dispatch oopspec calls to
    /// specialized handlers. Str* variants get `mode_string`, Uni* variants
    /// get `mode_unicode`, paralleling the RPython table walk via
    /// `_OS_offset_uni`.
    fn optimize_oopspec_call(
        &self,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        ei: &EffectInfo,
        opt: &mut Option<&mut Optimizer>,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        match ei.oopspecindex {
            OopSpecIndex::StrConcat => {
                self.opt_call_stroruni_str_concat(op, op_rc, mode_string, opt, ctx)
            }
            OopSpecIndex::StrSlice => {
                self.opt_call_stroruni_str_slice(op, op_rc, mode_string, opt, ctx)
            }
            OopSpecIndex::StrEqual => {
                self.opt_call_stroruni_str_equal(op, op_rc, mode_string, opt, ctx)
            }
            OopSpecIndex::StrCmp => {
                self.opt_call_stroruni_str_cmp(op, op_rc, mode_string, opt, ctx)
            }
            OopSpecIndex::UniConcat => {
                self.opt_call_stroruni_str_concat(op, op_rc, mode_unicode, opt, ctx)
            }
            OopSpecIndex::UniSlice => {
                self.opt_call_stroruni_str_slice(op, op_rc, mode_unicode, opt, ctx)
            }
            OopSpecIndex::UniEqual => {
                self.opt_call_stroruni_str_equal(op, op_rc, mode_unicode, opt, ctx)
            }
            OopSpecIndex::UniCmp => {
                self.opt_call_stroruni_str_cmp(op, op_rc, mode_unicode, opt, ctx)
            }
            OopSpecIndex::Str2Unicode => self.opt_call_str_str2unicode(op, op_rc, ctx),
            OopSpecIndex::ShrinkArray => self.opt_call_shrink_array(op, op_rc, opt, ctx),
            _ => OptimizationResult::PassOn,
        }
    }

    /// `vstring.py` `OptString.opt_call_str_STR2UNICODE` — constant-fold
    /// ASCII `str -> unicode` conversions (`rstr.py` `ll_str2unicode` raises
    /// `UnicodeDecodeError` for any byte > 127).
    fn opt_call_str_str2unicode(
        &self,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        if op.num_args() < 2 {
            return OptimizationResult::PassOn;
        }
        let arg1 = ctx.resolve_operand_operand(&op.arg(1));
        let Some(chars) = ctx
            .getptrinfo(&arg1)
            .and_then(|info| info.get_constant_string_spec(ctx, mode_string))
        else {
            return OptimizationResult::PassOn;
        };
        if !chars.iter().all(|&b| (0..=127).contains(&b)) {
            return OptimizationResult::PassOn;
        }
        let Some(gcref) = crate::history::get_const_ptr_for_unicode(&chars, ctx) else {
            return OptimizationResult::PassOn;
        };
        let b = Operand::from_bound_op(op_rc);
        ctx.make_constant_box(&b, Value::Ref(gcref));
        self.last_emitted_removed.set(true);
        OptimizationResult::Remove
    }

    /// vstring.py opt_call_stroruni_STR_CONCAT
    fn opt_call_stroruni_str_concat(
        &self,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        mode: u8,
        opt: &mut Option<&mut Optimizer>,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        let _ = opt;
        if op.num_args() >= 3 {
            // vstring.py:654-655: make_nonnull_str on each concat operand,
            // unconditionally. The resolved string boxes are the PtrInfo hosts.
            let vleft_box = ctx.resolve_operand_operand(&op.arg(1));
            let vright_box = ctx.resolve_operand_operand(&op.arg(2));
            ctx.make_nonnull_str(&vleft_box, mode);
            ctx.make_nonnull_str(&vright_box, mode);
            let b = Operand::from_bound_op(op_rc);
            ctx.set_ptr_info(
                &b,
                PtrInfo::Str(StrPtrInfo {
                    lenbound: None,
                    lgtop: None,
                    mode,
                    length: -1,
                    _is_virtual: true,
                    variant: VStringVariant::Concat(VStringConcatInfo {
                        vleft: vleft_box.clone(),
                        vright: vright_box.clone(),
                    }),
                    last_guard_pos: -1,
                    avpi: crate::optimizeopt::info::AbstractVirtualPtrInfo::new(),
                }),
            );
            // `vstring.py` `opt_call_stroruni_STR_CONCAT`: `self.last_emitted_operation = REMOVED`.
            self.last_emitted_removed.set(true);
            return OptimizationResult::Remove;
        }
        OptimizationResult::PassOn
    }

    /// vstring.py opt_call_stroruni_STR_SLICE
    fn opt_call_stroruni_str_slice(
        &self,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        mode: u8,
        opt: &mut Option<&mut Optimizer>,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        if op.num_args() >= 4 {
            // vstring.py:663: self.make_nonnull_str(op.getarg(1), mode)
            let mut s = ctx.resolve_operand_operand(&op.arg(1));
            ctx.make_nonnull_str(&s, mode);
            let mut start = ctx.resolve_operand_operand(&op.arg(2));
            let stop = ctx.resolve_operand_operand(&op.arg(3));
            let lgtop = self.int_sub(opt, &stop, &start, ctx);
            // vstring.py: `isinstance(vstr, VStringSliceInfo)` — no `is_virtual()`.
            if let Some(info) = self.get_slice_info(&s, ctx) {
                let source = info.s;
                let source_start = info.start;
                s = source;
                start = _int_add_with(opt, &source_start, &start, ctx);
            }
            // vstring.py: VStringSliceInfo.__init__ sets
            // self.lgtop = length on the inherited StrPtrInfo field.
            let b = Operand::from_bound_op(op_rc);
            ctx.set_ptr_info(
                &b,
                PtrInfo::Str(StrPtrInfo {
                    lenbound: None,
                    lgtop: Some(lgtop.clone()),
                    mode,
                    length: -1,
                    _is_virtual: true,
                    variant: VStringVariant::Slice(VStringSliceInfo {
                        s: s.clone(),
                        start,
                        lgtop,
                    }),
                    last_guard_pos: -1,
                    avpi: crate::optimizeopt::info::AbstractVirtualPtrInfo::new(),
                }),
            );
            // `vstring.py` `opt_call_stroruni_STR_SLICE`: set after reentrant
            // `int_sub` / `_int_add_with` so extra ops cannot clear it.
            self.last_emitted_removed.set(true);
            return OptimizationResult::Remove;
        }
        OptimizationResult::PassOn
    }

    /// vstring.py opt_call_stroruni_STR_EQUAL
    fn opt_call_stroruni_str_equal(
        &self,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        mode: u8,
        opt: &mut Option<&mut Optimizer>,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        if op.num_args() < 3 {
            return OptimizationResult::PassOn;
        }
        // vstring.py OptString.opt_call_stroruni_STR_EQUAL
        let arg1 = ctx.resolve_operand_operand(&op.arg(1));
        let arg2 = ctx.resolve_operand_operand(&op.arg(2));
        let i1 = ctx.getptrinfo(&arg1).is_some();
        let i2 = ctx.getptrinfo(&arg2).is_some();
        // vstring.py: l1box = i1.getstrlen(arg1, self, mode)
        let l1box = if i1 {
            self.getstrlen_with(opt, &arg1, mode, ctx)
        } else {
            None
        };
        let l2box = if i2 {
            self.getstrlen_with(opt, &arg2, mode, ctx)
        } else {
            None
        };
        // vstring.py OptString.opt_call_stroruni_STR_EQUAL: isinstance(ConstInt) + different values
        if let (Some(l1), Some(l2)) = (&l1box, &l2box) {
            let l1c = l1.const_int();
            let l2c = l2.const_int();
            if let (Some(v1), Some(v2)) = (l1c, l2c)
                && v1 != v2
            {
                let b = Operand::from_bound_op(op_rc);
                ctx.make_constant_box(&b, Value::Int(0));
                return OptimizationResult::Remove;
            }
        }
        // vstring.py: handle_str_equal_level1 both directions
        if let Some(result) = self.handle_str_equal_level1(&arg1, &arg2, op, op_rc, mode, opt, ctx)
        {
            return result;
        }
        if let Some(result) = self.handle_str_equal_level1(&arg2, &arg1, op, op_rc, mode, opt, ctx)
        {
            return result;
        }
        // vstring.py: handle_str_equal_level2 both directions, each
        // passing the strlen box of its second argument computed above.
        if let Some(result) =
            self.handle_str_equal_level2(&arg1, &arg2, l2box.as_ref(), op, mode, opt, ctx)
        {
            return result;
        }
        if let Some(result) =
            self.handle_str_equal_level2(&arg2, &arg1, l1box.as_ref(), op, mode, opt, ctx)
        {
            return result;
        }
        // vstring.py OptString.opt_call_stroruni_STR_EQUAL: nonnull fallback with same_box check
        let a_nonnull = i1 && self.is_known_nonnull(&arg1, ctx);
        let b_nonnull = i2 && self.is_known_nonnull(&arg2, ctx);
        if a_nonnull && b_nonnull {
            // `opt_call_stroruni_STR_EQUAL`: l1box.same_box(l2box), compared on the
            // `get_box_replacement` of each length box.
            let same_len = matches!((&l1box, &l2box), (Some(a), Some(b))
                if a.get_box_replacement(false).same_box(&b.get_box_replacement(false)));
            let oopspec = if same_len {
                OopSpecIndex::StreqLengthok
            } else {
                OopSpecIndex::StreqNonnull
            };
            if let Some(result) =
                self.generate_modified_call(oopspec, &[arg1.clone(), arg2.clone()], op, mode, ctx)
            {
                return result;
            }
        }
        OptimizationResult::PassOn
    }

    /// vstring.py handle_str_equal_level1
    fn handle_str_equal_level1(
        &self,
        arg1: &Operand,
        arg2: &Operand,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        mode: u8,
        opt: &mut Option<&mut Optimizer>,
        ctx: &mut OptContext,
    ) -> Option<OptimizationResult> {
        // vstring.py: l2box = i2.getstrlen(arg2, self, mode)
        let i2 = ctx.getptrinfo(arg2).is_some();
        let l2box = if i2 {
            self.getstrlen_with(opt, arg2, mode, ctx)
        } else {
            None
        };
        let l2_const = l2box.and_then(|r| r.const_int());
        // vstring.py OptString.handle_str_equal_level1: isinstance(l2box, ConstInt) checks
        if let Some(l2val) = l2_const {
            if l2val == 0 {
                // vstring.py OptString.handle_str_equal_level1: len-0 check
                if self.is_known_nonnull(arg1, ctx) {
                    // vstring.py OptString.handle_str_equal_level1: self.make_nonnull_str(arg1, mode)
                    ctx.make_nonnull_str(arg1, mode);
                    // vstring.py: lengthbox = i1.getstrlen(arg1, self, mode)
                    if let Some(arg_len) = self.getstrlen_with(opt, arg1, mode, ctx) {
                        let arg_zero = Operand::const_in(Const::Int(0), &ctx.arena);
                        let eq_op = Op::new(OpCode::IntEq, &[arg_len.clone(), arg_zero.clone()]);
                        eq_op.pos().set(op.pos().get());
                        // vstring.py OptString.handle_str_equal_level1: replace_op_with(INT_EQ, [len, 0]) then
                        // seo(op) = send_extra_operation(op, opt=None) restarts from
                        // first_optimization. Restart, not a final Emit.
                        return Some(OptimizationResult::Restart(eq_op));
                    }
                }
            }
            if l2val == 1 {
                // vstring.py: l1box = i1.getstrlen(arg1, self, mode)
                let i1 = ctx.getptrinfo(arg1).is_some();
                let l1box = if i1 {
                    self.getstrlen_with(opt, arg1, mode, ctx)
                } else {
                    None
                };
                let l1_const = l1box.and_then(|r| r.const_int());
                if l1_const == Some(1) {
                    // vstring.py OptString.handle_str_equal_level1: both length 1 → compare chars. Each
                    // strgetitem either folds a virtual/const char or emits a
                    // STRGETITEM, so both operands are always available.
                    let zero = Operand::const_in(Const::Int(0), &ctx.arena);
                    let arg_ch1 = self.strgetitem(opt, None, arg1, &zero, mode, ctx).0;
                    let arg_ch2 = self.strgetitem(opt, None, arg2, &zero, mode, ctx).0;
                    let eq_op = Op::new(OpCode::IntEq, &[arg_ch1.clone(), arg_ch2.clone()]);
                    eq_op.pos().set(op.pos().get());
                    // vstring.py OptString.handle_str_equal_level1: replace_op_with(INT_EQ, [c1, c2]) then
                    // seo(op) = send_extra_operation(op, opt=None) restarts from
                    // first_optimization. Restart, not a final Emit.
                    return Some(OptimizationResult::Restart(eq_op));
                }
                // vstring.py handle_str_equal_level1:
                // `isinstance(i1, VStringSliceInfo)` — no `is_virtual()`.
                if let Some(info) = self.get_slice_info(arg1, ctx) {
                    let source = info.s.clone();
                    let start = info.start.clone();
                    let length = info.lgtop.clone();
                    let zero = Operand::const_in(Const::Int(0), &ctx.arena);
                    let vchar = self.strgetitem(opt, None, arg2, &zero, mode, ctx).0;
                    return self.generate_modified_call(
                        OopSpecIndex::StreqSliceChar,
                        &[source, start, length, vchar],
                        op,
                        mode,
                        ctx,
                    );
                }
            }
        }
        // vstring.py:776-787: arg2 is null
        if self.is_known_null(arg2, ctx) {
            if self.is_known_nonnull(arg1, ctx) {
                let b = Operand::from_bound_op(op_rc);
                ctx.make_constant_box(&b, Value::Int(0));
                return Some(OptimizationResult::Remove);
            }
            if self.is_known_null(arg1, ctx) {
                let b = Operand::from_bound_op(op_rc);
                ctx.make_constant_box(&b, Value::Int(1));
                return Some(OptimizationResult::Remove);
            }
            // vstring.py:784: PTR_EQ against CONST_NULL (ref-null, not int-zero)
            let arg_null = Operand::const_in(Const::from_gcref(majit_ir::GcRef::NULL), &ctx.arena);
            let eq_op = Op::new(OpCode::PtrEq, &[arg1.clone(), arg_null]);
            eq_op.pos().set(op.pos().get());
            // vstring.py:785-786: replace_op_with(PTR_EQ, ...) then self.emit(op)
            // (Optimization.emit) — the op flows on to the passes after OptString.
            // pyre's Replace continues current_op through the rest of the chain.
            return Some(OptimizationResult::Replace(eq_op));
        }
        None
    }

    /// vstring.py handle_str_equal_level2 — `l2box` is the strlen
    /// box of `arg2`, computed once by the caller (vstring.py) and
    /// threaded through, never recomputed here.
    fn handle_str_equal_level2(
        &self,
        arg1: &Operand,
        arg2: &Operand,
        l2box: Option<&Operand>,
        op: &Op,
        mode: u8,
        opt: &mut Option<&mut Optimizer>,
        ctx: &mut OptContext,
    ) -> Option<OptimizationResult> {
        // vstring.py:792-805: if l2box: l2info = self.getintbound(l2box)
        if let Some(l2ref) = l2box {
            let l2info = {
                let b = ctx.resolve_operand_operand(l2ref);
                ctx.getintbound_handle(&b).borrow().clone()
            };
            if l2info.is_constant() && l2info.get_constant_int() == 1 {
                // vstring.py: vchar = self.strgetitem(None, arg2, CONST_0, mode)
                let zero = Operand::const_in(Const::Int(0), &ctx.arena);
                let vchar = self.strgetitem(opt, None, arg2, &zero, mode, ctx).0;
                // vstring.py:800-804
                let oopspec = if self.is_known_nonnull(arg1, ctx) {
                    OopSpecIndex::StreqNonnullChar
                } else {
                    OopSpecIndex::StreqChecknullChar
                };
                return self.generate_modified_call(oopspec, &[arg1.clone(), vchar], op, mode, ctx);
            }
        }
        // vstring.py handle_str_equal_level2:
        // `isinstance(i1, VStringSliceInfo) and i1.is_virtual()`
        if let Some(info) = self.get_virtual_slice_info(arg1, ctx) {
            let source = info.s.clone();
            let start = info.start.clone();
            let length = info.lgtop.clone();
            let oopspec = if self.is_known_nonnull(arg2, ctx) {
                OopSpecIndex::StreqSliceNonnull
            } else {
                OopSpecIndex::StreqSliceChecknull
            };
            return self.generate_modified_call(
                oopspec,
                &[source, start, length, arg2.clone()],
                op,
                mode,
                ctx,
            );
        }
        None
    }

    /// vstring.py `i2 and i2.is_null()` — uses getptrinfo which
    /// synthesizes ConstPtrInfo for constant refs.
    fn is_known_null(&self, op: &Operand, ctx: &OptContext) -> bool {
        if let Some(info) = ctx.getptrinfo(op) {
            return info.is_null();
        }
        false
    }

    /// vstring.py:777,800,808 `i1 and i1.is_nonnull()` — uses getptrinfo
    /// which synthesizes ConstPtrInfo for constant refs.
    fn is_known_nonnull(&self, op: &Operand, ctx: &OptContext) -> bool {
        if let Some(info) = ctx.getptrinfo(op) {
            return info.is_nonnull() || info.is_virtual();
        }
        false
    }

    /// vstring.py `oopspecindex += mode.OS_offset`.
    /// `mode_string.OS_offset` is 0; `mode_unicode.OS_offset` is
    /// `EffectInfo._OS_offset_uni`.
    fn oopspec_plus_mode_os_offset(oopspec: OopSpecIndex, mode: u8) -> OopSpecIndex {
        if mode == 0 {
            return oopspec;
        }
        let mapped = match oopspec {
            OopSpecIndex::StreqSliceChecknull => OopSpecIndex::UnieqSliceChecknull,
            OopSpecIndex::StreqSliceNonnull => OopSpecIndex::UnieqSliceNonnull,
            OopSpecIndex::StreqSliceChar => OopSpecIndex::UnieqSliceChar,
            OopSpecIndex::StreqNonnull => OopSpecIndex::UnieqNonnull,
            OopSpecIndex::StreqNonnullChar => OopSpecIndex::UnieqNonnullChar,
            OopSpecIndex::StreqChecknullChar => OopSpecIndex::UnieqChecknullChar,
            OopSpecIndex::StreqLengthok => OopSpecIndex::UnieqLengthok,
            other => return other,
        };
        debug_assert_eq!(mapped as u16, oopspec as u16 + EffectInfo::_OS_OFFSET_UNI);
        mapped
    }

    /// vstring.py generate_modified_call
    ///
    /// Look up the calldescr and func_ptr for the given oopspec in the
    /// CallInfoCollection, and emit a CALL_I with those args.
    fn generate_modified_call(
        &self,
        oopspec: OopSpecIndex,
        args: &[Operand],
        result_op: &Op,
        mode: u8,
        ctx: &mut OptContext,
    ) -> Option<OptimizationResult> {
        // vstring.py: oopspecindex += mode.OS_offset
        let oopspec = Self::oopspec_plus_mode_os_offset(oopspec, mode);
        // Clone Arc to avoid borrow conflict with ctx
        let cic = ctx.callinfocollection.clone()?;
        // vstring.py: calldescr, func = cic.callinfo_for_oopspec(oopspecindex)
        // — a missing oopspec yields (None, 0). PyPy then builds CALL_I with
        // descr=calldescr (possibly None). Op.descr is `Option<DescrRef>`, so
        // encode the None-descr CALL directly instead of bailing.
        let (calldescr, func_addr) = cic.callinfo_for_oopspec(oopspec);
        // `generate_modified_call`: `[ConstInt(func)] + args`
        let mut call_args_operand: Vec<Operand> = Vec::with_capacity(args.len() + 1);
        let func_box = Operand::const_in(Const::Int(func_addr as i64), &ctx.arena);
        call_args_operand.push(func_box);
        call_args_operand.extend(args.iter().cloned());
        // vstring.py:854: replace_op_with(result, rop.CALL_I, [...], descr=calldescr)
        let call_op = match calldescr {
            Some(d) => Op::with_descr(OpCode::CallI, &call_args_operand, d.clone()),
            None => Op::new(OpCode::CallI, &call_args_operand),
        };
        call_op.pos().set(result_op.pos().get());
        // vstring.py:857: return self.emit(op) (Optimization.emit) — the CALL_I
        // flows on to the passes after OptString (OptPure/OptHeap), not a final
        // emit. pyre's Replace re-runs current_op through the rest of the chain.
        Some(OptimizationResult::Replace(call_op))
    }

    /// vstring.py opt_call_stroruni_STR_CMP
    fn opt_call_stroruni_str_cmp(
        &self,
        op: &Op,
        _op_rc: &majit_ir::OpRc,
        mode: u8,
        opt: &mut Option<&mut Optimizer>,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        if op.num_args() < 3 {
            return OptimizationResult::PassOn;
        }
        // vstring.py OptString.opt_call_stroruni_str_cmp: bail out if either info is missing
        let i1 = ctx
            .getptrinfo(&op.arg(1).get_box_replacement(false))
            .is_some();
        let i2 = ctx
            .getptrinfo(&op.arg(2).get_box_replacement(false))
            .is_some();
        if !i1 || !i2 {
            return OptimizationResult::PassOn;
        }
        // vstring.py: l1box = i1.getstrlen(arg1, self, mode)
        let l1c = self
            .getstrlen_with(opt, &op.arg(1), mode, ctx)
            .and_then(|b| b.const_int());
        let l2c = self
            .getstrlen_with(opt, &op.arg(2), mode, ctx)
            .and_then(|b| b.const_int());
        // vstring.py OptString.opt_call_stroruni_str_cmp: isinstance(ConstInt) and both == 1
        if l1c == Some(1) && l2c == Some(1) {
            // vstring.py OptString.opt_call_stroruni_str_cmp: comparing two single chars. `replace_op_with`
            // rewrites the original op into INT_SUB(char1, char2) preserving its
            // result box, then `seo = send_extra_operation; seo(op)` re-dispatches
            // it. `seo`'s default `opt=None` (optimizer.py) restarts from
            // first_optimization, so the INT_SUB runs the whole pass chain — not
            // a final Emit, which would skip every subsequent pass. Mirror that
            // with a new op whose pos is the original result position
            // (replace_op_with) and a Restart result (send_extra_operation).
            let zero = Operand::const_in(Const::Int(0), &ctx.arena);
            let arg_char1 = self.strgetitem(opt, None, &op.arg(1), &zero, mode, ctx).0;
            let arg_char2 = self.strgetitem(opt, None, &op.arg(2), &zero, mode, ctx).0;
            let sub_op = Op::new(OpCode::IntSub, &[arg_char1.clone(), arg_char2.clone()]);
            sub_op.pos().set(op.pos().get());
            return OptimizationResult::Restart(sub_op);
        }
        OptimizationResult::PassOn
    }

    /// vstring.py VStringPlainInfo.shrink
    ///
    /// ```text
    /// def shrink(self, length):
    ///     assert length >= 0
    ///     self.length = length
    ///     del self._chars[length:]
    /// ```
    ///
    fn vstring_plain_shrink(sinfo: &mut StrPtrInfo, length: usize) {
        sinfo.length = length as i32;
        if let VStringVariant::Plain(info) = &mut sinfo.variant {
            info._chars.truncate(length);
        }
    }

    /// vstring.py opt_call_SHRINK_ARRAY
    ///
    /// ```text
    /// def opt_call_SHRINK_ARRAY(self, op):
    ///     i1 = getptrinfo(op.getarg(1))
    ///     i2 = self.getintbound(op.getarg(2))
    ///     # If the index is constant, if the argument is virtual (we only
    ///     # support VStringPlainValue for now) we can optimize away the call.
    ///     if (i2 and i2.is_constant() and i1 and i1.is_virtual() and
    ///         isinstance(i1, VStringPlainInfo)):
    ///         length = i2.get_constant_int()
    ///         i1.shrink(length)
    ///         self.last_emitted_operation = REMOVED
    ///         self.make_equal_to(op, op.getarg(1))
    ///         return True
    ///     return False
    /// ```
    fn opt_call_shrink_array(
        &self,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        opt: &mut Option<&mut Optimizer>,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        let _ = opt;
        if op.num_args() >= 3 {
            let arg1_box = ctx.resolve_operand_operand_opt(&op.arg(1));
            let length = ctx
                .resolve_operand_operand_opt(&op.arg(2))
                .and_then(|b| ctx.get_constant_int_box(&b));
            // vstring.py: i2.is_constant() && i1.is_virtual() &&
            // isinstance(i1, VStringPlainInfo)
            if let Some(length) = length {
                let did_shrink = arg1_box
                    .as_ref()
                    .and_then(|b| {
                        ctx.with_ptr_info_mut(b, |info| {
                            if let PtrInfo::Str(sinfo) = info
                                && sinfo.is_virtual()
                                && matches!(sinfo.variant, VStringVariant::Plain(_))
                            {
                                // vstring.py: i1.shrink(length)
                                Self::vstring_plain_shrink(sinfo, length as usize);
                                return true;
                            }
                            false
                        })
                    })
                    .unwrap_or(false);
                if did_shrink {
                    // `vstring.py` `opt_call_SHRINK_ARRAY`: `self.last_emitted_operation = REMOVED`.
                    self.last_emitted_removed.set(true);
                    let b_old = Operand::from_bound_op(op_rc);
                    let b_arg1 = arg1_box.expect("body-namespace OpRef must have an operand slot");
                    ctx.make_equal_to(&b_old, &b_arg1);
                    return OptimizationResult::Remove;
                }
            }
        }
        OptimizationResult::PassOn
    }
}

impl Default for OptString {
    fn default() -> Self {
        Self::new()
    }
}

impl OptString {
    fn propagate_inner(
        &self,
        opt: &mut Option<&mut Optimizer>,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        match op.opcode {
            // vstring.py optimize_NEWSTR / optimize_NEWUNICODE:
            // both dispatch to _optimize_NEWSTR(op, mode).
            OpCode::Newstr => self._optimize_newstr(op, op_rc, mode_string, ctx),
            OpCode::Newunicode => self._optimize_newstr(op, op_rc, mode_unicode, ctx),
            OpCode::Strsetitem => self.optimize_strsetitem(op, opt, ctx),
            OpCode::Strgetitem => self.optimize_strgetitem(op, op_rc, mode_string, opt, ctx),
            OpCode::Strlen => self.optimize_strlen(op, op_rc, opt, ctx),
            OpCode::Copystrcontent => self.optimize_copystrcontent(opt, op, mode_string, ctx),

            // vstring.py: Unicode operations — same logic as string ops
            // but with unicode-specific opcodes.
            OpCode::Unicodesetitem => self.optimize_strsetitem(op, opt, ctx),
            OpCode::Unicodegetitem => self.optimize_strgetitem(op, op_rc, mode_unicode, opt, ctx),
            OpCode::Unicodelen => self.optimize_strlen(op, op_rc, opt, ctx),
            OpCode::Copyunicodecontent => self.optimize_copystrcontent(opt, op, mode_unicode, ctx),

            // `vstring.py` `OptString.optimize_STRHASH` / `optimize_UNICODEHASH`.
            OpCode::Strhash => self.optimize_strhash(op, op_rc, mode_string, ctx),
            OpCode::Unicodehash => self.optimize_strhash(op, op_rc, mode_unicode, ctx),

            // `vstring.py` `OptString.optimize_GUARD_NO_EXCEPTION`: if the
            // last emitted operation was a removed string oopspec call, skip
            // the trailing guard.
            OpCode::GuardNoException => {
                if self.last_emitted_removed.get() {
                    return OptimizationResult::Remove;
                }
                OptimizationResult::PassOn
            }

            // vstring.py: oopspec call handlers for string operations.
            // STR_CONCAT, STR_SLICE, STR_EQUAL are dispatched by OopSpecIndex
            // on CALL_* ops. For now, check if the call is a string oopspec.
            // vstring.py:621-627: optimize_CALL_R/F/N + optimize_CALL_PURE_*
            // are all aliased to optimize_CALL_I.
            OpCode::CallI
            | OpCode::CallR
            | OpCode::CallF
            | OpCode::CallN
            | OpCode::CallPureI
            | OpCode::CallPureR
            | OpCode::CallPureF
            | OpCode::CallPureN => {
                let __descr_arc_descr = op.getdescr();
                if let Some(descr) = __descr_arc_descr.as_ref()
                    && let Some(cd) = descr.as_call_descr()
                {
                    let ei = cd.get_extra_info();
                    if ei.has_oopspec() {
                        return self.optimize_oopspec_call(op, op_rc, ei, opt, ctx);
                    }
                }
                OptimizationResult::PassOn
            }

            // `vstring.py` `dispatch_opt` default is `emit`; forcing belongs to
            // `OptEarlyForce` / `Optimizer._emit_operation`.
            _ => OptimizationResult::PassOn,
        }
    }
}

impl Optimization for OptString {
    fn propagate_forward(
        &self,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        opt: &mut Option<&mut Optimizer>,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        let result = self.propagate_inner(opt, op, op_rc, ctx);
        // `optimizer.py` `Optimization.emit` sets `self.last_emitted_operation = op`.
        // Removals leave the flag as the arm set it (matching `vstring.py`, where
        // only `opt_call_stroruni_STR_CONCAT`, `opt_call_stroruni_STR_SLICE`, and
        // `opt_call_SHRINK_ARRAY` mark `REMOVED`). `Restart` also leaves it
        // untouched: `vstring.py` `handle_str_equal_level1` and
        // `opt_call_stroruni_STR_CMP` call `send_extra_operation`, which only
        // updates `OptString`'s marker if the restarted op reaches `OptString`
        // and emits there.
        if matches!(
            result,
            OptimizationResult::PassOn
                | OptimizationResult::Emit(_)
                | OptimizationResult::Replace(_)
        ) {
            self.last_emitted_removed.set(false);
        }
        result
    }

    fn have_postprocess(&self) -> bool {
        true
    }

    fn have_postprocess_op(&self, opcode: OpCode) -> bool {
        matches!(opcode, OpCode::Newstr | OpCode::Newunicode)
    }

    fn note_emit_extra(&self, _op: &OpRc) {
        self.last_emitted_removed.set(false);
    }

    fn propagate_postprocess(&self, op: &Op, op_rc: &OpRc, ctx: &mut OptContext) {
        // `vstring.py` `OptString.postprocess_NEWSTR` / `postprocess_NEWUNICODE`:
        // `self.pure_from_args1(mode.STRLEN, op, op.getarg(0))`
        let strlen_opcode = match op.opcode {
            OpCode::Newstr => OpCode::Strlen,
            OpCode::Newunicode => OpCode::Unicodelen,
            _ => return,
        };
        let result = Operand::from_bound_op(op_rc);
        ctx.register_pure_from_args1(strlen_opcode, &result, op.arg_ref(0));
    }

    fn setup(&self) {
        self.last_emitted_removed.set(false);
    }

    fn name(&self) -> &'static str {
        "string"
    }
}

#[cfg(test)]
mod tests {
    //! Upstream parity anchor: `rpython/jit/metainterp/test/test_string.py`
    //! for string-builder and copy-content behavior, plus
    //! `rpython/jit/metainterp/optimizeopt/vstring.py`.
    //!
    //! Tests that focus on `IntBound`-only constants, `lgtop` caching identity,
    //! or partial-pass behavior are original Rust regressions for helper paths
    //! that upstream usually exercises only through larger optimizer tests.

    use super::*;
    use crate::history::test_support::rooted_resop_operand;
    use crate::optimizeopt::info::{
        PtrInfo, StrPtrInfo, VStringConcatInfo, VStringPlainInfo, VStringSliceInfo, VStringVariant,
    };
    use crate::optimizeopt::optimizer::Optimizer;
    use majit_ir::{OpRef, Type};
    use std::rc::Rc;

    /// Bound drop-in for `from_opref(OpRef::int_op(n))` at an op-argument site:
    /// a rooted synthetic Int ResOp producer (sheds to `Operand::Op`, not the
    /// position-only `Operand::Box`) whose `to_opref()` stays `int_op(n)`, so
    /// the constant-map / PtrInfo keys this trace seeds by absolute position
    /// still resolve. The OptString driver runs that single pass and resolves
    /// args by position, so the detached synthetic never diverges.
    fn iop(n: u32) -> Operand {
        rooted_resop_operand(Type::Int, n)
    }

    /// Bound drop-in for `from_opref(OpRef::ref_op(n))` at an op-argument site.
    fn rop(n: u32) -> Operand {
        rooted_resop_operand(Type::Ref, n)
    }

    /// Assign sequential positions to ops and pre-seed constants in OptContext.
    fn assign_positions(ops: &mut [Op]) {
        for (i, op) in ops.iter_mut().enumerate() {
            op.pos().set(OpRef::op_typed(i as u32, op.type_));
        }
    }

    /// Run the OptString pass on a list of ops, with given pre-seeded constants.
    /// Keeps `ctx` so a test can read virtual chars after the walk. The wrapped
    /// ops are the bound result boxes the walk mutated (`from_bound_op`).
    fn run_string_pass(ops: &[Op], constants: &[(u32, i64)]) -> (OptString, OptContext, Vec<OpRc>) {
        let mut opt = Optimizer::new();
        opt.add_pass(Box::new(OptString::new()));

        // Constants are Const operands in the args (oparser `ConstInt`), not a
        // SameAs stand-in registered at the same position as a rooted operand.
        let mut owned: Vec<Op> = ops.to_vec();
        for op in &mut owned {
            for i in 0..op.num_args() {
                let r = op.arg(i).to_opref();
                if let Some(val) = constants
                    .iter()
                    .find_map(|&(idx, val)| (r == OpRef::int_op(idx)).then_some(val))
                {
                    op.setarg(i, Operand::const_from_value_in(Value::Int(val), &opt.arena));
                }
            }
        }

        // One object per position: a producer's result box is what later args
        // at that position carry, and a leaf keeps the first operand seen.
        let mut wrapped: Vec<OpRc> = Vec::with_capacity(owned.len());
        let mut leaves: Vec<Operand> = Vec::new();
        for op in &owned {
            let rc = OpRc::new(op.clone());
            for i in 0..rc.num_args() {
                let arg = rc.arg(i);
                if arg.is_constant() || arg.is_none() {
                    continue;
                }
                let opref = arg.to_opref();
                if let Some(prod) = wrapped.iter().rev().find(|p| {
                    let pos = p.pos().get();
                    pos == opref && p.opcode.result_type() != Type::Void
                }) {
                    rc.setarg(i, Operand::from_bound_op(prod));
                    continue;
                }
                if let Some(leaf) = leaves.iter().find(|leaf| leaf.to_opref() == opref) {
                    rc.setarg(i, leaf.clone());
                    continue;
                }
                leaves.push(arg);
            }
            wrapped.push(rc);
        }

        // Seed reserve_pos above any trace op.pos so that force_virtual's
        // synthesized ops don't collide with the original trace positions —
        // the same start_next_pos `optimize_with_constants_and_inputs` uses.
        let max_pos = wrapped
            .iter()
            .map(|op| op.pos().get())
            .filter(|op| !op.is_none() && !op.is_constant())
            .map(|op| op.raw())
            .max()
            .unwrap_or(0);
        let start_next_pos = (max_pos + 1).max(wrapped.len() as u32);
        let mut ctx =
            OptContext::with_num_inputs_and_start_pos(wrapped.len(), 0, 0, start_next_pos);
        ctx.arena = Rc::clone(&opt.arena);

        let pass = OptString::new();
        pass.setup();

        for rc in &wrapped {
            // optimizer.py setarg loop. Resolve on this OpRc so the registered
            // producer and the args are the same object.
            for i in 0..rc.num_args() {
                let resolved = ctx.resolve_operand_operand(&rc.arg(i));
                rc.setarg(i, resolved);
            }
            match pass.propagate_forward(rc, rc, &mut None, &mut ctx) {
                OptimizationResult::Emit(emitted) => {
                    for i in 0..emitted.num_args() {
                        let forced = ctx.force_box_inline(&emitted.arg(i));
                        emitted.setarg(i, forced);
                    }
                    ctx.emit(emitted);
                }
                OptimizationResult::Replace(replaced) | OptimizationResult::Restart(replaced) => {
                    for i in 0..replaced.num_args() {
                        let forced = ctx.force_box_inline(&replaced.arg(i));
                        replaced.setarg(i, forced);
                    }
                    ctx.emit(replaced);
                }
                OptimizationResult::Remove => {
                    // Op removed, nothing emitted.
                }
                OptimizationResult::PassOn => {
                    // Mirror `Optimizer::emit_operation_inner`: forcing belongs
                    // to `OptEarlyForce` / emission, not `OptString`.
                    for i in 0..rc.num_args() {
                        let forced = ctx.force_box_inline(&rc.arg(i));
                        rc.setarg(i, forced);
                    }
                    ctx.emit_rc(rc.clone());
                }
                OptimizationResult::InvalidLoop(_) => {
                    panic!("unexpected InvalidLoop in test");
                }
            }
        }

        pass.flush(&mut None, &mut ctx);
        (pass, ctx, wrapped)
    }

    fn run_with_constants(ops: &[Op], constants: &[(u32, i64)]) -> Vec<Op> {
        let (_pass, ctx, _wrapped) = run_string_pass(ops, constants);
        ctx.new_operations
            .into_iter()
            .map(|rc| (*rc).clone())
            .collect()
    }

    fn set_vstring_plain(ctx: &mut OptContext, host: &Operand, chars: Vec<Option<Operand>>) {
        let length = chars.len() as i32;
        ctx.set_ptr_info(
            host,
            PtrInfo::Str(StrPtrInfo {
                lenbound: None,
                lgtop: None,
                mode: 0,
                length,
                _is_virtual: true,
                variant: VStringVariant::Plain(VStringPlainInfo { _chars: chars }),
                last_guard_pos: -1,
                avpi: crate::optimizeopt::info::AbstractVirtualPtrInfo::new(),
            }),
        );
    }

    fn set_vstring_concat(ctx: &mut OptContext, host: &Operand, vleft: Operand, vright: Operand) {
        ctx.set_ptr_info(
            host,
            PtrInfo::Str(StrPtrInfo {
                lenbound: None,
                lgtop: None,
                mode: 0,
                length: -1,
                _is_virtual: true,
                variant: VStringVariant::Concat(VStringConcatInfo { vleft, vright }),
                last_guard_pos: -1,
                avpi: crate::optimizeopt::info::AbstractVirtualPtrInfo::new(),
            }),
        );
    }

    fn set_vstring_slice(
        ctx: &mut OptContext,
        host: &Operand,
        s: Operand,
        start: Operand,
        lgtop: Operand,
    ) {
        ctx.set_ptr_info(
            host,
            PtrInfo::Str(StrPtrInfo {
                lenbound: None,
                lgtop: Some(lgtop.clone()), // vstring.py VStringSliceInfo.__init__ self.lgtop = length
                mode: 0,
                length: -1,
                _is_virtual: true,
                variant: VStringVariant::Slice(VStringSliceInfo { s, start, lgtop }),
                last_guard_pos: -1,
                avpi: crate::optimizeopt::info::AbstractVirtualPtrInfo::new(),
            }),
        );
    }

    // ── Test 1: STRGETITEM on virtual string returns tracked character ──

    #[test]
    fn test_strgetitem_virtual_plain() {
        // Setup:
        //   i100 = const 3   (length)
        //   i101 = const 0   (index 0)
        //   i102 = const 1   (index 1)
        //   i200 = <some char value for index 0>
        //   i201 = <some char value for index 1>
        //
        // Trace:
        //   p0 = newstr(i100)         -> virtual, removed
        //   _  = strsetitem(p0, i101, i200)  -> stored in virtual, removed
        //   _  = strsetitem(p0, i102, i201)  -> stored in virtual, removed
        //   i3 = strgetitem(p0, i101) -> should resolve to i200, removed

        let mut ops = vec![
            Op::new(OpCode::Newstr, &[iop(100)]), // op 0: p0 = newstr(3)
            Op::new(OpCode::Strsetitem, &[rop(0), iop(101), iop(200)]), // op 1
            Op::new(OpCode::Strsetitem, &[rop(0), iop(102), iop(201)]), // op 2
            Op::new(OpCode::Strgetitem, &[rop(0), iop(101)]), // op 3: get char at 0
        ];
        assign_positions(&mut ops);

        let constants = vec![
            (100, 3), // length = 3
            (101, 0), // index 0
            (102, 1), // index 1
        ];

        let result = run_with_constants(&ops, &constants);

        // All ops should be removed (string is fully virtual).
        assert!(
            result.is_empty(),
            "Expected all ops removed, got {} ops: {:?}",
            result.len(),
            result.iter().map(|o| o.opcode).collect::<Vec<_>>()
        );
    }

    // ── Test 2: STRLEN on virtual string returns constant ──

    #[test]
    fn test_strlen_virtual() {
        // p0 = newstr(5)
        // i1 = strlen(p0) -> should be constant 5
        let mut ops = vec![
            Op::new(OpCode::Newstr, &[iop(100)]), // op 0
            Op::new(OpCode::Strlen, &[rop(0)]),   // op 1
        ];
        assign_positions(&mut ops);

        let constants = vec![(100, 5)];

        let result = run_with_constants(&ops, &constants);

        // Both ops removed: newstr virtualized, strlen resolved to constant.
        assert!(
            result.is_empty(),
            "Expected empty result, got {} ops: {:?}",
            result.len(),
            result.iter().map(|o| o.opcode).collect::<Vec<_>>()
        );
    }

    // ── Test 3: Virtual string that escapes -> forced ──

    #[test]
    fn test_force_virtual_on_escape() {
        // p0 = newstr(2)
        // strsetitem(p0, 0, c0)
        // strsetitem(p0, 1, c1)
        // call_n(p0)     -> forces the string
        let mut ops = vec![
            Op::new(OpCode::Newstr, &[iop(100)]), // op 0
            Op::new(OpCode::Strsetitem, &[rop(0), iop(101), iop(200)]), // op 1
            Op::new(OpCode::Strsetitem, &[rop(0), iop(102), iop(201)]), // op 2
            Op::new(OpCode::CallN, &[rop(0)]),    // op 3: forces
        ];
        assign_positions(&mut ops);

        let constants = vec![(100, 2), (101, 0), (102, 1)];

        let result = run_with_constants(&ops, &constants);

        // After forcing, we expect:
        // - SameAsI (constant 2 for length)
        // - Newstr
        // - SameAsI (constant 0), Strsetitem (char at 0)
        // - SameAsI (constant 1), Strsetitem (char at 1)
        // - CallN (with forwarded ref to the new Newstr)
        //
        // The exact count depends on how many constant-int SameAsI ops are emitted.
        // Key check: there should be a Newstr, Strsetitem ops, and the call.

        let newstr_count = result.iter().filter(|o| o.opcode == OpCode::Newstr).count();
        let setitem_count = result
            .iter()
            .filter(|o| o.opcode == OpCode::Strsetitem)
            .count();
        let call_count = result.iter().filter(|o| o.opcode == OpCode::CallN).count();

        assert_eq!(newstr_count, 1, "Should have 1 Newstr after forcing");
        assert_eq!(setitem_count, 2, "Should have 2 Strsetitem after forcing");
        assert_eq!(call_count, 1, "Should have 1 CallN");
    }

    // ── Test 4: Concat virtual string length ──

    #[test]
    fn test_concat_length() {
        // Build two virtual strings, create a concat in PtrInfo::Str, then
        // query length.

        let pass = OptString::new();
        let mut ctx = OptContext::new(10);

        // Constant length refs
        let b = iop(100);
        ctx.make_constant_box(&b, Value::Int(3));
        let b = iop(101);
        ctx.make_constant_box(&b, Value::Int(4));

        // Virtual plain strings
        let left = rop(10);
        let right = rop(11);
        set_vstring_plain(&mut ctx, &left, vec![None; 3]);
        set_vstring_plain(&mut ctx, &right, vec![None; 4]);

        // Virtual concat
        let concat = rop(12);
        set_vstring_concat(&mut ctx, &concat, left.clone(), right.clone());

        // Check total length = 3 + 4 = 7
        let total_len = pass.get_known_length(&concat, &ctx);
        assert_eq!(total_len, Some(7));
    }

    // ── Test 5: Slice virtual string ──

    #[test]
    fn test_slice_get_char() {
        // Build a virtual plain string, create a slice, get a character.
        let pass = OptString::new();
        let mut ctx = OptContext::new(10);

        // source = "abc" (chars at indices 0, 1, 2)
        let c200 = iop(200);
        let c201 = iop(201);
        let c202 = iop(202);
        let src = rop(10);
        set_vstring_plain(
            &mut ctx,
            &src,
            vec![Some(c200.clone()), Some(c201.clone()), Some(c202.clone())],
        );

        // slice = source[1:3] (start=1, length=2)
        let start = iop(300);
        ctx.make_constant_box(&start, Value::Int(1));
        let length = iop(301);
        ctx.make_constant_box(&length, Value::Int(2));
        let slice = rop(11);
        set_vstring_slice(&mut ctx, &slice, src.clone(), start, length);

        // Get char at index 0 of the slice -> should be source[1] = c201
        let idx0 = Operand::const_in(Const::Int(0), &ctx.arena);
        let ch = pass
            .strgetitem(&mut None, None, &slice, &idx0, mode_string, &mut ctx)
            .0;
        assert!(ch.same_box(&c201));

        // Get char at index 1 of the slice -> should be source[2] = c202
        let idx1 = Operand::const_in(Const::Int(1), &ctx.arena);
        let ch = pass
            .strgetitem(&mut None, None, &slice, &idx1, mode_string, &mut ctx)
            .0;
        assert!(ch.same_box(&c202));
        assert!(ctx.new_operations.is_empty());
    }

    #[test]
    fn test_slice_get_char_with_intbound_constant_start() {
        let mut opt = Optimizer::new();
        opt.add_pass(Box::new(crate::optimizeopt::intbounds::OptIntBounds::new()));
        opt.add_pass(Box::new(crate::optimizeopt::rewrite::OptRewrite::new()));
        opt.add_pass(Box::new(OptString::new()));

        let c200 = Operand::const_in(Const::Int(200), &opt.arena);
        let c201 = Operand::const_in(Const::Int(201), &opt.arena);
        let c202 = Operand::const_in(Const::Int(202), &opt.arena);
        let c0 = Operand::const_in(Const::Int(0), &opt.arena);
        let c1 = Operand::const_in(Const::Int(1), &opt.arena);
        let c2 = Operand::const_in(Const::Int(2), &opt.arena);
        let c3 = Operand::const_in(Const::Int(3), &opt.arena);

        let src = OpRc::new(Op::new(OpCode::Newstr, &[c3]));
        src.pos().set(OpRef::ref_op(10));
        let src_opnd = Operand::from_bound_op(&src);
        let s0 = OpRc::new(Op::new(
            OpCode::Strsetitem,
            &[src_opnd.clone(), c0.clone(), c200],
        ));
        s0.pos().set(OpRef::void_op(11));
        let s1 = OpRc::new(Op::new(
            OpCode::Strsetitem,
            &[src_opnd.clone(), c1.clone(), c201],
        ));
        s1.pos().set(OpRef::void_op(12));
        let s2 = OpRc::new(Op::new(
            OpCode::Strsetitem,
            &[src_opnd.clone(), c2.clone(), c202],
        ));
        s2.pos().set(OpRef::void_op(13));

        // Prove `1 <= start <= 1` through `OptIntBounds` (`INT_GE` / `INT_LE` +
        // `GUARD_TRUE`), so `start` has a constant `IntBound` without being a
        // literal `ConstInt` box.
        let start = iop(0);
        let ge = OpRc::new(Op::new(OpCode::IntGe, &[start.clone(), c1.clone()]));
        ge.pos().set(OpRef::int_op(14));
        let guard_ge = OpRc::new(Op::new(OpCode::GuardTrue, &[Operand::from_bound_op(&ge)]));
        guard_ge.pos().set(OpRef::void_op(15));
        let le = OpRc::new(Op::new(OpCode::IntLe, &[start.clone(), c1.clone()]));
        le.pos().set(OpRef::int_op(16));
        let guard_le = OpRc::new(Op::new(OpCode::GuardTrue, &[Operand::from_bound_op(&le)]));
        guard_le.pos().set(OpRef::void_op(17));
        let fn_slice = Operand::const_in(Const::Int(0x5000), &opt.arena);
        let slice = OpRc::new(Op::with_descr(
            OpCode::CallR,
            &[fn_slice, src_opnd, start, c2],
            make_oopspec_call_descr(50, OopSpecIndex::StrSlice),
        ));
        slice.pos().set(OpRef::ref_op(18));
        let slice_opnd = Operand::from_bound_op(&slice);
        let g0 = OpRc::new(Op::new(OpCode::Strgetitem, &[slice_opnd.clone(), c0]));
        g0.pos().set(OpRef::int_op(19));
        let g1 = OpRc::new(Op::new(OpCode::Strgetitem, &[slice_opnd, c1]));
        g1.pos().set(OpRef::int_op(20));
        let finish = OpRc::new(Op::new(
            OpCode::Finish,
            &[Operand::from_bound_op(&g0), Operand::from_bound_op(&g1)],
        ));
        finish.pos().set(OpRef::void_op(21));

        let ops = [
            src, s0, s1, s2, ge, guard_ge, le, guard_le, slice, g0, g1, finish,
        ];
        seed_guard_snapshots(&mut opt, &ops);
        let mut consts = majit_ir::ConstMap::default();
        let out = opt
            .optimize_with_constants_and_inputs_oprc(&ops, &mut consts, 1)
            .expect("optimize must succeed");
        assert!(
            !out.iter().any(|op| op.opcode == OpCode::Strgetitem),
            "slice with IntBound-constant start must fold STRGETITEM via OptIntBounds + OptString"
        );
        let finish_out = out
            .iter()
            .find(|op| op.opcode == OpCode::Finish)
            .expect("Finish must remain");
        assert_eq!(finish_out.arg(0).const_int(), Some(201));
        assert_eq!(finish_out.arg(1).const_int(), Some(202));
    }

    #[test]
    fn test_strgetitem_emit_virtual_slice_targets_source() {
        // vstring.py:490-493: when a virtual slice's char cannot be folded
        // statically (here the slice start is non-constant), the residual
        // STRGETITEM must read the SOURCE string at `start + index`, not the
        // slice box — emitting STRGETITEM(slice, index) would force the slice.
        let pass = OptString::new();
        let mut ctx = OptContext::new(12);

        let src = rop(10);
        set_vstring_plain(&mut ctx, &src, vec![None; 3]);

        // start is a non-constant int box (no constant/bound installed), so the
        // slice can't resolve the char statically and falls to the residual.
        let start = iop(300);
        let length = iop(301);
        ctx.make_constant_box(&length, Value::Int(2));

        let slice = rop(11);
        set_vstring_slice(&mut ctx, &slice, src.clone(), start.clone(), length);

        let idx0 = Operand::const_in(Const::Int(0), &ctx.arena);
        let res = pass
            .strgetitem(&mut None, None, &slice, &idx0, mode_string, &mut ctx)
            .0;

        let op = ctx
            .new_operations
            .last()
            .expect("strgetitem must emit a residual STRGETITEM");
        assert!(res.same_box(&Operand::from_bound_op(op)));
        assert_eq!(op.opcode, OpCode::Strgetitem);
        // arg0 is the SOURCE, not the slice; arg1 is `start + 0`, which
        // collapses back to the start box.
        assert!(op.arg(0).same_box(&src));
        assert!(op.arg(1).same_box(&start));
    }

    #[test]
    fn test_strgetitem_emit_virtual_concat_targets_child() {
        // vstring.py:505-512: when a virtual concat's char cannot be folded
        // statically (here the children's chars are unset), the residual
        // STRGETITEM must read the CHILD holding that index, not the concat
        // box — STRGETITEM(concat, index) would force the whole concat.
        let pass = OptString::new();
        let mut ctx = OptContext::new(14);

        // vleft: plain length 2, vright: plain length 3; chars unset.
        let vleft = rop(10);
        let vright = rop(11);
        set_vstring_plain(&mut ctx, &vleft, vec![None; 2]);
        set_vstring_plain(&mut ctx, &vright, vec![None; 3]);

        let concat = rop(12);
        set_vstring_concat(&mut ctx, &concat, vleft.clone(), vright.clone());

        // index 3 lands in vright at offset 3 - len(vleft) = 1.
        let idx3 = Operand::const_in(Const::Int(3), &ctx.arena);
        let res = pass
            .strgetitem(&mut None, None, &concat, &idx3, mode_string, &mut ctx)
            .0;

        let (res_box, opcode, arg0, arg1) = {
            let op = ctx
                .new_operations
                .last()
                .expect("strgetitem must emit a residual STRGETITEM");
            (
                Operand::from_bound_op(op),
                op.opcode,
                op.arg(0),
                op.arg(1).get_box_replacement(false),
            )
        };
        assert!(res.same_box(&res_box));
        assert_eq!(opcode, OpCode::Strgetitem);
        // arg0 is the RIGHT child, not the concat.
        assert!(arg0.same_box(&vright));
        // arg1 is the rebased index 3 - 2 = 1.
        assert_eq!(ctx.get_constant_int_box(&arg1), Some(1));
    }

    #[test]
    fn test_optimize_strgetitem_virtual_slice_rebases_to_source() {
        // vstring.py:490-493: STRGETITEM over a virtual slice with a
        // non-constant index rewrites to read the SOURCE at start+index
        // (replace_op_with) rather than forcing the slice and passing the op on.
        let pass = OptString::new();
        pass.setup();
        let mut ctx = OptContext::new(20);

        // Non-virtual source ref: the residual STRGETITEM reads this box.
        let src = rop(10);
        // Non-constant start so the static fold misses → residual path.
        let start = iop(300);
        let length = iop(301);
        ctx.make_constant_box(&length, Value::Int(3));

        let slice = rop(11);
        set_vstring_slice(&mut ctx, &slice, src.clone(), start, length);

        // STRGETITEM(slice, index) with a non-constant index.
        let index = iop(302);
        let pos = ctx.alloc_op_position_typed(majit_ir::Type::Int);
        let getitem = Op::new(OpCode::Strgetitem, &[slice, index.clone()]);
        getitem.pos().set(pos);
        let op_rc = OpRc::new(getitem.clone());

        let result = pass.optimize_strgetitem(&getitem, &op_rc, mode_string, &mut None, &mut ctx);

        match result {
            OptimizationResult::Replace(emitted) => {
                assert_eq!(emitted.opcode, OpCode::Strgetitem);
                // arg0 is the SOURCE, not the slice.
                assert!(emitted.arg(0).same_box(&src));
                // arg1 is INT_ADD(start, index), not the original index alone.
                assert!(!emitted.arg(1).same_box(&index));
                // The rewritten op keeps the original result position.
                assert_eq!(emitted.pos().get(), pos);
            }
            other => panic!("expected Replace(STRGETITEM on source), got {other:?}"),
        }
    }

    #[test]
    fn test_optimize_strgetitem_slice_of_concat_rebases_to_child() {
        // vstring.py:490-512: STRGETITEM over a virtual slice whose source is a
        // virtual concat continues the dispatch past the slice rebase into the
        // concat branch, so the residual reads the CHILD that holds the index,
        // not the whole concat (which the slice-only rebase would have forced).
        let pass = OptString::new();
        pass.setup();
        let mut ctx = OptContext::new(20);

        // concat = vleft(plain len 2) ++ vright(non-virtual source ref).
        let vleft = rop(10);
        let vright = rop(11);
        set_vstring_plain(&mut ctx, &vleft, vec![None; 2]);
        let concat = rop(12);
        set_vstring_concat(&mut ctx, &concat, vleft.clone(), vright.clone());

        // slice of the concat: start = 1, length = 3.
        let start = iop(300);
        ctx.make_constant_box(&start, Value::Int(1));
        let length = iop(301);
        ctx.make_constant_box(&length, Value::Int(3));
        let slice = rop(13);
        set_vstring_slice(&mut ctx, &slice, concat, start, length);

        // STRGETITEM(slice, 1) → concat[start 1 + 1 = 2] → vright[2 - len 2 = 0].
        let index = iop(302);
        ctx.make_constant_box(&index, Value::Int(1));
        let pos = ctx.alloc_op_position_typed(majit_ir::Type::Int);
        let getitem = Op::new(OpCode::Strgetitem, &[slice, index]);
        getitem.pos().set(pos);
        let op_rc = OpRc::new(getitem.clone());

        let result = pass.optimize_strgetitem(&getitem, &op_rc, mode_string, &mut None, &mut ctx);

        match result {
            OptimizationResult::Replace(emitted) => {
                assert_eq!(emitted.opcode, OpCode::Strgetitem);
                // arg0 is the RIGHT child, not the slice or concat.
                assert!(emitted.arg(0).same_box(&vright));
                // arg1 is the fully rebased index (1 + 1) - 2 = 0.
                assert_eq!(
                    ctx.get_constant_int_box(&emitted.arg(1).get_box_replacement(false)),
                    Some(0)
                );
                assert_eq!(emitted.pos().get(), pos);
            }
            other => panic!("expected Replace(STRGETITEM on child), got {other:?}"),
        }
    }

    // ── Test 6: Slice length via STRLEN ──

    #[test]
    fn test_slice_strlen() {
        let pass = OptString::new();
        let mut ctx = OptContext::new(10);

        let src = rop(10);
        set_vstring_plain(&mut ctx, &src, vec![None; 5]);

        let start = iop(300);
        ctx.make_constant_box(&start, Value::Int(1));
        let length = iop(301);
        ctx.make_constant_box(&length, Value::Int(3));

        let slice = rop(11);
        set_vstring_slice(&mut ctx, &slice, src, start, length);

        let len = pass.get_known_length(&slice, &ctx);
        assert_eq!(len, Some(3));
    }

    #[test]
    fn test_getstrlen_uses_unicodelen_for_unicode() {
        let pass = OptString::new();
        let mut ctx = OptContext::new(10);
        let unicode_box = rop(7);
        // vstring.py make_nonnull_str(op, mode_unicode) installs a
        // non-virtual StrPtrInfo with `mode = 1` so that later getstrlen
        // selects UNICODELEN instead of STRLEN.
        ctx.make_nonnull_str(&unicode_box, 1);

        let len_ref = pass
            .getstrlen(&mut None, &unicode_box, &mut ctx)
            .expect("non-virtual StrPtrInfo must emit UNICODELEN");
        // getstrlen delegates to ctx.getstrlen_with which emits via
        // emit_for_force (downstream pipeline), so check new_operations.
        let last_op = ctx
            .new_operations
            .last()
            .expect("getstrlen must emit a len op");

        assert!(len_ref.same_box(&Operand::from_bound_op(last_op)));
        assert_eq!(last_op.opcode, OpCode::Unicodelen);
        assert!(last_op.arg(0).same_box(&unicode_box));
    }

    // ── Test 7: Non-constant length NEWSTR passes through ──

    #[test]
    fn test_newstr_non_constant_passes_through() {
        // newstr(i0) where i0 is not a known constant -> should emit.
        let mut ops = vec![Op::new(OpCode::Newstr, &[iop(50)])];
        assign_positions(&mut ops);

        let result = run_with_constants(&ops, &[]);

        assert_eq!(result.len(), 1);
        assert_eq!(result[0].opcode, OpCode::Newstr);
    }

    // ── Test 8: Too-large NEWSTR passes through ──

    #[test]
    fn test_newstr_too_large_passes_through() {
        let mut ops = vec![Op::new(OpCode::Newstr, &[iop(50)])];
        assign_positions(&mut ops);

        let constants = vec![(50, (MAX_CONST_LEN + 1) as i64)];
        let result = run_with_constants(&ops, &constants);

        assert_eq!(result.len(), 1);
        assert_eq!(result[0].opcode, OpCode::Newstr);
    }

    // ── Test 9: STRGETITEM on non-virtual string passes through ──

    #[test]
    fn test_strgetitem_non_virtual() {
        let mut ops = vec![Op::new(OpCode::Strgetitem, &[rop(50), iop(51)])];
        assign_positions(&mut ops);

        let constants = vec![(51, 0)];
        let result = run_with_constants(&ops, &constants);

        assert_eq!(result.len(), 1);
        assert_eq!(result[0].opcode, OpCode::Strgetitem);
    }

    // ── Test 10: Force empty virtual string ──

    #[test]
    fn test_force_empty_virtual() {
        // p0 = newstr(0) -> virtual (0 chars)
        // call_n(p0)      -> force: emits newstr(0) only, no strsetitem
        let mut ops = vec![
            Op::new(OpCode::Newstr, &[iop(100)]),
            Op::new(OpCode::CallN, &[rop(0)]),
        ];
        assign_positions(&mut ops);

        let constants = vec![(100, 0)];
        let result = run_with_constants(&ops, &constants);

        let newstr_count = result.iter().filter(|o| o.opcode == OpCode::Newstr).count();
        let setitem_count = result
            .iter()
            .filter(|o| o.opcode == OpCode::Strsetitem)
            .count();
        assert_eq!(newstr_count, 1);
        assert_eq!(setitem_count, 0);
    }

    // ── Test 11: COPYSTRCONTENT into virtual string ──

    #[test]
    fn test_copystrcontent_virtual_to_virtual() {
        // src = newstr(2), strsetitem(src, 0, c0), strsetitem(src, 1, c1)
        // dst = newstr(2)
        // copystrcontent(src, dst, 0, 0, 2)
        // strgetitem(dst, 0) -> c0
        let mut ops = vec![
            Op::new(OpCode::Newstr, &[iop(100)]), // op 0: src
            Op::new(OpCode::Strsetitem, &[rop(0), iop(101), iop(200)]), // op 1
            Op::new(OpCode::Strsetitem, &[rop(0), iop(102), iop(201)]), // op 2
            Op::new(OpCode::Newstr, &[iop(100)]), // op 3: dst
            Op::new(
                OpCode::Copystrcontent,
                &[rop(0), rop(3), iop(101), iop(101), iop(100)],
            ), // op 4: copy src->dst
            Op::new(OpCode::Strgetitem, &[rop(3), iop(101)]), // op 5: get dst[0]
        ];
        assign_positions(&mut ops);

        let constants = vec![(100, 2), (101, 0), (102, 1)];

        let result = run_with_constants(&ops, &constants);

        // All ops should be removed since everything is virtual.
        assert!(
            result.is_empty(),
            "Expected all ops removed, got {} ops: {:?}",
            result.len(),
            result.iter().map(|o| o.opcode).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_copystrcontent_virtual_self_overlap_writes_each_char() {
        // vstring.py `_optimize_COPYSTRCONTENT`: a self-overlapping copy
        // writes each character immediately after reading it, so
        // COPYSTRCONTENT(s, s, 0, 1, 3) on virtual "abcde" yields "aaaae".
        let mut ops = vec![
            Op::new(OpCode::Newstr, &[iop(100)]), // op 0: s, length 5
            Op::new(OpCode::Strsetitem, &[rop(0), iop(101), iop(200)]), // s[0] = a
            Op::new(OpCode::Strsetitem, &[rop(0), iop(102), iop(201)]), // s[1] = b
            Op::new(OpCode::Strsetitem, &[rop(0), iop(103), iop(202)]), // s[2] = c
            Op::new(OpCode::Strsetitem, &[rop(0), iop(104), iop(203)]), // s[3] = d
            Op::new(OpCode::Strsetitem, &[rop(0), iop(105), iop(204)]), // s[4] = e
            Op::new(
                OpCode::Copystrcontent,
                &[rop(0), rop(0), iop(101), iop(102), iop(106)],
            ), // copy 3 chars from 0 to 1
            Op::new(OpCode::Strgetitem, &[rop(0), iop(101)]), // s[0]
            Op::new(OpCode::Strgetitem, &[rop(0), iop(102)]), // s[1]
            Op::new(OpCode::Strgetitem, &[rop(0), iop(103)]), // s[2]
            Op::new(OpCode::Strgetitem, &[rop(0), iop(104)]), // s[3]
            Op::new(OpCode::Strgetitem, &[rop(0), iop(105)]), // s[4]
        ];
        assign_positions(&mut ops);

        let constants = vec![
            (100, 5),
            (101, 0),
            (102, 1),
            (103, 2),
            (104, 3),
            (105, 4),
            (106, 3),
            (200, b'a' as i64),
            (201, b'b' as i64),
            (202, b'c' as i64),
            (203, b'd' as i64),
            (204, b'e' as i64),
        ];

        let (pass, mut ctx, wrapped) = run_string_pass(&ops, &constants);
        let s = Operand::from_bound_op(&wrapped[0]);
        let want = [
            b'a' as i64,
            b'a' as i64,
            b'a' as i64,
            b'a' as i64,
            b'e' as i64,
        ];
        for (i, expected) in want.iter().enumerate() {
            let idx = Operand::const_in(Const::Int(i as i64), &ctx.arena);
            let ch = pass
                .strgetitem(&mut None, None, &s, &idx, mode_string, &mut ctx)
                .0;
            assert_eq!(ch.const_int(), Some(*expected), "virtual char at {i}");
        }
    }

    #[test]
    fn test_copyunicodecontent_inline_uses_unicodegetitem() {
        let mut ops = vec![
            Op::new(OpCode::Newunicode, &[iop(100)]),
            Op::new(OpCode::Newunicode, &[iop(100)]),
            Op::new(
                OpCode::Copyunicodecontent,
                &[rop(0), rop(1), iop(101), iop(101), iop(100)],
            ),
        ];
        assign_positions(&mut ops);

        let constants = vec![(100, 2), (101, 0)];

        let result = run_with_constants(&ops, &constants);

        let unicode_getitem_count = result
            .iter()
            .filter(|op| op.opcode == OpCode::Unicodegetitem)
            .count();
        let str_getitem_count = result
            .iter()
            .filter(|op| op.opcode == OpCode::Strgetitem)
            .count();

        assert_eq!(unicode_getitem_count, 2);
        assert_eq!(str_getitem_count, 0);
    }

    // ── Test 12: Multiple STRLEN calls on same virtual ──

    #[test]
    fn test_strlen_multiple_calls() {
        // p0 = newstr(3)
        // i1 = strlen(p0) -> const 3
        // i2 = strlen(p0) -> const 3
        let mut ops = vec![
            Op::new(OpCode::Newstr, &[iop(100)]),
            Op::new(OpCode::Strlen, &[rop(0)]),
            Op::new(OpCode::Strlen, &[rop(0)]),
        ];
        assign_positions(&mut ops);

        let constants = vec![(100, 3)];
        let result = run_with_constants(&ops, &constants);

        // All should be removed.
        assert!(result.is_empty());
    }

    // ── Test 13: STRGETITEM with uninitialized char falls through ──

    #[test]
    fn test_strgetitem_uninitialized_char() {
        // p0 = newstr(3), no strsetitem for index 0
        // strgetitem(p0, 0) -> char not set, must force and emit
        let mut ops = vec![
            Op::new(OpCode::Newstr, &[iop(100)]),
            Op::new(OpCode::Strgetitem, &[rop(0), iop(101)]),
        ];
        assign_positions(&mut ops);

        let constants = vec![(100, 3), (101, 0)];

        let result = run_with_constants(&ops, &constants);

        // The string is forced, so we should see at least a Newstr + Strgetitem.
        let has_newstr = result.iter().any(|o| o.opcode == OpCode::Newstr);
        let has_getitem = result.iter().any(|o| o.opcode == OpCode::Strgetitem);
        assert!(has_newstr, "Should have forced Newstr");
        assert!(has_getitem, "Should have Strgetitem in output");
    }

    // ── Test 14: Concat virtual get_known_length with nested concat ──

    #[test]
    fn test_nested_concat_length() {
        let pass = OptString::new();
        let mut ctx = OptContext::new(10);

        let b = iop(100);
        ctx.make_constant_box(&b, Value::Int(2));
        let b = iop(101);
        ctx.make_constant_box(&b, Value::Int(3));
        let b = iop(102);
        ctx.make_constant_box(&b, Value::Int(4));

        let a = rop(10);
        let b = rop(11);
        let c = rop(12);
        set_vstring_plain(&mut ctx, &a, vec![None; 2]);
        set_vstring_plain(&mut ctx, &b, vec![None; 3]);
        set_vstring_plain(&mut ctx, &c, vec![None; 4]);

        // ab = concat(a, b)
        let ab = rop(20);
        set_vstring_concat(&mut ctx, &ab, a.clone(), b.clone());

        // abc = concat(ab, c)
        let abc = rop(21);
        set_vstring_concat(&mut ctx, &abc, ab, c);

        assert_eq!(pass.get_known_length(&abc, &ctx), Some(9));
    }

    // ── Test 15: Concat get char across boundary ──

    #[test]
    fn test_concat_get_char() {
        let pass = OptString::new();
        let mut ctx = OptContext::new(10);

        let b = iop(100);
        ctx.make_constant_box(&b, Value::Int(2));
        let b = iop(101);
        ctx.make_constant_box(&b, Value::Int(2));

        let c200 = iop(200);
        let c201 = iop(201);
        let c202 = iop(202);
        let c203 = iop(203);
        let left = rop(10);
        let right = rop(11);
        set_vstring_plain(
            &mut ctx,
            &left,
            vec![Some(c200.clone()), Some(c201.clone())],
        );
        set_vstring_plain(
            &mut ctx,
            &right,
            vec![Some(c202.clone()), Some(c203.clone())],
        );

        let concat = rop(12);
        set_vstring_concat(&mut ctx, &concat, left, right);

        // Index 0 -> left[0] = c200
        let idx0 = Operand::const_in(Const::Int(0), &ctx.arena);
        assert!(
            pass.strgetitem(&mut None, None, &concat, &idx0, mode_string, &mut ctx)
                .0
                .same_box(&c200)
        );
        // Index 1 -> left[1] = c201
        let idx1 = Operand::const_in(Const::Int(1), &ctx.arena);
        assert!(
            pass.strgetitem(&mut None, None, &concat, &idx1, mode_string, &mut ctx)
                .0
                .same_box(&c201)
        );
        // Index 2 -> right[0] = c202
        let idx2 = Operand::const_in(Const::Int(2), &ctx.arena);
        assert!(
            pass.strgetitem(&mut None, None, &concat, &idx2, mode_string, &mut ctx)
                .0
                .same_box(&c202)
        );
        // Index 3 -> right[1] = c203
        let idx3 = Operand::const_in(Const::Int(3), &ctx.arena);
        assert!(
            pass.strgetitem(&mut None, None, &concat, &idx3, mode_string, &mut ctx)
                .0
                .same_box(&c203)
        );
        assert!(ctx.new_operations.is_empty());
    }

    #[test]
    fn test_strlen_caching_non_virtual() {
        // `OptString` alone keeps the second STRLEN of a non-virtual string;
        // removing it is the heap cache's work.
        let mut ops = vec![
            Op::new(OpCode::Strlen, &[rop(100)]),
            Op::new(OpCode::Strlen, &[rop(100)]),
            Op::new(OpCode::Finish, &[]),
        ];
        assign_positions(&mut ops);
        let result = run_with_constants(&ops, &[]);
        let opcodes: Vec<OpCode> = result.iter().map(|op| op.opcode).collect();
        assert_eq!(opcodes, [OpCode::Strlen, OpCode::Strlen, OpCode::Finish]);
    }

    #[test]
    fn test_concat_oopspec_creates_virtual() {
        // Verify that STR_CONCAT creates a virtual Concat.
        let pass = OptString::new();
        pass.setup();

        let left = OpRef::ref_op(100);

        // Simulate: NEWSTR(2) for left
        let mut ctx = OptContext::new(10);
        let left_op = Op::new(
            OpCode::Newstr,
            &[Operand::const_from_value_in(Value::Int(2), &ctx.arena)],
        );
        left_op.pos().set(left);

        // Process NEWSTR → creates virtual Plain
        let left_op_rc = OpRc::new(left_op.clone());
        let _ = pass.propagate_forward(&left_op, &left_op_rc, &mut None, &mut ctx);
        assert!(ctx.is_virtual(&Operand::from_bound_op(&left_op_rc)));
    }

    // ── Box/state parity tests ──

    /// vstring.py: VStringPlainInfo.getstrlen caches lgtop.
    /// Second call must return the SAME box (identity reuse).
    #[test]
    fn test_lgtop_reuse_plain() {
        let mut ctx = OptContext::with_num_inputs_and_start_pos(4, 0, 0, 50);
        let p0 = rop(0);
        set_vstring_plain(
            &mut ctx,
            &p0,
            vec![Some(iop(10)), Some(iop(11)), Some(iop(12))],
        );

        let first = ctx
            .getstrlen_with(&mut None, &p0, 0)
            .expect("plain virtual string has known length");
        let second = ctx
            .getstrlen_with(&mut None, &p0, 0)
            .expect("cached lgtop must return Some");
        // vstring.py VStringPlainInfo.getstrlen: self.lgtop = ConstInt(len(self._chars))
        // Both calls must return the SAME cached box.
        assert!(
            first.same_box(&second),
            "lgtop must be reused: first={:?}, second={:?}",
            first,
            second
        );
        // The cached value must equal the Plain length (3).
        assert_eq!(first.const_int(), Some(3));
    }

    /// vstring.py: StrPtrInfo.getstrlen caches STRLEN result in lgtop.
    /// After emitting STRLEN, the second call must return the cached OpRef.
    #[test]
    fn test_lgtop_reuse_nonvirtual() {
        let mut ctx = OptContext::with_num_inputs_and_start_pos(4, 0, 0, 50);
        let p0 = rop(0);
        // Non-virtual Str with unknown length
        ctx.set_ptr_info(
            &p0,
            PtrInfo::Str(StrPtrInfo {
                lenbound: None,
                lgtop: None,
                mode: 0,
                length: -1,
                _is_virtual: false,
                variant: VStringVariant::Ptr,
                last_guard_pos: -1,
                avpi: crate::optimizeopt::info::AbstractVirtualPtrInfo::new(),
            }),
        );

        let first = ctx
            .getstrlen_with(&mut None, &p0, 0)
            .expect("non-virtual StrPtrInfo emits STRLEN");
        let second = ctx
            .getstrlen_with(&mut None, &p0, 0)
            .expect("cached lgtop must return Some");
        // vstring.py StrPtrInfo.getstrlen: self.lgtop = lengthop — cached STRLEN result
        assert!(
            first.same_box(&second),
            "STRLEN result must be cached in lgtop: first={:?}, second={:?}",
            first,
            second
        );
    }

    /// vstring.py OptString.opt_call_stroruni_STR_EQUAL: l1box.same_box(l2box) succeeds when both strings
    /// have the same cached lgtop. getstrlen_if_known must return the
    /// cached OpRef, not a freshly-created constant.
    #[test]
    fn test_same_box_identity() {
        let mut ctx = OptContext::with_num_inputs_and_start_pos(4, 0, 0, 50);
        let pass = OptString::new();

        let p0 = rop(0);
        let p1 = rop(1);
        // Two virtual strings of the same length (3 chars).
        set_vstring_plain(
            &mut ctx,
            &p0,
            vec![Some(iop(10)), Some(iop(11)), Some(iop(12))],
        );
        set_vstring_plain(
            &mut ctx,
            &p1,
            vec![Some(iop(20)), Some(iop(21)), Some(iop(22))],
        );

        // First call caches lgtop on each string.
        let l1 = pass.getstrlen_if_known(&p0, &mut ctx);
        let l2 = pass.getstrlen_if_known(&p1, &mut ctx);
        assert!(l1.is_some() && l2.is_some());

        // Second call must return the same cached box.
        let l1_again = pass.getstrlen_if_known(&p0, &mut ctx);
        let l2_again = pass.getstrlen_if_known(&p1, &mut ctx);
        assert!(
            l1.as_ref()
                .zip(l1_again.as_ref())
                .is_some_and(|(a, b)| a.same_box(b)),
            "lgtop identity: p0 must return same box"
        );
        assert!(
            l2.as_ref()
                .zip(l2_again.as_ref())
                .is_some_and(|(a, b)| a.same_box(b)),
            "lgtop identity: p1 must return same box"
        );

        // Both have value 3, and RPython's same_box checks constant equality.
        assert_eq!(l1.and_then(|cb| cb.const_int()), Some(3));
        assert_eq!(l2.and_then(|cb| cb.const_int()), Some(3));
    }

    /// vstring.py: copy_str_content uses getintbound().is_constant()
    /// for the inline threshold check. Verify intbound-based constant
    /// detection enables the same inlining as literal constant detection.
    #[test]
    fn test_copy_str_content_intbound_inline() {
        use crate::optimizeopt::intutils::IntBound;

        let mut ctx = OptContext::with_num_inputs_and_start_pos(10, 0, 0, 50);

        // srcbox (p0): non-null string, not virtual
        let p0 = rop(0);
        ctx.set_ptr_info(
            &p0,
            PtrInfo::Str(StrPtrInfo {
                lenbound: None,
                lgtop: None,
                mode: 0,
                length: -1,
                _is_virtual: false,
                variant: VStringVariant::Ptr,
                last_guard_pos: -1,
                avpi: crate::optimizeopt::info::AbstractVirtualPtrInfo::new(),
            }),
        );
        // targetbox: non-virtual bound box so the inline force re-emits the
        // STRSETITEM target arg as the same producer.
        let p1 = rop(1);

        // lengthbox (i2): int with constant intbound = 2
        // Use a bound int box with IntBound set (not a literal constant)
        let i2 = iop(2);
        ctx.with_intbound_mut(&i2, |b| {
            *b = IntBound::from_constant(2);
        });

        // offsetbox and srcoffsetbox: constant 0
        let off_op = Operand::const_from_value_in(Value::Int(0), &ctx.arena);

        // Call copy_str_content. With intbound-constant length = 2 <= M=2,
        // it should inline to STRGETITEM+STRSETITEM instead of COPYSTRCONTENT.
        let _result = copy_str_content_with(
            &mut None, &mut ctx, &p0, &p1, &off_op, &off_op, &i2, 0, true,
        );

        // Check that STRGETITEM ops were emitted (inline path) instead of
        // a single COPYSTRCONTENT (bulk path).
        let getitem_count = ctx
            .new_operations
            .iter()
            .filter(|o| o.opcode == OpCode::Strgetitem)
            .count();
        let copy_count = ctx
            .new_operations
            .iter()
            .filter(|o| o.opcode == OpCode::Copystrcontent)
            .count();
        assert!(
            getitem_count > 0 && copy_count == 0,
            "intbound-constant length should trigger inline path: \
             getitem={}, copy={}",
            getitem_count,
            copy_count,
        );
    }

    /// vstring.py getstrlen parity:
    /// getstrlen_with looks up info from the box and emits STRLEN on cache
    /// miss. Cached lgtop is returned on second call.
    #[test]
    fn test_getstrlen_opref_on_nonvirtual() {
        let mut ctx = OptContext::with_num_inputs_and_start_pos(10, 0, 0, 50);
        let arg2 = rop(1);

        ctx.set_ptr_info(
            &arg2,
            PtrInfo::Str(StrPtrInfo {
                lenbound: None,
                lgtop: None,
                mode: 0,
                length: -1,
                _is_virtual: false,
                variant: VStringVariant::Ptr,
                last_guard_pos: -1,
                avpi: crate::optimizeopt::info::AbstractVirtualPtrInfo::new(),
            }),
        );

        let strlen_ref = ctx
            .getstrlen_with(&mut None, &arg2, 0)
            .expect("non-virtual StrPtrInfo emits STRLEN");

        let strlen_op = ctx
            .new_operations
            .last()
            .expect("should have emitted STRLEN");
        assert_eq!(strlen_op.opcode, OpCode::Strlen);
        assert!(strlen_op.arg(0).same_box(&arg2));
        assert!(strlen_ref.same_box(&Operand::from_bound_op(strlen_op)));

        // Subsequent call must return the cached lgtop.
        let strlen_ref2 = ctx
            .getstrlen_with(&mut None, &arg2, 0)
            .expect("cached lgtop must return Some");
        assert!(strlen_ref.same_box(&strlen_ref2));
    }

    #[test]
    fn test_force_then_strlen_reuse() {
        let mut ctx = OptContext::with_num_inputs_and_start_pos(10, 0, 0, 50);

        let p0 = rop(0);
        // Virtual Plain string with 3 chars.
        set_vstring_plain(
            &mut ctx,
            &p0,
            vec![Some(iop(10)), Some(iop(11)), Some(iop(12))],
        );

        // getstrlen_with should cache lgtop = ConstInt(3).
        let len1 = ctx
            .getstrlen_with(&mut None, &p0, 0)
            .expect("plain virtual string has known length");
        assert_eq!(len1.const_int(), Some(3));

        // Query again — must return the same cached box.
        let len2 = ctx
            .getstrlen_with(&mut None, &p0, 0)
            .expect("cached lgtop must return Some");
        assert!(
            len1.same_box(&len2),
            "force-then-strlen: lgtop must be reused"
        );
    }

    fn make_oopspec_call_descr(idx: u32, oopspec: OopSpecIndex) -> majit_ir::DescrRef {
        std::sync::Arc::new(majit_ir::SimpleCallDescr::new(
            idx,
            vec![majit_ir::Type::Ref, majit_ir::Type::Ref],
            majit_ir::Type::Ref,
            true,
            std::mem::size_of::<usize>(),
            majit_ir::EffectInfo::new(majit_ir::ExtraEffect::ElidableCanRaise, oopspec),
        ))
    }

    fn seed_guard_snapshots(opt: &mut Optimizer, ops: &[OpRc]) {
        let scratch: Vec<Op> = ops.iter().map(|op| (**op).clone()).collect();
        let (seeded, snapshots) = crate::optimizeopt::seed_empty_guard_snapshots(&scratch);
        for (op, seed) in ops.iter().zip(seeded.iter()) {
            op.set_rd_resume_position(seed.rd_resume_position());
        }
        opt.snapshot_boxes = snapshots;
    }

    #[test]
    fn test_guard_no_exception_removed_after_virtualized_concat_slice_shrink() {
        let cases = [
            OopSpecIndex::StrConcat,
            OopSpecIndex::StrSlice,
            OopSpecIndex::ShrinkArray,
        ];
        for (case_idx, oopspec) in cases.into_iter().enumerate() {
            let mut opt = Optimizer::new();
            opt.add_pass(Box::new(OptString::new()));
            let fn_box = Operand::const_in(Const::Int(0x1000 + case_idx as i64), &opt.arena);
            let s0 = rop(0);
            let s1 = rop(1);
            let i0 = iop(2);
            let i1 = iop(3);
            let c1 = Operand::const_in(Const::Int(1), &opt.arena);
            let c2 = Operand::const_in(Const::Int(2), &opt.arena);

            let mut ops: Vec<OpRc> = Vec::new();
            let call_args: Vec<Operand> = match oopspec {
                OopSpecIndex::StrConcat => vec![fn_box, s0, s1],
                OopSpecIndex::StrSlice => vec![fn_box, s0, i0, i1],
                OopSpecIndex::ShrinkArray => {
                    let newstr = OpRc::new(Op::new(OpCode::Newstr, &[c2]));
                    newstr.pos().set(OpRef::ref_op(10));
                    let newstr_opnd = Operand::from_bound_op(&newstr);
                    ops.push(newstr);
                    vec![fn_box, newstr_opnd, c1]
                }
                _ => unreachable!(),
            };
            let call = OpRc::new(Op::with_descr(
                OpCode::CallR,
                &call_args,
                make_oopspec_call_descr(case_idx as u32 + 1, oopspec),
            ));
            call.pos().set(OpRef::ref_op(11));
            let guard = OpRc::new(Op::new(OpCode::GuardNoException, &[]));
            guard.pos().set(OpRef::void_op(12));
            ops.push(call);
            ops.push(guard);
            seed_guard_snapshots(&mut opt, &ops);

            let mut consts = majit_ir::ConstMap::default();
            let out = opt
                .optimize_with_constants_and_inputs_oprc(&ops, &mut consts, 4)
                .expect("optimize must succeed");
            assert!(
                !out.iter().any(|op| op.opcode == OpCode::GuardNoException),
                "GuardNoException must be dropped immediately after virtualized {oopspec:?}"
            );
        }

        // An intervening emitted op clears `last_emitted_removed`, preserving the guard.
        let mut opt = Optimizer::new();
        opt.add_pass(Box::new(OptString::new()));
        let fn_box = Operand::const_in(Const::Int(0x2000), &opt.arena);
        let call = OpRc::new(Op::with_descr(
            OpCode::CallR,
            &[fn_box, rop(0), rop(1)],
            make_oopspec_call_descr(99, OopSpecIndex::StrConcat),
        ));
        call.pos().set(OpRef::ref_op(10));
        let add = OpRc::new(Op::new(OpCode::IntAdd, &[iop(2), iop(3)]));
        add.pos().set(OpRef::int_op(11));
        let guard = OpRc::new(Op::new(OpCode::GuardNoException, &[]));
        guard.pos().set(OpRef::void_op(12));
        let ops = [call, add, guard];
        seed_guard_snapshots(&mut opt, &ops);
        let mut consts = majit_ir::ConstMap::default();
        let out = opt
            .optimize_with_constants_and_inputs_oprc(&ops, &mut consts, 4)
            .expect("optimize must succeed");
        assert!(
            out.iter().any(|op| op.opcode == OpCode::GuardNoException),
            "intervening emitted op must clear last_emitted_removed"
        );

        // Non-call removal (small NEWSTR) must NOT mark last_emitted_removed.
        let mut opt2 = Optimizer::new();
        opt2.add_pass(Box::new(OptString::new()));
        let newstr = OpRc::new(Op::new(
            OpCode::Newstr,
            &[Operand::const_in(Const::Int(2), &opt2.arena)],
        ));
        newstr.pos().set(OpRef::ref_op(10));
        let guard2 = OpRc::new(Op::new(OpCode::GuardNoException, &[]));
        guard2.pos().set(OpRef::void_op(11));
        let ops2 = [newstr, guard2];
        seed_guard_snapshots(&mut opt2, &ops2);
        let mut consts2 = majit_ir::ConstMap::default();
        let out2 = opt2
            .optimize_with_constants_and_inputs_oprc(&ops2, &mut consts2, 4)
            .expect("optimize must succeed");
        assert!(
            out2.iter().any(|op| op.opcode == OpCode::GuardNoException),
            "removed NEWSTR must not suppress a trailing GuardNoException"
        );
    }

    #[test]
    fn test_postprocess_newstr_and_newunicode_register_strlen_pure() {
        assert!(OptString::new().have_postprocess());
        for (new_op, len_op) in [
            (OpCode::Newstr, OpCode::Strlen),
            (OpCode::Newunicode, OpCode::Unicodelen),
        ] {
            let mut opt = Optimizer::new();
            opt.add_pass(Box::new(OptString::new()));
            opt.add_pass(Box::new(crate::optimizeopt::pure::OptPure::new()));

            let dyn_len = iop(0);
            let s = OpRc::new(Op::new(new_op, &[dyn_len.clone()]));
            s.pos().set(OpRef::ref_op(10));
            let s_opnd = Operand::from_bound_op(&s);
            let len = OpRc::new(Op::new(len_op, &[s_opnd]));
            len.pos().set(OpRef::int_op(11));
            let finish = OpRc::new(Op::new(OpCode::Finish, &[Operand::from_bound_op(&len)]));
            finish.pos().set(OpRef::void_op(12));

            let mut consts = majit_ir::ConstMap::default();
            let out = opt
                .optimize_with_constants_and_inputs_oprc(&[s, len, finish], &mut consts, 1)
                .expect("optimize must succeed");

            assert!(
                !out.iter().any(|op| op.opcode == len_op),
                "{len_op:?} after non-constant {new_op:?} must fold via postprocess"
            );
            let finish_out = out
                .iter()
                .find(|op| op.opcode == OpCode::Finish)
                .expect("Finish must remain");
            assert!(
                finish_out.arg(0).same_box(&dyn_len),
                "{len_op:?} must forward to the {new_op:?} length operand"
            );
        }
    }

    #[test]
    fn test_strgetitem_dynamic_index_marks_nonnull_str() {
        let pass = OptString::new();
        pass.setup();
        let mut ctx = OptContext::with_num_inputs_and_start_pos(6, 0, 0, 50);
        let p0 = rop(0);
        let p1 = rop(1);
        let idx = iop(2);

        let g_str = OpRc::new(Op::new(OpCode::Strgetitem, &[p0.clone(), idx.clone()]));
        g_str.pos().set(OpRef::int_op(10));
        let _ = pass.propagate_forward(&g_str, &g_str, &mut None, &mut ctx);
        let p0_info = ctx.getptrinfo(&p0);
        match p0_info.as_ref() {
            Some(PtrInfo::Str(info)) => {
                assert!(p0_info.as_ref().is_some_and(|i| i.is_nonnull()));
                assert_eq!(info.mode, mode_string);
            }
            other => panic!("expected non-null mode_string StrPtrInfo, got {other:?}"),
        }

        let g_uni = OpRc::new(Op::new(OpCode::Unicodegetitem, &[p1.clone(), idx]));
        g_uni.pos().set(OpRef::int_op(11));
        let _ = pass.propagate_forward(&g_uni, &g_uni, &mut None, &mut ctx);
        let p1_info = ctx.getptrinfo(&p1);
        match p1_info.as_ref() {
            Some(PtrInfo::Str(info)) => {
                assert!(p1_info.as_ref().is_some_and(|i| i.is_nonnull()));
                assert_eq!(info.mode, mode_unicode);
            }
            other => panic!("expected non-null mode_unicode StrPtrInfo, got {other:?}"),
        }
    }

    #[test]
    fn test_strgetitem_intbound_constant_index_folds() {
        let pass = OptString::new();
        pass.setup();
        let mut ctx = OptContext::with_num_inputs_and_start_pos(6, 0, 0, 50);
        let s = rop(0);
        let ch = iop(1);
        let idx = iop(2);
        set_vstring_plain(&mut ctx, &s, vec![None, Some(ch.clone()), None]);
        ctx.with_intbound_mut(&idx, |b| {
            let _ = b.make_ge_const(1);
            let _ = b.make_le_const(1);
        });
        assert!(idx.const_int().is_none());
        assert_eq!(ctx.get_constant_int_box(&idx), Some(1));

        let getitem = OpRc::new(Op::new(OpCode::Strgetitem, &[s, idx]));
        getitem.pos().set(OpRef::int_op(10));
        let res = pass.propagate_forward(&getitem, &getitem, &mut None, &mut ctx);
        assert!(matches!(res, OptimizationResult::Remove));
        let resolved = ctx.resolve_operand_operand(&Operand::from_bound_op(&getitem));
        assert!(
            resolved.same_box(&ch),
            "IntBound-constant index must fold STRGETITEM to the stored char"
        );
    }

    #[test]
    fn test_helper_emit_extra_clears_last_emitted_removed() {
        // Case 1: STR_CONCAT; STRLEN(non_virtual_uncached); GUARD_NO_EXCEPTION
        // `STRLEN` is emitted via `emit_for_force_rc_with` -> `note_pass_emit_extra`,
        // so `last_emitted_removed` must be cleared and the guard retained.
        let mut opt = Optimizer::new();
        opt.add_pass(Box::new(OptString::new()));
        let fn_box = Operand::const_in(Const::Int(0x3000), &opt.arena);
        let s0 = rop(0);
        let s1 = rop(1);
        let s2 = rop(2);
        let idx = iop(3);
        let prime = OpRc::new(Op::new(OpCode::Strgetitem, &[s2.clone(), idx]));
        prime.pos().set(OpRef::int_op(10));
        let concat = OpRc::new(Op::with_descr(
            OpCode::CallR,
            &[fn_box, s0, s1],
            make_oopspec_call_descr(10, OopSpecIndex::StrConcat),
        ));
        concat.pos().set(OpRef::ref_op(11));
        let strlen = OpRc::new(Op::new(OpCode::Strlen, &[s2]));
        strlen.pos().set(OpRef::int_op(12));
        let guard = OpRc::new(Op::new(OpCode::GuardNoException, &[]));
        guard.pos().set(OpRef::void_op(13));
        let ops = [prime, concat, strlen, guard];
        seed_guard_snapshots(&mut opt, &ops);
        let mut consts = majit_ir::ConstMap::default();
        let out = opt
            .optimize_with_constants_and_inputs_oprc(&ops, &mut consts, 4)
            .expect("optimize must succeed");
        assert!(
            out.iter().any(|op| op.opcode == OpCode::Strlen),
            "uncached non-virtual STRLEN must be emitted"
        );
        assert!(
            out.iter().any(|op| op.opcode == OpCode::GuardNoException),
            "helper-emitted STRLEN must clear last_emitted_removed and retain GuardNoException"
        );

        // Case 2: STR_CONCAT; STRLEN(virtual_plain); GUARD_NO_EXCEPTION
        // Folding a virtual string's length emits nothing, so the guard is removed.
        let mut opt = Optimizer::new();
        opt.add_pass(Box::new(OptString::new()));
        let fn_box = Operand::const_in(Const::Int(0x3001), &opt.arena);
        let c2 = Operand::const_in(Const::Int(2), &opt.arena);
        let vplain = OpRc::new(Op::new(OpCode::Newstr, &[c2]));
        vplain.pos().set(OpRef::ref_op(10));
        let vplain_opnd = Operand::from_bound_op(&vplain);
        let concat = OpRc::new(Op::with_descr(
            OpCode::CallR,
            &[fn_box, rop(0), rop(1)],
            make_oopspec_call_descr(11, OopSpecIndex::StrConcat),
        ));
        concat.pos().set(OpRef::ref_op(11));
        let strlen = OpRc::new(Op::new(OpCode::Strlen, &[vplain_opnd]));
        strlen.pos().set(OpRef::int_op(12));
        let guard = OpRc::new(Op::new(OpCode::GuardNoException, &[]));
        guard.pos().set(OpRef::void_op(13));
        let ops = [vplain, concat, strlen, guard];
        seed_guard_snapshots(&mut opt, &ops);
        let mut consts = majit_ir::ConstMap::default();
        let out = opt
            .optimize_with_constants_and_inputs_oprc(&ops, &mut consts, 4)
            .expect("optimize must succeed");
        assert!(
            !out.iter().any(|op| op.opcode == OpCode::Strlen),
            "virtual plain STRLEN must fold without emitting"
        );
        assert!(
            !out.iter().any(|op| op.opcode == OpCode::GuardNoException),
            "folded virtual STRLEN must preserve last_emitted_removed"
        );

        // Case 3: STR_CONCAT; COPYSTRCONTENT(non_virtual_src, non_virtual_dst, 0, 0, 2);
        // GUARD_NO_EXCEPTION — inline `copy_str_content_with` emits STRGETITEM/STRSETITEM
        // through `emit_for_force_rc_with`, clearing `last_emitted_removed`.
        let mut opt = Optimizer::new();
        opt.add_pass(Box::new(OptString::new()));
        let fn_box = Operand::const_in(Const::Int(0x3002), &opt.arena);
        let c0 = Operand::const_in(Const::Int(0), &opt.arena);
        let c2 = Operand::const_in(Const::Int(2), &opt.arena);
        let src = rop(0);
        let dst = rop(1);
        let concat = OpRc::new(Op::with_descr(
            OpCode::CallR,
            &[fn_box, rop(2), rop(3)],
            make_oopspec_call_descr(12, OopSpecIndex::StrConcat),
        ));
        concat.pos().set(OpRef::ref_op(10));
        let copy = OpRc::new(Op::new(
            OpCode::Copystrcontent,
            &[src, dst, c0.clone(), c0, c2],
        ));
        copy.pos().set(OpRef::void_op(11));
        let guard = OpRc::new(Op::new(OpCode::GuardNoException, &[]));
        guard.pos().set(OpRef::void_op(12));
        let ops = [concat, copy, guard];
        seed_guard_snapshots(&mut opt, &ops);
        let mut consts = majit_ir::ConstMap::default();
        let out = opt
            .optimize_with_constants_and_inputs_oprc(&ops, &mut consts, 4)
            .expect("optimize must succeed");
        assert!(
            out.iter().any(|op| op.opcode == OpCode::Strsetitem),
            "inline COPYSTRCONTENT must emit STRSETITEM"
        );
        assert!(
            out.iter().any(|op| op.opcode == OpCode::GuardNoException),
            "helper-emitted COPYSTRCONTENT must clear last_emitted_removed and retain GuardNoException"
        );
    }

    #[test]
    fn test_restart_folded_before_optstring_preserves_last_emitted_removed() {
        // Case 1: comparing two distinct virtual 1-char strings holding the same
        // constant restarts `INT_EQ(97, 97)`, which OptRewrite folds before it
        // reaches OptString; `last_emitted_removed` from STR_CONCAT stays set.
        let mut opt = Optimizer::new();
        opt.add_pass(Box::new(crate::optimizeopt::intbounds::OptIntBounds::new()));
        opt.add_pass(Box::new(crate::optimizeopt::rewrite::OptRewrite::new()));
        opt.add_pass(Box::new(OptString::new()));
        let fn_concat = Operand::const_in(Const::Int(0x4000), &opt.arena);
        let fn_eq = Operand::const_in(Const::Int(0x4001), &opt.arena);
        let c0 = Operand::const_in(Const::Int(0), &opt.arena);
        let c1 = Operand::const_in(Const::Int(1), &opt.arena);
        let ch_a = Operand::const_in(Const::Int(b'a' as i64), &opt.arena);

        let v1 = OpRc::new(Op::new(OpCode::Newstr, &[c1.clone()]));
        v1.pos().set(OpRef::ref_op(10));
        let v1_opnd = Operand::from_bound_op(&v1);
        let set1 = OpRc::new(Op::new(
            OpCode::Strsetitem,
            &[v1_opnd.clone(), c0.clone(), ch_a.clone()],
        ));
        set1.pos().set(OpRef::void_op(11));

        let v2 = OpRc::new(Op::new(OpCode::Newstr, &[c1]));
        v2.pos().set(OpRef::ref_op(12));
        let v2_opnd = Operand::from_bound_op(&v2);
        let set2 = OpRc::new(Op::new(OpCode::Strsetitem, &[v2_opnd.clone(), c0, ch_a]));
        set2.pos().set(OpRef::void_op(13));

        let concat = OpRc::new(Op::with_descr(
            OpCode::CallR,
            &[fn_concat, rop(0), rop(1)],
            make_oopspec_call_descr(20, OopSpecIndex::StrConcat),
        ));
        concat.pos().set(OpRef::ref_op(14));
        let str_eq = OpRc::new(Op::with_descr(
            OpCode::CallI,
            &[fn_eq, v1_opnd, v2_opnd],
            make_oopspec_call_descr(21, OopSpecIndex::StrEqual),
        ));
        str_eq.pos().set(OpRef::int_op(15));
        let guard = OpRc::new(Op::new(OpCode::GuardNoException, &[]));
        guard.pos().set(OpRef::void_op(16));
        let ops = [v1, set1, v2, set2, concat, str_eq, guard];
        seed_guard_snapshots(&mut opt, &ops);
        let mut consts = majit_ir::ConstMap::default();
        let out = opt
            .optimize_with_constants_and_inputs_oprc(&ops, &mut consts, 4)
            .expect("optimize must succeed");
        assert!(
            !out.iter().any(|op| op.opcode == OpCode::IntEq),
            "restarted INT_EQ(97, 97) must fold before reaching OptString"
        );
        assert!(
            !out.iter().any(|op| op.opcode == OpCode::GuardNoException),
            "Restart folded before OptString must preserve last_emitted_removed"
        );

        // Case 2: comparing two virtual 1-char strings with distinct dynamic chars
        // restarts `INT_EQ(c1, c2)`, which reaches OptString, emits via PassOn,
        // clears `last_emitted_removed`, and retains GuardNoException.
        let mut opt = Optimizer::new();
        opt.add_pass(Box::new(crate::optimizeopt::intbounds::OptIntBounds::new()));
        opt.add_pass(Box::new(crate::optimizeopt::rewrite::OptRewrite::new()));
        opt.add_pass(Box::new(OptString::new()));
        let fn_concat = Operand::const_in(Const::Int(0x4010), &opt.arena);
        let fn_eq = Operand::const_in(Const::Int(0x4011), &opt.arena);
        let c0 = Operand::const_in(Const::Int(0), &opt.arena);
        let c1 = Operand::const_in(Const::Int(1), &opt.arena);
        let dyn1 = iop(2);
        let dyn2 = iop(3);

        let v1 = OpRc::new(Op::new(OpCode::Newstr, &[c1.clone()]));
        v1.pos().set(OpRef::ref_op(10));
        let v1_opnd = Operand::from_bound_op(&v1);
        let set1 = OpRc::new(Op::new(
            OpCode::Strsetitem,
            &[v1_opnd.clone(), c0.clone(), dyn1],
        ));
        set1.pos().set(OpRef::void_op(11));

        let v2 = OpRc::new(Op::new(OpCode::Newstr, &[c1]));
        v2.pos().set(OpRef::ref_op(12));
        let v2_opnd = Operand::from_bound_op(&v2);
        let set2 = OpRc::new(Op::new(OpCode::Strsetitem, &[v2_opnd.clone(), c0, dyn2]));
        set2.pos().set(OpRef::void_op(13));

        let concat = OpRc::new(Op::with_descr(
            OpCode::CallR,
            &[fn_concat, rop(0), rop(1)],
            make_oopspec_call_descr(22, OopSpecIndex::StrConcat),
        ));
        concat.pos().set(OpRef::ref_op(14));
        let str_eq = OpRc::new(Op::with_descr(
            OpCode::CallI,
            &[fn_eq, v1_opnd, v2_opnd],
            make_oopspec_call_descr(23, OopSpecIndex::StrEqual),
        ));
        str_eq.pos().set(OpRef::int_op(15));
        let guard = OpRc::new(Op::new(OpCode::GuardNoException, &[]));
        guard.pos().set(OpRef::void_op(16));
        let ops = [v1, set1, v2, set2, concat, str_eq, guard];
        seed_guard_snapshots(&mut opt, &ops);
        let mut consts = majit_ir::ConstMap::default();
        let out = opt
            .optimize_with_constants_and_inputs_oprc(&ops, &mut consts, 4)
            .expect("optimize must succeed");
        assert!(
            out.iter().any(|op| op.opcode == OpCode::IntEq),
            "restarted INT_EQ(dyn1, dyn2) must reach OptString and emit"
        );
        assert!(
            out.iter().any(|op| op.opcode == OpCode::GuardNoException),
            "restarted INT_EQ emitted by OptString must clear last_emitted_removed"
        );
    }

    #[test]
    fn test_getstrlen_returns_none_for_null_and_non_string_ptrinfo() {
        // `STR_EQUAL(s, NULL)` must rewrite to `PTR_EQ(s, NULL)` without
        // emitting `STRLEN(NULL)`.
        let mut opt = Optimizer::new();
        opt.add_pass(Box::new(OptString::new()));
        let fn_eq = Operand::const_in(Const::Int(0x5100), &opt.arena);
        let null_ptr = Operand::const_in(Const::from_gcref(majit_ir::GcRef::NULL), &opt.arena);
        let s = rop(0);
        let str_eq = OpRc::new(Op::with_descr(
            OpCode::CallI,
            &[fn_eq, s, null_ptr],
            make_oopspec_call_descr(51, OopSpecIndex::StrEqual),
        ));
        str_eq.pos().set(OpRef::int_op(10));
        let finish = OpRc::new(Op::new(OpCode::Finish, &[Operand::from_bound_op(&str_eq)]));
        finish.pos().set(OpRef::void_op(11));

        let mut consts = majit_ir::ConstMap::default();
        let out = opt
            .optimize_with_constants_and_inputs_oprc(&[str_eq, finish], &mut consts, 1)
            .expect("optimize must succeed");
        assert!(
            !out.iter().any(|op| op.opcode == OpCode::Strlen),
            "STR_EQUAL against NULL must never emit STRLEN(NULL)"
        );
        assert!(
            out.iter().any(|op| op.opcode == OpCode::PtrEq),
            "STR_EQUAL against unknown s and NULL must rewrite to PtrEq"
        );

        // Non-string PtrInfo (`NonNull`) must return `None` from `getstrlen_with`
        // and pass `STRLEN` onward without emitting a duplicate extra `STRLEN`.
        let pass = OptString::new();
        pass.setup();
        let mut ctx = OptContext::with_num_inputs_and_start_pos(4, 0, 0, 50);
        let p0 = rop(0);
        ctx.set_ptr_info(&p0, PtrInfo::nonnull());
        assert!(ctx.getstrlen_with(&mut None, &p0, mode_string).is_none());
        let strlen = OpRc::new(Op::new(OpCode::Strlen, &[p0]));
        strlen.pos().set(OpRef::int_op(10));
        let res = pass.propagate_forward(&strlen, &strlen, &mut None, &mut ctx);
        assert!(matches!(res, OptimizationResult::PassOn));
        assert!(ctx.new_operations.is_empty());
    }

    #[test]
    fn test_str2unicode_constant_folds_and_drops_guard_and_rejects_non_ascii() {
        let ascii_ref = majit_ir::GcRef(0x1111_0000);
        let non_ascii_ref = majit_ir::GcRef(0x2222_0000);
        let uni_out_ref = majit_ir::GcRef(0x3333_0000);
        let resolver: crate::optimizeopt::info::StringContentResolver =
            std::sync::Arc::new(move |r, mode| {
                if mode != mode_string {
                    return None;
                }
                if r == ascii_ref {
                    Some(vec![b'h' as i64, b'i' as i64])
                } else if r == non_ascii_ref {
                    Some(vec![b'a' as i64, 0x80])
                } else {
                    None
                }
            });
        let alloc: crate::optimizeopt::info::StringConstantAllocator =
            std::sync::Arc::new(move |chars, is_unicode| {
                if is_unicode && chars == [b'h' as i64, b'i' as i64] {
                    uni_out_ref
                } else {
                    majit_ir::GcRef::NULL
                }
            });

        // Case 1: ASCII constant folds and drops trailing GuardNoException.
        let mut opt = Optimizer::new();
        opt.string_content_resolver = Some(resolver.clone());
        opt.string_constant_alloc = Some(alloc.clone());
        opt.add_pass(Box::new(OptString::new()));
        let fn_s2u = Operand::const_in(Const::Int(0x5200), &opt.arena);
        let c_ascii = Operand::const_in(Const::from_gcref(ascii_ref), &opt.arena);
        let call = OpRc::new(Op::with_descr(
            OpCode::CallR,
            &[fn_s2u, c_ascii],
            make_oopspec_call_descr(52, OopSpecIndex::Str2Unicode),
        ));
        call.pos().set(OpRef::ref_op(10));
        let guard = OpRc::new(Op::new(OpCode::GuardNoException, &[]));
        guard.pos().set(OpRef::void_op(11));
        let finish = OpRc::new(Op::new(OpCode::Finish, &[Operand::from_bound_op(&call)]));
        finish.pos().set(OpRef::void_op(12));
        let ops = [call, guard, finish];
        seed_guard_snapshots(&mut opt, &ops);
        let mut consts = majit_ir::ConstMap::default();
        let out = opt
            .optimize_with_constants_and_inputs_oprc(&ops, &mut consts, 0)
            .expect("optimize must succeed");
        assert!(
            !out.iter().any(|op| op.opcode == OpCode::CallR),
            "ASCII STR2UNICODE must fold away"
        );
        assert!(
            !out.iter().any(|op| op.opcode == OpCode::GuardNoException),
            "folded STR2UNICODE must drop its trailing GuardNoException"
        );
        let finish_out = out
            .iter()
            .find(|op| op.opcode == OpCode::Finish)
            .expect("Finish must remain");
        assert_eq!(
            finish_out.arg(0).const_value(),
            Some(Value::Ref(uni_out_ref))
        );

        // Case 2: Non-ASCII constant (> 127) must keep CallR and GuardNoException.
        let mut opt2 = Optimizer::new();
        opt2.string_content_resolver = Some(resolver);
        opt2.string_constant_alloc = Some(alloc);
        opt2.add_pass(Box::new(OptString::new()));
        let fn_s2u = Operand::const_in(Const::Int(0x5201), &opt2.arena);
        let c_non_ascii = Operand::const_in(Const::from_gcref(non_ascii_ref), &opt2.arena);
        let call2 = OpRc::new(Op::with_descr(
            OpCode::CallR,
            &[fn_s2u, c_non_ascii],
            make_oopspec_call_descr(53, OopSpecIndex::Str2Unicode),
        ));
        call2.pos().set(OpRef::ref_op(10));
        let guard2 = OpRc::new(Op::new(OpCode::GuardNoException, &[]));
        guard2.pos().set(OpRef::void_op(11));
        let ops2 = [call2, guard2];
        seed_guard_snapshots(&mut opt2, &ops2);
        let mut consts2 = majit_ir::ConstMap::default();
        let out2 = opt2
            .optimize_with_constants_and_inputs_oprc(&ops2, &mut consts2, 0)
            .expect("optimize must succeed");
        assert!(
            out2.iter().any(|op| op.opcode == OpCode::CallR),
            "non-ASCII STR2UNICODE must remain residual"
        );
        assert!(
            out2.iter().any(|op| op.opcode == OpCode::GuardNoException),
            "residual STR2UNICODE must keep its trailing GuardNoException"
        );
    }

    #[test]
    fn test_strgetitem_slice_rebase_retries_plain_and_constptr_folds() {
        let src_ref = majit_ir::GcRef(0x4444_0000);
        let resolver: crate::optimizeopt::info::StringContentResolver =
            std::sync::Arc::new(move |r, mode| {
                if r == src_ref && mode == mode_string {
                    Some(vec![b'x' as i64, b'y' as i64, b'z' as i64])
                } else {
                    None
                }
            });

        // Slice of a ConstPtr rebases through `_int_add` and folds via `_strgetitem`.
        let mut opt = Optimizer::new();
        opt.string_content_resolver = Some(resolver);
        opt.add_pass(Box::new(crate::optimizeopt::intbounds::OptIntBounds::new()));
        opt.add_pass(Box::new(OptString::new()));
        let fn_slice = Operand::const_in(Const::Int(0x5300), &opt.arena);
        let c_src = Operand::const_in(Const::from_gcref(src_ref), &opt.arena);
        let c1 = Operand::const_in(Const::Int(1), &opt.arena);
        let c3 = Operand::const_in(Const::Int(3), &opt.arena);
        let slice = OpRc::new(Op::with_descr(
            OpCode::CallR,
            &[fn_slice, c_src, c1.clone(), c3],
            make_oopspec_call_descr(54, OopSpecIndex::StrSlice),
        ));
        slice.pos().set(OpRef::ref_op(10));
        let getitem = OpRc::new(Op::new(
            OpCode::Strgetitem,
            &[Operand::from_bound_op(&slice), c1],
        ));
        getitem.pos().set(OpRef::int_op(11));
        let finish = OpRc::new(Op::new(OpCode::Finish, &[Operand::from_bound_op(&getitem)]));
        finish.pos().set(OpRef::void_op(12));

        let mut consts = majit_ir::ConstMap::default();
        let out = opt
            .optimize_with_constants_and_inputs_oprc(&[slice, getitem, finish], &mut consts, 0)
            .expect("optimize must succeed");
        assert!(
            !out.iter().any(|op| op.opcode == OpCode::Strgetitem),
            "slice of ConstPtr must rebase and fold STRGETITEM"
        );
        let finish_out = out
            .iter()
            .find(|op| op.opcode == OpCode::Finish)
            .expect("Finish must remain");
        assert_eq!(finish_out.arg(0).const_int(), Some(b'z' as i64));
    }

    #[test]
    fn test_optstring_does_not_force_virtual_before_optpure() {
        let pass = OptString::new();
        pass.setup();
        let mut ctx = OptContext::with_num_inputs_and_start_pos(4, 0, 0, 50);
        let vstr = rop(0);
        set_vstring_plain(&mut ctx, &vstr, vec![Some(iop(1)), Some(iop(2))]);

        let call = OpRc::new(Op::new(OpCode::CallN, &[vstr.clone()]));
        call.pos().set(OpRef::void_op(10));
        let res = pass.propagate_forward(&call, &call, &mut None, &mut ctx);
        assert!(matches!(res, OptimizationResult::PassOn));
        assert!(
            ctx.is_virtual(&vstr),
            "OptString must leave virtual string forcing to OptEarlyForce / emit"
        );
        assert!(ctx.new_operations.is_empty());
    }

    #[test]
    fn test_nested_concat_force_with_unresolved_const_emits_strlen_before_newstr() {
        let mut opt = Optimizer::default_pipeline();
        let fn_concat = Operand::const_in(Const::Int(0x5400), &opt.arena);
        let c_left = Operand::const_in(Const::from_gcref(majit_ir::GcRef(0x1111)), &opt.arena);
        let c_right = Operand::const_in(Const::from_gcref(majit_ir::GcRef(0x2222)), &opt.arena);
        let dyn_str = crate::history::test_support::rooted_inputarg_operand(majit_ir::Type::Ref, 0);

        let v1 = OpRc::new(Op::with_descr(
            OpCode::CallPureR,
            &[fn_concat.clone(), c_left, dyn_str.clone()],
            make_oopspec_call_descr(55, OopSpecIndex::StrConcat),
        ));
        v1.pos().set(OpRef::ref_op(10));
        let v2 = OpRc::new(Op::with_descr(
            OpCode::CallPureR,
            &[fn_concat.clone(), Operand::from_bound_op(&v1), c_right],
            make_oopspec_call_descr(55, OopSpecIndex::StrConcat),
        ));
        v2.pos().set(OpRef::ref_op(11));
        let use_v2 = OpRc::new(Op::new(
            OpCode::CallR,
            &[fn_concat, Operand::from_bound_op(&v2)],
        ));
        use_v2.pos().set(OpRef::ref_op(12));

        let mut consts = majit_ir::ConstMap::default();
        let out = opt
            .optimize_with_constants_and_inputs_oprc(&[v1, v2, use_v2], &mut consts, 1)
            .expect("optimize must succeed");

        let mut defined = std::collections::HashSet::new();
        let mut newstr_indices = Vec::new();
        let mut strlen_indices = Vec::new();
        for (idx, op) in out.iter().enumerate() {
            for arg in op.args_slice() {
                if arg.is_resop() {
                    let pos = arg.to_opref();
                    assert!(
                        defined.contains(&pos),
                        "op[{idx}] {:?} uses {pos:?} before its definition in trace: {:?}",
                        op.opcode,
                        out.iter()
                            .map(|o| (o.opcode, o.pos().get()))
                            .collect::<Vec<_>>()
                    );
                }
            }
            if op.opcode == OpCode::Newstr {
                newstr_indices.push(idx);
            } else if op.opcode == OpCode::Strlen {
                strlen_indices.push(idx);
            }
            let pos = op.pos().get();
            if !pos.is_none() {
                defined.insert(pos);
            }
        }
        assert_eq!(
            newstr_indices.len(),
            1,
            "inner virtual concat must not be forced separately; ops={:?}",
            out.iter().map(|o| o.opcode).collect::<Vec<_>>()
        );
        assert!(
            !strlen_indices.is_empty(),
            "unresolved leaves must emit STRLEN; ops={:?}",
            out.iter().map(|o| o.opcode).collect::<Vec<_>>()
        );
        let newstr_at = newstr_indices[0];
        assert!(
            strlen_indices.iter().all(|&i| i < newstr_at),
            "all STRLEN ops must precede NEWSTR: strlen={strlen_indices:?}, newstr={newstr_at}"
        );
    }

    #[test]
    fn test_strgetitem_preserves_descr_and_passes_on_when_unchanged() {
        let pass = OptString::new();
        pass.setup();
        let mut ctx = OptContext::with_num_inputs_and_start_pos(4, 0, 0, 50);
        let str_descr = majit_ir::descr::make_array_descr(17, 1, majit_ir::Type::Int);

        // Case 1: unchanged residual STRGETITEM returns PassOn (keeping op and descr).
        let s = rop(0);
        let idx = iop(1);
        let getitem = OpRc::new(Op::with_descr(
            OpCode::Strgetitem,
            &[s.clone(), idx.clone()],
            str_descr.clone(),
        ));
        getitem.pos().set(OpRef::int_op(10));
        let res = pass.propagate_forward(&getitem, &getitem, &mut None, &mut ctx);
        assert!(
            matches!(res, OptimizationResult::PassOn),
            "unchanged residual STRGETITEM must PassOn"
        );
        assert!(
            getitem
                .getdescr()
                .is_some_and(|d| std::sync::Arc::ptr_eq(&d, &str_descr)),
            "original STRGETITEM must keep its ArrayDescr"
        );

        // Case 2: virtual-slice rebase returns Replace and preserves ArrayDescr.
        let slice = rop(2);
        let start = Operand::const_in(Const::Int(3), &ctx.arena);
        let len = Operand::const_in(Const::Int(5), &ctx.arena);
        set_vstring_slice(&mut ctx, &slice, s, start, len);
        let getitem2 = OpRc::new(Op::with_descr(
            OpCode::Strgetitem,
            &[slice, idx],
            str_descr.clone(),
        ));
        getitem2.pos().set(OpRef::int_op(11));
        match pass.propagate_forward(&getitem2, &getitem2, &mut None, &mut ctx) {
            OptimizationResult::Replace(replaced) => {
                assert_eq!(replaced.opcode, OpCode::Strgetitem);
                assert!(
                    replaced
                        .getdescr()
                        .is_some_and(|d| std::sync::Arc::ptr_eq(&d, &str_descr)),
                    "rebased STRGETITEM must preserve its ArrayDescr"
                );
            }
            other => panic!("expected Replace for virtual-slice STRGETITEM, got {other:?}"),
        }
    }

    #[test]
    fn test_strhash_and_unicodehash_fold_constptr_via_getstrhash() {
        let ref_abc = majit_ir::GcRef(0x5555_0000);
        let ref_empty = majit_ir::GcRef(0x5555_0010);
        let ref_ab = majit_ir::GcRef(0x5555_0020);
        let resolver: crate::optimizeopt::info::StringContentResolver =
            std::sync::Arc::new(move |r, mode| {
                if r == ref_abc && mode == mode_string {
                    Some(vec![b'a' as i64, b'b' as i64, b'c' as i64])
                } else if r == ref_empty && mode == mode_string {
                    Some(Vec::new())
                } else if r == ref_ab && mode == mode_unicode {
                    Some(vec![b'a' as i64, b'b' as i64])
                } else {
                    None
                }
            });

        let expected_hash = |bytes: &[u8]| -> i64 {
            let Some(&first) = bytes.first() else {
                return -1;
            };
            let mut x = (first as isize) << 7;
            for &c in bytes {
                x = 1_000_003isize.wrapping_mul(x) ^ (c as isize);
            }
            x ^= bytes.len() as isize;
            if x == 0 { 29_872_897 } else { x as i64 }
        };

        let run_case = |opcode: OpCode, target: majit_ir::GcRef| -> (Optimizer, Vec<OpRc>) {
            let mut opt = Optimizer::new();
            opt.string_content_resolver = Some(resolver.clone());
            opt.add_pass(Box::new(OptString::new()));
            let c_str = Operand::const_in(Const::from_gcref(target), &opt.arena);
            let h = OpRc::new(Op::new(opcode, &[c_str]));
            h.pos().set(OpRef::int_op(10));
            let finish = OpRc::new(Op::new(OpCode::Finish, &[Operand::from_bound_op(&h)]));
            finish.pos().set(OpRef::void_op(11));
            let mut consts = majit_ir::ConstMap::default();
            let out = opt
                .optimize_with_constants_and_inputs_oprc(&[h, finish], &mut consts, 0)
                .expect("optimize must succeed");
            (opt, out)
        };

        let (_opt_abc, out_abc) = run_case(OpCode::Strhash, ref_abc);
        assert!(!out_abc.iter().any(|op| op.opcode == OpCode::Strhash));
        assert_eq!(
            out_abc
                .iter()
                .find(|op| op.opcode == OpCode::Finish)
                .unwrap()
                .arg(0)
                .const_int(),
            Some(expected_hash(b"abc"))
        );

        let (_opt_empty, out_empty) = run_case(OpCode::Strhash, ref_empty);
        assert!(!out_empty.iter().any(|op| op.opcode == OpCode::Strhash));
        assert_eq!(
            out_empty
                .iter()
                .find(|op| op.opcode == OpCode::Finish)
                .unwrap()
                .arg(0)
                .const_int(),
            Some(-1)
        );

        let (_opt_uni, out_uni) = run_case(OpCode::Unicodehash, ref_ab);
        assert!(!out_uni.iter().any(|op| op.opcode == OpCode::Unicodehash));
        assert_eq!(
            out_uni
                .iter()
                .find(|op| op.opcode == OpCode::Finish)
                .unwrap()
                .arg(0)
                .const_int(),
            Some(expected_hash(b"ab"))
        );

        let (_opt_null, out_null) = run_case(OpCode::Strhash, majit_ir::GcRef::NULL);
        assert!(
            out_null.iter().any(|op| op.opcode == OpCode::Strhash),
            "Strhash(NULL) must remain residual"
        );

        // Virtual VStringPlainInfo must not fold Strhash.
        let pass = OptString::new();
        pass.setup();
        let mut ctx = OptContext::with_num_inputs_and_start_pos(4, 0, 0, 50);
        ctx.string_content_resolver = Some(resolver);
        let vstr = rop(0);
        set_vstring_plain(&mut ctx, &vstr, vec![Some(iop(1)), Some(iop(2))]);
        let h_virt = OpRc::new(Op::new(OpCode::Strhash, &[vstr]));
        h_virt.pos().set(OpRef::int_op(12));
        assert!(matches!(
            pass.propagate_forward(&h_virt, &h_virt, &mut None, &mut ctx),
            OptimizationResult::PassOn
        ));
    }

    #[test]
    fn test_strhash_prefers_cpu_over_resolver_without_speculative_gate() {
        use crate::cpu::{Cpu, DefaultCpu};

        struct FixedStrhashCpu;
        impl Cpu for FixedStrhashCpu {
            fn bh_classof(&self, gcref: majit_ir::GcRef) -> i64 {
                DefaultCpu.bh_classof(gcref)
            }
            fn bh_getfield_gc_i(&self, base: usize, descr: &dyn majit_ir::FieldDescr) -> i64 {
                DefaultCpu.bh_getfield_gc_i(base, descr)
            }
            fn bh_getfield_gc_r(
                &self,
                base: usize,
                descr: &dyn majit_ir::FieldDescr,
            ) -> majit_ir::GcRef {
                DefaultCpu.bh_getfield_gc_r(base, descr)
            }
            fn bh_getfield_gc_f(&self, base: usize, descr: &dyn majit_ir::FieldDescr) -> f64 {
                DefaultCpu.bh_getfield_gc_f(base, descr)
            }
            // Deliberately do NOT override str_descr/unicode_descr or
            // protect_speculative_string/unicode: optimize_strhash calls
            // bh_strhash/bh_unicodehash directly.
            fn bh_strhash(&self, _string: majit_ir::GcRef) -> Option<i64> {
                Some(0x1234_5678)
            }
            fn bh_unicodehash(&self, _unicode: majit_ir::GcRef) -> Option<i64> {
                Some(0x2345_6789)
            }
        }

        let resolver: crate::optimizeopt::info::StringContentResolver =
            std::sync::Arc::new(|_gcref, _mode| Some(vec![b'a' as i64, b'b' as i64]));

        for (opcode, expected) in [
            (OpCode::Strhash, 0x1234_5678),
            (OpCode::Unicodehash, 0x2345_6789),
        ] {
            let mut opt = Optimizer::new();
            opt.cpu = std::sync::Arc::new(FixedStrhashCpu);
            opt.string_content_resolver = Some(resolver.clone());
            opt.add_pass(Box::new(OptString::new()));
            let c_str =
                Operand::const_in(Const::from_gcref(majit_ir::GcRef(0x6666_0000)), &opt.arena);
            let h = OpRc::new(Op::new(opcode, &[c_str]));
            h.pos().set(OpRef::int_op(10));
            let finish = OpRc::new(Op::new(OpCode::Finish, &[Operand::from_bound_op(&h)]));
            finish.pos().set(OpRef::void_op(11));

            let mut consts = majit_ir::ConstMap::default();
            let out = opt
                .optimize_with_constants_and_inputs_oprc(&[h, finish], &mut consts, 0)
                .expect("optimize must succeed");
            assert!(
                !out.iter().any(|op| op.opcode == opcode),
                "{opcode:?} must fold via Cpu hash method"
            );
            assert_eq!(
                out.iter()
                    .find(|op| op.opcode == OpCode::Finish)
                    .unwrap()
                    .arg(0)
                    .const_int(),
                Some(expected)
            );
        }
    }

    #[test]
    fn test_str_lenbound_shared_with_strlen_result_and_cloned_on_unroll() {
        let mut opt = Optimizer::new();
        opt.add_pass(Box::new(crate::optimizeopt::intbounds::OptIntBounds::new()));
        opt.add_pass(Box::new(crate::optimizeopt::rewrite::OptRewrite::new()));
        opt.add_pass(Box::new(OptString::new()));

        let p0_ia = majit_ir::InputArgRc::new(majit_ir::InputArg::new_ref(0));
        let p0 = Operand::InputArg(&p0_ia);
        let c1 = Operand::const_in(Const::Int(1), &opt.arena);

        let len_op = OpRc::new(Op::new(OpCode::Strlen, std::slice::from_ref(&p0)));
        len_op.pos().set(OpRef::int_op(10));
        let len_b = Operand::from_bound_op(&len_op);

        let cmp_op = OpRc::new(Op::new(OpCode::IntGe, &[len_b.clone(), c1]));
        cmp_op.pos().set(OpRef::int_op(11));
        let cmp_b = Operand::from_bound_op(&cmp_op);

        let guard_op = OpRc::new(Op::new(OpCode::GuardTrue, &[cmp_b]));
        guard_op.pos().set(OpRef::void_op(12));

        let finish_op = OpRc::new(Op::new(OpCode::Finish, &[len_b.clone()]));
        finish_op.pos().set(OpRef::void_op(13));

        let ops = [len_op, cmp_op, guard_op, finish_op];
        seed_guard_snapshots(&mut opt, &ops);
        let mut consts = majit_ir::ConstMap::default();
        let _out = opt
            .optimize_with_constants_and_inputs_oprc(&ops, &mut consts, 1)
            .expect("optimize must succeed");

        let preamble_info = p0
            .ptr_info_handle()
            .expect("p0 must carry StrPtrInfo after Strlen");
        let lower = match &*preamble_info.borrow() {
            PtrInfo::Str(sinfo) => {
                let rc = sinfo
                    .lenbound
                    .as_ref()
                    .expect("StrPtrInfo.lenbound must be populated");
                assert!(
                    majit_ir::intbound::IntBoundRc::ptr_eq(
                        rc,
                        &len_b
                            .int_bound_handle()
                            .expect("len_b must share IntBoundRc"),
                    ),
                    "STRLEN result must share the exact StrPtrInfo.lenbound cell"
                );
                rc.borrow().lower
            }
            other => panic!("expected PtrInfo::Str, got {other:?}"),
        };
        assert!(
            lower >= 1,
            "GUARD_TRUE(INT_GE(len, 1)) must tighten StrPtrInfo.lenbound.lower, got {lower}"
        );

        // StrPtrInfo::make_guards must observe the tightened bound and emit STRLEN.
        let mut ctx = OptContext::with_num_inputs_and_start_pos(2, 0, 0, 50);
        let mut short = Vec::new();
        assert!(
            preamble_info
                .borrow()
                .make_guards(&p0, &mut short, &mut ctx)
        );
        assert!(
            short.iter().any(|op| op.opcode == OpCode::Strlen),
            "make_guards must emit STRLEN when shared lenbound.lower >= 1"
        );

        // setinfo_from_preamble must deep-clone lenbound into an independent cell.
        let peeled_ia = majit_ir::InputArgRc::new(majit_ir::InputArg::new_ref(0));
        let peeled_p0 = Operand::InputArg(&peeled_ia);
        ctx.setinfo_from_preamble(&peeled_p0, &preamble_info, None);
        let peeled_info = peeled_p0
            .ptr_info_handle()
            .expect("peeled_p0 must carry imported StrPtrInfo");
        let peeled_rc = match &*peeled_info.borrow() {
            PtrInfo::Str(sinfo) => sinfo
                .lenbound
                .clone()
                .expect("imported StrPtrInfo must carry lenbound"),
            other => panic!("expected imported PtrInfo::Str, got {other:?}"),
        };
        {
            let pre_borrow = preamble_info.borrow();
            let pre_rc = match &*pre_borrow {
                PtrInfo::Str(sinfo) => sinfo.lenbound.as_ref().unwrap(),
                _ => unreachable!(),
            };
            assert!(
                !majit_ir::intbound::IntBoundRc::ptr_eq(pre_rc, &peeled_rc),
                "setinfo_from_preamble must clone StrPtrInfo.lenbound into a fresh IntBoundRc"
            );
        }
        let _ = peeled_rc.borrow_mut().make_ge_const(5);
        let pre_lower = match &*preamble_info.borrow() {
            PtrInfo::Str(sinfo) => sinfo.lenbound.as_ref().unwrap().borrow().lower,
            _ => unreachable!(),
        };
        assert_eq!(pre_lower, lower, "preamble lenbound must stay untouched");

        // emit_strlen_for_box_with followed by postprocess_strlen must not
        // double-borrow the shared RefCell<IntBound>.
        let mut opt2 = Optimizer::new();
        opt2.add_pass(Box::new(crate::optimizeopt::intbounds::OptIntBounds::new()));
        opt2.add_pass(Box::new(OptString::new()));
        let mut ctx2 = OptContext::with_num_inputs_and_start_pos(2, 0, 0, 50);
        let s_box = rop(0);
        ctx2.set_ptr_info(
            &s_box,
            PtrInfo::Str(StrPtrInfo {
                lenbound: None,
                lgtop: None,
                mode: mode_string,
                length: -1,
                _is_virtual: false,
                variant: VStringVariant::Ptr,
                last_guard_pos: -1,
                avpi: crate::optimizeopt::info::AbstractVirtualPtrInfo::new(),
            }),
        );
        let mut opt_ref = Some(&mut opt2);
        let emitted_len = ctx2.emit_strlen_for_box_with(&mut opt_ref, &s_box, &s_box, mode_string);
        let s_rc = match &*s_box.ptr_info_handle().unwrap().borrow() {
            PtrInfo::Str(sinfo) => sinfo.lenbound.clone().unwrap(),
            _ => unreachable!(),
        };
        assert!(majit_ir::intbound::IntBoundRc::ptr_eq(
            &s_rc,
            &emitted_len.int_bound_handle().unwrap(),
        ));
    }

    #[test]
    fn test_concat_getstrlen_caches_child_lgtop() {
        let mut ctx = OptContext::with_num_inputs_and_start_pos(4, 0, 0, 50);
        let left = rop(0);
        let right = rop(1);
        let concat = rop(2);
        let ca = Operand::const_in(Const::Int(b'a' as i64), &ctx.arena);
        let cb = Operand::const_in(Const::Int(b'b' as i64), &ctx.arena);
        let cc = Operand::const_in(Const::Int(b'c' as i64), &ctx.arena);

        set_vstring_plain(&mut ctx, &left, vec![Some(ca.clone()), Some(cb.clone())]);
        set_vstring_plain(&mut ctx, &right, vec![Some(ca), Some(cb), Some(cc)]);
        set_vstring_concat(&mut ctx, &concat, left.clone(), right.clone());

        let total = ctx
            .getstrlen_with(&mut None, &concat, mode_string)
            .expect("concat getstrlen must return Some");
        assert_eq!(total.const_int(), Some(5));

        let left_lgtop = match ctx.getptrinfo(&left) {
            Some(PtrInfo::Str(sinfo)) => sinfo.lgtop.and_then(|o| o.const_int()),
            other => panic!("expected left Plain StrPtrInfo, got {other:?}"),
        };
        let right_lgtop = match ctx.getptrinfo(&right) {
            Some(PtrInfo::Str(sinfo)) => sinfo.lgtop.and_then(|o| o.const_int()),
            other => panic!("expected right Plain StrPtrInfo, got {other:?}"),
        };
        assert_eq!(left_lgtop, Some(2));
        assert_eq!(right_lgtop, Some(3));
    }

    #[test]
    fn test_strgetitem_and_constant_string_spec_cpu_fallback() {
        use crate::cpu::{Cpu, DefaultCpu};

        struct StubStringCpu;
        impl Cpu for StubStringCpu {
            fn bh_classof(&self, gcref: majit_ir::GcRef) -> i64 {
                DefaultCpu.bh_classof(gcref)
            }
            fn bh_getfield_gc_i(&self, base: usize, descr: &dyn majit_ir::FieldDescr) -> i64 {
                DefaultCpu.bh_getfield_gc_i(base, descr)
            }
            fn bh_getfield_gc_r(
                &self,
                base: usize,
                descr: &dyn majit_ir::FieldDescr,
            ) -> majit_ir::GcRef {
                DefaultCpu.bh_getfield_gc_r(base, descr)
            }
            fn bh_getfield_gc_f(&self, base: usize, descr: &dyn majit_ir::FieldDescr) -> f64 {
                DefaultCpu.bh_getfield_gc_f(base, descr)
            }
            // Deliberately do NOT override str_descr/unicode_descr or
            // protect_speculative_string/unicode: typed constant-string reads
            // call bh_* directly.
            fn bh_strlen(&self, _string: majit_ir::GcRef) -> Option<i64> {
                Some(3)
            }
            fn bh_strgetitem(&self, _string: majit_ir::GcRef, index: i64) -> Option<i64> {
                [b'x' as i64, b'y' as i64, b'z' as i64]
                    .get(usize::try_from(index).ok()?)
                    .copied()
            }
            fn bh_unicodelen(&self, _unicode: majit_ir::GcRef) -> Option<i64> {
                Some(2)
            }
            fn bh_unicodegetitem(&self, _unicode: majit_ir::GcRef, index: i64) -> Option<i64> {
                [0x03b1_i64, 0x03b2_i64]
                    .get(usize::try_from(index).ok()?)
                    .copied()
            }
        }

        let gcref = majit_ir::GcRef(0x7777_0000);
        let mut ctx = OptContext::with_num_inputs_and_start_pos(2, 0, 0, 50);
        ctx.cpu = std::sync::Arc::new(StubStringCpu);
        assert!(ctx.string_content_resolver.is_none());

        let c_info = PtrInfo::Constant(gcref);
        assert_eq!(
            c_info.get_constant_string_spec(&ctx, mode_string),
            Some(vec![b'x' as i64, b'y' as i64, b'z' as i64])
        );
        assert_eq!(
            c_info.get_constant_string_spec(&ctx, mode_unicode),
            Some(vec![0x03b1_i64, 0x03b2_i64])
        );

        for (opcode, idx, expected) in [
            (OpCode::Strgetitem, 1, b'y' as i64),
            (OpCode::Unicodegetitem, 1, 0x03b2_i64),
        ] {
            let mut opt = Optimizer::new();
            opt.cpu = std::sync::Arc::new(StubStringCpu);
            opt.add_pass(Box::new(OptString::new()));
            let c_str = Operand::const_in(Const::from_gcref(gcref), &opt.arena);
            let c_idx = Operand::const_in(Const::Int(idx), &opt.arena);
            let get = OpRc::new(Op::new(opcode, &[c_str, c_idx]));
            get.pos().set(OpRef::int_op(10));
            let finish = OpRc::new(Op::new(OpCode::Finish, &[Operand::from_bound_op(&get)]));
            finish.pos().set(OpRef::void_op(11));

            let mut consts = majit_ir::ConstMap::default();
            let out = opt
                .optimize_with_constants_and_inputs_oprc(&[get, finish], &mut consts, 0)
                .expect("optimize must succeed");
            assert!(
                !out.iter().any(|op| op.opcode == opcode),
                "{opcode:?} must fold via Cpu fallback"
            );
            assert_eq!(
                out.iter()
                    .find(|op| op.opcode == OpCode::Finish)
                    .unwrap()
                    .arg(0)
                    .const_int(),
                Some(expected)
            );
        }
    }

    #[test]
    fn test_strgetitem_and_unicodegetitem_refine_lenbound_and_preamble_preserves_length() {
        for (opcode, mode) in [
            (OpCode::Strgetitem, mode_string),
            (OpCode::Unicodegetitem, mode_unicode),
        ] {
            let mut opt = Optimizer::new();
            opt.add_pass(Box::new(crate::optimizeopt::intbounds::OptIntBounds::new()));
            opt.add_pass(Box::new(OptString::new()));

            let p0_ia = majit_ir::InputArgRc::new(majit_ir::InputArg::new_ref(0));
            let p0 = Operand::InputArg(&p0_ia);
            let mut ctx = OptContext::with_num_inputs_and_start_pos(1, 0, 0, 10);
            ctx.set_ptr_info(
                &p0,
                PtrInfo::Str(StrPtrInfo {
                    lenbound: None,
                    lgtop: None,
                    mode,
                    length: -1,
                    _is_virtual: false,
                    variant: VStringVariant::Ptr,
                    last_guard_pos: -1,
                    avpi: crate::optimizeopt::info::AbstractVirtualPtrInfo::new(),
                }),
            );
            let c5 = Operand::const_in(Const::Int(5), &ctx.arena);
            let get = OpRc::new(Op::new(opcode, &[p0.clone(), c5]));
            get.pos().set(OpRef::int_op(10));
            let res = Operand::from_bound_op(&get);

            let intbounds = crate::optimizeopt::intbounds::OptIntBounds::new();
            intbounds.propagate_postprocess(&get, &get, &mut ctx);
            let lower = match &*p0.ptr_info_handle().unwrap().borrow() {
                PtrInfo::Str(sinfo) => {
                    sinfo
                        .lenbound
                        .as_ref()
                        .expect("strgetitem/unicodegetitem postprocess must initialize lenbound")
                        .borrow()
                        .lower
                }
                other => panic!("expected PtrInfo::Str, got {other:?}"),
            };
            assert!(
                lower >= 6,
                "{opcode:?}(p0, 5) must tighten lenbound.lower >= 6, got {lower}"
            );
            let res_bound = ctx.getintbound_handle(&res).borrow().clone();
            if mode == mode_string {
                assert_eq!((res_bound.lower, res_bound.upper), (0, 255));
            } else {
                assert_eq!(res_bound.lower, 0);
            }
        }

        // PtrInfo::getlenbound must lazily store StrPtrInfo.lenbound, and
        // setinfo_from_preamble must preserve sinfo.length when lenbound is None.
        let mut ctx = OptContext::with_num_inputs_and_start_pos(2, 0, 0, 20);
        let pre_ia = majit_ir::InputArgRc::new(majit_ir::InputArg::new_ref(0));
        let pre_p0 = Operand::InputArg(&pre_ia);
        ctx.set_ptr_info(
            &pre_p0,
            PtrInfo::Str(StrPtrInfo {
                lenbound: None,
                lgtop: None,
                mode: mode_string,
                length: 4,
                _is_virtual: false,
                variant: VStringVariant::Ptr,
                last_guard_pos: -1,
                avpi: crate::optimizeopt::info::AbstractVirtualPtrInfo::new(),
            }),
        );
        let pre_handle = pre_p0.ptr_info_handle().unwrap();
        let peeled_ia = majit_ir::InputArgRc::new(majit_ir::InputArg::new_ref(0));
        let peeled_p0 = Operand::InputArg(&peeled_ia);
        ctx.setinfo_from_preamble(&peeled_p0, &pre_handle, None);
        match &*peeled_p0.ptr_info_handle().unwrap().borrow() {
            PtrInfo::Str(sinfo) => {
                let b = sinfo.lenbound.as_ref().unwrap().borrow().clone();
                assert_eq!(
                    (b.lower, b.upper),
                    (4, 4),
                    "setinfo_from_preamble must preserve known sinfo.length"
                );
            }
            other => panic!("expected PtrInfo::Str, got {other:?}"),
        }

        // Calling PtrInfo::getlenbound directly must lazily populate lenbound.
        let rc = pre_handle
            .borrow_mut()
            .getlenbound(Some(mode_string), &ctx.arena)
            .expect("StrPtrInfo.getlenbound must return Some");
        match &*pre_handle.borrow() {
            PtrInfo::Str(sinfo) => {
                let stored = sinfo
                    .lenbound
                    .as_ref()
                    .expect("PtrInfo::getlenbound must lazily initialize StrPtrInfo.lenbound");
                assert!(majit_ir::intbound::IntBoundRc::ptr_eq(stored, &rc));
                assert_eq!((stored.borrow().lower, stored.borrow().upper), (4, 4));
            }
            other => panic!("expected PtrInfo::Str, got {other:?}"),
        }
    }

    #[test]
    fn test_strgetitem_invalid_loop_and_get_known_str_length_without_speculative_gate() {
        use crate::cpu::{Cpu, DefaultCpu};

        struct StubLenCpu;
        impl Cpu for StubLenCpu {
            fn bh_classof(&self, gcref: majit_ir::GcRef) -> i64 {
                DefaultCpu.bh_classof(gcref)
            }
            fn bh_getfield_gc_i(&self, base: usize, descr: &dyn majit_ir::FieldDescr) -> i64 {
                DefaultCpu.bh_getfield_gc_i(base, descr)
            }
            fn bh_getfield_gc_r(
                &self,
                base: usize,
                descr: &dyn majit_ir::FieldDescr,
            ) -> majit_ir::GcRef {
                DefaultCpu.bh_getfield_gc_r(base, descr)
            }
            fn bh_getfield_gc_f(&self, base: usize, descr: &dyn majit_ir::FieldDescr) -> f64 {
                DefaultCpu.bh_getfield_gc_f(base, descr)
            }
            fn bh_strlen(&self, _string: majit_ir::GcRef) -> Option<i64> {
                Some(4)
            }
            fn bh_unicodelen(&self, _unicode: majit_ir::GcRef) -> Option<i64> {
                Some(4)
            }
        }

        let gcref = majit_ir::GcRef(0x8888_0000);
        let mut ctx = OptContext::with_num_inputs_and_start_pos(2, 0, 0, 50);
        ctx.cpu = std::sync::Arc::new(StubLenCpu);
        assert_eq!(
            PtrInfo::Constant(gcref).get_known_str_length(&ctx, mode_string),
            Some(4)
        );
        assert_eq!(
            PtrInfo::Constant(gcref).get_known_str_length(&ctx, mode_unicode),
            Some(4)
        );

        let intbounds = crate::optimizeopt::intbounds::OptIntBounds::new();
        for (opcode, mode) in [
            (OpCode::Strgetitem, mode_string),
            (OpCode::Unicodegetitem, mode_unicode),
        ] {
            // Non-constant StrPtrInfo with length == 4 and index == 4 -> InvalidLoop.
            let mut ctx_nc = OptContext::with_num_inputs_and_start_pos(2, 0, 0, 10);
            let p0_ia = majit_ir::InputArgRc::new(majit_ir::InputArg::new_ref(0));
            let p0 = Operand::InputArg(&p0_ia);
            ctx_nc.set_ptr_info(
                &p0,
                PtrInfo::Str(StrPtrInfo {
                    lenbound: None,
                    lgtop: None,
                    mode,
                    length: 4,
                    _is_virtual: false,
                    variant: VStringVariant::Ptr,
                    last_guard_pos: -1,
                    avpi: crate::optimizeopt::info::AbstractVirtualPtrInfo::new(),
                }),
            );
            let c4 = Operand::const_in(Const::Int(4), &ctx_nc.arena);
            let get_nc = OpRc::new(Op::new(opcode, &[p0, c4]));
            get_nc.pos().set(OpRef::int_op(10));
            intbounds.propagate_postprocess(&get_nc, &get_nc, &mut ctx_nc);
            assert!(
                ctx_nc.take_invalid_loop().is_some(),
                "{opcode:?} on non-constant length-4 string at index 4 must signal InvalidLoop"
            );

            // Constant string with CPU length == 4 and index == 4 -> InvalidLoop.
            let mut ctx_c = OptContext::with_num_inputs_and_start_pos(1, 0, 0, 10);
            ctx_c.cpu = std::sync::Arc::new(StubLenCpu);
            let c_str = Operand::const_in(Const::from_gcref(gcref), &ctx_c.arena);
            let c4 = Operand::const_in(Const::Int(4), &ctx_c.arena);
            let get_c = OpRc::new(Op::new(opcode, &[c_str, c4]));
            get_c.pos().set(OpRef::int_op(10));
            intbounds.propagate_postprocess(&get_c, &get_c, &mut ctx_c);
            assert!(
                ctx_c.take_invalid_loop().is_some(),
                "{opcode:?} on constant length-4 string at index 4 must signal InvalidLoop"
            );
        }
    }
}
